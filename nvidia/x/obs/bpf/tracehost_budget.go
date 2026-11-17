package bpf

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/tmc/lib/ebpfhost"
	"github.com/tmc/lib/ebpfhost/bpfprobe"
)

// maxTasks bounds the thread snapshot read from /proc before selection.
const maxTasks = 4096

// A BudgetError reports a BPF probe set that does not fit the group's
// attachment bound. Each symbol needs an entry and a return probe on every
// probed thread. It is returned before any probe is attached.
type BudgetError struct {
	Threads, Symbols int
}

// Attachments returns the attachment count the probe set needs.
func (e *BudgetError) Attachments() int { return 2 * e.Threads * e.Symbols }

func (e *BudgetError) Error() string {
	return fmt.Sprintf("cudatracehost: %d threads x %d symbols x 2 probes = %d attachments exceeds %d; %d threads fit %d symbols, %d symbols fit %d threads; select threads or probe fewer symbols",
		e.Threads, e.Symbols, e.Attachments(), maxAttachments, ThreadBudget(e.Symbols), e.Symbols, SymbolBudget(e.Threads), e.Threads)
}

// SymbolBudget returns the largest number of symbols the BPF backend can
// probe on threads threads. It is the inverse of [ThreadBudget].
func SymbolBudget(threads int) int {
	if threads < 1 {
		return 0
	}
	return maxAttachments / (2 * threads)
}

// CheckBudget reports a [*BudgetError] when probing symbols symbols on
// threads threads exceeds the BPF attachment bound.
func CheckBudget(threads, symbols int) error {
	if threads < 1 || symbols < 1 {
		return fmt.Errorf("cudatracehost: empty probe set: %d threads, %d symbols", threads, symbols)
	}
	if threads > ThreadBudget(symbols) {
		return &BudgetError{Threads: threads, Symbols: symbols}
	}
	return nil
}

// attachProbes checks the budget for threads and len(probes) entry/return
// probes and, only when they fit, calls attach with one configuration per
// thread and probe. config builds probe i on thread tid.
func attachProbes(threads []ThreadSnapshot, probes int, config func(tid, i int) bpfprobe.Config, attach func([]bpfprobe.Config) (*bpfprobe.Group, error)) (*bpfprobe.Group, error) {
	if probes%2 != 0 {
		return nil, fmt.Errorf("cudatracehost: unpaired probe count %d", probes)
	}
	if err := CheckBudget(len(threads), probes/2); err != nil {
		return nil, err
	}
	configs := make([]bpfprobe.Config, 0, len(threads)*probes)
	for _, t := range threads {
		for i := 0; i < probes; i++ {
			configs = append(configs, config(int(t.TID), i))
		}
	}
	return attach(configs)
}

// Thread selection values recorded in [SnapshotCoverage.Selection].
const (
	SelectAll      = "all"            // every thread in the snapshot
	SelectExplicit = "explicit"       // threads listed by Config.Threads
	SelectObserved = "observed_calls" // threads seen calling a probed symbol
)

// selectThreads partitions the snapshot into the threads to probe and the
// excluded rest. A nil keep selects every thread; otherwise keep reports
// whether a thread is probed.
func selectThreads(all []ThreadSnapshot, keep func(uint32) bool) (selected, excluded []ThreadSnapshot) {
	for _, t := range all {
		if keep == nil || keep(t.TID) {
			selected = append(selected, t)
		} else {
			excluded = append(excluded, t)
		}
	}
	return selected, excluded
}

// explicitThreads returns a selector for the listed thread IDs. Every listed
// thread must be present in the snapshot.
func explicitThreads(all []ThreadSnapshot, tids []int) (func(uint32) bool, error) {
	if len(tids) == 0 {
		return nil, errors.New("cudatracehost: empty thread list")
	}
	keep := make(map[uint32]bool, len(tids))
	for _, tid := range tids {
		if tid <= 0 || uint64(tid) > uint64(^uint32(0)) || keep[uint32(tid)] {
			return nil, fmt.Errorf("cudatracehost: invalid or duplicate thread %d", tid)
		}
		keep[uint32(tid)] = true
	}
	present := make(map[uint32]bool, len(all))
	for _, t := range all {
		present[t.TID] = true
	}
	var missing []int
	for _, tid := range tids {
		if !present[uint32(tid)] {
			missing = append(missing, tid)
		}
	}
	if len(missing) > 0 {
		slices.Sort(missing)
		return nil, fmt.Errorf("cudatracehost: threads %v are not in the target", missing)
	}
	return func(tid uint32) bool { return keep[tid] }, nil
}

// eventSource is the part of a [bpfprobe.Group] the discovery pass reads.
type eventSource interface {
	Read(context.Context) (bpfprobe.Event, error)
	Close() error
}

// discoveryProbes returns how many entry probes fit on each of threads
// threads during discovery, at most symbols.
func discoveryProbes(threads, symbols int) (int, error) {
	n := min(symbols, maxAttachments/max(threads, 1))
	if threads < 1 || n < 1 {
		return 0, fmt.Errorf("cudatracehost: %d threads exceed the %d-attachment discovery bound", threads, maxAttachments)
	}
	return n, nil
}

// observeCallingThreads attaches entry probes to every snapshot thread for
// window and returns the threads that entered a probed function. config builds
// entry probe i on thread tid. An event from a thread outside the snapshot or
// process means per-task delivery is not task-scoped, so it is refused.
func observeCallingThreads(ctx context.Context, pid int, all []ThreadSnapshot, probes int, window time.Duration, config func(tid, i int) bpfprobe.Config, attach func([]bpfprobe.Config) (eventSource, error)) (map[uint32]bool, error) {
	if window <= 0 || window > time.Minute {
		return nil, fmt.Errorf("cudatracehost: thread selection window %v outside (0, 1m]", window)
	}
	n, err := discoveryProbes(len(all), probes)
	if err != nil {
		return nil, err
	}
	member := make(map[uint32]bool, len(all))
	configs := make([]bpfprobe.Config, 0, len(all)*n)
	for _, t := range all {
		member[t.TID] = true
		for i := 0; i < n; i++ {
			configs = append(configs, config(int(t.TID), i))
		}
	}
	src, err := attach(configs)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, window)
	defer cancel()
	seen := make(map[uint32]bool)
	for {
		e, err := src.Read(ctx)
		if err != nil {
			closeErr := src.Close()
			if !errors.Is(err, context.DeadlineExceeded) || ctx.Err() == nil {
				return nil, errors.Join(err, closeErr)
			}
			if closeErr != nil {
				return nil, closeErr
			}
			break
		}
		tid := uint32(e.PIDTGID)
		if int(e.PIDTGID>>32) != pid || !member[tid] {
			return nil, errors.Join(fmt.Errorf("cudatracehost: discovery observed unattached task %d/%d", e.PIDTGID>>32, tid), src.Close())
		}
		seen[tid] = true
	}
	if len(seen) == 0 {
		return nil, fmt.Errorf("cudatracehost: no thread entered a probed symbol during the %v selection window", window)
	}
	return seen, nil
}

func validateSelection(cfg TraceHostConfig, backend string) error {
	if len(cfg.Threads) == 0 && cfg.SelectWindow == 0 {
		return nil
	}
	switch {
	case backend != "bpf":
		return errors.New("cudatracehost: thread selection requires the bpf backend")
	case len(cfg.Threads) > 0 && cfg.SelectWindow != 0:
		return errors.New("cudatracehost: explicit threads and a selection window are exclusive")
	case cfg.ThreadRescanInterval > 0:
		return errors.New("cudatracehost: thread rescans attach every new thread and cannot follow a selection")
	}
	return nil
}

// selectCoverage narrows c.Threads to the threads cfg selects, recording the
// excluded rest. probes holds the entry/return pair of each cfg.Symbols entry.
func selectCoverage(c *SnapshotCoverage, cfg TraceHostConfig, probes []ebpfhost.Probe) error {
	return selectCoverageWith(c, cfg, probes, func(configs []bpfprobe.Config) (eventSource, error) {
		g, err := bpfprobe.AttachGroup(configs)
		if err != nil {
			return nil, err
		}
		return g, nil
	})
}

func selectCoverageWith(c *SnapshotCoverage, cfg TraceHostConfig, probes []ebpfhost.Probe, attach func([]bpfprobe.Config) (eventSource, error)) error {
	var keep func(uint32) bool
	switch {
	case len(cfg.Threads) > 0:
		var err error
		if keep, err = explicitThreads(c.Threads, cfg.Threads); err != nil {
			return err
		}
		c.Selection = SelectExplicit
	case cfg.SelectWindow > 0:
		symbols := len(probes) / 2
		n, err := discoveryProbes(len(c.Threads), symbols)
		if err != nil {
			return err
		}
		seen, err := observeCallingThreads(context.Background(), cfg.PID, c.Threads, symbols, cfg.SelectWindow, func(tid, i int) bpfprobe.Config {
			p := probes[2*i]
			return bpfprobe.Config{Path: p.Path, Offset: p.Offset, PID: tid, Tag: uint64(2 * i), Capacity: 65536, TGID: uint32(cfg.PID)}
		}, attach)
		if err != nil {
			return err
		}
		keep = func(tid uint32) bool { return seen[tid] }
		c.Selection = SelectObserved
		c.SelectionWindow = cfg.SelectWindow
		c.SelectionSymbols = slices.Clone(cfg.Symbols[:n])
	default:
		c.Selection = SelectAll
	}
	c.Threads, c.Excluded = selectThreads(c.Threads, keep)
	return nil
}
