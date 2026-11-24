package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// The controller-owned finalize.
//
// Every other finalization route asks something of the target: a libc exit
// path, a SIGTERM it lets through, a cudaProfilerStop it calls. A framework
// that ends its workers with SIGKILL offers none, and SIGKILL reaches no
// handler, so a capture of it is finalized before the kill or not at all.
// --finalize-request=PATH and --finalize-after=DURATION make that the
// controller's job:
//
//  1. PATH appears, the controller receives SIGUSR1, or DURATION has passed
//     since the target started.
//  2. The controller creates finalize.request in the transport directory.
//     Every agent of the capture watches that file (CUDAPROF_FINALIZE_REQUEST)
//     and finalizes its journal when it sees it. The processes keep running.
//  3. Each agent writes finalize.done beside its journal. The controller
//     waits, up to the drain timeout, until every generation still running
//     has one, and writes its receipt to PATH.done when it has a PATH. The
//     receipt is in the capture status either way.
//
// A caller touches PATH (or runs cudaprof finalize PATH, which also waits),
// reads PATH.done, and only then lets the framework shut down. A kill after
// that costs nothing: the journals are closed.
//
// The request is final. Collection is over in every process that saw it,
// and a process that starts afterwards finalizes at once and records
// nothing.
const finalizeReceiptSchema = 1

// finalizeReceipt is the controller's record of one finalize request. It is
// written to PATH.done and kept in the capture status as finalize_request.
type finalizeReceipt struct {
	Schema int `json:"schema"`
	// Source is what raised the request: "file", "signal" or "timer".
	Source          string `json:"source"`
	RequestUnixNano int64  `json:"request_unix_nano"`
	// WaitNanos is how long the controller waited for the acknowledgements.
	WaitNanos int64 `json:"wait_nanos"`
	// Finalized lists the processes whose journals were finalized when the
	// wait ended, and Pending those still running without one: the request
	// did not reach them in time, and a kill now loses their records.
	Finalized []uint64 `json:"finalized"`
	Pending   []uint64 `json:"pending,omitempty"`
	// Ended lists processes that were already gone without finalizing when
	// the request was raised. Their journals say what that cost.
	Ended []uint64 `json:"ended_unfinalized,omitempty"`
	// Complete reports that no running process was left unfinalized.
	Complete bool `json:"complete"`
}

// finalizeRequestFile is the file the agents watch.
func finalizeRequestFile(dir string) string { return filepath.Join(dir, "finalize.request") }

const sessionWatchInterval = 20 * time.Millisecond

// commandRefreshInterval is how often the watch reads again the command
// line of each process still running, where that is cheap. A process that
// renames itself after it starts (setproctitle, as SGLang names its
// tensor-parallel schedulers) is recorded by its last name.
const commandRefreshInterval = time.Second

// finalizeArmed reports whether the capture can be finalized by its
// controller: the agents are told to watch for the request.
func (o captureOptions) finalizeArmed() bool { return o.FinalizeRequest != "" || o.FinalizeAfter > 0 }

// prepareFinalizeRequest refuses a request path that would fire the moment
// the target starts, and clears a receipt an earlier capture left there.
func prepareFinalizeRequest(path string) error {
	if path == "" {
		return nil
	}
	if _, err := os.Stat(path); err == nil {
		return fmt.Errorf("--finalize-request: %s already exists, so the capture would be finalized as it starts; remove it or name another path", path)
	}
	if err := os.Remove(path + ".done"); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("--finalize-request: %w", err)
	}
	return nil
}

// A sessionWatch follows a capture's transport directory while the target
// runs. It reads the command line of each process that starts writing there,
// which is what --processes=cmd: matches and what the process report shows,
// and it relays a finalize request to the agents. Where command lines are
// cheap to read, it reads them again while the processes run and keeps the
// last.
type sessionWatch struct {
	dir      string
	armed    bool   // the agents watch for a request
	request  string // the caller's path; "" when it gave none
	timer    <-chan time.Time
	timeout  time.Duration
	commands bool
	log      io.Writer
	sigs     chan os.Signal
	stopc    chan struct{}
	done     chan struct{}

	// cmdline and started read a process's command line and an
	// identity of the process that the pid alone is not: its start time,
	// which tells a pid reused by another process from the one first seen.
	// started returns "" where it cannot be read, and then the command is
	// not read again.
	cmdline   func(pid int) string
	started   func(pid int) string
	schedstat func(pid int) (schedstatSample, bool)

	mu         sync.Mutex
	seen       map[string]bool
	command    map[[2]uint64]string
	first      map[[2]uint64]string
	start      map[[2]uint64]string
	schedStart map[[2]uint64]schedstatSample
	schedLast  map[[2]uint64]schedstatSample
	schedDelta map[[2]uint64]*processSchedstat
	refreshed  time.Time
	receipt    *finalizeReceipt
	asked      time.Time
	finished   bool
}

// startSessionWatch starts the watch a capture needs, or returns nil when
// it needs none. A nil watch stops to nothing.
func startSessionWatch(dir string, o captureOptions, selection processSelection, log io.Writer) *sessionWatch {
	commands := selection.needsCommands() || (o.Inject != "" && commandsAreCheap)
	if !o.finalizeArmed() && !commands && o.Inject == "" && o.termCh == nil {
		return nil
	}
	w := &sessionWatch{
		dir: dir, armed: o.finalizeArmed(), request: o.FinalizeRequest, timeout: o.DrainTimeout, commands: commands, log: log,
		stopc: make(chan struct{}), done: make(chan struct{}),
		seen: make(map[string]bool), command: make(map[[2]uint64]string), first: make(map[[2]uint64]string), start: make(map[[2]uint64]string),
		schedStart: make(map[[2]uint64]schedstatSample), schedLast: make(map[[2]uint64]schedstatSample),
		cmdline: processCommand, started: processStarted, schedstat: processSchedstatRead,
	}
	if w.timeout <= 0 {
		w.timeout = 2 * time.Second
	}
	if w.armed {
		w.sigs = make(chan os.Signal, 1)
		signal.Notify(w.sigs, syscall.SIGUSR1)
	}
	if o.FinalizeAfter > 0 {
		// The watch starts as the target does, so this is the target's
		// running time to within the start itself.
		w.timer = time.After(o.FinalizeAfter)
	}
	go w.run()
	return w
}

func (w *sessionWatch) run() {
	defer close(w.done)
	tick := time.NewTicker(sessionWatchInterval)
	defer tick.Stop()
	for {
		w.poll("")
		select {
		case <-w.stopc:
			w.poll("")
			return
		case <-w.sigs:
			w.poll("signal")
		case <-w.timer:
			w.poll("timer")
		case <-tick.C:
		}
	}
}

// triggerAndWait broadcasts finalize.request to every live agent in the
// session and waits, up to w.timeout, for every live process generation to
// acknowledge with finalize.done. It is safe to call even when --finalize-request
// was not passed (e.g., on controller SIGTERM).
func (w *sessionWatch) triggerAndWait(source string) *finalizeReceipt {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	if !w.finished {
		if w.receipt == nil {
			w.armed = true
			w.asked = time.Now()
			w.receipt = &finalizeReceipt{Schema: finalizeReceiptSchema, Source: source, RequestUnixNano: w.asked.UnixNano()}
			if err := os.WriteFile(finalizeRequestFile(w.dir), nil, 0600); err != nil {
				fmt.Fprintf(w.log, "cudaprof: finalize request: %v\n", err)
			}
		}
	}
	w.mu.Unlock()

	tick := time.NewTicker(sessionWatchInterval)
	defer tick.Stop()
	for {
		w.mu.Lock()
		if w.finished {
			r := w.receipt
			w.mu.Unlock()
			return r
		}
		c := w.census()
		if len(c.pending) == 0 || time.Since(w.asked) >= w.timeout {
			w.finish(c)
			r := w.receipt
			w.mu.Unlock()
			return r
		}
		w.mu.Unlock()
		select {
		case <-w.stopc:
			w.mu.Lock()
			if !w.finished {
				w.finish(w.census())
			}
			r := w.receipt
			w.mu.Unlock()
			return r
		case <-tick.C:
		}
	}
}

// stop ends the watch and returns the last and the first command line it
// read for each generation and the receipt of the finalize request, nil
// when none was raised. A request still waiting
// for acknowledgements is closed as it stands.
func (w *sessionWatch) stop() (last, first map[[2]uint64]string, _ *finalizeReceipt) {
	if w == nil {
		return nil, nil, nil
	}
	close(w.stopc)
	<-w.done
	if w.sigs != nil {
		signal.Stop(w.sigs)
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.receipt != nil && !w.finished {
		w.finish(w.census())
	}
	w.finalizeSchedstatsLocked()
	return w.command, w.first, w.receipt
}

// schedstats returns the per-generation /proc/<pid>/schedstat deltas computed
// when the watch stopped, or nil when none were sampled.
func (w *sessionWatch) schedstats() map[[2]uint64]*processSchedstat {
	if w == nil {
		return nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.schedDelta
}

func (w *sessionWatch) finalizeSchedstatsLocked() {
	if len(w.schedStart) == 0 {
		return
	}
	deltas := make(map[[2]uint64]*processSchedstat, len(w.schedStart))
	for key, startSample := range w.schedStart {
		pid := int(key[0])
		if w.schedstat != nil {
			started, hasStart := w.start[key]
			if !hasStart || w.started == nil || w.started(pid) == started {
				if s, ok := w.schedstat(pid); ok {
					if !hasStart || w.started == nil || w.started(pid) == started {
						w.schedLast[key] = s
					}
				}
			}
		}
		endSample, ok := w.schedLast[key]
		if !ok {
			endSample = startSample
		}
		deltas[key] = diffSchedstat(startSample, endSample)
	}
	w.schedDelta = deltas
}

// poll is one pass: note new processes, raise a request that has arrived,
// and close one whose acknowledgements are in.
func (w *sessionWatch) poll(source string) {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.commands {
		w.readCommands()
	}
	if !w.armed || w.finished {
		return
	}
	if w.receipt == nil {
		if source == "" {
			if w.request == "" {
				return
			}
			if _, err := os.Stat(w.request); err != nil {
				return
			}
			source = "file"
		}
		w.asked = time.Now()
		w.receipt = &finalizeReceipt{Schema: finalizeReceiptSchema, Source: source, RequestUnixNano: w.asked.UnixNano()}
		if err := os.WriteFile(finalizeRequestFile(w.dir), nil, 0600); err != nil {
			fmt.Fprintf(w.log, "cudaprof: finalize request: %v\n", err)
		}
	}
	c := w.census()
	if len(c.pending) == 0 || time.Since(w.asked) >= w.timeout {
		w.finish(c)
	}
}

// generationCensus sorts the capture's generations by what a finalize
// request found.
type generationCensus struct {
	finalized, pending, ended []uint64
}

// census reads which generations have acknowledged the request. A
// generation exists once its handshake does: the agent writes that last, so
// a process still loading is not yet one, and it will meet the request file
// on its first look.
func (w *sessionWatch) census() generationCensus {
	var c generationCensus
	dirs, _ := filepath.Glob(filepath.Join(w.dir, "process-*", "handshake.json"))
	for _, h := range dirs {
		dir := filepath.Dir(h)
		pid, _, ok := parseProcessDir(filepath.Base(dir))
		if !ok {
			continue
		}
		switch _, err := os.Stat(filepath.Join(dir, "finalize.done")); {
		case err == nil:
			c.finalized = append(c.finalized, pid)
		case childProcessAlive(int(pid)):
			c.pending = append(c.pending, pid)
		default:
			c.ended = append(c.ended, pid)
		}
	}
	for _, pids := range [][]uint64{c.finalized, c.pending, c.ended} {
		sort.Slice(pids, func(i, j int) bool { return pids[i] < pids[j] })
	}
	return c
}

// finish closes the request with what the census found and publishes the
// receipt beside the caller's path.
func (w *sessionWatch) finish(c generationCensus) {
	r := w.receipt
	r.WaitNanos = int64(time.Since(w.asked))
	r.Finalized, r.Pending, r.Ended = c.finalized, c.pending, c.ended
	if r.Finalized == nil {
		r.Finalized = []uint64{}
	}
	r.Complete = len(r.Pending) == 0
	w.finished = true
	if r.Complete {
		fmt.Fprintf(w.log, "cudaprof: finalize request (%s): %d process(es) finalized in %s\n", r.Source, len(r.Finalized), time.Duration(r.WaitNanos).Round(time.Millisecond))
	} else {
		fmt.Fprintf(w.log, "cudaprof: finalize request (%s): %d process(es) finalized, pid %s still running unfinalized after %s; a kill now loses their records\n", r.Source, len(r.Finalized), formatUint64List(r.Pending), time.Duration(r.WaitNanos).Round(time.Millisecond))
	}
	if w.request == "" {
		return
	}
	data, err := json.Marshal(r)
	if err == nil {
		err = writeFileAtomic(w.request+".done", append(data, '\n'))
	}
	if err != nil {
		fmt.Fprintf(w.log, "cudaprof: finalize receipt: %v\n", err)
	}
}

// readCommands reads the command line of each process directory not seen
// before. The agent makes the directory first thing, so this runs within a
// poll of the process starting; a process gone by then has no command.
func (w *sessionWatch) readCommands() {
	entries, err := os.ReadDir(w.dir)
	if err != nil {
		return
	}
	for _, e := range entries {
		name := e.Name()
		if w.seen[name] {
			continue
		}
		pid, generation, ok := parseProcessDir(name)
		if !ok {
			continue
		}
		w.seen[name] = true
		key := [2]uint64{pid, generation}
		if started := w.started(int(pid)); started != "" {
			w.start[key] = started
		}
		if cmd := w.cmdline(int(pid)); cmd != "" {
			w.command[key], w.first[key] = cmd, cmd
		}
		if w.schedstat != nil {
			if s, ok := w.schedstat(int(pid)); ok {
				w.schedStart[key] = s
				w.schedLast[key] = s
			}
		}
	}
	if time.Since(w.refreshed) < commandRefreshInterval {
		return
	}
	w.refreshed = time.Now()
	for key, started := range w.start {
		pid := int(key[0])
		if w.started(pid) != started {
			// Gone, or the pid is another process's now.
			delete(w.start, key)
			continue
		}
		if cmd := w.cmdline(pid); cmd != "" && w.started(pid) == started {
			w.command[key] = cmd
			if w.first[key] == "" {
				w.first[key] = cmd
			}
		}
		if w.schedstat != nil {
			if s, ok := w.schedstat(pid); ok && w.started(pid) == started {
				w.schedLast[key] = s
			}
		}
	}
}

// parseProcessDir splits an agent's process-PID-GENERATION directory name.
func parseProcessDir(name string) (pid, generation uint64, ok bool) {
	rest, found := strings.CutPrefix(name, "process-")
	if !found {
		return 0, 0, false
	}
	p, g, found := strings.Cut(rest, "-")
	if !found {
		return 0, 0, false
	}
	pid, err1 := strconv.ParseUint(p, 10, 64)
	generation, err2 := strconv.ParseUint(g, 10, 64)
	return pid, generation, err1 == nil && err2 == nil && pid != 0
}

// writeFileAtomic writes data to path so that a reader polling for the file
// never sees part of it.
func writeFileAtomic(path string, data []byte) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// stampTargetEnd restates process completeness once the target's wait
// status is known, and says so when the target died after its capture was
// already whole.
func stampTargetEnd(result captureResult, log io.Writer) captureResult {
	if result.ProcessCompleteness != nil {
		result.ProcessCompleteness = buildProcessCompleteness(result)
	}
	if note := targetEndNote(result); note != "" && result.CaptureSuccess {
		fmt.Fprintf(log, "cudaprof: %s; the capture is complete\n", note)
	}
	return result
}
