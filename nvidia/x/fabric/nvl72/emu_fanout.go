package nvl72

import (
	"context"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

//go:embed fanout.cu
var fanoutSource string

// A Config describes one emulated fan-out run.
type EmuConfig struct {
	// Ranks is the number of emulated GPUs: ranks 0 to Ranks-1 of
	// Topology, so the last tray in use may be short.
	Ranks int
	// Topology is the rack the ranks are placed in.
	Topology Topology
	// Steps is the number of steps the planner writes.
	Steps int
	// Period is the time between the planner's writes of two steps.
	Period time.Duration
	// Deadline is how long after the planner's write a rank waits for a
	// step before giving up on it. It must be less than Period.
	Deadline time.Duration
	// Epoch is the membership epoch written in every header.
	Epoch uint64
	// Hop1 returns the modeled network delay from the planner to tray's
	// leader for step. A nil Hop1 models no delay.
	Hop1 func(tray, step int) time.Duration
	// Abort makes a missed deadline stop the group: the planner checks
	// that every rank acknowledged each step by its deadline and, when
	// one has not, raises the abort word with stepdesc.AbortDeadline.
	// Ranks then wait for a step's header or the abort word, and stop
	// when they see it. Without Abort, a rank that misses a step moves
	// on to the next.
	Abort bool
	// Drill injects one failure.
	Drill Drill
	// VirtualClock times the run on a virtual clock per rank instead of
	// the host's: waiting until an instant jumps a rank's clock to it,
	// each clock read advances it by 1 ns, and a rank that reads a step
	// catches its clock up to the leader's write. Latencies then depend
	// on Hop1 and the protocol's own steps, not on the host's load, and
	// the leader reuses a mailbox slot only once its tray has read it.
	// A wait cannot time out while no virtual time passes, so a virtual
	// run takes neither Abort nor a Drill.
	VirtualClock bool

	// flags are extra compiler flags, for mutants in tests.
	flags []string
}

// A DrillKind is a failure [RunEmuFanout] can inject.
type DrillKind int

const (
	NoDrill DrillKind = iota
	// DropTray takes tray Target out of service at step Step: its ranks
	// stop, reporting stepdesc.AbortRankLost.
	DropTray
	// CutTray cuts the descriptor channel to tray Target from step Step
	// on: its leader receives nothing.
	CutTray
	// LateRank keeps rank Target busy at step Step until one and a half
	// deadlines after the planner's write.
	LateRank
)

// A Drill is a failure to inject.
type Drill struct {
	Kind         DrillKind
	Target, Step int
}

// Trays returns the number of trays c's ranks occupy.
func (c *EmuConfig) Trays() int { return c.Topology.Tray(c.Ranks-1) + 1 }

// Tray returns the tray of rank r.
func (c *EmuConfig) Tray(r int) int { return c.Topology.Tray(r) }

// TrayRanks returns the ranks of c in tray t.
func (c *EmuConfig) TrayRanks(t int) []int {
	rs := c.Topology.Ranks(t)
	return rs[:max(0, min(len(rs), c.Ranks-rs[0]))]
}

func (c *EmuConfig) validate() error {
	switch {
	case c.Ranks < 1 || c.Ranks > mega.MaxRanks:
		return fmt.Errorf("%d ranks, want 1 to %d", c.Ranks, mega.MaxRanks)
	case c.Topology.Validate() != nil:
		return c.Topology.Validate()
	case c.Ranks > c.Topology.GPUs():
		return fmt.Errorf("%d ranks in a rack of %d", c.Ranks, c.Topology.GPUs())
	case c.Steps < 1:
		return fmt.Errorf("%d steps", c.Steps)
	case c.Period <= 0:
		return fmt.Errorf("period %v", c.Period)
	case c.Deadline <= 0 || c.Deadline >= c.Period:
		return fmt.Errorf("deadline %v, want more than 0 and less than period %v", c.Deadline, c.Period)
	case c.Drill.Kind < NoDrill || c.Drill.Kind > LateRank:
		return fmt.Errorf("unknown drill %d", c.Drill.Kind)
	case c.VirtualClock && (c.Abort || c.Drill.Kind != NoDrill):
		return fmt.Errorf("a virtual clock takes neither the abort check nor a drill")
	}
	return nil
}

// An Outcome is what one rank made of one step.
type EmuOutcome uint8

const (
	// Read means the rank read the step's header before the deadline.
	EmuRead EmuOutcome = iota
	// Missed means the deadline passed before the rank read the step.
	EmuMissed
	// Overrun means the tray's mailbox slot held a later step by the time
	// the rank read it.
	EmuOverrun
	// BadHeader means the rank read a header that was not the step's.
	EmuBadHeader
	// Stopped means the rank had stopped before the step.
	EmuStopped
)

var outcomeNames = [...]string{"read", "missed", "overrun", "bad header", "stopped"}

func (o EmuOutcome) String() string {
	if int(o) < len(outcomeNames) {
		return outcomeNames[o]
	}
	return fmt.Sprintf("Outcome(%d)", uint8(o))
}

// A Result holds every rank's latency and outcome for every step of a run.
// Latencies are host emulator latencies: they bound the protocol and the
// code, not a NIC's or NVLink's.
type EmuResult struct {
	EmuConfig
	// Abort is the abort word at the end of the run: 0, or the
	// stepdesc code the planner raised.
	Abort uint32
	// AbortAt is when the planner raised the abort word, from the
	// planner's write of step 0.
	AbortAt time.Duration
	// Stops records how each rank stopped, indexed by rank.
	Stops []EmuRankStop

	lat []int64      // [rank*Steps+step] ns from the planner's write to the read
	out []EmuOutcome // [rank*Steps+step]
}

// A RankStop is how one rank stopped before the last step.
type EmuRankStop struct {
	// Cause is the stepdesc abort code the rank stopped with, or 0 if it
	// ran every step.
	Cause uint32
	// At is when it stopped, from the planner's write of step 0.
	At time.Duration
}

// Planned returns when the planner wrote step, from its write of step 0.
func (r *EmuResult) Planned(step int) time.Duration { return time.Duration(step) * r.Period }

// At returns rank's latency and outcome for step.
func (r *EmuResult) At(rank, step int) (time.Duration, EmuOutcome) {
	i := rank*r.Steps + step
	return time.Duration(r.lat[i]), r.out[i]
}

// Stats summarizes latency samples. A sample that was not read before
// the deadline counts at the time the rank gave up, at least the deadline,
// so a percentile at or above the deadline is a lower bound.
type EmuStats struct {
	// N is the number of samples, and Missed the number of them not read
	// before the deadline.
	N, Missed          int
	Min, P50, P99, Max time.Duration
}

func (s EmuStats) String() string {
	return fmt.Sprintf("n=%d missed=%d min=%v p50=%v p99=%v max=%v", s.N, s.Missed, s.Min, s.P50, s.P99, s.Max)
}

// summarize returns the nearest-rank percentiles of lat, of which missed
// samples were not read.
func summarize(lat []time.Duration, missed int) EmuStats {
	s := EmuStats{N: len(lat), Missed: missed}
	if len(lat) == 0 {
		return s
	}
	slices.Sort(lat)
	pct := func(p float64) time.Duration {
		return lat[max(0, int(math.Ceil(p*float64(len(lat))))-1)]
	}
	s.Min, s.P50, s.P99, s.Max = lat[0], pct(0.50), pct(0.99), lat[len(lat)-1]
	return s
}

// sample returns rank's latency for step, counting a step it did not read
// at no less than the deadline, and whether it read it.
func (r *EmuResult) sample(rank, step int) (time.Duration, bool) {
	d, o := r.At(rank, step)
	if o != EmuRead {
		return max(d, r.Deadline), false
	}
	return d, true
}

// Summary summarizes the latencies of ranks over the steps keep accepts; a
// nil keep accepts every step.
func (r *EmuResult) Summary(ranks []int, keep func(step int) bool) EmuStats {
	var lat []time.Duration
	missed := 0
	for _, rank := range ranks {
		for s := range r.Steps {
			if keep != nil && !keep(s) {
				continue
			}
			d, ok := r.sample(rank, s)
			if !ok {
				missed++
			}
			lat = append(lat, d)
		}
	}
	return summarize(lat, missed)
}

// PerTray summarizes each tray's latencies over the steps keep accepts,
// indexed by tray. It is the per-tray cost a placement search compares.
func (r *EmuResult) PerTray(keep func(step int) bool) []EmuStats {
	st := make([]EmuStats, r.Trays())
	for t := range st {
		st[t] = r.Summary(r.TrayRanks(t), keep)
	}
	return st
}

// Total summarizes, over the steps keep accepts, the time from the
// planner's write to the last rank's read. A step that any rank failed to
// read counts as missed.
func (r *EmuResult) Total(keep func(step int) bool) EmuStats {
	var lat []time.Duration
	missed := 0
	for s := range r.Steps {
		if keep != nil && !keep(s) {
			continue
		}
		var last time.Duration
		all := true
		for rank := range r.Ranks {
			d, ok := r.sample(rank, s)
			all = all && ok
			last = max(last, d)
		}
		if !all {
			missed++
		}
		lat = append(lat, last)
	}
	return summarize(lat, missed)
}

// ErrBadHeader is returned by [RunEmuFanout] when a rank read a header that was not
// the one the planner wrote for that step.
var ErrEmuBadHeader = errors.New("rackemu: rank read a malformed header")

// Run runs the fan-out c describes on cudahostemu, one emulated GPU per
// rank, and returns every rank's latency and outcome. It returns an error
// wrapping [cudahostemu.ErrNoCompiler] when no C++ compiler is installed.
func RunEmuFanout(ctx context.Context, c EmuConfig) (*EmuResult, error) {
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("rackemu: run: %w", err)
	}
	trays := c.Trays()
	slot := (mega.HeaderSize + mega.TrailerSize + 7) &^ 7
	net := make([]byte, 0, c.Steps*slot)
	for s := range c.Steps {
		// DeadlineNs stays 0: the planner does not share the emulated
		// ranks' clock, so the kernel applies c.Deadline itself.
		d := mega.Descriptor{Header: mega.Header{Epoch: c.Epoch, StepID: uint64(s)}}
		for r := range c.Ranks {
			d.SetActive(r, 0)
		}
		b, err := d.AppendBinary(net)
		if err != nil {
			return nil, fmt.Errorf("rackemu: run: %w", err)
		}
		net = append(b, make([]byte, slot-(len(b)-len(net)))...)
	}
	hop1 := make([]byte, 8*trays*c.Steps)
	if c.Hop1 != nil {
		for t := range trays {
			for s := range c.Steps {
				d := c.Hop1(t, s)
				if d < 0 {
					return nil, fmt.Errorf("rackemu: run: tray %d step %d: negative hop 1 delay %v", t, s, d)
				}
				binary.LittleEndian.PutUint64(hop1[8*(t*c.Steps+s):], uint64(d))
			}
		}
	}
	lat := make([]byte, 8*c.Ranks*c.Steps)
	out := hostemu.Poison(c.Ranks * c.Steps)
	const ring, seqStride = 8, 8 // FANOUT_RING, FANOUT_SEQ_STRIDE
	drill := make([]byte, 8*4)   // DRILL_LEN
	if c.Abort {
		binary.LittleEndian.PutUint64(drill[0:], 1)
	}
	binary.LittleEndian.PutUint64(drill[8:], uint64(c.Drill.Kind))
	binary.LittleEndian.PutUint64(drill[16:], uint64(c.Drill.Target))
	binary.LittleEndian.PutUint64(drill[24:], uint64(c.Drill.Step))
	abort := make([]byte, 4)
	abortAt := make([]byte, 8)
	stop := make([]byte, 16*c.Ranks)
	flags := c.flags
	if c.VirtualClock {
		flags = append(slices.Clone(flags), "-DFANOUT_VIRTUAL")
	}
	err := hostemu.RunMultiRank(ctx, fanoutSource, c.Ranks,
		hostemu.Launch{Kernel: "rack_fanout", Block: hostemu.Dim3{X: 2}, Flags: flags},
		hostemu.BufferArg("net", "unsigned char", net),
		hostemu.BufferArg("hop1", "long long", hop1),
		hostemu.ZeroBufferArg("mailbox", "unsigned char", trays*ring*slot),
		hostemu.ZeroBufferArg("stamp", "long long", 8*trays*ring),
		hostemu.ZeroBufferArg("seq", "unsigned long long", 8*trays*seqStride),
		hostemu.ZeroBufferArg("ack", "unsigned long long", 8*c.Ranks*seqStride),
		hostemu.BufferArg("abort_word", "unsigned", abort),
		hostemu.BufferArg("abort_at", "long long", abortAt),
		hostemu.BufferArg("stop", "long long", stop),
		hostemu.BufferArg("drill", "long long", drill),
		hostemu.ZeroBufferArg("start", "unsigned long long", 8),
		hostemu.ZeroBufferArg("bar", "unsigned", 4),
		hostemu.BufferArg("lat", "long long", lat),
		hostemu.BufferArg("outcome", "unsigned char", out),
		hostemu.IntArg(c.Steps),
		hostemu.IntArg(c.Topology.GPUsPerTray),
		hostemu.ScalarArg(fmt.Sprintf("%dll", c.Period.Nanoseconds())),
		hostemu.ScalarArg(fmt.Sprintf("%dll", c.Deadline.Nanoseconds())),
		hostemu.IntArg(slot),
		hostemu.ScalarArg(fmt.Sprintf("%dull", c.Epoch)),
	)
	if err != nil {
		return nil, fmt.Errorf("rackemu: run %d ranks: %w", c.Ranks, err)
	}
	le := binary.LittleEndian
	res := &EmuResult{
		EmuConfig: c,
		Abort:     le.Uint32(abort),
		AbortAt:   time.Duration(le.Uint64(abortAt)),
		Stops:     make([]EmuRankStop, c.Ranks),
		lat:       make([]int64, c.Ranks*c.Steps),
		out:       make([]EmuOutcome, c.Ranks*c.Steps),
	}
	for r := range res.Stops {
		res.Stops[r] = EmuRankStop{Cause: uint32(le.Uint64(stop[16*r+8:])), At: time.Duration(le.Uint64(stop[16*r:]))}
	}
	for i := range res.lat {
		res.lat[i] = int64(binary.LittleEndian.Uint64(lat[8*i:]))
		res.out[i] = EmuOutcome(out[i])
		switch res.out[i] {
		case EmuRead, EmuMissed, EmuOverrun, EmuStopped:
		case EmuBadHeader:
			return res, fmt.Errorf("rackemu: rank %d step %d: %w", i/c.Steps, i%c.Steps, ErrEmuBadHeader)
		default:
			return res, fmt.Errorf("rackemu: rank %d step %d: kernel wrote no outcome (%d)", i/c.Steps, i%c.Steps, out[i])
		}
	}
	return res, nil
}
