package rackemu

import (
	"context"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

//go:embed fanout.cu
var fanoutSource string

// GB300 is the number of ranks per tray in a GB300 NVL72: 18 trays of 4.
const GB300 = 4

// A Config describes one emulated fan-out run.
type Config struct {
	// Ranks is the number of emulated GPUs.
	Ranks int
	// GPUsPerTray is the number of ranks per tray. Rank r is in tray
	// r/GPUsPerTray; the last tray may be short.
	GPUsPerTray int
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
}

// Trays returns the number of trays c's ranks occupy.
func (c *Config) Trays() int {
	return (c.Ranks + c.GPUsPerTray - 1) / c.GPUsPerTray
}

// Tray returns the tray of rank r.
func (c *Config) Tray(r int) int { return r / c.GPUsPerTray }

// TrayRanks returns the ranks in tray t.
func (c *Config) TrayRanks(t int) []int {
	var rs []int
	for r := t * c.GPUsPerTray; r < min((t+1)*c.GPUsPerTray, c.Ranks); r++ {
		rs = append(rs, r)
	}
	return rs
}

func (c *Config) validate() error {
	switch {
	case c.Ranks < 1 || c.Ranks > stepdesc.MaxRanks:
		return fmt.Errorf("%d ranks, want 1 to %d", c.Ranks, stepdesc.MaxRanks)
	case c.GPUsPerTray < 1:
		return fmt.Errorf("%d gpus per tray", c.GPUsPerTray)
	case c.Steps < 1:
		return fmt.Errorf("%d steps", c.Steps)
	case c.Period <= 0:
		return fmt.Errorf("period %v", c.Period)
	case c.Deadline <= 0 || c.Deadline >= c.Period:
		return fmt.Errorf("deadline %v, want more than 0 and less than period %v", c.Deadline, c.Period)
	}
	return nil
}

// An Outcome is what one rank made of one step.
type Outcome uint8

const (
	// Read means the rank read the step's header before the deadline.
	Read Outcome = iota
	// Missed means the deadline passed before the rank read the step.
	Missed
	// Overrun means the tray's mailbox slot held a later step by the time
	// the rank read it.
	Overrun
	// BadHeader means the rank read a header that was not the step's.
	BadHeader
)

var outcomeNames = [...]string{"read", "missed", "overrun", "bad header"}

func (o Outcome) String() string {
	if int(o) < len(outcomeNames) {
		return outcomeNames[o]
	}
	return fmt.Sprintf("Outcome(%d)", uint8(o))
}

// A Result holds every rank's latency and outcome for every step of a run.
// Latencies are host emulator latencies: they bound the protocol and the
// code, not a NIC's or NVLink's.
type Result struct {
	Config
	lat []int64   // [rank*Steps+step] ns from the planner's write to the read
	out []Outcome // [rank*Steps+step]
}

// At returns rank's latency and outcome for step.
func (r *Result) At(rank, step int) (time.Duration, Outcome) {
	i := rank*r.Steps + step
	return time.Duration(r.lat[i]), r.out[i]
}

// Stats summarizes latency samples. A sample that was not read before
// the deadline counts at the time the rank gave up, at least the deadline,
// so a percentile at or above the deadline is a lower bound.
type Stats struct {
	// N is the number of samples, and Missed the number of them not read
	// before the deadline.
	N, Missed          int
	Min, P50, P99, Max time.Duration
}

func (s Stats) String() string {
	return fmt.Sprintf("n=%d missed=%d min=%v p50=%v p99=%v max=%v", s.N, s.Missed, s.Min, s.P50, s.P99, s.Max)
}

// summarize returns the nearest-rank percentiles of lat, of which missed
// samples were not read.
func summarize(lat []time.Duration, missed int) Stats {
	s := Stats{N: len(lat), Missed: missed}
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
func (r *Result) sample(rank, step int) (time.Duration, bool) {
	d, o := r.At(rank, step)
	if o != Read {
		return max(d, r.Deadline), false
	}
	return d, true
}

// Summary summarizes the latencies of ranks over the steps keep accepts; a
// nil keep accepts every step.
func (r *Result) Summary(ranks []int, keep func(step int) bool) Stats {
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

// Total summarizes, over the steps keep accepts, the time from the
// planner's write to the last rank's read. A step that any rank failed to
// read counts as missed.
func (r *Result) Total(keep func(step int) bool) Stats {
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

// ErrBadHeader is returned by [Run] when a rank read a header that was not
// the one the planner wrote for that step.
var ErrBadHeader = errors.New("rackemu: rank read a malformed header")

// Run runs the fan-out c describes on cudahostemu, one emulated GPU per
// rank, and returns every rank's latency and outcome. It returns an error
// wrapping [cudahostemu.ErrNoCompiler] when no C++ compiler is installed.
func Run(ctx context.Context, c Config) (*Result, error) {
	if err := c.validate(); err != nil {
		return nil, fmt.Errorf("rackemu: run: %w", err)
	}
	trays := c.Trays()
	slot := (stepdesc.HeaderSize + stepdesc.TrailerSize + 7) &^ 7
	net := make([]byte, 0, c.Steps*slot)
	for s := range c.Steps {
		// DeadlineNs stays 0: the planner does not share the emulated
		// ranks' clock, so the kernel applies c.Deadline itself.
		d := stepdesc.Descriptor{Header: stepdesc.Header{Epoch: c.Epoch, StepID: uint64(s)}}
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
	out := cudahostemu.Poison(c.Ranks * c.Steps)
	const ring, seqStride = 8, 8 // FANOUT_RING, FANOUT_SEQ_STRIDE
	err := cudahostemu.RunMultiRank(ctx, fanoutSource, c.Ranks, cudahostemu.Launch{Kernel: "rack_fanout"},
		cudahostemu.BufferArg("net", "unsigned char", net),
		cudahostemu.BufferArg("hop1", "long long", hop1),
		cudahostemu.ZeroBufferArg("mailbox", "unsigned char", trays*ring*slot),
		cudahostemu.ZeroBufferArg("seq", "unsigned long long", 8*trays*seqStride),
		cudahostemu.ZeroBufferArg("start", "unsigned long long", 8),
		cudahostemu.ZeroBufferArg("bar", "unsigned", 4),
		cudahostemu.BufferArg("lat", "long long", lat),
		cudahostemu.BufferArg("outcome", "unsigned char", out),
		cudahostemu.IntArg(c.Steps),
		cudahostemu.IntArg(c.GPUsPerTray),
		cudahostemu.ScalarArg(fmt.Sprintf("%dll", c.Period.Nanoseconds())),
		cudahostemu.ScalarArg(fmt.Sprintf("%dll", c.Deadline.Nanoseconds())),
		cudahostemu.IntArg(slot),
		cudahostemu.ScalarArg(fmt.Sprintf("%dull", c.Epoch)),
	)
	if err != nil {
		return nil, fmt.Errorf("rackemu: run %d ranks: %w", c.Ranks, err)
	}
	res := &Result{Config: c, lat: make([]int64, c.Ranks*c.Steps), out: make([]Outcome, c.Ranks*c.Steps)}
	for i := range res.lat {
		res.lat[i] = int64(binary.LittleEndian.Uint64(lat[8*i:]))
		res.out[i] = Outcome(out[i])
		switch res.out[i] {
		case Read, Missed, Overrun:
		case BadHeader:
			return res, fmt.Errorf("rackemu: rank %d step %d: %w", i/c.Steps, i%c.Steps, ErrBadHeader)
		default:
			return res, fmt.Errorf("rackemu: rank %d step %d: kernel wrote no outcome (%d)", i/c.Steps, i%c.Steps, out[i])
		}
	}
	return res, nil
}
