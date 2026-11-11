package rankgroup

import (
	"errors"
	"fmt"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/racktopology"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// A FanoutConfig describes the ranks a [Fanout] serves and how a step
// reaches them.
type FanoutConfig struct {
	// Ranks is the number of ranks, at most stepdesc.MaxRanks: ranks 0
	// to Ranks-1 of Topology, so the last tray in use may be short.
	Ranks int
	// Topology is the rack the ranks are placed in.
	Topology racktopology.Topology
	// Epoch is the membership epoch the planner starts in.
	Epoch uint64
	// Deadline bounds each step: every active rank must acknowledge it
	// within Deadline of the planner's write.
	Deadline time.Duration
	// Plan plans rank's batch for step and returns its rows. Each tray
	// plans its own ranks, so trays plan in parallel. Nil plans no rows.
	Plan func(rank int, step uint64) []stepdesc.Row
	// Hop1 returns the modeled network delay from the planner to tray for
	// step, and whether the header arrives at all. Nil delivers every
	// step at once.
	Hop1 func(tray int, step uint64) (delay time.Duration, ok bool)
	// Stall reports whether rank stops acknowledging at step, to drill a
	// rank that hangs inside a wait. Nil stalls none.
	Stall func(rank int, step uint64) bool
	// RankEpoch returns the membership epoch rank acknowledges under. Nil
	// means Epoch for every rank.
	RankEpoch func(rank int) uint64
	// Clock returns the current time on a monotonic clock. Deadlines,
	// hop-1 delays and every reported time are read from it. Nil uses
	// the host's monotonic clock; tests pass a clock they advance
	// themselves, so that deadlines do not depend on the host's load.
	Clock func() time.Duration
}

func (c *FanoutConfig) trays() int { return c.Topology.Tray(c.Ranks-1) + 1 }

// A Fanout is a planner that sends one step descriptor at a time to ranks
// grouped in trays, in two hops: to each tray's leader (hop 1), then from
// the leader through tray memory to the tray's ranks (hop 2). Ranks and
// tray leaders run as goroutines that poll, as device waits would.
//
// Every wait is bounded. A rank waiting for a step also watches the
// planner's abort word, and the planner waits for acknowledgements only
// until the step's deadline. When a rank misses it, the planner raises
// the abort word with [stepdesc.AbortDeadline], every rank stops, and
// the Fanout serves no more steps.
type Fanout struct {
	cfg     FanoutConfig
	epoch   atomic.Uint64
	abort   atomic.Uint32
	trays   []*fanoutTray
	ranks   []*fanoutRank
	wg      sync.WaitGroup
	step    uint64
	last    StepResult
	now     func() time.Duration
	abortAt atomic.Int64 // clock time the abort word was raised

	// checkAbort is false only in tests that show what happens without it.
	checkAbort bool
}

// fanoutMsg is a header in flight on hop 1.
type fanoutMsg struct {
	h            stepdesc.Header
	sent, arrive time.Duration
}

// fanoutSlot is tray memory: one encoded descriptor and the time the
// planner wrote the step.
type fanoutSlot struct {
	b    []byte
	sent time.Duration
}

type fanoutTray struct {
	net   atomic.Pointer[fanoutMsg]  // hop 1: the planner's latest header
	mem   atomic.Pointer[fanoutSlot] // hop 2: the tray's descriptor
	ranks []int
}

type fanoutRank struct {
	ack    atomic.Uint64 // step+1 of the last step acknowledged
	epoch  atomic.Uint64 // the epoch the rank acknowledged under
	plan   atomic.Int64  // ns its tray spent planning its last step
	ackAt  atomic.Int64  // clock time of its last acknowledgement
	sentAt atomic.Int64  // clock time the planner wrote that step
	cause  atomic.Uint32 // why it stopped, once it has; nonzero then
	stopAt atomic.Int64  // clock time it stopped
}

// NewFanout starts the tray leaders and ranks c describes.
func NewFanout(c FanoutConfig) (*Fanout, error) { return newFanout(c, true) }

// newFanout is NewFanout; without checkAbort, ranks ignore the abort word,
// for tests of the check itself.
func newFanout(c FanoutConfig, checkAbort bool) (*Fanout, error) {
	switch {
	case c.Ranks < 1 || c.Ranks > stepdesc.MaxRanks:
		return nil, fmt.Errorf("rankgroup: fanout: %d ranks, want 1 to %d", c.Ranks, stepdesc.MaxRanks)
	case c.Topology.Validate() != nil:
		return nil, fmt.Errorf("rankgroup: fanout: %w", c.Topology.Validate())
	case c.Ranks > c.Topology.GPUs():
		return nil, fmt.Errorf("rankgroup: fanout: %d ranks in a rack of %d", c.Ranks, c.Topology.GPUs())
	case c.Deadline <= 0:
		return nil, fmt.Errorf("rankgroup: fanout: deadline %v", c.Deadline)
	}
	// Step waits for every active rank, and only a tray serves a rank: a
	// rank in no tray would be waited for until the deadline, which a fake
	// clock never reaches.
	served := make([]bool, c.Ranks)
	for t := range c.trays() {
		for _, r := range c.Topology.Ranks(t) {
			if r >= 0 && r < c.Ranks {
				served[r] = true
			}
		}
	}
	if r := slices.Index(served, false); r >= 0 {
		return nil, fmt.Errorf("rankgroup: fanout: rank %d in none of %d trays", r, c.trays())
	}
	return startFanout(c, checkAbort), nil
}

func startFanout(c FanoutConfig, checkAbort bool) *Fanout {
	f := &Fanout{cfg: c, checkAbort: checkAbort, now: c.Clock}
	if f.now == nil {
		base := time.Now()
		f.now = func() time.Duration { return time.Since(base) }
	}
	f.epoch.Store(c.Epoch)
	for range c.Ranks {
		f.ranks = append(f.ranks, &fanoutRank{})
	}
	for t := range c.trays() {
		tr := &fanoutTray{}
		for _, r := range c.Topology.Ranks(t) {
			if r < c.Ranks {
				tr.ranks = append(tr.ranks, r)
			}
		}
		f.trays = append(f.trays, tr)
	}
	f.last.Ranks = make([]RankStep, c.Ranks)
	for _, tr := range f.trays {
		f.wg.Add(1)
		go f.lead(tr)
		for _, r := range tr.ranks {
			e := c.Epoch
			if c.RankEpoch != nil {
				e = c.RankEpoch(r)
			}
			f.wg.Add(1)
			go f.serve(r, tr, e)
		}
	}
	return f
}

// lead is a tray's leader: it receives each header from hop 1, plans the
// tray's ranks, and writes the tray's descriptor into tray memory.
func (f *Fanout) lead(tr *fanoutTray) {
	defer f.wg.Done()
	next := uint64(0)
	for {
		m := tr.net.Load()
		if m == nil || m.h.StepID < next {
			if f.abort.Load() != 0 {
				return
			}
			runtime.Gosched()
			continue
		}
		for f.now() < m.arrive {
			if f.abort.Load() != 0 {
				return
			}
			runtime.Gosched()
		}
		next = m.h.StepID + 1
		d := stepdesc.Descriptor{Header: m.h}
		for _, r := range tr.ranks {
			t0 := f.now()
			var rows []stepdesc.Row
			if f.cfg.Plan != nil {
				rows = f.cfg.Plan(r, m.h.StepID)
			}
			f.ranks[r].plan.Store(int64(f.now() - t0))
			d.RankTokens[r] = uint32(len(rows))
			d.Rows = append(d.Rows, rows...)
		}
		b, err := d.MarshalBinary()
		if err != nil {
			b = nil // ranks report BadDescriptor
		}
		tr.mem.Store(&fanoutSlot{b: b, sent: m.sent})
	}
}

// serve is rank r: it waits for each step in tray memory, decodes it and
// acknowledges it, until the abort word is raised.
func (f *Fanout) serve(r int, tr *fanoutTray, epoch uint64) {
	defer f.wg.Done()
	rk := f.ranks[r]
	stop := func(c uint32) {
		rk.stopAt.Store(int64(f.now()))
		rk.cause.Store(c)
	}
	next := uint64(0)
	var seen *fanoutSlot
	for {
		if f.checkAbort {
			if c := f.abort.Load(); c != 0 {
				stop(c)
				return
			}
		}
		p := tr.mem.Load()
		if p == nil || p == seen {
			runtime.Gosched()
			continue
		}
		seen = p
		var d stepdesc.Descriptor
		if err := d.UnmarshalBinary(p.b); err != nil {
			stop(stepdesc.AbortBadDescriptor)
			return
		}
		if d.StepID < next || !d.Active(r) {
			continue
		}
		if f.cfg.Stall != nil && f.cfg.Stall(r, d.StepID) {
			// Hang inside the wait: nothing but the abort word ends it.
			for !f.checkAbort || f.abort.Load() == 0 {
				runtime.Gosched()
			}
			continue
		}
		next = d.StepID + 1
		rk.ackAt.Store(int64(f.now()))
		rk.sentAt.Store(int64(p.sent))
		rk.epoch.Store(epoch)
		rk.ack.Store(next)
	}
}

// A RankStep is one rank's part of a step.
type RankStep struct {
	// Ack is the time from the planner's write to the rank's
	// acknowledgement, as the rank stamped it.
	Ack time.Duration
	// Plan is the time the rank's tray spent planning its batch.
	Plan time.Duration
	// Cause is why the rank did not acknowledge, a stepdesc abort code,
	// or stepdesc.AbortNone.
	Cause uint32
}

// A StepResult is the outcome of one [Fanout.Step].
type StepResult struct {
	// Latency is the time from the planner's write to the last rank's
	// acknowledgement, as the ranks stamped them, or, when a rank never
	// acknowledged, the time the planner gave up.
	Latency time.Duration
	// Cause is the step's stepdesc abort code: stepdesc.AbortNone when
	// every active rank acknowledged in time.
	Cause uint32
	// Ranks holds every rank's part, indexed by rank. Inactive ranks are
	// zero.
	Ranks []RankStep
}

// ErrAborted is wrapped by the error [Fanout.Step] returns once the group
// has been stopped.
var ErrAborted = errors.New("rankgroup: fanout aborted")

// Step sends h to every rank it marks active and waits for their
// acknowledgements until the deadline. The planner sets h's epoch and step
// id. The result is valid until the next call.
//
// A rank is late if its acknowledgement, as stamped by the rank, comes
// after the deadline, however soon the planner sees it. If a rank is late
// or never acknowledges, or acknowledges under an older epoch, Step raises
// the abort word, stops every rank and returns an error wrapping
// [ErrAborted] with the result naming each rank's cause.
func (f *Fanout) Step(h stepdesc.Header) (*StepResult, error) {
	if c := f.abort.Load(); c != 0 {
		return nil, fmt.Errorf("step %d: %w (%s)", f.step, ErrAborted, stepdesc.AbortName(c))
	}
	h.Epoch, h.StepID = f.epoch.Load(), f.step
	f.step++
	res := &f.last
	clear(res.Ranks)
	res.Cause = stepdesc.AbortNone

	sent := f.now()
	deadline := sent + f.cfg.Deadline
	for t, tr := range f.trays {
		m := &fanoutMsg{h: h, sent: sent, arrive: sent}
		if f.cfg.Hop1 != nil {
			d, ok := f.cfg.Hop1(t, h.StepID)
			if !ok {
				continue // the channel to this tray is cut
			}
			m.arrive = sent + d
		}
		tr.net.Store(m)
	}

	want, epoch := h.StepID+1, h.Epoch
	all := false
	for {
		done, stale := true, false
		for r, rk := range f.ranks {
			if !h.Active(r) {
				continue
			}
			if rk.ack.Load() < want {
				done = false
			} else if rk.epoch.Load() != epoch {
				stale = true
			}
		}
		now := f.now()
		res.Latency = now - sent
		if stale {
			// A rank of another membership answered: stop now, without
			// waiting for the deadline.
			res.Cause = stepdesc.AbortStaleEpoch
			break
		}
		if done {
			all = true
			res.Latency = 0
			break
		}
		if now > deadline {
			res.Cause = stepdesc.AbortDeadline
			break
		}
		runtime.Gosched()
	}
	for r, rk := range f.ranks {
		if !h.Active(r) {
			continue
		}
		rs := &res.Ranks[r]
		rs.Plan = time.Duration(rk.plan.Load())
		switch {
		case rk.ack.Load() < want:
			if res.Cause == stepdesc.AbortDeadline {
				rs.Cause = stepdesc.AbortDeadline
			}
		case rk.epoch.Load() != epoch:
			rs.Cause = stepdesc.AbortStaleEpoch
		default:
			at := time.Duration(rk.ackAt.Load())
			rs.Ack = at - time.Duration(rk.sentAt.Load())
			if all {
				res.Latency = max(res.Latency, rs.Ack)
			}
			if at > deadline && res.Cause != stepdesc.AbortStaleEpoch {
				rs.Cause = stepdesc.AbortDeadline
				res.Cause = stepdesc.AbortDeadline
			}
		}
	}
	if res.Cause != stepdesc.AbortNone {
		f.raise(res.Cause)
		return res, fmt.Errorf("step %d: %w (%s)", h.StepID, ErrAborted, stepdesc.AbortName(res.Cause))
	}
	return res, nil
}

// raise raises the abort word with c unless it is already raised.
func (f *Fanout) raise(c uint32) {
	if f.abort.CompareAndSwap(0, c) {
		f.abortAt.Store(int64(f.now()))
	}
}

// A RankStop is how one rank stopped.
type RankStop struct {
	// Cause is the abort word's value when the rank saw it, a cause of
	// the rank's own, or stepdesc.AbortNone if the rank had not stopped.
	Cause uint32
	// After is the time from the abort word's raising to the rank's stop.
	After time.Duration
}

// Stop raises the abort word with [stepdesc.AbortShutdown], unless it is
// already raised, and waits up to timeout, on the host's clock, for every
// rank and tray leader to stop. It returns how each rank stopped, and an error if any had not
// stopped by timeout.
func (f *Fanout) Stop(timeout time.Duration) ([]RankStop, error) {
	f.raise(stepdesc.AbortShutdown)
	done := make(chan struct{})
	go func() { f.wg.Wait(); close(done) }()
	var err error
	select {
	case <-done:
	case <-time.After(timeout):
		err = fmt.Errorf("rankgroup: fanout: ranks still running %v after the abort", timeout)
	}
	raised := f.abortAt.Load()
	stops := make([]RankStop, len(f.ranks))
	for r, rk := range f.ranks {
		if c := rk.cause.Load(); c != 0 {
			stops[r] = RankStop{Cause: c, After: time.Duration(max(0, rk.stopAt.Load()-raised))}
		}
	}
	return stops, err
}
