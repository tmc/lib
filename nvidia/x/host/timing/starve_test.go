package timing_test

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

// A starveGPU models a foreground that cannot finish a step while the
// background runs, as a persistent grid that needs every SM cannot
// while a background holds some: Step waits, in wall time, until Stop,
// and then for rest, the part of the step left once the background has
// gone. Alone steps take 7000 µs ± 1%, reported without waiting.
type starveGPU struct {
	mu      sync.Mutex
	running bool
	release chan struct{}
	start   time.Time
	n       int
	rest    time.Duration
	early   bool // a mutant: Step returns as Stop begins, before the background leaves
}

func (f *starveGPU) gpu() timing.GPU {
	return timing.GPU{Name: "starve", L2Bytes: 128 << 20, Foreground: starveFG{f}, Background: starveBG{f}}
}

type starveFG struct{ f *starveGPU }

func (s starveFG) WeightBytes() int64 { return 8 << 30 }

func (s starveFG) Step(ctx context.Context) (float64, error) {
	f := s.f
	f.mu.Lock()
	f.n++
	alone := 7000 * (1 + 0.01*float64(f.n%7-3)/3)
	if !f.running {
		f.mu.Unlock()
		return alone, nil
	}
	ch := f.release
	f.mu.Unlock()
	t0 := time.Now()
	select {
	case <-ch:
	case <-ctx.Done():
		return 0, ctx.Err()
	}
	time.Sleep(f.rest)
	return float64(time.Since(t0)) / float64(time.Microsecond), nil
}

type starveBG struct{ f *starveGPU }

func (b starveBG) Start(context.Context) error {
	b.f.mu.Lock()
	defer b.f.mu.Unlock()
	b.f.running, b.f.release, b.f.start = true, make(chan struct{}), time.Now()
	return nil
}

func (b starveBG) Stop(context.Context) (timing.Work, error) {
	b.f.mu.Lock()
	defer b.f.mu.Unlock()
	b.f.running = false
	close(b.f.release)
	if b.f.early {
		time.Sleep(20 * time.Millisecond) // the background takes its time to leave
	}
	d := float64(time.Since(b.f.start)) / float64(time.Microsecond)
	return timing.Work{Units: 400 * d, Time: d}, nil
}

func (b starveBG) Solo(context.Context) (timing.Work, error) {
	return timing.Work{Units: 400 * 1000, Time: 1000}, nil
}

// TestPatience starves the foreground while the background runs: no
// together step finishes before the deadline stops the background, every
// one counts as late, none ends while the background is resident, the
// rest of each takes what is left of a step, Patience cuts each segment,
// and the alone steps in the same blocks are normal.
func TestPatience(t *testing.T) {
	const patience = 3
	p := timing.CorunPlan{Steps: 25, Warmup: 5, Blocks: 4, Patience: patience, Unit: time.Microsecond}
	r, err := timing.RunCorun(context.Background(), p, (&starveGPU{rest: 2 * time.Millisecond}).gpu())
	if err != nil {
		t.Fatal(err)
	}
	g := r.GPUs[0]
	segs := 2 * p.Blocks
	if g.Attainment.Value != 0 || g.Late != patience*segs || g.Together.N != patience*segs || g.Cut != segs {
		t.Errorf("attainment %v, %d late of %d together steps, %d cut, want 0, %d of %d, %d\n%v",
			g.Attainment.Value, g.Late, g.Together.N, g.Cut, patience*segs, patience*segs, segs, g)
	}
	if g.Together.P50 < g.Deadline {
		t.Errorf("together p50 %.4g before the deadline %.4g: a step finished beside the background", g.Together.P50, g.Deadline)
	}
	if g.Alone.N != segs*p.Steps || !(g.Alone.P99 < g.Deadline) {
		t.Errorf("alone %+v, want %d steps under the deadline %.4g", g.Alone, segs*p.Steps, g.Deadline)
	}
	// The tail is wall time, a sleep of rest plus scheduling, so on a
	// loaded host its upper quantiles stretch; its median does not.
	if g.Resident != 0 || g.Tail.N != g.Late || !(g.Tail.P50 >= 2000 && g.Tail.P50 <= g.Alone.P99) {
		t.Errorf("%d steps ended with the background resident, tail %+v: want 0, and %d tails with a median of at least the 2000 µs rest and at most the alone p99 %.4g",
			g.Resident, g.Tail, g.Late, g.Alone.P99)
	}

	// A step that ends before the background has left ended beside it.
	r, err = timing.RunCorun(context.Background(), p, (&starveGPU{early: true}).gpu())
	if err != nil {
		t.Fatal(err)
	}
	if g := r.GPUs[0]; g.Resident != g.Together.N {
		t.Errorf("early: %d of %d together steps ended with the background resident, want all", g.Resident, g.Together.N)
	}

	// A foreground the background does not starve finishes every
	// together step, and the deadline changes nothing.
	f := newFake(9)
	r, err = timing.RunCorun(context.Background(), p, f.gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	g = r.GPUs[0]
	if g.Late != 0 || g.Cut != 0 || g.Together.N != segs*p.Steps || g.Resident != g.Together.N || g.Attainment.Value < 0.95 {
		t.Errorf("unstarved: %d late, %d cut, %d together steps, %d resident, attainment %.3f, want 0, 0, %d, all, at least 0.95\n%v",
			g.Late, g.Cut, g.Together.N, g.Resident, g.Attainment.Value, segs*p.Steps, g)
	}
}
