package timing_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	pairedtiming "github.com/tmc/lib/nvidia/x/host/timing"
)

var plan = timing.CorunPlan{Steps: 25, Warmup: 5, Blocks: 8}

// TestBlockLifetime is the paper's control: background blocks of 2 µs
// leave the step on time, and blocks of 50 µs, which each of the step's
// launches may wait out, collapse attainment.
func TestBlockLifetime(t *testing.T) {
	tests := []struct {
		block    float64
		jitter   float64 // zero means the fake's 1%
		share    float64 // zero means the fake's 0.2%
		min, max float64 // attainment bounds
		outcome  pairedtiming.Outcome
	}{
		{2, 0, 0, 0.95, 1, pairedtiming.Slower},
		{50, 0, 0, 0, 0.05, pairedtiming.Slower},
		// A 7% cost under 5% noise: about 0.89 of steps lie under 1.06
		// times the alone p99, and 0.41 under 1.06 times its p50.
		{0, 0.05, 0.07, 0.8, 0.97, pairedtiming.Slower},
	}
	for _, tt := range tests {
		f := newFake(1)
		f.block = tt.block
		if tt.jitter != 0 {
			f.jitter = tt.jitter
		}
		if tt.share != 0 {
			f.share = tt.share
		}
		r, err := timing.RunCorun(context.Background(), plan, f.gpu("g0"))
		if err != nil {
			t.Fatal(err)
		}
		g := r.GPUs[0]
		if a := g.Attainment.Value; a < tt.min || a > tt.max {
			t.Errorf("%v µs blocks: attainment %.3f, want in [%v, %v]\n%v", tt.block, a, tt.min, tt.max, g)
		}
		if g.Verdict.Outcome != tt.outcome {
			t.Errorf("%v µs blocks: verdict %v, want %v\n%v", tt.block, g.Verdict.Outcome, tt.outcome, g)
		}
		// The alone arm against itself stays on time.
		if g.Attainment.AA < 0.95 || g.Attainment.Floor.N != plan.Blocks {
			t.Errorf("%v µs blocks: A/A attainment %.3f over %d blocks, want at least 0.95 over %d", tt.block, g.Attainment.AA, g.Attainment.Floor.N, plan.Blocks)
		}
		// Steps vary by ±jitter, so the A/A p50 floor is positive and
		// within it.
		if j := f.jitter; !(g.P50.Floor.Max > 0 && g.P50.Floor.Max < j) || g.P50.Floor.N != plan.Blocks {
			t.Errorf("%v µs blocks: A/A p50 floor %v, want in (0, %v) over %d blocks", tt.block, g.P50.Floor, j, plan.Blocks)
		}
		if tt.block == 50 && !(1-g.Attainment.Value > g.Attainment.Floor.Max) {
			t.Errorf("collapse %.3f within the A/A floor %v", 1-g.Attainment.Value, g.Attainment.Floor)
		}
	}
}

// TestBaselinePerGPU co-runs a fast GPU whose background costs it 10%
// beside a GPU 10% slower whose background costs nothing. Each must be
// judged against its own alone steps: a shared baseline would pass the
// first and fail the second.
func TestBaselinePerGPU(t *testing.T) {
	fast, slow := newFake(2), newFake(3)
	fast.share = 0.10
	slow.step, slow.share, slow.block = 7700, 0, 0
	r, err := timing.RunCorun(context.Background(), plan, fast.gpu("fast"), slow.gpu("slow"))
	if err != nil {
		t.Fatal(err)
	}
	if a := r.GPUs[0].Attainment.Value; a > 0.05 {
		t.Errorf("fast gpu with a 10%% background cost: attainment %.3f, want at most 0.05\n%v", a, r)
	}
	if a := r.GPUs[1].Attainment.Value; a < 0.95 {
		t.Errorf("slow gpu with a free background: attainment %.3f, want at least 0.95\n%v", a, r)
	}
	if got := r.GPUs[1].Alone.P50; math.Abs(got/7700-1) > 0.01 {
		t.Errorf("slow gpu alone p50 %.4g, want about 7700", got)
	}
}

// TestAttainmentFloor gives the alone steps a rare slow tail, so that
// some A/A blocks have steps over budget: the floor must show them.
func TestAttainmentFloor(t *testing.T) {
	f := newFake(9)
	f.spike, f.block, f.share = 0.005, 0, 0
	p := plan
	p.AA = 40
	r, err := timing.RunCorun(context.Background(), p, f.gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	a := r.GPUs[0].Attainment
	if !(a.Floor.Max > 0 && a.Floor.Max <= 0.1) || !(a.AA < 1 && a.AA > 0.97) || a.Floor.N != p.AA {
		t.Errorf("A/A attainment %.4f, floor %v, want in (0.97, 1) with floor in (0, 0.1] over %d", a.AA, a.Floor, p.AA)
	}
}

func TestWeights(t *testing.T) {
	tests := []struct {
		name    string
		weights int64
		l2      int64
		mult    float64
		wantErr error // nil: no error
		anyErr  bool
	}{
		{"full step", 8 << 30, 128 << 20, 0, nil, false},
		{"one layer", 264 << 20, 128 << 20, 0, timing.ErrL2Resident, true},
		{"at the multiple", 512 << 20, 128 << 20, 0, nil, false},
		{"just under", 512<<20 - 1, 128 << 20, 0, timing.ErrL2Resident, true},
		{"stricter multiple", 1 << 30, 128 << 20, 16, timing.ErrL2Resident, true},
		{"unknown l2", 8 << 30, 0, 0, nil, true},
	}
	for _, tt := range tests {
		f := newFake(4)
		f.weights = tt.weights
		g := f.gpu(tt.name)
		g.L2Bytes = tt.l2
		p := plan
		p.L2Multiple = tt.mult
		_, err := timing.RunCorun(context.Background(), p, g)
		if (err != nil) != tt.anyErr || tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
			t.Errorf("%s: Run error %v, want error %v (any error: %v)", tt.name, err, tt.wantErr, tt.anyErr)
		}
		if err != nil && f.steps != 0 {
			t.Errorf("%s: refused run timed %d steps, want none", tt.name, f.steps)
		}
	}
}

// TestWorth checks GPUs' worth against the fake's rate beside the step
// over its best solo rate, which lies within 2% of its nominal rate.
func TestWorth(t *testing.T) {
	f := newFake(5)
	f.keep = 0.25
	r, err := timing.RunCorun(context.Background(), plan, f.gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	g := r.GPUs[0]
	if w := g.Worth.Value; w < 0.25 || w > 0.25/0.98 {
		t.Errorf("worth %.4f, want in [0.25, %.4f]", w, 0.25/0.98)
	}
	if g.Worth.Floor.N != plan.Blocks || g.Worth.Floor.Max > 0.02 || g.Worth.AA > 1 || g.Worth.AA < 0.98 {
		t.Errorf("worth A/A %.4f, floor %v, want in [0.98, 1] with floor at most 0.02 over %d windows", g.Worth.AA, g.Worth.Floor, plan.Blocks)
	}
}

// TestSchedule checks what Run times: the warmup, then 4 segments for
// each A/B and A/A block, with the background beside the foreground in
// half of each A/B block's segments, interleaved with alone segments.
func TestSchedule(t *testing.T) {
	f := newFake(6)
	p := plan
	p.AA = 3
	r, err := timing.RunCorun(context.Background(), p, f.gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	g := r.GPUs[0]
	if want := p.Warmup + 4*(p.Blocks+p.AA)*p.Steps; f.steps != want {
		t.Errorf("ran %d steps, want %d", f.steps, want)
	}
	if want := 2 * p.Blocks * p.Steps; g.Alone.N != want || g.Together.N != want {
		t.Errorf("alone %d and together %d steps, want %d each", g.Alone.N, g.Together.N, want)
	}
	if f.starts != 2*p.Blocks || f.ups != f.starts {
		t.Errorf("background started %d and stopped %d times, want %d", f.starts, f.ups, 2*p.Blocks)
	}
	if g.P50.Floor.N != p.AA || g.Verdict.AA != p.AA || g.Verdict.Blocks != p.Blocks {
		t.Errorf("A/A floor over %d blocks, verdict over %d A/B and %d A/A, want %d and %d", g.P50.Floor.N, g.Verdict.Blocks, g.Verdict.AA, p.Blocks, p.AA)
	}
	together := 0
	for i, k := range f.kinds {
		if k {
			together++
		}
		if i < p.Warmup && k {
			t.Fatalf("warmup step %d ran beside the background", i)
		}
	}
	if together != g.Together.N {
		t.Errorf("%d steps ran beside the background, report has %d", together, g.Together.N)
	}
	// Segments switch kind at least twice per A/B block.
	switches := 0
	for i := 1; i < len(f.kinds); i++ {
		if f.kinds[i] != f.kinds[i-1] {
			switches++
		}
	}
	if switches < 2*p.Blocks {
		t.Errorf("%d switches between alone and together, want at least %d", switches, 2*p.Blocks)
	}
}

func TestPlan(t *testing.T) {
	for _, p := range []timing.CorunPlan{
		{},
		{Steps: 1},
		{Blocks: 1},
		{Steps: 1, Blocks: 1, Warmup: -1},
		{Steps: 1, Blocks: 1, Budget: 0.9},
		{Steps: 1, Blocks: 1, L2Multiple: 0.5},
		{Steps: 1, Blocks: 1, Budget: math.NaN()},
		{Steps: 1, Blocks: 1, Patience: -1},
		{Steps: 1, Blocks: 1, Warmup: 1, Patience: 1},
		{Steps: 1, Blocks: 1, Patience: 1, Unit: time.Microsecond},
	} {
		if _, err := timing.RunCorun(context.Background(), p, newFake(7).gpu("g0")); err == nil {
			t.Errorf("Run with plan %+v: no error", p)
		}
	}
	if _, err := timing.RunCorun(context.Background(), plan); err == nil {
		t.Error("Run with no gpus: no error")
	}
}

func TestTick(t *testing.T) {
	f := newFake(8)
	p := plan
	p.Tick = 1e6 // far coarser than any effect
	r, err := timing.RunCorun(context.Background(), p, f.gpu("g0"))
	if !errors.Is(err, pairedtiming.ErrBelowResolution) {
		t.Fatalf("Run error %v, want ErrBelowResolution", err)
	}
	if len(r.GPUs) != 1 || r.GPUs[0].Verdict.Outcome != pairedtiming.NoClaim {
		t.Errorf("report %+v, want one gpu with NO_CLAIM", r)
	}
}

// TestSteps checks that the report's step records are the A/B blocks'
// steps in the order run: segments 1 and 2 of each block together, their
// times the ones the alone and together stats summarize, and each step
// between the stamps read around it: the stamp counts the foreground
// steps run, so exactly one step lies between a record's stamps.
func TestSteps(t *testing.T) {
	f := newFake(3)
	p := plan
	p.Stamp = func() int64 { return int64(f.steps) }
	r, err := timing.RunCorun(context.Background(), p, f.gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	g := r.GPUs[0]
	if want := 4 * p.Blocks * p.Steps; len(g.Steps) != want {
		t.Fatalf("%d step records, want %d", len(g.Steps), want)
	}
	var alone, together []float64
	last := int64(0)
	for i, s := range g.Steps {
		pos := i % p.Steps
		seg := i / p.Steps % 4
		if s.Block != i/(4*p.Steps) || s.Segment != seg || s.Index != pos || s.Together != (seg == 1 || seg == 2) {
			t.Fatalf("step %d: %+v, want block %d, segment %d, index %d, together %v", i, s, i/(4*p.Steps), seg, pos, seg == 1 || seg == 2)
		}
		if s.Start < last || s.End != s.Start+1 {
			t.Fatalf("step %d: stamps %d, %d after %d, want one step between them", i, s.Start, s.End, last)
		}
		last = s.End
		if s.Together {
			together = append(together, s.Time)
		} else {
			alone = append(alone, s.Time)
		}
	}
	if len(together) != g.Together.N || len(alone) != g.Alone.N {
		t.Errorf("records hold %d alone and %d together steps, stats %d and %d", len(alone), len(together), g.Alone.N, g.Together.N)
	}
	if m := median(together); m != g.Together.P50 {
		t.Errorf("together records' median %v, stats p50 %v", m, g.Together.P50)
	}

	r, err = timing.RunCorun(context.Background(), plan, newFake(3).gpu("g0"))
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range r.GPUs[0].Steps {
		if s.Start != 0 || s.End != 0 {
			t.Fatalf("without Stamp: step %+v has stamps", s)
		}
	}
}

// median returns the nearest-rank median, as corun's stats take it.
func median(x []float64) float64 {
	s := slices.Sorted(slices.Values(x))
	return s[(len(s)+1)/2-1]
}
