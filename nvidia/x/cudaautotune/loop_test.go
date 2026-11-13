package cudaautotune

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/kernelrank"
	"github.com/tmc/lib/nvidia/x/pairedtiming"
	"github.com/tmc/lib/nvidia/x/ptxasinfo"
)

// fakeEval models a kernel whose cost depends on the TILE and UNROLL it
// reads back from the edited source, never from the Config, so a knob
// whose edit did not apply has no effect.
//
//	tile:   1 -> 1500 ns, 2 -> 1200, 4 -> 1000, 8 spills
//	unroll: 1 computes a different output, 4 costs 5% more
type fakeEval struct {
	rng    *rand.Rand
	builds int
	calls  map[string]int // arm calls by config key
}

var defineRE = regexp.MustCompile(`#define (TILE|UNROLL) (\d+)\n`)

func (e *fakeEval) Build(ctx context.Context, c Config, src Sources) (*Build, error) {
	e.builds++
	v := make(map[string]int)
	for _, m := range defineRE.FindAllStringSubmatch(src["k.cu"], -1) {
		v[m[1]], _ = strconv.Atoi(m[2])
	}
	cost := map[int]float64{1: 1500, 2: 1200, 4: 1000, 8: 900}[v["TILE"]]
	if cost == 0 {
		return nil, fmt.Errorf("tile %d does not compile", v["TILE"])
	}
	if v["UNROLL"] == 4 {
		cost *= 1.05
	}
	fn := fakeFn{name: "k", regs: 16 * v["TILE"]}
	if v["TILE"] == 8 {
		fn.regs, fn.spillStores, fn.spillLoads, fn.stack = 255, 64, 64, 64
	}
	rep, err := ptxasinfo.Parse(strings.NewReader(ptxasText("sm_121a", fn)))
	if err != nil {
		return nil, err
	}
	b := &Build{
		Compiled: Compiled{rep, map[string]int{"k": 128}},
		Output:   "sum=42",
		Arms:     make(map[string]pairedtiming.Arm),
	}
	if v["UNROLL"] == 1 {
		b.Output = "sum=41"
	}
	key := c.Key()
	for bench, scale := range map[string]float64{"big": 4, "small": 1} {
		b.Arms[bench] = armFunc(func(ctx context.Context) (float64, error) {
			if e.calls == nil {
				e.calls = make(map[string]int)
			}
			e.calls[key]++
			return scale * cost * (1 + 0.002*(e.rng.Float64()-0.5)), nil
		})
	}
	return b, nil
}

type armFunc func(ctx context.Context) (float64, error)

func (f armFunc) Time(ctx context.Context) (float64, error) { return f(ctx) }

func testLoop() (*Loop, *fakeEval) {
	e := &fakeEval{rng: rand.New(rand.NewPCG(1, 2))}
	return &Loop{
		Space:   tileSpace(),
		Base:    Sources{"k.cu": tileSource},
		Eval:    e,
		Benches: []string{"big", "small"},
		Arch:    "sm_121a",
		Confirm: pairedtiming.Plan{Pairs: 8, AA: 8},
	}, e
}

func mustConfig(t *testing.T, key string) Config {
	t.Helper()
	c, err := ParseConfig(key)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestLoopRound(t *testing.T) {
	l, e := testLoop()
	inc := mustConfig(t, "tile=2,unroll=2")
	rr, err := l.Round(context.Background(), inc)
	if err != nil {
		t.Fatal(err)
	}
	if got := rr.Next.Key(); got != "tile=4,unroll=2" {
		t.Errorf("Next = %s, want tile=4,unroll=2", got)
	}
	want := map[string]struct {
		stage    Stage
		err      error
		promoted bool
	}{
		"tile=1,unroll=2": {StageScreen, nil, false},
		"tile=4,unroll=2": {StageConfirm, nil, true},
		"tile=2,unroll=1": {StageOutput, ErrOutputMismatch, false},
		"tile=2,unroll=4": {StageScreen, nil, false},
		"tile=1,unroll=1": {StageOutput, ErrOutputMismatch, false},
		"tile=1,unroll=4": {StageScreen, nil, false},
		"tile=4,unroll=1": {StageOutput, ErrOutputMismatch, false},
		"tile=4,unroll=4": {StageScreen, nil, false},
	}
	if len(rr.Results) != len(want) {
		t.Fatalf("%d results, want %d", len(rr.Results), len(want))
	}
	for _, r := range rr.Results {
		key := r.Config.Key()
		w, ok := want[key]
		if !ok {
			t.Errorf("unexpected candidate %s", key)
			continue
		}
		if r.Stage != w.stage || r.Promoted != w.promoted || (w.err != nil) != (r.Err != nil) || (w.err != nil && !errors.Is(r.Err, w.err)) {
			t.Errorf("%s: stage %s promoted %v err %v; want %s %v %v", key, r.Stage, r.Promoted, r.Err, w.stage, w.promoted, w.err)
		}
		if r.Err == nil && r.Screen == nil {
			t.Errorf("%s: passed the gates but was not screened", key)
		}
		if r.Stage == StageConfirm {
			for _, bench := range l.Benches {
				if rep, ok := r.Confirm[bench]; !ok || rep.Outcome != pairedtiming.Faster {
					t.Errorf("%s on %s: confirm %+v, want Faster", key, bench, rep.Verdict)
				}
			}
		}
	}
	// A slower candidate costs the screen only: 3 blocks of 2 B samples
	// on each of its benches.
	if n := e.calls["tile=1,unroll=2"]; n != 2*3*2 {
		t.Errorf("slower candidate timed %d times, want %d", n, 2*3*2)
	}
	// An unroll move screens only the bench it declares.
	if r := find(rr, "tile=2,unroll=4"); len(r.Screen.Loads) != 1 || r.Screen.Loads[0].Load != "small" {
		t.Errorf("unroll move screened %+v, want small only", r.Screen.Loads)
	}
}

func find(rr *RoundResult, key string) *Result {
	for i := range rr.Results {
		if rr.Results[i].Config.Key() == key {
			return &rr.Results[i]
		}
	}
	return nil
}

func TestLoopResourceRefusal(t *testing.T) {
	l, _ := testLoop()
	rr, err := l.Round(context.Background(), mustConfig(t, "tile=4,unroll=2"))
	if err != nil {
		t.Fatal(err)
	}
	r := find(rr, "tile=8,unroll=2")
	if r == nil || r.Stage != StageResources || !errors.Is(r.Err, ErrResource) {
		t.Fatalf("tile=8 result %+v, want refused at resources", r)
	}
	if r.Screen != nil {
		t.Error("a refused candidate was timed")
	}
	if rr.Promoted() != nil || rr.Next.Key() != "tile=4,unroll=2" {
		t.Errorf("round from the optimum promoted %s", rr.Next.Key())
	}
}

// TestLoopScreenDoesNotPromote checks that a candidate the screen passes
// is still judged by pairedtiming: with ScreenMin below every ratio, every
// candidate reaches confirmation, and only Faster verdicts promote.
func TestLoopScreenDoesNotPromote(t *testing.T) {
	l, _ := testLoop()
	l.ScreenMin = 0.01
	l.MaxConfirm = 100
	rr, err := l.Round(context.Background(), mustConfig(t, "tile=4,unroll=2"))
	if err != nil {
		t.Fatal(err)
	}
	confirmed := 0
	for _, r := range rr.Results {
		if r.Stage != StageConfirm {
			continue
		}
		confirmed++
		if r.Promoted {
			t.Errorf("%s promoted; every neighbor of the optimum is slower", r.Config.Key())
		}
		for bench, rep := range r.Confirm {
			if rep.Outcome != pairedtiming.Slower {
				t.Errorf("%s on %s: %v, want Slower", r.Config.Key(), bench, rep.Outcome)
			}
		}
	}
	if confirmed < 2 {
		t.Errorf("%d candidates confirmed, want the slower ones to reach pairedtiming", confirmed)
	}
}

func TestLoopSearch(t *testing.T) {
	l, _ := testLoop()
	rounds, err := l.Search(context.Background(), mustConfig(t, "tile=1,unroll=2"), 10)
	if err != nil {
		t.Fatal(err)
	}
	var path []string
	for _, rr := range rounds {
		path = append(path, rr.Next.Key())
	}
	want := []string{"tile=2,unroll=2", "tile=4,unroll=2", "tile=4,unroll=2"}
	if fmt.Sprint(path) != fmt.Sprint(want) {
		t.Errorf("search path %v, want %v", path, want)
	}
}

func TestLoopErrors(t *testing.T) {
	ctx := context.Background()
	inc := Config{"tile": "2", "unroll": "2"}
	l, _ := testLoop()
	l.Confirm.Pairs = 0
	if _, err := l.Round(ctx, inc); err == nil {
		t.Error("Round with no confirmation pairs = nil error")
	}
	l, _ = testLoop()
	if _, err := l.Round(ctx, Config{"tile": "3", "unroll": "2"}); err == nil {
		t.Error("Round from an undeclared incumbent = nil error")
	}
	l, _ = testLoop()
	l.Benches = append(l.Benches, "missing")
	if _, err := l.Round(ctx, inc); err == nil {
		t.Error("Round with a bench the build has no arm for = nil error")
	}
	l, _ = testLoop()
	l.Base = Sources{"k.cu": "#define TILE 4\n"}
	if _, err := l.Round(ctx, inc); !errors.Is(err, ErrAnchor) {
		t.Errorf("Round over a stale base = %v, want ErrAnchor", err)
	}
	l, _ = testLoop()
	cctx, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := l.Round(cctx, inc); !errors.Is(err, context.Canceled) {
		t.Errorf("Round with a canceled context = %v, want context.Canceled", err)
	}
}

func TestRoundDecisions(t *testing.T) {
	l, _ := testLoop()
	rr, err := l.Round(context.Background(), mustConfig(t, "tile=2,unroll=2"))
	if err != nil {
		t.Fatal(err)
	}
	spec := DecisionSpec{
		Device:        kernelrank.Device{Product: "synthetic", Arch: "sm_121a", Marking: kernelrank.Synthetic},
		Toolchain:     kernelrank.Toolchain{Compiler: "fake", Marking: kernelrank.Synthetic},
		Boundary:      kernelrank.Boundary{Kind: kernelrank.KernelSum, Method: "fake arm", Marking: kernelrank.Synthetic},
		Provenance:    kernelrank.Provenance{Custody: kernelrank.SyntheticStand, Source: "loop_test.go", Date: "2026-11-13", Contention: "none"},
		Capture:       "loop_test capture",
		SampleMarking: kernelrank.Synthetic,
		Describe: func(c Config) ([]kernelrank.Launch, kernelrank.Work, error) {
			return []kernelrank.Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}}, kernelrank.Work{Derivation: "none"}, nil
		},
	}
	ds, capture, err := rr.Decisions(spec)
	if err != nil {
		t.Fatal(err)
	}
	if len(ds) != 2 || len(capture) == 0 {
		t.Fatalf("%d decisions, %d capture bytes; want one per bench of the confirmed candidate", len(ds), len(capture))
	}
	for _, d := range ds {
		if err := d.Validate(); err != nil {
			t.Error(err)
		}
		inc, cand := d.Candidates[0], d.Candidates[1]
		if inc.Name != "tile=2,unroll=2" || cand.Name != "tile=4,unroll=2" || !*cand.Kept || *inc.Kept {
			t.Errorf("decision %s: candidates %s kept %v, %s kept %v", d.ID, inc.Name, *inc.Kept, cand.Name, *cand.Kept)
		}
		if len(cand.Samples) != 16 || d.Control == nil || len(d.Control.Ns) != 32 {
			t.Errorf("decision %s: %d samples, control %v", d.ID, len(cand.Samples), d.Control)
		}
		if r := cand.Launches[0].Registers; r == nil || *r != 64 {
			t.Errorf("decision %s: candidate registers %v, want 64 from ptxas", d.ID, r)
		}
		if inc.MedianNs() <= cand.MedianNs() {
			t.Errorf("decision %s: incumbent median %v not above candidate %v", d.ID, inc.MedianNs(), cand.MedianNs())
		}
	}
}

// costEval builds a single kernel whose time on each bench is cost of the
// source text, with a little seeded noise.
type costEval struct {
	rng  *rand.Rand
	cost func(src, bench string) float64
}

func (e *costEval) Build(ctx context.Context, c Config, src Sources) (*Build, error) {
	rep, err := ptxasinfo.Parse(strings.NewReader(ptxasText("sm_121a", fakeFn{name: "k", regs: 32})))
	if err != nil {
		return nil, err
	}
	b := &Build{Compiled: Compiled{rep, map[string]int{"k": 128}}, Output: "same", Arms: make(map[string]pairedtiming.Arm)}
	for _, bench := range []string{"x", "y"} {
		ns := e.cost(src["k.cu"], bench)
		b.Arms[bench] = armFunc(func(ctx context.Context) (float64, error) {
			return ns * (1 + 0.002*(e.rng.Float64()-0.5)), nil
		})
	}
	return b, nil
}

// TestLoopPromotionRule checks that only a Faster verdict with no Slower
// one promotes, whatever the screen said.
func TestLoopPromotionRule(t *testing.T) {
	tests := []struct {
		name string
		cost func(src, bench string) float64
		x, y pairedtiming.Outcome
	}{
		{"no effect", func(src, bench string) float64 { return 1000 }, pairedtiming.NoClaim, pairedtiming.NoClaim},
		{"faster on x, slower on y", func(src, bench string) float64 {
			if strings.Contains(src, "MODE b") {
				return map[string]float64{"x": 800, "y": 1200}[bench]
			}
			return 1000
		}, pairedtiming.Faster, pairedtiming.Slower},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			l := &Loop{
				Space: &Space{Knobs: []*Knob{{Name: "mode", Values: []string{"a", "b"}, Edits: func(v string) []Edit {
					return []Edit{{File: "k.cu", Old: "MODE a", New: "MODE " + v}}
				}}}},
				Base:       Sources{"k.cu": "MODE a"},
				Eval:       &costEval{rng: rand.New(rand.NewPCG(3, 4)), cost: tt.cost},
				Benches:    []string{"x", "y"},
				Arch:       "sm_121a",
				ScreenMin:  1e-9, // let everything through to the verdict
				MaxConfirm: 10,
				Confirm:    pairedtiming.Plan{Pairs: 8},
			}
			rr, err := l.Round(context.Background(), Config{"mode": "a"})
			if err != nil {
				t.Fatal(err)
			}
			r := find(rr, "mode=b")
			if r.Stage != StageConfirm {
				t.Fatalf("mode=b stage %s, want confirm", r.Stage)
			}
			if x, y := r.Confirm["x"].Outcome, r.Confirm["y"].Outcome; x != tt.x || y != tt.y {
				t.Errorf("verdicts x=%v y=%v, want %v %v", x, y, tt.x, tt.y)
			}
			if r.Promoted || rr.Next["mode"] != "a" {
				t.Errorf("mode=b promoted with verdicts x=%v y=%v", r.Confirm["x"].Outcome, r.Confirm["y"].Outcome)
			}
		})
	}
}
