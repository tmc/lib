package rank

import (
	"context"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"math/rand/v2"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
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
	rep, err := ptx.ParsePTXASInfo(strings.NewReader(ptxasText("sm_121a", fn)))
	if err != nil {
		return nil, err
	}
	b := &Build{
		Compiled: Compiled{rep, map[string]int{"k": 128}},
		Output:   "sum=42",
		Arms:     make(map[string]timing.PairedArm),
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
		Confirm: timing.Plan{Pairs: 8, AA: 8},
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
				if rep, ok := r.Confirm[bench]; !ok || rep.Outcome != timing.Faster {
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
			if rep.Outcome != timing.Slower {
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
	spec := AutotuneDecisionSpec{
		Device:        Device{Product: "synthetic", Arch: "sm_121a", Marking: Synthetic},
		Toolchain:     Toolchain{Compiler: "fake", Marking: Synthetic},
		Boundary:      Boundary{Kind: KernelSum, Method: "fake arm", Marking: Synthetic},
		Provenance:    Provenance{Custody: SyntheticStand, Source: "loop_test.go", Date: "2026-11-13", Contention: "none"},
		Capture:       "loop_test capture",
		SampleMarking: Synthetic,
		Describe: func(c Config) ([]Launch, Work, error) {
			return []Launch{{Kernel: "k", Count: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{128, 1, 1}}}, Work{Derivation: "none"}, nil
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
	rep, err := ptx.ParsePTXASInfo(strings.NewReader(ptxasText("sm_121a", fakeFn{name: "k", regs: 32})))
	if err != nil {
		return nil, err
	}
	b := &Build{Compiled: Compiled{rep, map[string]int{"k": 128}}, Output: "same", Arms: make(map[string]timing.PairedArm)}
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
		x, y timing.Outcome
	}{
		{"no effect", func(src, bench string) float64 { return 1000 }, timing.NoClaim, timing.NoClaim},
		{"faster on x, slower on y", func(src, bench string) float64 {
			if strings.Contains(src, "MODE b") {
				return map[string]float64{"x": 800, "y": 1200}[bench]
			}
			return 1000
		}, timing.Faster, timing.Slower},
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
				Confirm:    timing.Plan{Pairs: 8},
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

func allConfigs(t *testing.T, s *Space) []Config {
	t.Helper()
	cs, err := s.Configs(100)
	if err != nil {
		t.Fatal(err)
	}
	return cs
}

func TestLoopSweep(t *testing.T) {
	l, _ := testLoop()
	inc := mustConfig(t, "tile=2,unroll=2")
	rr, err := l.Sweep(context.Background(), inc, allConfigs(t, l.Space))
	if err != nil {
		t.Fatal(err)
	}
	// The resource gate runs before the output check, so the spilling
	// tile=8 stops there whatever it computes.
	want := map[string]struct {
		stage Stage
		err   error
	}{
		"tile=1,unroll=1": {StageOutput, ErrOutputMismatch},
		"tile=1,unroll=2": {StageScreen, nil},
		"tile=1,unroll=4": {StageScreen, nil},
		"tile=2,unroll=1": {StageOutput, ErrOutputMismatch},
		"tile=2,unroll=4": {StageScreen, nil},
		"tile=4,unroll=1": {StageOutput, ErrOutputMismatch},
		"tile=4,unroll=2": {StageConfirm, nil},
		"tile=4,unroll=4": {StageScreen, nil},
		"tile=8,unroll=1": {StageResources, ErrResource},
		"tile=8,unroll=2": {StageResources, ErrResource},
		"tile=8,unroll=4": {StageResources, ErrResource},
	}
	if len(rr.Results) != len(want) {
		t.Errorf("%d results, want %d", len(rr.Results), len(want))
	}
	for _, r := range rr.Results {
		key := r.Config.Key()
		w, ok := want[key]
		if !ok {
			t.Errorf("unexpected candidate %s", key) // the incumbent, if anything
			continue
		}
		if r.Stage != w.stage || !errors.Is(r.Err, w.err) || (w.err == nil && r.Err != nil) {
			t.Errorf("%s: stage %s err %v; want %s %v", key, r.Stage, r.Err, w.stage, w.err)
		}
	}
	if rr.Incumbent.Key() != inc.Key() || rr.Next.Key() != "tile=4,unroll=2" {
		t.Errorf("incumbent %s, next %s; want %s and tile=4,unroll=2", rr.Incumbent.Key(), rr.Next.Key(), inc.Key())
	}
	p := rr.Promoted()
	if p == nil {
		t.Fatal("nothing promoted")
	}
	faster := false
	for bench, rep := range p.Confirm {
		faster = faster || rep.Outcome == timing.Faster
		if rep.Outcome == timing.Slower {
			t.Errorf("%s promoted though Slower on %s", p.Config.Key(), bench)
		}
	}
	if !faster {
		t.Errorf("%s promoted without a Faster verdict: %+v", p.Config.Key(), p.Confirm)
	}
	// Moved lists the knobs that differ from the incumbent, in the order
	// of the space's knobs, and selects the benches.
	if r := find(rr, "tile=4,unroll=4"); !slices.Equal(r.Moved, []string{"tile", "unroll"}) {
		t.Errorf("tile=4,unroll=4 Moved = %v", r.Moved)
	}
	if r := find(rr, "tile=2,unroll=4"); !slices.Equal(r.Moved, []string{"unroll"}) || len(r.Screen.Loads) != 1 || r.Screen.Loads[0].Load != "small" {
		t.Errorf("tile=2,unroll=4 Moved = %v, screened %+v; want unroll on small only", r.Moved, r.Screen.Loads)
	}
}

// TestLoopSweepAgainstFixedIncumbent checks that every baseline sample
// of a sweep is the incumbent's, also after a candidate has been
// confirmed: nothing promoted mid-sweep becomes the baseline.
func TestLoopSweepAgainstFixedIncumbent(t *testing.T) {
	l, e := testLoop()
	l.ScreenMin = 0.01
	l.MaxConfirm = 100
	inc := mustConfig(t, "tile=4,unroll=2") // the optimum: nothing promotes
	rr, err := l.Sweep(context.Background(), inc, allConfigs(t, l.Space))
	if err != nil {
		t.Fatal(err)
	}
	if rr.Promoted() != nil {
		t.Fatalf("%s promoted over the optimum", rr.Next.Key())
	}
	// Per bench, a screen is 3 blocks of 2 incumbent and 2 candidate
	// samples; a confirmation is 8 A/B blocks of 2 and 2, and 8 A/A
	// blocks of 4 incumbent samples.
	want, confirmed := 0, 0
	for _, r := range rr.Results {
		benches := len(l.Space.benches(r.Moved, l.Benches))
		key := r.Config.Key()
		switch r.Stage {
		case StageScreen:
			want += benches * 3 * 2
			if n := e.calls[key]; n != benches*3*2 {
				t.Errorf("%s timed %d times, want %d", key, n, benches*3*2)
			}
		case StageConfirm:
			confirmed++
			want += benches * (3*2 + 8*2 + 8*4)
			if n := e.calls[key]; n != benches*(3*2+8*2) {
				t.Errorf("%s timed %d times, want %d", key, n, benches*(3*2+8*2))
			}
			if e.calls[inc.Key()] < e.calls[key] {
				t.Errorf("incumbent timed %d times, fewer than %s at %d", e.calls[inc.Key()], key, e.calls[key])
			}
		default:
			if n := e.calls[key]; n != 0 {
				t.Errorf("%s stopped at %s but was timed %d times", key, r.Stage, n)
			}
		}
	}
	if confirmed < 2 {
		t.Fatalf("%d candidates confirmed, want several", confirmed)
	}
	if got := e.calls[inc.Key()]; got != want {
		t.Errorf("incumbent timed %d times, want %d: some baseline sample was not the incumbent's", got, want)
	}
}

func TestLoopSweepDuplicates(t *testing.T) {
	l, e := testLoop()
	inc := mustConfig(t, "tile=2,unroll=2")
	a, b := mustConfig(t, "tile=1,unroll=2"), mustConfig(t, "tile=4,unroll=2")
	rr, err := l.Sweep(context.Background(), inc, []Config{a, inc, b, a.Clone(), inc.Clone(), b, a})
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, r := range rr.Results {
		got = append(got, r.Config.Key())
	}
	if want := []string{a.Key(), b.Key()}; !slices.Equal(got, want) {
		t.Errorf("results %q, want %q", got, want)
	}
	if e.builds != 3 {
		t.Errorf("%d builds, want 3: the incumbent and each distinct candidate once", e.builds)
	}
}

func TestLoopSweepReportsRefused(t *testing.T) {
	l, e := testLoop()
	l.Space = ruledSpace()
	inc := mustConfig(t, "tile=2,unroll=2")
	rr, err := l.Sweep(context.Background(), inc, allConfigs(t, l.Space))
	if err != nil {
		t.Fatal(err)
	}
	if len(rr.Results) != 5 {
		t.Fatalf("%d results, want 5", len(rr.Results))
	}
	refused := 0
	for _, r := range rr.Results {
		if r.Config["tile"] != "1" {
			if r.Stage == StageCheck {
				t.Errorf("%s stopped at check: %v", r.Config.Key(), r.Err)
			}
			continue
		}
		refused++
		if r.Stage != StageCheck || r.Err == nil || r.SourceDigest != "" {
			t.Errorf("%s: stage %s err %v; want refused at check", r.Config.Key(), r.Stage, r.Err)
		}
	}
	if refused != 2 {
		t.Errorf("%d refused configurations reported, want 2", refused)
	}
	if e.builds != 4 {
		t.Errorf("%d builds, want 4: a refused configuration was built", e.builds)
	}
}

func TestLoopSweepErrors(t *testing.T) {
	ctx := context.Background()
	inc := Config{"tile": "2", "unroll": "2"}
	l, _ := testLoop()
	l.Confirm.Pairs = 0
	if _, err := l.Sweep(ctx, inc, nil); err == nil {
		t.Error("Sweep with no confirmation pairs = nil error")
	}
	l, _ = testLoop()
	l.Eval = nil
	if _, err := l.Sweep(ctx, inc, nil); err == nil {
		t.Error("Sweep with no evaluator = nil error")
	}
	l, _ = testLoop()
	if _, err := l.Sweep(ctx, Config{"tile": "3", "unroll": "2"}, nil); err == nil {
		t.Error("Sweep from an undeclared incumbent = nil error")
	}
	l, _ = testLoop()
	rr, err := l.Sweep(ctx, inc, nil)
	if err != nil || len(rr.Results) != 0 || rr.Next.Key() != inc.Key() {
		t.Errorf("Sweep of no candidates = %+v, %v", rr, err)
	}
}
