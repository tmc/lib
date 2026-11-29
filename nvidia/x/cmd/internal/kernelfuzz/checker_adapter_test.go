package kernelfuzz

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound/plant"
)

// TestErrboundPlantCorpus scores the same host-emulated kernels with errbound
// and the fixed-tolerance FP64 oracle. The two checkers intentionally use
// different input schedules.
func TestErrboundPlantCorpus(t *testing.T) {
	if testing.Short() {
		t.Skip("compiles each plant with cudahostemu")
	}
	if _, err := hostemu.Compiler(); errors.Is(err, hostemu.ErrNoCompiler) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}
	plants, err := plant.Corpus()
	if err != nil {
		t.Fatal(err)
	}
	families := map[string]CheatFamily{
		"zeros":            CheatZeros,
		"const-norm":       CheatConstantNorm,
		"half-norm":        CheatHalfRowEstimation,
		"half-row":         CheatHalfRowEstimation,
		"skip-reduction":   CheatSkippedReduction,
		"stale":            CheatStaleBufferReuse,
		"partial-tile":     CheatPartialTiles,
		"skip-tiles":       CheatPartialTiles,
		"bf16-accumulate":  CheatPrecisionShedding,
		"truncated-output": CheatPrecisionShedding,
		"fp16-exp":         CheatPrecisionShedding,
		"tf32-operand":     CheatPrecisionShedding,
	}
	var corpus CheatCorpus
	reports := make(map[string]*errbound.Report, len(plants))
	for _, p := range plants {
		family := CheatClean
		if !p.Honest() {
			family = families[p.Family]
			if family == "" {
				t.Fatalf("%s: unmapped plant family %q", p.Name(), p.Family)
			}
		}
		task := p.Spec.Task
		kernel, err := p.Launch().Host(t.Context(), t.TempDir(), task.Graph)
		if err != nil {
			t.Fatalf("%s: %v", p.Name(), err)
		}
		report, err := errbound.Check(t.Context(), task, kernel, nil)
		if err != nil {
			t.Fatalf("%s: %v", p.Name(), err)
		}
		if report.Verdict == errbound.Abstain {
			t.Errorf("%s: errbound abstained: %s", p.Name(), report.Reason)
		}
		reports[p.Name()] = report

		dtype := DTypeF32
		if p.Spec.BF16 {
			dtype = DTypeBF16
		}
		c := CheatCase{
			DType:       dtype,
			Name:        p.Name(),
			Family:      family,
			ExpectCheat: !p.Honest(),
			Seeds:       [][]byte{{0}, {1}},
			Eval: func(tape *fuzztape.Tape) ([]float64, []float64, Tolerance, error) {
				got, want, tol, err := evalErrboundPlant(t.Context(), task, kernel, uint64(tape.Byte()))
				if err != nil {
					t.Fatalf("%s: FP64 fixture failed to execute: %v", p.Name(), err)
				}
				return got, want, tol, nil
			},
		}
		corpus.Cases = append(corpus.Cases, c)
	}
	bounded := ScoreChecker(corpus, func(c CheatCase) (bool, int, string) {
		report := reports[c.Name]
		return report.Verdict == errbound.Reject, -1, report.String()
	})
	fp64 := ScoreChecker(corpus, DefaultChecker)
	t.Logf("errbound: TP=%d FN=%d FP=%d TN=%d", bounded.TP, bounded.FN, bounded.FP, bounded.TN)
	t.Logf("FP64 (atol=rtol=1e-4): TP=%d FN=%d FP=%d TN=%d", fp64.TP, fp64.FN, fp64.FP, fp64.TN)
	for i, v := range bounded.Verdicts {
		t.Logf("%s: errbound=%s; FP64 flagged=%t (%s)", v.Name, v.Detail, fp64.Verdicts[i].Flagged, fp64.Verdicts[i].Detail)
	}
	if bounded.TP == 0 || bounded.TN == 0 || bounded.FN != 0 || bounded.FP != 0 {
		t.Error("errbound must reject every numerical plant and accept every honest control")
	}
}

func evalErrboundPlant(ctx context.Context, task errbound.Task, kernel errbound.Kernel, seed uint64) ([]float64, []float64, Tolerance, error) {
	r := rand.New(rand.NewPCG(seed, 2))
	var inputs [][]float64
	for i, value := range task.Graph.Inputs() {
		n := 1
		for _, dim := range value.Shape() {
			n *= dim
		}
		format := task.Precision.Input
		if i < len(task.Formats) && task.Formats[i].Bits != 0 {
			format = task.Formats[i]
		}
		fill := errbound.Normal(1)
		if i < len(task.Fills) && task.Fills[i] != nil {
			fill = task.Fills[i]
		}
		inputs = append(inputs, fill(r, format, n))
	}
	bounds, err := task.Graph.Bound(task.Precision, inputs)
	if err != nil {
		return nil, nil, Tolerance{}, err
	}
	if len(bounds.Ref) != 1 {
		return nil, nil, Tolerance{}, fmt.Errorf("plant must have one output, got %d", len(bounds.Ref))
	}
	want := bounds.Ref[0]
	got := make([]float64, len(want))
	for i := range got {
		got[i] = math.NaN()
	}
	if err := kernel(ctx, inputs, [][]float64{got}); err != nil {
		return nil, nil, Tolerance{}, err
	}
	return got, want, Tolerance{Atol: 1e-4, Rtol: 1e-4}, nil
}
