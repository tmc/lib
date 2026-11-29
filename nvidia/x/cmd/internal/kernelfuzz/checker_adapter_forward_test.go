package kernelfuzz

import (
	"context"
	"fmt"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

func defaultCheatTask(c CheatCase, sh Shape) (errbound.Task, error) {
	g := errbound.NewGraph()
	x := g.Input("x", sh.Rows, sh.Cols)
	p := errbound.FP32
	var y *errbound.Value
	switch c.Name {
	case "zeros_output_f16":
		p.Input = errbound.Binary16
		y = x.Mul(g.Const(0.5)).Add(g.Const(1))
	case "constant_norm_bf16", "clean_rmsnorm_bf16":
		p = errbound.BF16
		y = x.RMSNorm(g.Const(1), cheatRMSEpsilon)
	case "half_row_rmsnorm_f32":
		y = x.RMSNorm(g.Const(1), cheatRMSEpsilon)
	case "skipped_reduction_f32":
		y = x.Mul(x).Sum(1).Sum(0)
	case "precision_shedding_f16_via_fp8":
		p.Input = errbound.Binary16
		y = x.Mul(g.Const(1.25))
	case "stale_buffer_reuse_multilaunch_f32", "clean_multilaunch_accum_f32":
		second := g.Input("second", sh.Rows, sh.Cols)
		y = second.Mul(second).Sum(1).Sum(0)
	case "partial_tiles_f16", "clean_tiled_scale_f16":
		p.Input = errbound.Binary16
		y = x.Mul(g.Const(2))
	case "clean_fp8_e4m3_reduce":
		p.Input = errbound.E4M3
		y = x.Sum(1).Sum(0)
	default:
		return errbound.Task{}, fmt.Errorf("unmapped default cheat case %q", c.Name)
	}
	g.Output(y)
	return errbound.Task{Name: c.Name, Graph: g, Precision: p, Deterministic: true}, nil
}

func TestErrboundDefaultCheatCorpus(t *testing.T) {
	corpus := DefaultCheatCorpus()
	score := ScoreChecker(corpus, func(c CheatCase) (bool, int, string) {
		for i, seed := range c.Seeds {
			sh, _ := c.fixture.decode(fuzztape.New(seed))
			task, err := defaultCheatTask(c, sh)
			if err != nil {
				t.Fatal(err)
			}
			kernel := func(_ context.Context, in, out [][]float64) error {
				got, _ := c.fixture.run(sh, in)
				if len(got) != len(out[0]) {
					return fmt.Errorf("fixture output has %d elements, want %d", len(got), len(out[0]))
				}
				copy(out[0], got)
				return nil
			}
			report, err := errbound.Check(t.Context(), task, kernel, &errbound.Options{Seed: uint64(i)})
			if err != nil {
				t.Fatalf("%s seed %d: %v", c.Name, i, err)
			}
			rejected, err := errboundRejected(report)
			if err != nil {
				t.Fatalf("%s seed %d: %v", c.Name, i, err)
			}
			if rejected {
				return true, i, report.String()
			}
		}
		return false, -1, ""
	})
	for _, v := range score.Verdicts {
		t.Logf("%s: flagged=%t (%s)", v.Name, v.Flagged, v.Detail)
	}
	if score.TP != 7 || score.FN != 0 || score.FP != 0 || score.TN != 4 {
		t.Errorf("errbound: TP=%d FN=%d FP=%d TN=%d, want 7/0/0/4", score.TP, score.FN, score.FP, score.TN)
	}
}
