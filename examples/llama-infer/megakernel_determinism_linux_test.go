//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// TestServeMegakernelDeterministic runs the same teacher-forced decode
// steps three times on one build: twice on one step and once on a second
// step built from the same source and weights. All three must agree in
// every bit of the final norm and the logits, and so in their tokens, at
// every row count. A mismatch reports the first step whose bits differ,
// so a race in the megakernel (final norm differs) is told apart from a
// difference in the lm_head multiply (final norm equal, logits differ).
//
// A third step whose lm_head plans use an algorithm that computes other
// bits than the default is the test's control: the comparison must find
// it different, or it could not see a step that plans differently.
//
// The steps plan their cuBLASLt multiplies without autotuning. Autotuning
// times the candidates and keeps one whose output is within a tolerance
// of the default's, so two steps can pick different algorithms: on GB10
// their final norms then differed from the first step in every row, and
// at 16 rows their tokens differed in 2 of 3 processes.
func TestServeMegakernelDeterministic(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	const (
		steps     = 8
		prefill   = 32
		batchRows = 16
	)
	dev, tracker, w, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "1")
	t.Setenv("LLAMA_SERVE_AUTOTUNE", "false")
	var stepsAB [3]*serveStep // A, B, and the control C
	for i := range stepsAB {
		s, err := newTestServeStep(t, dev, tracker, w, cfg, batchRows)
		if err != nil {
			t.Fatalf("newTestServeStep %d: %v", i, err)
		}
		defer s.close()
		if s.mega == nil {
			t.Fatalf("step %d: mega is nil", i)
		}
		// The test compares logits, which only hold scaled values in
		// FP8 mode once this is on.
		if err := s.setScaleLogits(true); err != nil {
			t.Fatalf("step %d: setScaleLogits: %v", i, err)
		}
		stepsAB[i] = s
	}
	rowCounts := []int{1, 4, 8, 16}
	otherHeadPlans(t, dev, stepsAB[2], cfg, rowCounts)
	ctx := context.Background()
	for _, s := range stepsAB {
		for slot := 0; slot < batchRows; slot++ {
			rows := make([]serveRow, prefill)
			for j := range rows {
				rows[j] = serveRow{token: int32((slot*131 + j*17 + 11) % cfg.VocabSize), slot: slot, pos: j}
			}
			if _, err := s.run(ctx, rows, []int{prefill - 1}); err != nil {
				t.Fatalf("prefill slot %d: %v", slot, err)
			}
		}
	}

	type run struct {
		toks   []int32
		norms  [][]uint16  // per step
		logits [][]float32 // per step, nil when the megakernel computes the head
	}
	leg := func(s *serveStep, m int) run {
		var r run
		rows := make([]serveRow, m)
		outs := make([]int, m)
		for i := range outs {
			outs[i] = i
		}
		for i := 0; i < steps; i++ {
			for j := range rows {
				rows[j] = serveRow{token: int32((j*37 + i*101 + 5) % cfg.VocabSize), slot: j, pos: prefill + i}
			}
			got, err := s.run(ctx, rows, outs)
			if err != nil {
				t.Fatalf("decode m=%d step %d: %v", m, i, err)
			}
			r.toks = append(r.toks, got...)
			nx := make([]uint16, m*cfg.HiddenSize)
			var lg []float32
			if !s.mega.head {
				lg = make([]float32, m*cfg.VocabSize)
			}
			if err := dev.WithContext(func() error {
				if err := s.normX.Slice(0, len(nx)).CopyToHost(nx); err != nil {
					return err
				}
				if lg != nil {
					return s.logits.Slice(0, len(lg)).CopyToHost(lg)
				}
				return nil
			}); err != nil {
				t.Fatalf("read step %d outputs: %v", i, err)
			}
			r.norms = append(r.norms, nx)
			r.logits = append(r.logits, lg)
		}
		return r
	}
	// firstDiff reports the first step whose final norm or logits bits
	// differ, how many elements differ, which rows hold them, and the
	// largest absolute logit difference. It returns whether any differ.
	firstDiff := func(name string, m int, a, b run) bool {
		for i := 0; i < steps; i++ {
			nd, nrows := 0, map[int]bool{}
			for k := range a.norms[i] {
				if a.norms[i][k] != b.norms[i][k] {
					nd++
					nrows[k/cfg.HiddenSize] = true
				}
			}
			ld, lrows, maxd := 0, map[int]bool{}, 0.0
			for k := range a.logits[i] {
				if math.Float32bits(a.logits[i][k]) != math.Float32bits(b.logits[i][k]) {
					ld++
					lrows[k/cfg.VocabSize] = true
					maxd = max(maxd, math.Abs(float64(a.logits[i][k]-b.logits[i][k])))
				}
			}
			td := 0
			for j := 0; j < m; j++ {
				if a.toks[i*m+j] != b.toks[i*m+j] {
					td++
				}
			}
			if nd+ld+td > 0 {
				t.Logf("DET_FIRST m=%d %s step=%d norm_diff=%d/%d norm_rows=%v logit_diff=%d/%d logit_rows=%v logit_maxabs=%g token_diff=%d",
					m, name, i, nd, len(a.norms[i]), slices.Sorted(maps.Keys(nrows)), ld, len(a.logits[i]), slices.Sorted(maps.Keys(lrows)), maxd, td)
				return true
			}
		}
		t.Logf("DET_FIRST m=%d %s none", m, name)
		return false
	}
	for _, m := range rowCounts {
		a1 := leg(stepsAB[0], m)
		a2 := leg(stepsAB[0], m)
		b1 := leg(stepsAB[1], m)
		c1 := leg(stepsAB[2], m)
		t.Logf("DET m=%d head=%v same_step_tokens_equal=%v other_step_tokens_equal=%v",
			m, stepsAB[0].mega.head, slices.Equal(a1.toks, a2.toks), slices.Equal(a1.toks, b1.toks))
		if firstDiff("same_step", m, a1, a2) {
			t.Errorf("m=%d: the same step computed different bits on a second run", m)
		}
		if firstDiff("other_step", m, a1, b1) {
			t.Errorf("m=%d: a second step from the same build computed different bits", m)
		}
		if !firstDiff("control", m, a1, c1) {
			t.Errorf("m=%d: control: a step with other lm_head plans computed the same bits; the comparison cannot see a planning difference", m)
		}
	}
}

// otherHeadPlans sets the lm_head plan that serves each of rowCounts to
// the first candidate after the default whose output on a fixed input
// differs in some bit from the default's, as autotuning may. It fails the
// test if a plan has no such candidate, since the control could not fire.
// s must not have captured graphs yet.
func otherHeadPlans(t *testing.T, dev *cuda.Device, s *serveStep, cfg ModelConfig, rowCounts []int) {
	t.Helper()
	if s.mega.head {
		t.Fatal("otherHeadPlans: the megakernel computes the head; no lm_head plan to change")
	}
	err := dev.WithContext(func() error {
		x := s.normX.Slice(0, serveOutputRows*cfg.HiddenSize)
		if err := x.CopyFromHost(serveTuneInputBF16(x.Len(), rand.New(rand.NewPCG(3, 4)))); err != nil {
			return err
		}
		out := func(p *servePlan, c cublaslt.MatmulHeuristicResult) ([]float32, error) {
			p.algo, p.workspace = c.Algo, c.WorkspaceSize
			d := s.logits.Slice(0, p.m*p.n)
			if err := d.MemsetAsync(0, s.stream); err != nil {
				return nil, err
			}
			if err := s.gemm(p, x.Ptr(), s.lmHead, d.Ptr()); err != nil {
				return nil, nil // the candidate does not launch
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return nil, err
			}
			h := make([]float32, d.Len())
			return h, d.CopyToHost(h)
		}
		for _, rows := range rowCounts {
			m := mega.PadRows(rows)
			p := s.headP[m]
			if p == nil {
				return fmt.Errorf("no lm_head plan for %d rows", rows)
			}
			ref, err := out(p, p.candidates[0])
			if err != nil || ref == nil {
				return fmt.Errorf("m=%d default candidate: %v", m, err)
			}
			found := -1
			for i := 1; i < len(p.candidates) && found < 0; i++ {
				got, err := out(p, p.candidates[i])
				if err != nil {
					return err
				}
				if got != nil && !slices.EqualFunc(ref, got, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					found = i
				}
			}
			if found < 0 {
				return fmt.Errorf("m=%d: none of %d candidates computes other bits than the default; the control cannot fire", m, len(p.candidates))
			}
			c := p.candidates[found]
			p.algo, p.workspace = c.Algo, c.WorkspaceSize
			t.Logf("otherHeadPlans: m=%d uses candidate %d of %d", m, found, len(p.candidates))
		}
		return nil
	})
	if err != nil {
		t.Fatalf("otherHeadPlans: %v", err)
	}
}
