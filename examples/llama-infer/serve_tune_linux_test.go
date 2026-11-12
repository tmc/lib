//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"math/rand/v2"
	"os"
	"strings"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cublasltx"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// tunedPlansTolerance is the largest difference from a plan's default
// algorithm, relative to the default output's largest magnitude, that
// TestServeTunedPlansAgree accepts in a tuned one. It is fixed here
// rather than read from serveTuneTolerance so that loosening the tuner
// does not loosen the test.
var tunedPlansTolerance = map[bool]float64{true: 0, false: 1e-3}

// TestServeTunedPlansAgree checks that every plan autotuning chose
// computes what the plan's default algorithm does, to within
// tunedPlansTolerance, on an input and weights other than the ones the
// tuner checked: the last layer's, and a different pseudo-random input.
func TestServeTunedPlansAgree(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	if strings.EqualFold(os.Getenv("LLAMA_SERVE_DTYPE"), "fp8") {
		cfg.Precision = "fp8"
	}
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	if !step.runtimeSnapshot.Compiler.CUBLASLtAutotune {
		t.Skip("autotuning is off")
	}
	tol := tunedPlansTolerance[step.fp8]
	r := rand.New(rand.NewPCG(3, 4))
	normX, attn, act, resD := step.normX.Ptr(), step.attn.Ptr(), step.act.Ptr(), step.x
	err = step.dev.WithContext(func() error {
		if step.fp8 {
			normX, attn, act, resD = step.normXFP8.Ptr(), step.attnFP8.Ptr(), step.actFP8.Ptr(), step.qkv
			for _, b := range []cudamem.Slice[byte]{step.normXFP8, step.attnFP8, step.actFP8} {
				if err := b.CopyFromHostAsync(serveTuneInputFP8(b.Len(), r), step.stream); err != nil {
					return err
				}
			}
		} else {
			for _, b := range []cudamem.Slice[uint16]{step.normX, step.attn, step.act} {
				if err := b.CopyFromHostAsync(serveTuneInputBF16(b.Len(), r), step.stream); err != nil {
					return err
				}
			}
		}
		return step.stream.Synchronize(context.Background())
	})
	if err != nil {
		t.Fatal(err)
	}
	last := step.layers[len(step.layers)-1]
	run := func(p *servePlan, algo cublaslt.MatmulAlgo, ws uint, x, w driver.DevicePtr, d cudamem.Slice[float32]) ([]float32, error) {
		saved, savedWS := p.algo, p.workspace
		defer func() { p.algo, p.workspace = saved, savedWS }()
		p.algo, p.workspace = algo, ws
		d = d.Slice(0, p.m*p.n)
		if err := d.MemsetAsync(0, step.stream); err != nil {
			return nil, err
		}
		if err := step.gemm(p, x, w, d.Ptr()); err != nil {
			return nil, err
		}
		if err := step.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		out := make([]float32, p.m*p.n)
		return out, d.CopyToHost(out)
	}
	var checked, tuned int
	err = step.dev.WithContext(func() error {
		for _, g := range []struct {
			name   string
			plans  map[int]*servePlan
			widths []int
			x, w   driver.DevicePtr
			d      cudamem.Slice[float32]
		}{
			{"qkv", step.qkvP, stepdesc.PadWidths(servePrefillRows), normX, last.qkv, step.qkv},
			{"o", step.oP, stepdesc.PadWidths(servePrefillRows), attn, last.o, resD},
			{"gate-up", step.guP, stepdesc.PadWidths(servePrefillRows), normX, last.gateUp, step.gu},
			{"down", step.downP, stepdesc.PadWidths(servePrefillRows), act, last.down, resD},
			{"lm-head", step.headP, stepdesc.PadWidths(serveOutputRows), normX, step.lmHead, step.logits},
		} {
			for _, m := range g.widths {
				p := g.plans[m]
				if p == nil {
					continue
				}
				checked++
				def := p.candidates[0]
				if p.algo == def.Algo {
					continue
				}
				tuned++
				ref, err := run(p, def.Algo, def.WorkspaceSize, g.x, g.w, g.d)
				if err != nil {
					return err
				}
				got, err := run(p, p.algo, p.workspace, g.x, g.w, g.d)
				if err != nil {
					return err
				}
				if !serveTuneAgrees(ref, got, tol) {
					t.Errorf("%s at %d rows: tuned algorithm disagrees with the default beyond %g", g.name, m, tol)
				}
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if checked == 0 {
		t.Fatal("no plans checked")
	}
	t.Logf("%d of %d plans chose a non-default algorithm", tuned, checked)
}

// TestServeTuneCheckFlagsSplitK checks that the comparison
// TestServeTunedPlansAgree makes can fail: an fp8 down projection at 512
// rows run with a split-k algorithm, which fp8 plans exclude, must
// disagree with the plan's default.
func TestServeTuneCheckFlagsSplitK(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "fp8"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	step, err := newTestServeStep(t, eng.dev, eng.memory, eng.weights, eng.mCfg, 8)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	const m = 512
	p := step.downP[m]
	if !step.fp8 || p == nil {
		t.Fatalf("fp8=%v, no %d-row down plan=%v", step.fp8, m, p == nil)
	}
	saved, savedWS := p.algo, p.workspace
	defer func() { p.algo, p.workspace = saved, savedWS }()
	r := rand.New(rand.NewPCG(5, 6))
	d := step.qkv.Slice(0, p.m*p.n)
	run := func(c cublaslt.MatmulHeuristicResult) ([]float32, error) {
		p.algo, p.workspace = c.Algo, c.WorkspaceSize
		if err := d.MemsetAsync(0, step.stream); err != nil {
			return nil, err
		}
		if err := step.gemm(p, step.actFP8.Ptr(), step.layers[0].down, d.Ptr()); err != nil {
			return nil, err
		}
		if err := step.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		out := make([]float32, p.m*p.n)
		return out, d.CopyToHost(out)
	}
	var ref, got []float32
	var split cublasltx.AlgoConfig
	err = step.dev.WithContext(func() error {
		if err := step.actFP8.CopyFromHostAsync(serveTuneInputFP8(step.actFP8.Len(), r), step.stream); err != nil {
			return err
		}
		// The heuristic need not offer a split-k algorithm for this
		// shape (on the GB10 it offers three unsplit ones), so split
		// the default algorithm itself and keep the first split that
		// MatmulAlgoCheck accepts within the plan's workspace.
		var cand *cublaslt.MatmulHeuristicResult
		for _, k := range []int32{2, 4, 8} {
			for _, scheme := range []cublaslt.ReductionScheme{cublaslt.ReductionSchemeInplace, cublaslt.ReductionSchemeComputeType, cublaslt.ReductionSchemeOutputType} {
				algo := p.candidates[0].Algo
				if err := cublaslt.MatmulAlgoConfigSetAttribute(&algo, cublaslt.AlgoConfigSplitkNum, unsafe.Pointer(&k), uint(unsafe.Sizeof(k))); err != nil {
					return err
				}
				if err := cublaslt.MatmulAlgoConfigSetAttribute(&algo, cublaslt.AlgoConfigReductionScheme, unsafe.Pointer(&scheme), uint(unsafe.Sizeof(scheme))); err != nil {
					return err
				}
				r, err := step.lt.MatmulAlgoCheck(p.desc, p.w, p.x, p.d, p.d, &algo)
				if err != nil || r.State != cublaslt.Success || r.WorkspaceSize > serveWorkspaceBytes {
					continue
				}
				r.Algo = algo
				c, err := cublasltx.AlgoConfigOf(&r.Algo)
				if err != nil || c.SplitK != k {
					continue
				}
				cand, split = &r, c
				break
			}
			if cand != nil {
				break
			}
		}
		if cand == nil {
			return errors.New("no split-k form of the default algorithm passes MatmulAlgoCheck")
		}
		if ref, err = run(p.candidates[0]); err != nil {
			return err
		}
		got, err = run(*cand)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	if serveTuneAgrees(ref, got, tunedPlansTolerance[true]) {
		t.Errorf("split-k candidate %+v agrees with the default at fp8 tolerance %g", split, tunedPlansTolerance[true])
	}
	if !serveTuneAgrees(ref, ref, tunedPlansTolerance[true]) {
		t.Error("the default disagrees with itself")
	}
}
