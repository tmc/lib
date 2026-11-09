//go:build linux && !tpu

package main

import (
	"context"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestServeTunedPlansAgree checks that every plan autotuning chose
// computes what the plan's default algorithm does, to within
// serveTuneTolerance, on an input and weights other than the ones the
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
	tol := serveTuneTolerance(step.fp8)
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
			{"qkv", step.qkvP, serveWidths(servePrefillRows), normX, last.qkv, step.qkv},
			{"o", step.oP, serveWidths(servePrefillRows), attn, last.o, resD},
			{"gate-up", step.guP, serveWidths(servePrefillRows), normX, last.gateUp, step.gu},
			{"down", step.downP, serveWidths(servePrefillRows), act, last.down, resD},
			{"lm-head", step.headP, serveWidths(serveOutputRows), normX, step.lmHead, step.logits},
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
