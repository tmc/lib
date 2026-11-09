//go:build linux && !tpu

package main

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cudasample"
)

// TestBackendsSample checks which CUDA backends the HTTP layer lets
// sampled requests through to: the serve step samples on the device
// unless step descriptors are on or the step is tensor-parallel, and
// cudaServingBackend decodes greedily only.
func TestBackendsSample(t *testing.T) {
	var b continuousbatch.Backend = &serveBackend{step: &serveStep{}}
	if sb, ok := b.(samplingBackend); !ok || !sb.samples() {
		t.Error("serveBackend does not report device sampling")
	}
	b = &serveBackend{step: &serveStep{}, desc: &serveDescPlanner{}}
	if b.(samplingBackend).samples() {
		t.Error("serveBackend reports device sampling with -serve-descriptors, whose steps carry no sampling parameters")
	}
	b = &serveBackend{step: &serveStep{tp: &serveTPStep{}}}
	if b.(samplingBackend).samples() {
		t.Error("tensor-parallel serveBackend reports device sampling, but it takes the argmax on rank 0")
	}
	b = &cudaServingBackend{}
	if sb, ok := b.(samplingBackend); ok && sb.samples() {
		t.Error("cudaServingBackend reports sampling it does not do")
	}
}

// TestServeTPStepRefusesSampled checks that a tensor-parallel step, which
// takes the argmax on rank 0, refuses a sampled row instead of decoding
// it greedily. It refuses before touching a device.
func TestServeTPStepRefusesSampled(t *testing.T) {
	s := &serveStep{tp: &serveTPStep{}}
	rows := []serveRow{{}}
	sample := []cudasample.SampleRowParams{{Seed: 1, Temperature: 0.7}}
	_, err := s.runWith(t.Context(), rows, []int{0}, sample, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "tensor parallelism") {
		t.Fatalf("runWith(sampled row) on a tensor-parallel step = %v, want a tensor parallelism refusal", err)
	}
}

// TestServeSampledStep runs a four-row serve step whose rows are greedy,
// then sampled, in bfloat16 and fp8. A greedy step must return the argmax
// tokens and capture no sampled graph; a sampled step must keep the greedy
// row's argmax, draw the others as SampleSeededCPU does from the step's
// logits, and replay one captured graph for any parameters.
func TestServeSampledStep(t *testing.T) {
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	for _, dtype := range []string{"bf16", "fp8"} {
		t.Run(dtype, func(t *testing.T) {
			t.Setenv("LLAMA_SERVE_DTYPE", dtype)
			step, err := newTestServeStep(t, dev, tracker, weights, cfg, 4)
			if err != nil {
				t.Fatal(err)
			}
			defer step.close()
			ctx := context.Background()
			rows := []serveRow{{token: 1, slot: 0}, {token: 2, slot: 1}, {token: 3, slot: 2}, {token: 4, slot: 3}}
			outputs := []int{0, 1, 2, 3}
			greedy, err := step.run(ctx, rows, outputs)
			if err != nil {
				t.Fatal(err)
			}
			same, err := step.runSampled(ctx, rows, outputs, make([]cudasample.SampleRowParams, 4), nil)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(same, greedy) {
				t.Fatalf("all-greedy parameters gave %v, argmax %v", same, greedy)
			}
			for sh := range step.graphs {
				if sh.sampled {
					t.Fatalf("a greedy step captured sampled shape %+v", sh)
				}
			}
			graphs := len(step.graphs)
			var trials [][]cudasample.SampleRowParams
			var drawn [][]int32
			for trial := range 4 {
				params := []cudasample.SampleRowParams{
					{},
					{Seed: uint64(trial), Step: 1, Temperature: 0.8, TopK: 20},
					{Seed: uint64(100 + trial), Step: 2, Temperature: 1.2, TopP: 0.9},
					{Seed: uint64(200 + trial), Step: 3, Temperature: 0.7, TopK: 50, TopP: 0.95, MinP: 0.02},
				}
				got, err := step.runSampled(ctx, rows, outputs, params, nil)
				if err != nil {
					t.Fatal(err)
				}
				if got[0] != greedy[0] {
					t.Fatalf("trial %d: greedy row drew %d, argmax %d", trial, got[0], greedy[0])
				}
				trials, drawn = append(trials, params), append(drawn, got)
			}
			if !step.eager && len(step.graphs) != graphs+1 {
				t.Fatalf("%d graphs after 4 sampled steps of one shape, want %d", len(step.graphs), graphs+1)
			}

			// The step's logits, scaled as SampleRows scales them.
			if err := step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
			if _, err := step.run(ctx, rows, outputs); err != nil {
				t.Fatal(err)
			}
			vocab := cfg.VocabSize
			logits := make([]float32, 4*vocab)
			if err := step.dev.WithContext(func() error { return step.logits.Slice(0, 4*vocab).CopyToHost(logits) }); err != nil {
				t.Fatal(err)
			}
			for trial, params := range trials {
				for r := 1; r < 4; r++ {
					p := params[r]
					row := logits[r*vocab : (r+1)*vocab]
					want, _, err := cudasample.SampleSeededCPU(row, cudasample.SequenceSampleParams{SeqSeed: p.Seed, StepOffset: p.Step, Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
					if err != nil {
						t.Fatal(err)
					}
					if got := drawn[trial][r]; got != want {
						t.Errorf("trial %d row %d %+v: step drew %d (logit %v), SampleSeededCPU %d (logit %v)", trial, r, p, got, row[got], want, row[want])
					}
				}
			}
		})
	}
}
