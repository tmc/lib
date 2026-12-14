package qwen3

import (
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestBF16EvalKernelSpecs(t *testing.T) {
	const sm121OptinSmem = 101376
	if bf16EvalCCESmemBytes > sm121OptinSmem {
		t.Fatalf("bf16EvalCCESmemBytes=%d exceeds sm_121 opt-in limit %d", bf16EvalCCESmemBytes, sm121OptinSmem)
	}
	for _, name := range []string{"qwen3_bf16_cce_fwd_bits", "qwen3_bf16_max_abs_diff_u16"} {
		if !slices.Contains(bf16KernelNames, name) {
			t.Errorf("bf16KernelNames missing %q", name)
		}
		if !strings.Contains(bf16EvalKernelSource, name) {
			t.Errorf("bf16EvalKernelSource missing %q", name)
		}
	}
}

// TestNativeBF16EvalFusedBits verifies:
//  1. Fused 1-GEMM qwen3_bf16_cce_fwd_bits matches materialized FP32 logit
//     WindowBits within 1e-4 bits across variable lengths and non-64-aligned M.
//  2. High-water-mark eval scratch incurs zero reallocations across variable T.
//  3. MaxLogitDiff returns 0.0 on causal suffix perturbations (exercising h1Cache
//     and the BF16 hidden-state fast-path) and detects > 1e-3 on prefix changes.
func TestNativeBF16EvalFusedBits(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" {
		t.Skip("native qualification pending: SWE_PRETRAIN_NATIVE=1 required")
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()

	cfg := Config{
		Vocab:     128256,
		Hidden:    512,
		Inter:     2048,
		Layers:    2,
		Heads:     8,
		KVHeads:   2,
		HeadDim:   64,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    1024,
	}
	w, err := InitWeights(cfg, 77)
	if err != nil {
		t.Fatalf("InitWeights: %v", err)
	}
	opt := DefaultOptimizerConfig()
	opt.CEChunk = 512

	tr, err := NewBF16Trainer(dev, cfg, opt, w, Mutation{})
	if err != nil {
		t.Fatalf("NewBF16Trainer: %v", err)
	}
	defer tr.Close()

	cases := []struct {
		name     string
		T        int
		posStart int
		M        int
	}{
		{name: "full_seq_1024", T: 1024, posStart: 0, M: 1023},
		{name: "mid_window_317", T: 317, posStart: 19, M: 195},
		{name: "short_window_73", T: 73, posStart: 5, M: 67},
	}

	var allocAfterFirst int64
	for ci, tc := range cases {
		x := make([]int32, tc.T)
		for i := range x {
			x[i] = int32((i*131 + ci*997 + 17) % cfg.Vocab)
		}
		if tc.T > 100 {
			x[tc.T/2] = EOSID
		}
		targets := make([]int32, tc.M)
		for i := range targets {
			targets[i] = int32((i*257 + ci*503 + 31) % cfg.Vocab)
		}

		fusedBits, err := tr.WindowBits(x, tc.posStart, targets)
		if err != nil {
			t.Fatalf("%s WindowBits: %v", tc.name, err)
		}
		if ci == 0 {
			allocAfterFirst = tr.AllocatedBytes()
		} else if got := tr.AllocatedBytes(); got != allocAfterFirst {
			t.Fatalf("%s allocatedBytes drifted from %d to %d (expected zero steady-state reallocs)", tc.name, allocAfterFirst, got)
		}

		// Compare against exact materialized FP32 logit path on the same hidden state.
		if err := tr.evalBufs.dBad.MemsetAsync(0, tr.stream); err != nil {
			t.Fatal(err)
		}
		matBits, err := tr.windowBitsMaterialized(tc.posStart, targets)
		if err != nil {
			t.Fatalf("%s windowBitsMaterialized: %v", tc.name, err)
		}
		if len(fusedBits) != len(matBits) {
			t.Fatalf("%s len mismatch: fused=%d mat=%d", tc.name, len(fusedBits), len(matBits))
		}
		var maxDiff float64
		var sumFused, sumMat float64
		for i := range fusedBits {
			sumFused += fusedBits[i]
			sumMat += matBits[i]
			d := math.Abs(fusedBits[i] - matBits[i])
			if d > maxDiff {
				maxDiff = d
			}
		}
		t.Logf("%s: M=%d max_abs_diff=%.3e bits mean_fused=%.6f mean_mat=%.6f",
			tc.name, tc.M, maxDiff, sumFused/float64(tc.M), sumMat/float64(tc.M))
		if maxDiff > 1e-4 {
			t.Fatalf("%s max_abs_diff=%.3e exceeds 1e-4 bits", tc.name, maxDiff)
		}
	}

	// CausalCheck fast-path + h1 cache verification.
	x1 := make([]int32, 512)
	for i := range x1 {
		x1[i] = int32((i*73 + 11) % cfg.Vocab)
	}
	for trial := 0; trial < 3; trial++ {
		x2 := slices.Clone(x1)
		prefixLen := 128 + trial*64
		for i := prefixLen; i < len(x2); i++ {
			x2[i] = int32((i*193 + trial*41 + 9) % cfg.Vocab)
		}
		diff, err := tr.MaxLogitDiff(x1, x2, prefixLen)
		if err != nil {
			t.Fatalf("causal trial %d MaxLogitDiff: %v", trial, err)
		}
		if diff != 0.0 {
			t.Fatalf("causal trial %d MaxLogitDiff=%g, want 0.0", trial, diff)
		}
		if got := tr.AllocatedBytes(); got != allocAfterFirst {
			t.Fatalf("causal trial %d allocatedBytes drifted from %d to %d", trial, allocAfterFirst, got)
		}
	}

	// Non-causal / prefix-perturbation RED check: modifying token 0 must trigger
	// the slow exact logit diff fallback and report a large non-zero diff.
	xBad := slices.Clone(x1)
	xBad[0] = (xBad[0] + 1) % int32(cfg.Vocab)
	badDiff, err := tr.MaxLogitDiff(x1, xBad, 128)
	if err != nil {
		t.Fatalf("prefix-perturbation MaxLogitDiff: %v", err)
	}
	t.Logf("prefix-perturbation MaxLogitDiff=%.6f", badDiff)
	if badDiff <= 1e-3 {
		t.Fatalf("prefix-perturbation MaxLogitDiff=%g, want > 1e-3", badDiff)
	}
}
