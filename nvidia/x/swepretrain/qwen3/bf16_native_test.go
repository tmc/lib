package qwen3

import (
	"math"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const bf16FixtureDirEnv = "SWE_PRETRAIN_BF16_FIXTURE_DIR"

// TestBF16TrainerMatchesFP32 verifies BF16Trainer (including tiled FlashAttention-2
// for head_dim=64 and gradient accumulation mb=1, ga=2) against CUDATrainer FP32
// on a multi-doc GQA batch with non-multiple-of-64 document lengths.
func TestBF16TrainerMatchesFP32(t *testing.T) {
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
		Vocab:     int(EOSID) + 8,
		Hidden:    128,
		Inter:     256,
		Layers:    2,
		Heads:     2,
		KVHeads:   2,
		HeadDim:   64, // exercises tiled FlashAttention-2 m16n8k16 path
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    256,
	}
	wInit := randomWeights(t, cfg, 4242)
	opt := DefaultOptimizerConfig()
	opt.Eps = 1e-4
	opt.CEChunk = 128

	fp32Tr, err := NewCUDATrainer(dev, cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer fp32Tr.Close()

	bf16Tr, err := NewBF16Trainer(dev, cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer bf16Tr.Close()

	// Construct B=2, T=256 with varied document lengths (1, 7, 63, 64, 65, 56; 129, 127)
	// to exercise every FlashAttention-2 tile boundary and causal mask edge case.
	const B, T = 2, 256
	ids := make([]int32, B*T)
	for i := range ids {
		ids[i] = int32((i*37 + 13) % 1000)
	}
	// Window 0 EOS positions -> doc lengths 1, 7, 63, 64, 65, 56
	for _, pos := range []int{0, 7, 70, 134, 199} {
		ids[pos] = EOSID
	}
	// Window 1 EOS position -> doc lengths 129, 127
	ids[T+128] = EOSID

	var refOracle []OracleStep
	var gotStats []StepStats
	for s := 0; s < 5; s++ {
		lr := float32(0.01) * LRFactor(s, 10, 0.8)
		alr := float32(0.004) * LRFactor(s, 10, 0.8)
		fs, err := fp32Tr.Step(ids, B, T, lr, alr)
		if err != nil {
			t.Fatalf("FP32 step %d: %v", s+1, err)
		}
		// Exercise gradient accumulation: B=2 via mb=1, ga=2.
		bs, err := bf16Tr.StepAccum(ids, B, 1, T, lr, alr)
		if err != nil {
			t.Fatalf("BF16 step %d: %v", s+1, err)
		}
		t.Logf("step %d: fp32_loss=%.7f bf16_loss=%.7f |diff|=%.3e gnorm(m/h/a)=%.4f/%.4f/%.4f vs %.4f/%.4f/%.4f",
			s+1, fs.Loss, bs.Loss, math.Abs(float64(fs.Loss-bs.Loss)),
			bs.GNormMuon, bs.GNormHead, bs.GNormAdam,
			fs.GNormMuon, fs.GNormHead, fs.GNormAdam)
		refOracle = append(refOracle, OracleStep{
			Step: fs.Step, Loss: fs.Loss,
			GNormMuon: fs.GNormMuon, GNormHead: fs.GNormHead, GNormAdam: fs.GNormAdam,
			LR: fs.LR, AdamLR: fs.AdamLR,
		})
		gotStats = append(gotStats, bs)
	}

	tol := Tier2Tolerance()
	if err := CompareTrace(gotStats, refOracle, tol); err != nil {
		t.Fatalf("BF16 vs FP32 trace mismatch: %v", err)
	}
	fp32W, err := fp32Tr.SyncWeightsToHost()
	if err != nil {
		t.Fatal(err)
	}
	bf16W, err := bf16Tr.SyncWeightsToHost()
	if err != nil {
		t.Fatal(err)
	}
	m, h, a, _ := GroupRelL2Diff(bf16W, fp32W)
	t.Logf("final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)", m, h, a, tol.FinalWeightRel)
	if err := CompareWeights(bf16W, fp32W, tol); err != nil {
		t.Fatalf("BF16 vs FP32 weight mismatch: %v", err)
	}
}

// TestBF16CCEMatchesFP32 verifies the D == 512 zero-atomic fused LM head + CE
// kernels (qwen3_bf16_cce_fwd_lse_dh and qwen3_bf16_cce_bwd_dw) against FP32
// CUDATrainer, including non-multiple-of-64 vocab tail handling.
func TestBF16CCEMatchesFP32(t *testing.T) {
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
		Vocab:     int(EOSID) + 8, // 128009: exercises V % 64 != 0 tail
		Hidden:    512,            // exercises fused CCE path
		Inter:     1024,
		Layers:    1,
		Heads:     8,
		KVHeads:   8,
		HeadDim:   64,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    128,
	}
	wInit := randomWeights(t, cfg, 7777)
	opt := DefaultOptimizerConfig()
	opt.Eps = 1e-4
	opt.CEChunk = 128

	fp32Tr, err := NewCUDATrainer(dev, cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer fp32Tr.Close()

	bf16Tr, err := NewBF16Trainer(dev, cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer bf16Tr.Close()

	const B, T = 2, 128
	ids := make([]int32, B*T)
	for i := range ids {
		ids[i] = int32((i*41 + 17) % cfg.Vocab)
	}
	ids[31] = EOSID
	ids[128+65] = EOSID

	var refOracle []OracleStep
	var gotStats []StepStats
	for step := 1; step <= 3; step++ {
		lr := float32(0.01)
		adamLR := float32(0.01)
		fs, err := fp32Tr.Step(ids, B, T, lr, adamLR)
		if err != nil {
			t.Fatalf("fp32 step %d: %v", step, err)
		}
		bs, err := bf16Tr.StepAccum(ids, B, 1, T, lr, adamLR)
		if err != nil {
			t.Fatalf("bf16 cce step %d: %v", step, err)
		}
		t.Logf("step %d: fp32_loss=%.7f bf16_cce_loss=%.7f |diff|=%.3e gnorm(m/h/a)=%.4f/%.4f/%.4f vs %.4f/%.4f/%.4f",
			step, fs.Loss, bs.Loss, math.Abs(float64(bs.Loss-fs.Loss)),
			bs.GNormMuon, bs.GNormHead, bs.GNormAdam,
			fs.GNormMuon, fs.GNormHead, fs.GNormAdam)
		refOracle = append(refOracle, OracleStep{
			Step: step, LR: lr, AdamLR: adamLR, Loss: fs.Loss,
			GNormMuon: fs.GNormMuon, GNormHead: fs.GNormHead, GNormAdam: fs.GNormAdam,
		})
		gotStats = append(gotStats, bs)
	}

	tol := Tier2Tolerance()
	if err := CompareTrace(gotStats, refOracle, tol); err != nil {
		t.Fatalf("BF16 CCE vs FP32 trace mismatch: %v", err)
	}
	fp32W, err := fp32Tr.SyncWeightsToHost()
	if err != nil {
		t.Fatal(err)
	}
	bf16W, err := bf16Tr.SyncWeightsToHost()
	if err != nil {
		t.Fatal(err)
	}
	m, h, a, _ := GroupRelL2Diff(bf16W, fp32W)
	t.Logf("final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)", m, h, a, tol.FinalWeightRel)
	if err := CompareWeights(bf16W, fp32W, tol); err != nil {
		t.Fatalf("BF16 CCE vs FP32 weight mismatch: %v", err)
	}
}

// TestBF16NativeLossMatch verifies the Phase B Step 7 Tier 2 BF16 production-shape
// gate (PROTOCOL.md §2.3 & §2.4):
//  1. GREEN: unmutated BF16Trainer matches the PyTorch BF16 per-doc SDPA oracle
//     fixture at production shape (B=16 via grad accum, T=32768, real multi-doc
//     windows, eps=1e-20) within Tier2Tolerance.
//  2. RED (Mutation 1): DisableDocBoundaryReset=true must fail the check.
//  3. RED (Mutation 2): NewtonSchulzSteps=4 must fail the check.
func TestBF16NativeLossMatch(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" {
		t.Skip("native qualification pending: SWE_PRETRAIN_NATIVE=1 required")
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	fixDir := os.Getenv(bf16FixtureDirEnv)
	if fixDir == "" {
		t.Skip("SWE_PRETRAIN_BF16_FIXTURE_DIR not set; skipping BF16 oracle fixture match")
	}

	fix, err := LoadFixture(fixDir)
	if err != nil {
		t.Fatalf("LoadFixture(%q): %v", fixDir, err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	devName, _ := dev.Name()
	maj, min, _ := dev.ComputeCapability()

	mb := 1
	if s := os.Getenv("SWE_PRETRAIN_MB"); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v > 0 {
			mb = v
		}
	}
	if fix.Manifest.BatchSize%mb != 0 {
		mb = 1
	}

	t.Logf("device=%q sm_%d%d fixture=%s steps=%d B=%d mb=%d T=%d eps=%.1e",
		devName, maj, min, fixDir, fix.Manifest.Steps, fix.Manifest.BatchSize, mb, fix.Manifest.SeqLen, fix.Manifest.Optimizer.Eps)

	runArm := func(mut Mutation, maxSteps int) ([]StepStats, *Weights) {
		opt := fix.Manifest.Optimizer
		if opt.CEChunk > 4096 || opt.CEChunk <= 0 {
			opt.CEChunk = 4096
		}
		tr, err := NewBF16Trainer(dev, fix.Manifest.Model, opt, fix.Init.Clone(), mut)
		if err != nil {
			t.Fatalf("NewBF16Trainer: %v", err)
		}
		defer tr.Close()

		steps := fix.Manifest.Steps
		if maxSteps > 0 && maxSteps < steps {
			steps = maxSteps
		}
		stats := make([]StepStats, steps)
		for s := 0; s < steps; s++ {
			want := fix.Trace[s]
			st, err := tr.StepAccum(fix.Batches[s], fix.Manifest.BatchSize, mb, fix.Manifest.SeqLen, want.LR, want.AdamLR)
			if err != nil {
				t.Fatalf("Step %d: %v", s+1, err)
			}
			stats[s] = st
		}
		var w *Weights
		if steps == fix.Manifest.Steps && fix.Final != nil {
			w, err = tr.SyncWeightsToHost()
			if err != nil {
				t.Fatalf("SyncWeightsToHost: %v", err)
			}
		}
		return stats, w
	}

	tol := Tier2Tolerance()

	// 1. GREEN run (unmutated).
	t.Run("GREEN_unmutated", func(t *testing.T) {
		got, gotW := runArm(Mutation{}, 0)
		for i := range got {
			w := fix.Trace[i]
			t.Logf("step %2d: go_loss=%.7f py_loss=%.7f |diff|=%.3e gnorm(m/h/a)=%.5f/%.5f/%.5f vs %.5f/%.5f/%.5f",
				i+1, got[i].Loss, w.Loss, math.Abs(float64(got[i].Loss-w.Loss)),
				got[i].GNormMuon, got[i].GNormHead, got[i].GNormAdam,
				w.GNormMuon, w.GNormHead, w.GNormAdam)
		}
		if fix.Final != nil && gotW != nil {
			m, h, a, _ := GroupRelL2Diff(gotW, fix.Final)
			t.Logf("GREEN final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)", m, h, a, tol.FinalWeightRel)
			for _, s := range TensorSpecs(fix.Manifest.Model) {
				if s.Group != GroupAdam {
					continue
				}
				ga, _ := gotW.Tensor(s.Name)
				gb, _ := fix.Final.Tensor(s.Name)
				var ds, rs float64
				for i := range ga {
					d := float64(ga[i]) - float64(gb[i])
					ds += d * d
					rs += float64(gb[i]) * float64(gb[i])
				}
				rel := math.Sqrt(ds) / math.Max(math.Sqrt(rs), 1e-12)
				if s.Name == "embed.weight" || rel > 1e-3 {
					t.Logf("  adam tensor %s: relL2=%.3e", s.Name, rel)
				}
			}
		}
		if err := CompareTrace(got, fix.Trace, tol); err != nil {
			t.Fatalf("GREEN trace check failed: %v", err)
		}
		if fix.Final != nil && gotW != nil {
			if err := CompareWeights(gotW, fix.Final, tol); err != nil {
				t.Fatalf("GREEN weight check failed: %v", err)
			}
		}
	})

	// 2. Mandatory RED Mutation 1: disable document boundary reset (Step 1 is sufficient).
	t.Run("RED_mutant_disable_doc_boundary_reset", func(t *testing.T) {
		got, _ := runArm(Mutation{DisableDocBoundaryReset: true}, 2)
		err := CompareTrace(got, fix.Trace[:len(got)], tol)
		if err == nil {
			t.Fatal("Mutation 1 (DisableDocBoundaryReset) unexpectedly passed CompareTrace")
		}
		t.Logf("RED_CONFIRMED_MUTATION_1: %v", err)
	})

	// 3. Mandatory RED Mutation 2: change Newton-Schulz iterations 5 -> 4.
	t.Run("RED_mutant_newton_schulz_4", func(t *testing.T) {
		got, _ := runArm(Mutation{NewtonSchulzSteps: 4}, 0)
		err := CompareTrace(got, fix.Trace, tol)
		if err == nil {
			t.Fatal("Mutation 2 (NewtonSchulzSteps=4) unexpectedly passed CompareTrace")
		}
		t.Logf("RED_CONFIRMED_MUTATION_2: %v", err)
	})
}

// TestBF16SlidingWindowMatchesFP32 verifies hybrid per-layer sliding-window +
// global attention in qwen3_fa2_bf16_hd64_fwd and qwen3_fa2_bf16_hd64_bwd_fused_v2
// (with STSM.16.MT88.4 + REDG.E.ADD.F32x2) and V=32768 + custom EOSTokenID against
// the exact FP32 CPU reference, plus a RED control against full causal attention.
func TestBF16SlidingWindowMatchesFP32(t *testing.T) {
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
		Vocab:        32768,
		Hidden:       512,
		Inter:        1024,
		Layers:       4,
		Heads:        4,
		KVHeads:      2,
		HeadDim:      64,
		RoPETheta:    500000.0,
		Eps:          1e-5,
		SeqLen:       256,
		LayerWindows: "64,0,96,0",
		EOSTokenID:   1,
	}
	opt := DefaultOptimizerConfig()
	opt.Eps = 1e-8
	opt.CEChunk = 128
	if s := os.Getenv("SWE_PRETRAIN_SM_LIMIT"); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v > 0 {
			opt.SMLimit = v
		}
	}

	wInit, err := InitWeights(cfg, 2026)
	if err != nil {
		t.Fatal(err)
	}
	cpuTr, err := NewCPUTrainer(cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	bf16Tr, err := NewBF16Trainer(dev, cfg, opt, wInit.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer bf16Tr.Close()

	B, T := 2, cfg.SeqLen
	ids := make([]int32, B*T)
	for i := range ids {
		ids[i] = int32((i*137 + 19) % cfg.Vocab)
		if ids[i] == cfg.EOSTokenID {
			ids[i] = 2
		}
	}
	// Multi-doc boundaries: docs shorter than W=64, between 64 and 96, and > 96.
	ids[45] = cfg.EOSTokenID
	ids[150] = cfg.EOSTokenID
	ids[T+110] = cfg.EOSTokenID

	var refOracle []OracleStep
	var gotStats []StepStats
	for step := 1; step <= 3; step++ {
		lr, adamLR := float32(0.01), float32(0.01)
		fs, err := cpuTr.Step(ids, B, T, lr, adamLR)
		if err != nil {
			t.Fatalf("cpu step %d: %v", step, err)
		}
		bs, err := bf16Tr.StepAccum(ids, B, 1, T, lr, adamLR)
		if err != nil {
			t.Fatalf("bf16 swa step %d: %v", step, err)
		}
		t.Logf("step %d (V=32768 hybrid W=[96,0,128,0]): fp32=%.7f bf16=%.7f |diff|=%.3e gnorm(m/h/a)=%.4f/%.4f/%.4f vs %.4f/%.4f/%.4f",
			step, fs.Loss, bs.Loss, math.Abs(float64(bs.Loss-fs.Loss)),
			bs.GNormMuon, bs.GNormHead, bs.GNormAdam,
			fs.GNormMuon, fs.GNormHead, fs.GNormAdam)
		refOracle = append(refOracle, OracleStep{
			Step: step, LR: lr, AdamLR: adamLR, Loss: fs.Loss,
			GNormMuon: fs.GNormMuon, GNormHead: fs.GNormHead, GNormAdam: fs.GNormAdam,
		})
		gotStats = append(gotStats, bs)
	}

	tol := Tier2Tolerance()
	if err := CompareTrace(gotStats, refOracle, tol); err != nil {
		t.Fatalf("BF16 hybrid SWA vs FP32 trace mismatch: %v", err)
	}
	bf16W, err := bf16Tr.SyncWeightsToHost()
	if err != nil {
		t.Fatal(err)
	}
	m, h, a, _ := GroupRelL2Diff(bf16W, cpuTr.Weights())
	t.Logf("final weight rel L2 diff: muon=%.3e head=%.3e adam=%.3e (tol=%.3e)", m, h, a, tol.FinalWeightRel)
	if err := CompareWeights(bf16W, cpuTr.Weights(), tol); err != nil {
		t.Fatalf("BF16 hybrid SWA vs FP32 weight mismatch: %v", err)
	}

	// RED control: full causal (LayerWindows=nil) must diverge from hybrid SWA.
	cfgFull := cfg
	cfgFull.LayerWindows = ""
	wFull := wInit.Clone()
	wFull.Config = cfgFull
	fullTr, err := NewBF16Trainer(dev, cfgFull, opt, wFull, Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	defer fullTr.Close()
	fullSt, err := fullTr.StepAccum(ids, B, 1, T, 0.01, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	redDiff := math.Abs(float64(fullSt.Loss - gotStats[0].Loss))
	t.Logf("RED control (full causal vs hybrid SWA step 1): full=%.7f swa=%.7f |diff|=%.3e", fullSt.Loss, gotStats[0].Loss, redDiff)
	if redDiff < 1e-4 {
		t.Fatalf("RED control failed: full causal matched SWA too closely (|diff|=%.3e)", redDiff)
	}
}

// TestBF16SlidingWindowBench benchmarks production-shape (B=16, mb=1, T=32768)
// step time and per-phase breakdown for full-causal vs hybrid W=4096 SWA and V=32768.
func TestBF16SlidingWindowBench(t *testing.T) {
	if os.Getenv(nativeGateEnv) != "1" || os.Getenv("BENCH_SWA") != "1" {
		t.Skip("set SWE_PRETRAIN_NATIVE=1 BENCH_SWA=1 to run SWA benchmark")
	}
	if err := checkNativeGate(os.Getenv); err != nil {
		t.Fatalf("%v: run under gpu-lock", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()

	smLimit := 0
	if s := os.Getenv("SWE_PRETRAIN_SM_LIMIT"); s != "" {
		if v, err := strconv.Atoi(s); err == nil && v > 0 {
			smLimit = v
		}
	}

	cases := []struct {
		name    string
		vocab   int
		windows string
	}{
		{"full_V128k", 128256, ""},
		{"swa4k_4of6_V128k", 128256, "4096,4096,0,4096,4096,0"},
		{"swa4k_4of6_V32k", 32768, "4096,4096,0,4096,4096,0"},
	}
	B, T := 16, 32768
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			cfg.Vocab = tc.vocab
			cfg.LayerWindows = tc.windows
			if tc.vocab < int(EOSID) {
				cfg.EOSTokenID = 1
			}
			opt := DefaultOptimizerConfig()
			opt.SMLimit = smLimit
			w, err := InitWeights(cfg, 42)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := NewBF16Trainer(dev, cfg, opt, w, Mutation{})
			if err != nil {
				t.Fatal(err)
			}
			defer tr.Close()
			tr.SetProfile(true)

			ids := make([]int32, B*T)
			for i := range ids {
				ids[i] = int32((i*131 + 17) % cfg.Vocab)
			}
			// 1 untimed warmup + 2 timed steps.
			if _, err := tr.StepAccum(ids, B, 1, T, 0.01, 0.004); err != nil {
				t.Fatal(err)
			}
			for s := 1; s <= 2; s++ {
				t0 := time.Now()
				st, err := tr.StepAccum(ids, B, 1, T, 0.01, 0.004)
				if err != nil {
					t.Fatal(err)
				}
				dt := time.Since(t0).Seconds() * 1000
				p := tr.LastProfile()
				t.Logf("sm=%d %s step=%d wall=%.1fms loss=%.4f attn_fwd=%.1fms attn_bwd=%.1fms proj=%.1fms ce=%.1fms elem=%.1fms opt=%.1fms",
					smLimit, tc.name, s, dt, st.Loss, p.AttnFwdMS, p.AttnBwdMS, p.ProjGEMMMS, p.LMHeadCEMS, p.ElemMS, p.OptMS)
			}
		})
	}
}
