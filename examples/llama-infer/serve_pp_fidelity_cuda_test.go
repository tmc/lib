//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/tmc/fuzztape/budget"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

func resolvePPFidelityModelDir(t *testing.T) string {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("UserHomeDir: %v", err)
	}
	modelDir := os.Getenv("LLAMA_PP_MODEL1")
	if modelDir == "" {
		modelDir = filepath.Join(home, "models", "Llama-3.2-1B-Instruct")
	}
	if _, err := os.Stat(filepath.Join(modelDir, "config.json")); err != nil {
		t.Fatalf("native gate enabled but model missing at %s: %v", modelDir, err)
	}
	return modelDir
}

func ppFidelitySnapshot(t *testing.T, slots int, prefixOn bool, promptRows int) *servesettings.Snapshot {
	t.Helper()
	m, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{
		"serve.weight_dtype":         "bf16",
		"serve.cublaslt_autotune":    false,
		"serve.megakernel":           false,
		"serve.eager":                false,
		"serve.max_active":           slots,
		"serve.slots":                slots,
		"serve.prefix_cache":         prefixOn,
		"serve.prompt_rows_per_step": promptRows,
	}})
	if err != nil {
		t.Fatalf("servesettings: %v", err)
	}
	return m.Snapshot()
}

// TestServePPWavePPFidelitySeqGen generates the deterministic 11 completion
// sequences (cal-0..cal-7 + eval-0..eval-2) using P=1 BF16 greedy serving and
// writes validated logprob.Records to CUDA_PP_WAVEPP_SEQ_OUT so CPU ref64
// rescoring (-logprob-rescore -logprob-rescore-workers) can run completely
// outside gpu-lock.
func TestServePPWavePPFidelitySeqGen(t *testing.T) {
	outPath := os.Getenv(ppWavePPSeqOutEnv)
	if os.Getenv(ppWavePPFidelityEnv) != "1" || outPath == "" {
		t.Skipf("native qualification pending: %s=1 and %s=<path> required", ppWavePPFidelityEnv, ppWavePPSeqOutEnv)
	}
	dev := requirePPNativeEnv(t, ppWavePPFidelityEnv)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	modelDir := resolvePPFidelityModelDir(t)
	modelID := filepath.Base(filepath.Clean(modelDir))
	digest, err := checkpointDigest(modelDir)
	if err != nil {
		t.Fatalf("checkpointDigest(%s): %v", modelDir, err)
	}

	const (
		slots     = 4
		maxSeqLen = 2048
	)
	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	_, calSpecs, evalSpecs := ppWavePPFidelityPrompts(int32(cfg.BOSTokenID), cfg.VocabSize)
	allSpecs := append(slices.Clone(calSpecs), evalSpecs...)
	prompts := make([][]int32, len(allSpecs))
	for i, s := range allSpecs {
		prompts[i] = s.Tokens
	}

	snap := ppFidelitySnapshot(t, slots, false, 512)
	unsplit, err := newServeStepWithSettings(dev, nil, w, cfg, slots, snap)
	if err != nil {
		t.Fatalf("newServeStep(P=1): %v", err)
	}
	defer unsplit.close()

	gen := runServeLoopGreedy(t, &ppTestUnsplitDevice{step: unsplit, snapshot: snap}, slots, maxSeqLen, prompts, ppFidelityDecodeTokens)

	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", filepath.Dir(outPath), err)
	}
	f, err := os.Create(outPath)
	if err != nil {
		t.Fatalf("Create(%s): %v", outPath, err)
	}
	defer f.Close()

	sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: "raw", Sampling: logprob.Sampling{Method: "argmax"}}
	for i, spec := range allSpecs {
		fullToks := append(slices.Clone(spec.Tokens), gen[i]...)
		res, err := teacherForceServeStepCompletion(ctx, unsplit, 0, fullToks, ppFidelityPromptLen, 512, nil, sc)
		if err != nil {
			t.Fatalf("teacherForce P=1 %s: %v", spec.ID, err)
		}
		rec := newPPFidelityRecord(
			"cuda-serve-p1-cold",
			modelID,
			digest,
			logprob.Sequence{ID: spec.ID, TokenIDs: fullToks, PromptLen: ppFidelityPromptLen},
			logprob.Config{BatchRows: 1, PrefixCache: false, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"},
			res.Positions,
		)
		if err := checkLogprobRecord(rec); err != nil {
			t.Fatalf("checkLogprobRecord(%s): %v", spec.ID, err)
		}
		if err := logprob.WriteRecord(f, rec); err != nil {
			t.Fatalf("WriteRecord(%s): %v", spec.ID, err)
		}
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close %s: %v", outPath, err)
	}
	t.Logf("wrote %d validated P=1 completion records (N=%d scored decode positions each, weights=%s) to %s",
		len(allSpecs), ppFidelityDecodeTokens, digest.Root[:16], outPath)
}

// TestServePPWavePPFidelityNative qualifies Stage 1 FP64 logits fidelity for
// servePPStep + WavePP on GB10 using the shared nvidia/x/nn/logprob gate and
// precomputed CPU ref64 records (CUDA_PP_WAVEPP_REF64_IN, produced outside
// gpu-lock via `llama-infer -logprob-rescore`).
func TestServePPWavePPFidelityNative(t *testing.T) {
	dev := requirePPNativeEnv(t, ppWavePPFidelityEnv)

	refPath := os.Getenv(ppWavePPRef64InEnv)
	if refPath == "" {
		t.Fatalf("native gate enabled but %s is unset: generate sequences with TestServePPWavePPFidelitySeqGen and run CPU `llama-infer -logprob-rescore` outside gpu-lock first", ppWavePPRef64InEnv)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	modelDir := resolvePPFidelityModelDir(t)
	modelID := filepath.Base(filepath.Clean(modelDir))
	digest, err := checkpointDigest(modelDir)
	if err != nil {
		t.Fatalf("checkpointDigest(%s): %v", modelDir, err)
	}

	refFile, err := os.Open(refPath)
	if err != nil {
		t.Fatalf("open %s: %v", refPath, err)
	}
	refList, err := logprob.ReadRecords(refFile)
	refFile.Close()
	if err != nil {
		t.Fatalf("ReadRecords(%s): %v", refPath, err)
	}
	refByID := make(map[string]*logprob.Record, len(refList))
	for _, r := range refList {
		if r.Model.Weights == nil || r.Model.Weights.Algo != digest.Algo || r.Model.Weights.Root != digest.Root {
			t.Fatalf("ref64 record %s weights digest %+v does not match model digest %+v", r.Sequence.ID, r.Model.Weights, digest)
		}
		refByID[r.Sequence.ID] = r
	}

	const (
		slots     = 4
		maxSeqLen = 2048
	)
	retained, cfgPtr, err := LoadRetainedModel(modelDir)
	if err != nil {
		t.Fatalf("LoadRetainedModel(%s): %v", modelDir, err)
	}
	cfg := *cfgPtr
	cfg.MaxSeqLen = maxSeqLen
	if cfg.NumHiddenLayers < 16 {
		t.Fatalf("expected >= 16 layers for unequal P=2 split, got %d", cfg.NumHiddenLayers)
	}

	warmPrompt, calSpecs, evalSpecs := ppWavePPFidelityPrompts(int32(cfg.BOSTokenID), cfg.VocabSize)
	for _, s := range append(slices.Clone(calSpecs), evalSpecs...) {
		ref := refByID[s.ID]
		if ref == nil {
			t.Fatalf("ref64 file %s missing sequence %s", refPath, s.ID)
		}
		if ref.Sequence.PromptLen != ppFidelityPromptLen || len(ref.Sequence.TokenIDs) != ppFidelityPromptLen+ppFidelityDecodeTokens {
			t.Fatalf("ref64 %s shape promptLen=%d total=%d, want %d %d",
				s.ID, ref.Sequence.PromptLen, len(ref.Sequence.TokenIDs), ppFidelityPromptLen, ppFidelityPromptLen+ppFidelityDecodeTokens)
		}
		if !slices.Equal(ref.Sequence.TokenIDs[:ppFidelityPromptLen], s.Tokens) {
			t.Fatalf("ref64 %s prompt tokens do not match deterministic prompt spec", s.ID)
		}
		if len(ref.Pos) != ppFidelityDecodeTokens {
			t.Fatalf("ref64 %s scored positions = %d, want %d", s.ID, len(ref.Pos), ppFidelityDecodeTokens)
		}
	}

	w, err := UploadRetainedModelToGPUAs(dev, new(cuda.Tracker), retained, &cfg, WeightBF16)
	if err != nil {
		t.Fatalf("UploadRetainedModelToGPUAs: %v", err)
	}
	defer w.Free()

	sc := logprob.Scorer{Vocab: cfg.VocabSize, Mode: "raw", Sampling: logprob.Sampling{Method: "argmax"}}

	p1Snap := ppFidelitySnapshot(t, slots, false, 512)
	p1Step, err := newServeStepWithSettings(dev, nil, w, cfg, slots, p1Snap)
	if err != nil {
		t.Fatalf("newServeStep(P=1): %v", err)
	}
	defer p1Step.close()

	newP2 := func(t *testing.T, prefixOn, multiBlock bool) (*servePPStep, *budget.Ledger) {
		t.Helper()
		snap := ppFidelitySnapshot(t, slots, prefixOn, 512)
		ranges := []serveLayerRange{{0, 6}, {6, cfg.NumHiddenLayers}}
		pp, err := newServePPStepWithStages([]*cuda.Device{dev, dev}, []*GPUModelWeights{w, w}, nil, cfg, slots, snap, ranges)
		if err != nil {
			t.Fatalf("newServePPStepWithStages: %v", err)
		}
		var ledger *budget.Ledger
		if prefixOn {
			ledger = new(budget.Ledger)
			if err := pp.enableWavePP(nil, servePPWavePPConfig{
				StageBlocks:     []int{96, 64},
				StageFloors:     []int{1, 1},
				BlockSize:       servePrefixBlockTokens,
				MultiBlockNodes: multiBlock,
				DebugInvariants: true,
				Ledger:          ledger,
			}); err != nil {
				_ = pp.close()
				t.Fatalf("enableWavePP: %v", err)
			}
		}
		return pp, ledger
	}

	assertDrain := func(t *testing.T, pp *servePPStep, ledger *budget.Ledger) {
		t.Helper()
		if err := pp.wavepp.drainAndVerify(); err != nil {
			t.Fatalf("drainAndVerify: %v", err)
		}
		for _, res := range []string{"tree-pin", "stage-lease", "escrow-free", "escrow-victim", "cache-pin", "seq-alloc"} {
			if got := ledger.Outstanding(res); got != 0 {
				t.Fatalf("after drain ledger %q outstanding=%d, want 0", res, got)
			}
		}
	}

	makeRec := func(path string, ref *logprob.Record, lcfg logprob.Config, pos []logprob.Position) *logprob.Record {
		return newPPFidelityRecord(path, modelID, digest, ref.Sequence, lcfg, pos)
	}

	alignChecked := func(t *testing.T, label string, a, b *logprob.Record) *logprob.Aligned {
		t.Helper()
		al, err := logprob.Align(a, b)
		if err != nil {
			t.Fatalf("Align(%s): %v", label, err)
		}
		if al.Unverified != 0 {
			t.Fatalf("Align(%s): Unverified=%d, want 0 (weights digest missing)", label, al.Unverified)
		}
		if len(al.Missing) != 0 {
			t.Fatalf("Align(%s): missing positions %v", label, al.Missing)
		}
		return al
	}

	// -------------------------------------------------------------------------
	// 1. Calibrate gateRef (ref64 vs P=1 BF16 cold 144) and gateSelf (P=1 144
	//    vs P=1 96+48) strictly on cal-0..cal-7 (N=32, R=7 nulls, FFB=0.125).
	// -------------------------------------------------------------------------
	var gateRef, gateSelf logprob.Gate
	t.Run("Calibrate_P1_vs_Ref64", func(t *testing.T) {
		calRefAligns := make([]*logprob.Aligned, len(calSpecs))
		calSelfAligns := make([]*logprob.Aligned, len(calSpecs))
		for k, spec := range calSpecs {
			ref := refByID[spec.ID]
			r144, err := teacherForceServeStepCompletion(ctx, p1Step, 0, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, sc)
			if err != nil {
				t.Fatalf("P=1(144) %s: %v", spec.ID, err)
			}
			rec144 := makeRec("cuda-serve-p1-cold-144", ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, r144.Positions)
			if k == 0 {
				rRepeat, err := teacherForceServeStepCompletion(ctx, p1Step, 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, sc)
				if err != nil {
					t.Fatalf("P=1(144) repeat %s: %v", spec.ID, err)
				}
				recRep := makeRec("cuda-serve-p1-cold-144-repeat", ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, rRepeat.Positions)
				z := logprob.ZeroDiff(alignChecked(t, "p1-repeat", rec144, recRep))
				t.Logf("P=1(144) repeat ZeroDiff on %s: exact=%d/%d unequal=%d pass=%v", spec.ID, z.Exact, z.N, z.Unequal, z.Pass)
				if !z.Pass {
					t.Fatalf("P=1(144) repeat is not bit-exact: %+v", z)
				}
			}

			r96, err := teacherForceServeStepCompletion(ctx, p1Step, 2, ref.Sequence.TokenIDs, ppFidelityPromptLen, 96, nil, sc)
			if err != nil {
				t.Fatalf("P=1(96+48) %s: %v", spec.ID, err)
			}
			rec96 := makeRec("cuda-serve-p1-split-96-48", ref, logprob.Config{BatchRows: 1, PrefillChunk: 96, KVDType: "bf16", WeightDType: "bf16"}, r96.Positions)

			calRefAligns[k] = alignChecked(t, "cal-ref-"+spec.ID, ref, rec144)
			calSelfAligns[k] = alignChecked(t, "cal-self-"+spec.ID, rec144, rec96)
		}

		var err error
		gateRef, err = logprob.Calibrate(calRefAligns[0], calRefAligns[1:]...)
		if err != nil {
			t.Fatalf("Calibrate(gateRef): %v", err)
		}
		gateSelf, err = logprob.Calibrate(calSelfAligns[0], calSelfAligns[1:]...)
		if err != nil {
			t.Fatalf("Calibrate(gateSelf): %v", err)
		}
		fd := logprob.FirstDiv(calRefAligns[0], 0)
		t.Logf("gateRef (ref64 vs P=1 BF16 cold): N=%d threshold=%.6g nats allowed_over=%d false_fail_bound=%.4f AA(mean=%.4g p99=%.4g max=%.4g at pos=%d) firstDiv=%s@%d",
			gateRef.N, gateRef.Threshold, gateRef.AllowedOver, gateRef.FalseFailBound, gateRef.AA.Mean, gateRef.AA.P99, gateRef.AA.Max, gateRef.AA.MaxPos, fd.Pattern, fd.Pos)
		for i, ns := range gateRef.Nulls {
			t.Logf("  gateRef null[%d] (%s): mean=%.4g p99=%.4g max=%.4g over=%d", i, calSpecs[i+1].ID, ns.Mean, ns.P99, ns.Max, ns.Over)
		}
		t.Logf("gateSelf (P=1 144 vs P=1 96+48): N=%d threshold=%.6g nats allowed_over=%d AA(mean=%.4g p99=%.4g max=%.4g)",
			gateSelf.N, gateSelf.Threshold, gateSelf.AllowedOver, gateSelf.AA.Mean, gateSelf.AA.P99, gateSelf.AA.Max)
	})

	// Precompute P=1(144) and P=1(96+48) held-out records and logits for Split3
	// and exact-control comparisons across eval-0..eval-2.
	p1Eval144 := make([]*logprob.Record, len(evalSpecs))
	p1Eval144Res := make([]*servePPFidelityResult, len(evalSpecs))
	p1Eval96 := make([]*logprob.Record, len(evalSpecs))
	p1CleanFails := 0

	logCheck := func(t *testing.T, arm, id string, ref, p1Base, got *logprob.Record) (logprob.Result, *logprob.Split3Result) {
		t.Helper()
		al := alignChecked(t, arm+"-"+id, ref, got)
		z := logprob.ZeroDiff(al)
		r, err := gateRef.Check(al)
		if err != nil {
			t.Fatalf("gateRef.Check(%s %s): %v", arm, id, err)
		}
		counts := logprob.CountsOf(z, r)
		fd := logprob.FirstDiv(al, gateRef.Threshold)
		var s3 *logprob.Split3Result
		if p1Base != nil {
			s3, err = logprob.Split3(ref, p1Base, got, gateRef.Threshold, gateSelf.Threshold)
			if err != nil {
				t.Fatalf("Split3(%s %s): %v", arm, id, err)
			}
			t.Logf("%-34s %s: pass=%-5v counts(exact=%d tol=%d fail=%d) mean=%.4g p99=%.4g max=%.4g@%d over=%d/%d firstDiv=%s@%d | split3(ref_pre_max=%.4g pre_dec_max=%.4g k3_ref_dec=%.4g classes=%v)",
				arm, id, r.Pass, counts.Exact, counts.PassTolerance, counts.Fail,
				r.Summary.Mean, r.Summary.P99, r.Summary.Max, r.Summary.MaxPos, r.Summary.Over, gateRef.AllowedOver,
				fd.Pattern, fd.Pos,
				s3.RefPrefill.Max, s3.PrefillDecode.Max, s3.K3RefDecode.Mean, s3.Classes)
		} else {
			t.Logf("%-34s %s: pass=%-5v counts(exact=%d tol=%d fail=%d) mean=%.4g p99=%.4g max=%.4g@%d over=%d/%d firstDiv=%s@%d",
				arm, id, r.Pass, counts.Exact, counts.PassTolerance, counts.Fail,
				r.Summary.Mean, r.Summary.P99, r.Summary.Max, r.Summary.MaxPos, r.Summary.Over, gateRef.AllowedOver,
				fd.Pattern, fd.Pos)
		}
		return r, s3
	}

	// -------------------------------------------------------------------------
	// 2. Held-out P=1 baselines (eval-0..eval-2).
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P1_Baselines", func(t *testing.T) {
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			r144, err := teacherForceServeStepCompletion(ctx, p1Step, 0, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, sc)
			if err != nil {
				t.Fatalf("P=1(144) %s: %v", spec.ID, err)
			}
			p1Eval144Res[k] = r144
			p1Eval144[k] = makeRec("cuda-serve-p1-cold-144", ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, r144.Positions)
			res144, _ := logCheck(t, "P=1 cold(144)", spec.ID, ref, nil, p1Eval144[k])
			if !res144.Pass {
				p1CleanFails++
			}

			r96, err := teacherForceServeStepCompletion(ctx, p1Step, 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 96, nil, sc)
			if err != nil {
				t.Fatalf("P=1(96+48) %s: %v", spec.ID, err)
			}
			p1Eval96[k] = makeRec("cuda-serve-p1-split-96-48", ref, logprob.Config{BatchRows: 1, PrefillChunk: 96, KVDType: "bf16", WeightDType: "bf16"}, r96.Positions)
			_, _ = logCheck(t, "P=1 split(96+48)", spec.ID, ref, p1Eval144[k], p1Eval96[k])
		}
		t.Logf("Held-out P=1 cold(144) clean fails: %d/%d (gate FalseFailBound=%.4f)", p1CleanFails, len(evalSpecs), gateRef.FalseFailBound)
		if p1CleanFails > 1 {
			t.Fatalf("P=1 cold(144) failed %d/%d held-out prompts", p1CleanFails, len(evalSpecs))
		}
	})

	maxCleanFails := max(1, p1CleanFails)

	// -------------------------------------------------------------------------
	// 3. Held-out P=2 cold (no WavePP): must match P=1(144) bit-for-bit.
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_Cold_144", func(t *testing.T) {
		pp, _ := newP2(t, false, false)
		defer pp.close()
		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			res, err := teacherForceServePPCompletion(ctx, pp, int64(100+k), 0, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, false, sc)
			if err != nil {
				t.Fatalf("P=2 cold %s: %v", spec.ID, err)
			}
			rec := makeRec("cuda-serve-p2-cold-144", ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			zP1 := logprob.ZeroDiff(alignChecked(t, "p2-cold-vs-p1-"+spec.ID, p1Eval144[k], rec))
			t.Logf("P=2 cold(144) vs P=1(144) %s ZeroDiff: exact=%d/%d unequal=%d pass=%v", spec.ID, zP1.Exact, zP1.N, zP1.Unequal, zP1.Pass)
			if !zP1.Pass {
				t.Errorf("P=2 cold(144) diverged from P=1(144) on %s: %+v", spec.ID, zP1)
			}
			r, _ := logCheck(t, "P=2 cold(144)", spec.ID, ref, p1Eval144[k], rec)
			if !r.Pass {
				fails++
			}
		}
		if fails > maxCleanFails {
			t.Fatalf("P=2 cold(144) failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 4. Held-out P=2 WavePP sequential prefix reuse (128 restored + 16 suffix).
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_WavePP_SequentialReuse", func(t *testing.T) {
		pp, ledger := newP2(t, true, false)
		defer pp.close()
		if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
			t.Fatalf("warm: %v", err)
		}
		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			res, err := teacherForceServePPCompletion(ctx, pp, int64(200+k), 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, true, sc)
			if err != nil {
				t.Fatalf("P=2 WavePP seq %s: %v", spec.ID, err)
			}
			if res.CachedTokens != ppFidelityPrefixLen {
				t.Fatalf("%s cachedTokens=%d, want %d", spec.ID, res.CachedTokens, ppFidelityPrefixLen)
			}
			rec := makeRec("cuda-serve-p2-wavepp-seq", ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			r, _ := logCheck(t, "P=2 WavePP seq(128+16)", spec.ID, ref, p1Eval144[k], rec)
			if !r.Pass {
				fails++
			}
		}
		assertDrain(t, pp, ledger)
		if fails > maxCleanFails {
			t.Fatalf("P=2 WavePP seq failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 5. Held-out P=2 WavePP matched 96+48 eviction reconcile: must match
	//    P=1(96+48) bit-for-bit on every position.
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_WavePP_Matched_96_48_Reconcile", func(t *testing.T) {
		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			pp, ledger := newP2(t, true, false)
			if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 96); err != nil {
				_ = pp.close()
				t.Fatalf("warm(96): %v", err)
			}
			if ev, err := pp.wavepp.coord.EvictStage(1, 3); err != nil || ev != 3 {
				_ = pp.close()
				t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
			}
			res, err := teacherForceServePPCompletion(ctx, pp, int64(300+k), 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 96, nil, true, sc)
			if err != nil {
				_ = pp.close()
				t.Fatalf("matched_96_48 %s: %v", spec.ID, err)
			}
			if res.CachedTokens != 96 || pp.wavepp.coord.Stats().ReconcileTrims == 0 {
				_ = pp.close()
				t.Fatalf("%s matched_96_48 cached=%d trims=%d, want 96 and >0", spec.ID, res.CachedTokens, pp.wavepp.coord.Stats().ReconcileTrims)
			}
			rec := makeRec("cuda-serve-p2-wavepp-matched-96-48", ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 96, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			z96 := logprob.ZeroDiff(alignChecked(t, "p2-matched96-vs-p1-96-"+spec.ID, p1Eval96[k], rec))
			t.Logf("P=2 WavePP matched(96+48) vs P=1(96+48) %s ZeroDiff: exact=%d/%d unequal=%d pass=%v", spec.ID, z96.Exact, z96.N, z96.Unequal, z96.Pass)
			if !z96.Pass {
				t.Errorf("P=2 matched(96+48) diverged from P=1(96+48) on %s: %+v", spec.ID, z96)
			}
			r, _ := logCheck(t, "P=2 WavePP matched(96+48)", spec.ID, ref, p1Eval96[k], rec)
			if !r.Pass {
				fails++
			}
			assertDrain(t, pp, ledger)
			_ = pp.close()
		}
		if fails > maxCleanFails {
			t.Fatalf("P=2 WavePP matched(96+48) failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 6. Held-out P=2 WavePP cross-plan 144->96+48 eviction reconcile: closes
	//    Phase B's eval-0 (prompts[1]) firstDivPos=1 finding against ref64!
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_WavePP_CrossPlan_144_to_96_48_Reconcile", func(t *testing.T) {
		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			pp, ledger := newP2(t, true, false)
			if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
				_ = pp.close()
				t.Fatalf("warm(144): %v", err)
			}
			if ev, err := pp.wavepp.coord.EvictStage(1, 3); err != nil || ev != 3 {
				_ = pp.close()
				t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
			}
			res, err := teacherForceServePPCompletion(ctx, pp, int64(400+k), 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, true, sc)
			if err != nil {
				_ = pp.close()
				t.Fatalf("cross_plan %s: %v", spec.ID, err)
			}
			if res.CachedTokens != 96 || pp.wavepp.coord.Stats().ReconcileTrims == 0 {
				_ = pp.close()
				t.Fatalf("%s cross_plan cached=%d trims=%d, want 96 and >0", spec.ID, res.CachedTokens, pp.wavepp.coord.Stats().ReconcileTrims)
			}
			rec := makeRec("cuda-serve-p2-wavepp-crossplan-144-96-48", ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			r, s3 := logCheck(t, "P=2 WavePP cross-plan(144->96+48)", spec.ID, ref, p1Eval144[k], rec)
			if !r.Pass {
				fails++
			}
			if k == 0 {
				// Phase B prompts[1] diagnostic at decode pos 1 (sequence pos 145, logits row 144).
				const flipPos = ppFidelityPromptLen + 1 // 145
				p1T1, p1V1, p1T2, p1V2, p1Margin := topTwoLogitMargin(p1Eval144Res[0].Logits[flipPos-1], cfg.VocabSize)
				p2T1, p2V1, p2T2, p2V2, p2Margin := topTwoLogitMargin(res.Logits[flipPos-1], cfg.VocabSize)
				row := s3.Rows[1] // pos 145 is index 1 of [144..175]
				t.Logf("Phase B eval-0 pos=%d (firstDivPos=1) diagnostic: tok=%d ref_lp=%.6f p1_lp=%.6f p2_lp=%.6f | ref->p1=%.6g p1->p2=%.6g | P=1 top1=%d(%.4f) top2=%d(%.4f) margin=%.4f | P=2 top1=%d(%.4f) top2=%d(%.4f) margin=%.4f",
					flipPos, row.Token, row.Ref.Float(), row.Prefill.Float(), row.Decode.Float(),
					row.RefPrefill, row.PrefillDecode,
					p1T1, p1V1, p1T2, p1V2, p1Margin,
					p2T1, p2V1, p2T2, p2V2, p2Margin)
			}
			assertDrain(t, pp, ledger)
			_ = pp.close()
		}
		if fails > maxCleanFails {
			t.Fatalf("P=2 WavePP cross-plan failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 7. Held-out P=2 WavePP MultiBlockNodes=true sequential reuse.
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_WavePP_MultiBlockNodes", func(t *testing.T) {
		pp, ledger := newP2(t, true, true)
		defer pp.close()
		if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
			t.Fatalf("warm(multiblock): %v", err)
		}
		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			res, err := teacherForceServePPCompletion(ctx, pp, int64(500+k), 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, true, sc)
			if err != nil {
				t.Fatalf("P=2 WavePP multiblock %s: %v", spec.ID, err)
			}
			if res.CachedTokens != ppFidelityPrefixLen {
				t.Fatalf("%s multiblock cachedTokens=%d, want %d", spec.ID, res.CachedTokens, ppFidelityPrefixLen)
			}
			rec := makeRec("cuda-serve-p2-wavepp-multiblock", ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			r, _ := logCheck(t, "P=2 WavePP MultiBlock(128+16)", spec.ID, ref, p1Eval144[k], rec)
			if !r.Pass {
				fails++
			}
		}
		assertDrain(t, pp, ledger)
		if fails > maxCleanFails {
			t.Fatalf("P=2 WavePP MultiBlock failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 8. Held-out P=2 WavePP batched + chunked(32) sharing steps with a live
	//    decoding sequence on another slot.
	// -------------------------------------------------------------------------
	t.Run("HeldOut_P2_WavePP_BatchedChunked32", func(t *testing.T) {
		pp, ledger := newP2(t, true, false)
		defer pp.close()
		if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
			t.Fatalf("warm(batched): %v", err)
		}
		// Seed slot 2 with a 4-token anchor so every chunk/decode step shares a
		// batch with another live decoding slot.
		anchor := []int32{int32(cfg.BOSTokenID), 701, 702, 703}
		anchorRows := make([]serveRow, len(anchor))
		for i, tok := range anchor {
			anchorRows[i] = serveRow{token: tok, slot: 2, pos: i, prompt: true}
		}
		if _, err := pp.run(ctx, anchorRows, []int{len(anchorRows) - 1}, nil, nil); err != nil {
			t.Fatalf("seed anchor: %v", err)
		}
		batch := []serveRow{{token: 704, slot: 2, pos: len(anchor)}}

		fails := 0
		for k, spec := range evalSpecs {
			ref := refByID[spec.ID]
			res, err := teacherForceServePPCompletion(ctx, pp, int64(600+k), 1, ref.Sequence.TokenIDs, ppFidelityPromptLen, 32, batch, true, sc)
			if err != nil {
				t.Fatalf("P=2 WavePP batched %s: %v", spec.ID, err)
			}
			if res.CachedTokens != ppFidelityPrefixLen {
				t.Fatalf("%s batched cachedTokens=%d, want %d", spec.ID, res.CachedTokens, ppFidelityPrefixLen)
			}
			rec := makeRec("cuda-serve-p2-wavepp-batched32", ref, logprob.Config{BatchRows: 2, PrefixCache: true, PrefillChunk: 32, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			r, _ := logCheck(t, "P=2 WavePP batched(chunk=32)", spec.ID, ref, p1Eval144[k], rec)
			if !r.Pass {
				fails++
			}
		}
		assertDrain(t, pp, ledger)
		if fails > maxCleanFails {
			t.Fatalf("P=2 WavePP batched failed %d/%d held-out prompts (max allowed %d)", fails, len(evalSpecs), maxCleanFails)
		}
	})

	// -------------------------------------------------------------------------
	// 9. Planted false-win mutants & detection-power measurement strictly on
	//    held-out eval-0 (disjoint from calibration inputs cal-0..cal-7).
	// -------------------------------------------------------------------------
	eval0Ref := refByID[evalSpecs[0].ID]

	t.Run("Mutant_FM1_Stage1PoolCorrupt", func(t *testing.T) {
		pp, ledger := newP2(t, true, false)
		defer pp.close()
		if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
			t.Fatalf("warm: %v", err)
		}
		poolBlk, ok := pp.wavepp.firstCachedPoolBlock(1, eval0Ref.Sequence.TokenIDs[:ppFidelityPromptLen])
		if !ok {
			t.Fatal("expected cached block on stage 1")
		}
		if err := pp.waveppPools[1].corruptPoolBlock(pp.stages[1], poolBlk); err != nil {
			t.Fatalf("corruptPoolBlock: %v", err)
		}
		res, err := teacherForceServePPCompletion(ctx, pp, 701, 1, eval0Ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, true, sc)
		if err != nil {
			t.Fatalf("FM1 run: %v", err)
		}
		rec := makeRec("cuda-serve-p2-wavepp-fm1", eval0Ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
		al := alignChecked(t, "fm1", eval0Ref, rec)
		pow, err := gateRef.Power("FM1_stage1_pool_corrupt", al)
		if err != nil {
			t.Fatalf("gateRef.Power(FM1): %v", err)
		}
		t.Logf("FM1_stage1_pool_corrupt (poolBlk=%d): detected=%v mean=%.4g p99=%.4g max=%.4g over=%d/%d",
			poolBlk, pow.Detected, pow.Result.Summary.Mean, pow.Result.Summary.P99, pow.Result.Summary.Max, pow.Result.Summary.Over, gateRef.AllowedOver)
		if !pow.Detected {
			t.Fatalf("FM1 SURVIVED: stage-1 pool corruption passed gateRef! %+v", pow)
		}
		assertDrain(t, pp, ledger)
	})

	t.Run("Mutant_FM2_ReconcileBlockOffset", func(t *testing.T) {
		pp, ledger := newP2(t, true, false)
		defer pp.close()
		if err := warmServePPWavePPPrompt(ctx, pp, 1, 0, warmPrompt, 512); err != nil {
			t.Fatalf("warm: %v", err)
		}
		if ev, err := pp.wavepp.coord.EvictStage(1, 3); err != nil || ev != 3 {
			t.Fatalf("EvictStage(1, 3) = (%d, %v), want (3, nil)", ev, err)
		}
		pp.wavepp.restoreOffsetMutant = 1
		res, err := teacherForceServePPCompletion(ctx, pp, 702, 1, eval0Ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, true, sc)
		if err != nil {
			t.Fatalf("FM2 run: %v", err)
		}
		rec := makeRec("cuda-serve-p2-wavepp-fm2", eval0Ref, logprob.Config{BatchRows: 1, PrefixCache: true, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
		al := alignChecked(t, "fm2", eval0Ref, rec)
		pow, err := gateRef.Power("FM2_reconcile_block_offset", al)
		if err != nil {
			t.Fatalf("gateRef.Power(FM2): %v", err)
		}
		t.Logf("FM2_reconcile_block_offset (stage1 +1 pool shift): detected=%v mean=%.4g p99=%.4g max=%.4g over=%d/%d",
			pow.Detected, pow.Result.Summary.Mean, pow.Result.Summary.P99, pow.Result.Summary.Max, pow.Result.Summary.Over, gateRef.AllowedOver)
		if !pow.Detected {
			t.Fatalf("FM2 SURVIVED: stage-1 +1 restore block offset passed gateRef! %+v", pow)
		}
		assertDrain(t, pp, ledger)
	})

	t.Run("Mutant_FM3a_HandoffBF16Trunc", func(t *testing.T) {
		pp, _ := newP2(t, false, false)
		defer pp.close()
		pp.setHandoffBF16Trunc(true)
		res, err := teacherForceServePPCompletion(ctx, pp, 703, 0, eval0Ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, false, sc)
		if err != nil {
			t.Fatalf("FM3a run: %v", err)
		}
		rec := makeRec("cuda-serve-p2-fm3a-bf16trunc", eval0Ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
		alRef := alignChecked(t, "fm3a-ref", eval0Ref, rec)
		alP1 := alignChecked(t, "fm3a-p1", p1Eval144[0], rec)
		zP1 := logprob.ZeroDiff(alP1)
		pow, err := gateRef.Power("FM3a_handoff_bf16_trunc", alRef)
		if err != nil {
			t.Fatalf("gateRef.Power(FM3a): %v", err)
		}
		// Report honestly: bf16 truncation of one inter-stage residual hand-off
		// may sit above or below gateRef's N=32 BF16 floor; we measure both vs
		// ref64 and vs P=1(144) (where zero-diff must show non-zero perturbation).
		vP1, pP1 := alP1.AbsDeltas()
		sP1 := logprob.Summarize(vP1, pP1, 0)
		t.Logf("FM3a_handoff_bf16_trunc: vs_ref64(detected=%v mean=%.4g p99=%.4g max=%.4g over=%d/%d) vs_P1(unequal=%d/%d mean=%.4g max=%.4g)",
			pow.Detected, pow.Result.Summary.Mean, pow.Result.Summary.P99, pow.Result.Summary.Max, pow.Result.Summary.Over, gateRef.AllowedOver,
			zP1.Unequal, zP1.N, sP1.Mean, sP1.Max)
		if zP1.Unequal == 0 {
			t.Fatal("FM3a hook did not perturb P=2 hand-off logits relative to P=1(144)")
		}
	})

	t.Run("Mutant_FM3b_HandoffScale_Measure", func(t *testing.T) {
		pp, _ := newP2(t, false, false)
		defer pp.close()
		sizes := []float64{0.01, 0.05, 0.25, 1.0}
		planted := make([]*logprob.Aligned, len(sizes))
		for i, e := range sizes {
			pp.setHandoffScale(e)
			res, err := teacherForceServePPCompletion(ctx, pp, int64(710+i), 0, eval0Ref.Sequence.TokenIDs, ppFidelityPromptLen, 512, nil, false, sc)
			if err != nil {
				t.Fatalf("FM3b e=%g: %v", e, err)
			}
			rec := makeRec(fmt.Sprintf("cuda-serve-p2-fm3b-scale-%g", e), eval0Ref, logprob.Config{BatchRows: 1, PrefillChunk: 512, KVDType: "bf16", WeightDType: "bf16"}, res.Positions)
			planted[i] = alignChecked(t, fmt.Sprintf("fm3b-%g", e), eval0Ref, rec)
			pow, err := gateRef.Power(fmt.Sprintf("handoff_scale e=%g", e), planted[i])
			if err != nil {
				t.Fatalf("Power e=%g: %v", e, err)
			}
			t.Logf("FM3b handoff_scale e=%-4g: detected=%-5v mean=%.4g p99=%.4g max=%.4g over=%d/%d",
				e, pow.Detected, pow.Result.Summary.Mean, pow.Result.Summary.P99, pow.Result.Summary.Max, pow.Result.Summary.Over, gateRef.AllowedOver)
		}
		det, err := gateRef.Measure("handoff_scale", sizes, planted)
		if err != nil {
			t.Fatalf("gateRef.Measure(handoff_scale): %v", err)
		}
		gateRef.Detection = det
		t.Logf("gateRef.Reading(): %s (detected=%v missed=%v calInputs=%d detInputs=%d)",
			gateRef.Reading(), det.Detected, det.Missed, len(det.CalibrationInputs), len(det.DetectionInputs))
		if det.Floor == nil {
			t.Fatalf("FM3b SURVIVED at all tested sizes %v! reading=%s", sizes, gateRef.Reading())
		}
	})

	t.Run("Mutant_DroppedPosition", func(t *testing.T) {
		dropped := *p1Eval144[0]
		dropped.Pos = slices.Clone(p1Eval144[0].Pos[1:])
		al, err := logprob.Align(eval0Ref, &dropped)
		if err != nil {
			t.Fatalf("Align dropped: %v", err)
		}
		pow, err := gateRef.Power("dropped_position", al)
		if err != nil {
			t.Fatalf("Power dropped: %v", err)
		}
		t.Logf("Mutant_DroppedPosition: detected=%v missing=%v", pow.Detected, pow.Result.Missing)
		if !pow.Detected {
			t.Fatal("Mutant_DroppedPosition SURVIVED")
		}
	})
}
