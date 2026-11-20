//go:build !tpu

package main

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/fuzztape/budget"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

func TestServePPWavePPFidelityGateClosed(t *testing.T) {
	if os.Getenv(ppWavePPFidelityEnv) == "1" {
		t.Skip("closed-gate control skipped while native gate is open")
	}
	if os.Getenv(ppWavePPFidelityEnv) != "" {
		t.Fatalf("%s=%q, want unset or 1", ppWavePPFidelityEnv, os.Getenv(ppWavePPFidelityEnv))
	}
}

func TestServePPFidelityHostHelpers(t *testing.T) {
	// bf16TruncFloat32Slice: round-to-nearest-even, NaN preserved, non-exact float32 perturbed.
	in := []float32{1.0, 1.0001234, -3.1415927, float32(math.NaN()), 0}
	got := slices.Clone(in)
	bf16TruncFloat32Slice(got)
	if got[0] != 1.0 || got[4] != 0 {
		t.Fatalf("exact bf16 values changed: %v", got)
	}
	if !math.IsNaN(float64(got[3])) {
		t.Fatalf("NaN was not preserved: %v", got[3])
	}
	if got[1] == in[1] || got[2] == in[2] {
		t.Fatalf("non-bf16 float32 values were not rounded: in=%v got=%v", in, got)
	}
	if math.Float32bits(got[2])&0xffff != 0 {
		t.Fatalf("rounded bf16 value retains low 16 mantissa bits: 0x%08x", math.Float32bits(got[2]))
	}

	// scaleFloat32Slice.
	sc := []float32{2.0, -4.0, 0.5}
	scaleFloat32Slice(sc, 1.25)
	if !slices.Equal(sc, []float32{2.5, -5.0, 0.625}) {
		t.Fatalf("scaleFloat32Slice = %v, want [2.5 -5 0.625]", sc)
	}

	// shiftPoolBlock.
	if got := shiftPoolBlock(63, 1, 64); got != 0 {
		t.Fatalf("shiftPoolBlock(63, 1, 64) = %d, want 0", got)
	}
	if got := shiftPoolBlock(0, -1, 64); got != 63 {
		t.Fatalf("shiftPoolBlock(0, -1, 64) = %d, want 63", got)
	}

	// topTwoLogitMargin.
	t1, v1, t2, v2, m := topTwoLogitMargin([]float32{-1.0, 3.5, 3.25, 0.0, 99.0}, 4)
	if t1 != 1 || v1 != 3.5 || t2 != 2 || v2 != 3.25 || math.Abs(m-0.25) > 1e-6 {
		t.Fatalf("topTwoLogitMargin = (%d, %v, %d, %v, %v), want (1, 3.5, 2, 3.25, 0.25)", t1, v1, t2, v2, m)
	}

	// ppWavePPFidelityPrompts: exact Phase B eval-0 shape and disjoint cal/eval InputDigests.
	warm, cal, eval := ppWavePPFidelityPrompts(128000, 128256)
	if len(warm) != ppFidelityPromptLen {
		t.Fatalf("len(warm) = %d, want %d", len(warm), ppFidelityPromptLen)
	}
	if len(cal) != ppFidelityCalCount || len(eval) != ppFidelityEvalCount {
		t.Fatalf("cal=%d eval=%d, want %d %d", len(cal), len(eval), ppFidelityCalCount, ppFidelityEvalCount)
	}
	// eval-0 must share the exact 128-token prefix with warm and carry Phase B prompt[1]'s suffix.
	if !slices.Equal(warm[:ppFidelityPrefixLen], eval[0].Tokens[:ppFidelityPrefixLen]) {
		t.Fatal("eval-0 does not share the 128-token prefix with warm")
	}
	for j := range ppFidelitySuffixLen {
		wantTok := int32(1000 + 1*31 + j*7)
		if eval[0].Tokens[ppFidelityPrefixLen+j] != wantTok {
			t.Fatalf("eval-0 suffix[%d] = %d, want %d (Phase B prompt[1])", j, eval[0].Tokens[ppFidelityPrefixLen+j], wantTok)
		}
	}
	seen := make(map[string]string)
	for _, spec := range cal {
		if len(spec.Tokens) != ppFidelityPromptLen {
			t.Fatalf("%s len = %d, want %d", spec.ID, len(spec.Tokens), ppFidelityPromptLen)
		}
		d := logprob.InputDigest(logprob.Sequence{ID: spec.ID, TokenIDs: spec.Tokens, PromptLen: len(spec.Tokens)})
		if prev, dup := seen[d]; dup {
			t.Fatalf("duplicate cal InputDigest between %s and %s", prev, spec.ID)
		}
		seen[d] = spec.ID
	}
	for _, spec := range eval {
		if len(spec.Tokens) != ppFidelityPromptLen {
			t.Fatalf("%s len = %d, want %d", spec.ID, len(spec.Tokens), ppFidelityPromptLen)
		}
		d := logprob.InputDigest(logprob.Sequence{ID: spec.ID, TokenIDs: spec.Tokens, PromptLen: len(spec.Tokens)})
		if prev, dup := seen[d]; dup {
			t.Fatalf("InputDigest collision between %s and %s (cal/eval must be disjoint)", prev, spec.ID)
		}
		seen[d] = spec.ID
	}
}

func TestServePPWavePPRestoreOffsetMutant(t *testing.T) {
	ledger := new(budget.Ledger)
	w, err := newServePPWavePP([]serveLayerRange{{0, 6}, {6, 16}}, servePPWavePPConfig{
		StageBlocks:     []int{48, 32},
		StageFloors:     []int{1, 1},
		BlockSize:       servePrefixBlockTokens,
		DebugInvariants: true,
		Ledger:          ledger,
	})
	if err != nil {
		t.Fatalf("newServePPWavePP: %v", err)
	}
	warm, _, eval := ppWavePPFidelityPrompts(1, 128256)

	// Warm shared prefix with clean prompt 1.
	if _, _, err := w.preparePrompt(1, 0, warm); err != nil {
		t.Fatalf("preparePrompt(warm): %v", err)
	}
	_ = w.queueStores(1, len(warm))
	if err := w.onStepCompleted([]int64{1}); err != nil {
		t.Fatalf("onStepCompleted(warm): %v", err)
	}
	if err := w.endPrompt(1, true); err != nil {
		t.Fatalf("endPrompt(warm): %v", err)
	}

	// Clean restore pairs on eval-0.
	cachedClean, cleanPairs, err := w.preparePrompt(2, 1, eval[0].Tokens)
	if err != nil {
		t.Fatalf("preparePrompt(clean): %v", err)
	}
	if cachedClean != ppFidelityPrefixLen {
		t.Fatalf("cachedClean = %d, want %d", cachedClean, ppFidelityPrefixLen)
	}
	if err := w.endPrompt(2, false); err != nil {
		t.Fatalf("endPrompt(clean cancel): %v", err)
	}

	// Enable restoreOffsetMutant = 1: stage 0 pairs stay identical, stage 1 pool
	// block IDs shift by +1 mod 32, and drainAndVerify stays leak-free.
	w.restoreOffsetMutant = 1
	cachedMut, mutPairs, err := w.preparePrompt(3, 1, eval[0].Tokens)
	if err != nil {
		t.Fatalf("preparePrompt(mutant): %v", err)
	}
	if cachedMut != cachedClean {
		t.Fatalf("cachedMut = %d, want %d", cachedMut, cachedClean)
	}
	if !slices.Equal(cleanPairs[0], mutPairs[0]) {
		t.Fatalf("stage 0 restore pairs changed under restoreOffsetMutant: clean=%v mut=%v", cleanPairs[0], mutPairs[0])
	}
	if slices.Equal(cleanPairs[1], mutPairs[1]) {
		t.Fatalf("stage 1 restore pairs unchanged under restoreOffsetMutant: %v", mutPairs[1])
	}
	for i := 0; i < len(cleanPairs[1]); i += 2 {
		if mutPairs[1][i] != cleanPairs[1][i] {
			t.Fatalf("seqBlk at pair %d changed: got %d want %d", i/2, mutPairs[1][i], cleanPairs[1][i])
		}
		wantPool := int32(shiftPoolBlock(int(cleanPairs[1][i+1]), 1, 32))
		if mutPairs[1][i+1] != wantPool {
			t.Fatalf("poolBlk at pair %d = %d, want %d", i/2, mutPairs[1][i+1], wantPool)
		}
	}
	if err := w.endPrompt(3, false); err != nil {
		t.Fatalf("endPrompt(mutant cancel): %v", err)
	}
	if err := w.drainAndVerify(); err != nil {
		t.Fatalf("drainAndVerify: %v", err)
	}
}

// TestServePPFidelityGateCalibrationSynthetic exercises the exact Stage 1
// logprob.Calibrate + Gate.Check + Split3 + Gate.Measure (disjoint calibration
// vs detection inputs) pipeline on CPU using logprobTestModel and rescoreRef64.
func TestServePPFidelityGateCalibrationSynthetic(t *testing.T) {
	w, cfg := logprobTestModel(42)
	const (
		promptLen = 16
		decodeLen = 16
	)
	toksOf := func(seed int) []int32 {
		out := make([]int32, promptLen+decodeLen)
		for i := range out {
			out[i] = int32(1 + (seed*37+i*13)%(cfg.VocabSize-1))
		}
		return out
	}

	scoreCPU := func(mw *ModelWeights, id string, toks []int32, path string) (*logprob.Record, *logprob.Record) {
		t.Helper()
		seq := logprob.Sequence{ID: id, TokenIDs: toks, PromptLen: promptLen}
		full := bf16Record(t, mw, cfg, toks, "raw", logprob.Sampling{Method: "argmax"})
		got := newPPFidelityRecord(path, "synthetic-cpu", nil, seq, logprob.Config{WeightDType: "bf16"}, full.Pos[promptLen-1:])
		if err := got.Validate(); err != nil {
			t.Fatalf("got.Validate(%s): %v", id, err)
		}
		ref, err := rescoreRef64(w, cfg, got)
		if err != nil {
			t.Fatalf("rescoreRef64(%s): %v", id, err)
		}
		return ref, got
	}

	var calAligned []*logprob.Aligned
	for k := range 4 {
		ref, got := scoreCPU(w, "cal-"+string(rune('0'+k)), toksOf(10+k), "cpu-bf16-cal")
		al, err := logprob.Align(ref, got)
		if err != nil {
			t.Fatalf("Align cal-%d: %v", k, err)
		}
		calAligned = append(calAligned, al)
	}
	gate, err := logprob.Calibrate(calAligned[0], calAligned[1:]...)
	if err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	if gate.N != decodeLen || gate.FalseFailBound != 0.25 {
		t.Fatalf("gate N=%d FalseFailBound=%v, want %d 0.25", gate.N, gate.FalseFailBound, decodeLen)
	}

	// Held-out eval sequence (disjoint InputDigest from cal-0..cal-3).
	evalToks := toksOf(99)
	evalRef, evalGot := scoreCPU(w, "eval-0", evalToks, "cpu-bf16-eval")
	evalAl, err := logprob.Align(evalRef, evalGot)
	if err != nil {
		t.Fatalf("Align eval-0: %v", err)
	}
	if _, err := gate.Check(evalAl); err != nil {
		t.Fatalf("gate.Check(eval-0): %v", err)
	}
	s3, err := logprob.Split3(evalRef, evalGot, evalGot, gate.Threshold, 0)
	if err != nil {
		t.Fatalf("Split3: %v", err)
	}
	if s3.PrefillDecode.Max != 0 {
		t.Fatalf("self Split3 PrefillDecode.Max = %v, want 0", s3.PrefillDecode.Max)
	}

	// Planted weight-row scale on held-out eval-0 must validate disjointness via Gate.Measure.
	sizes := []float64{0.1, 1.0}
	planted := make([]*logprob.Aligned, len(sizes))
	for i, e := range sizes {
		pw := cloneWeights(w)
		row := pw.Layers[1].WDown[0:cfg.IntermediateSize]
		scaleFloat32Slice(row, 1+e)
		_, pGot := scoreCPU(pw, "eval-0", evalToks, "cpu-bf16-plant")
		al, err := logprob.Align(evalRef, pGot)
		if err != nil {
			t.Fatalf("Align plant e=%g: %v", e, err)
		}
		planted[i] = al
	}
	det, err := gate.Measure("weight_row_scale", sizes, planted)
	if err != nil {
		t.Fatalf("gate.Measure: %v", err)
	}
	if err := det.Validate(); err != nil {
		t.Fatalf("det.Validate: %v", err)
	}
	gate.Detection = det
	if det.Floor == nil {
		t.Fatalf("expected planted e=1.0 to be detected; reading=%q", gate.Reading())
	}

	// Dropped position must fail closed.
	droppedRec := *evalGot
	droppedRec.Pos = slices.Clone(evalGot.Pos[1:])
	droppedAl, err := logprob.Align(evalRef, &droppedRec)
	if err != nil {
		t.Fatalf("Align dropped: %v", err)
	}
	pow, err := gate.Power("dropped_position", droppedAl)
	if err != nil || !pow.Detected {
		t.Fatalf("dropped_position power = %+v, err = %v; want Detected=true", pow, err)
	}
}
