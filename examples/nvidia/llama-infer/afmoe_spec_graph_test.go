package main

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

func TestAfmoeSpecGraphEmbeddedCUDA(t *testing.T) {
	src := AfmoeSpecGraphCUDA()
	for _, want := range []string{
		"extern \"C\" __global__ void afmoe_clear_layer_faults",
		"extern \"C\" __global__ void afmoe_device_fault_latch_at",
		"extern \"C\" __global__ void afmoe_argmax_tokens_f32",
		"extern \"C\" __global__ void afmoe_device_argmax_bf16",
		"extern \"C\" __global__ void afmoe_spec_accept_and_advance",
		"extern \"C\" __global__ void afmoe_device_spec_accept_at",
	} {
		if !strings.Contains(src, want) {
			t.Fatalf("afmoe_spec_graph.cu missing %q", want)
		}
	}
}

func TestAfmoeSpecGraphDeterministicArgmaxVocab200192(t *testing.T) {
	const vocab = AfmoeSpecDefaultVocabSize // 200,192

	t.Run("SingleAndMultiTokenTieBreakingF32", func(t *testing.T) {
		const k = 8
		const numTokens = k + 1 // 9 tokens (0..K)
		logits := make([]float32, numTokens*vocab)
		for i := range logits {
			logits[i] = -10.0
		}

		// For each token row t in 0..8, plant exact tie values at multiple indices
		// across the 200,192-element vocabulary and verify lowest token ID wins.
		want := make([]int32, numTokens)
		tiePairs := [][3]int{
			{0, 1024, 200191},
			{17, 256, 199999},
			{511, 512, 150000},
			{4096, 8192, 163840},
			{33333, 66666, 199000},
			{65535, 65536, 131072},
			{100000, 150000, 200191},
			{199990, 200100, 200191},
			{200190, 200191, 200191},
		}
		for tokIdx := 0; tokIdx < numTokens; tokIdx++ {
			row := logits[tokIdx*vocab : (tokIdx+1)*vocab]
			ties := tiePairs[tokIdx]
			peak := float32(42.5 + float32(tokIdx))
			for _, vIdx := range ties {
				row[vIdx] = peak
			}
			// Also set a slightly smaller runner-up before the first tie.
			if ties[0] > 0 {
				row[ties[0]-1] = peak - 1e-5
			}
			want[tokIdx] = int32(ties[0])
		}

		got, err := AfmoeArgmaxTokensCPU(logits, numTokens, vocab)
		if err != nil {
			t.Fatalf("AfmoeArgmaxTokensCPU: %v", err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("argmax tokens = %v, want %v", got, want)
		}

		// Greedy 1-token slice (0 drafts -> 1 verify token).
		gotSingle, err := AfmoeArgmaxTokensCPU(logits[:vocab], 1, vocab)
		if err != nil {
			t.Fatalf("AfmoeArgmaxTokensCPU single: %v", err)
		}
		if len(gotSingle) != 1 || gotSingle[0] != want[0] {
			t.Fatalf("single-token argmax = %v, want [%d]", gotSingle, want[0])
		}
	})

	t.Run("BF16TieBreakingOverVocab200192", func(t *testing.T) {
		const numTokens = 3
		logitsBF16 := make([]uint16, numTokens*vocab)
		negOne := safetensors.Float32ToBFloat16(-1.0)
		for i := range logitsBF16 {
			logitsBF16[i] = negOne
		}
		peak := safetensors.Float32ToBFloat16(3.5)
		// Row 0: tie between 1234 and 180000 -> 1234 wins.
		logitsBF16[0*vocab+180000] = peak
		logitsBF16[0*vocab+1234] = peak
		// Row 1: tie between 99999 and 200191 -> 99999 wins.
		logitsBF16[1*vocab+200191] = peak
		logitsBF16[1*vocab+99999] = peak
		// Row 2: unique max at last vocab index 200191.
		logitsBF16[2*vocab+200191] = safetensors.Float32ToBFloat16(7.0)

		got, err := AfmoeArgmaxTokensBF16CPU(logitsBF16, numTokens, vocab)
		if err != nil {
			t.Fatalf("AfmoeArgmaxTokensBF16CPU: %v", err)
		}
		want := []int32{1234, 99999, 200191}
		if !slices.Equal(got, want) {
			t.Fatalf("BF16 argmax = %v, want %v", got, want)
		}
	})

	t.Run("NonFiniteLogitReturnsMinusOne", func(t *testing.T) {
		row := make([]float32, 1024)
		row[10] = 100.0
		row[512] = float32(math.NaN())
		if got := AfmoeArgmaxRowF32(row); got != -1 {
			t.Fatalf("NaN row argmax = %d, want -1", got)
		}
		row[512] = float32(math.Inf(1))
		if got := AfmoeArgmaxRowF32(row); got != -1 {
			t.Fatalf("+Inf row argmax = %d, want -1", got)
		}
	})
}

func makeVerifyTaps(numVerifyTokens, hiddenSize int, stepTag float32) []float32 {
	tapWidth := AfmoeSpecTapLayers * hiddenSize
	taps := make([]float32, numVerifyTokens*tapWidth)
	for tok := 0; tok < numVerifyTokens; tok++ {
		for layerOffset := 0; layerOffset < AfmoeSpecTapLayers; layerOffset++ {
			layerID := AfmoeSpecTapFirstLayer + layerOffset
			base := tok*tapWidth + layerOffset*hiddenSize
			for h := 0; h < hiddenSize; h++ {
				taps[base+h] = stepTag*10000 + float32(tok)*100 + float32(layerID) + float32(h)*0.001
			}
		}
	}
	return taps
}

func TestAfmoeWholeStepSpecAcceptRejectScenarios(t *testing.T) {
	const (
		hidden     = 16
		draftCount = 8
		initialPos = 32
		initialTok = 101
	)
	tapWidth := AfmoeSpecTapLayers * hidden

	tests := []struct {
		name               string
		drafts             []int32
		targets            []int32
		wantAcceptedCount  int
		wantAcceptedDrafts int
		wantEmitted        []int32
		wantNextStepToken  int32
		wantNextPos        int
		wantTapRow         int
	}{
		{
			name:               "ZeroDraftsAccepted_Emits1CorrectionToken",
			drafts:             []int32{10, 11, 12, 13, 14, 15, 16, 17},
			targets:            []int32{99, 11, 12, 13, 14, 15, 16, 17, 18},
			wantAcceptedCount:  1,
			wantAcceptedDrafts: 0,
			wantEmitted:        []int32{99},
			wantNextStepToken:  99,
			wantNextPos:        initialPos + 1,
			wantTapRow:         0,
		},
		{
			name:               "FiveOfEightDraftsAccepted_Emits6Tokens",
			drafts:             []int32{20, 21, 22, 23, 24, 25, 26, 27},
			targets:            []int32{20, 21, 22, 23, 24, 777, 26, 27, 28},
			wantAcceptedCount:  6,
			wantAcceptedDrafts: 5,
			wantEmitted:        []int32{20, 21, 22, 23, 24, 777},
			wantNextStepToken:  777,
			wantNextPos:        initialPos + 6,
			wantTapRow:         5,
		},
		{
			name:               "AllEightDraftsAccepted_Emits9TokensIncludingBonus",
			drafts:             []int32{30, 31, 32, 33, 34, 35, 36, 37},
			targets:            []int32{30, 31, 32, 33, 34, 35, 36, 37, 888},
			wantAcceptedCount:  9,
			wantAcceptedDrafts: 8,
			wantEmitted:        []int32{30, 31, 32, 33, 34, 35, 36, 37, 888},
			wantNextStepToken:  888,
			wantNextPos:        initialPos + 9,
			wantTapRow:         8,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			taps := makeVerifyTaps(draftCount+1, hidden, 1.0)
			cfg := AfmoeSpecLoopSimConfig{
				VocabSize:        AfmoeSpecDefaultVocabSize,
				HiddenSize:       hidden,
				DraftCount:       draftCount,
				NumDenseLayers:   2,
				NumMoELayers:     30,
				MaxSeqLen:        512,
				MaxOutputTokens:  128,
				InitialStepToken: initialTok,
				InitialPos:       initialPos,
			}
			steps := []AfmoeSpecStepInput{
				{
					DraftTokens:  tc.drafts,
					TargetArgmax: tc.targets,
					VerifyTaps:   taps,
				},
			}

			gotDevice, err := SimulateAfmoeWholeStepSpecLoop(cfg, steps)
			if err != nil {
				t.Fatalf("SimulateAfmoeWholeStepSpecLoop: %v", err)
			}
			gotEager, err := SimulateAfmoeEagerSpecLoop(cfg, steps)
			if err != nil {
				t.Fatalf("SimulateAfmoeEagerSpecLoop: %v", err)
			}

			if !slices.Equal(gotDevice.OutputTokens, tc.wantEmitted) {
				t.Fatalf("d_output_tokens = %v, want %v", gotDevice.OutputTokens, tc.wantEmitted)
			}
			if gotDevice.OutputLen != tc.wantAcceptedCount {
				t.Fatalf("d_output_len = %d, want %d", gotDevice.OutputLen, tc.wantAcceptedCount)
			}
			wantMeta := [4]int32{
				tc.wantNextStepToken,
				int32(tc.wantNextPos),
				int32(tc.wantAcceptedCount),
				int32(tc.wantAcceptedDrafts),
			}
			if gotDevice.StepMeta != wantMeta {
				t.Fatalf("d_step_meta = %v, want %v", gotDevice.StepMeta, wantMeta)
			}

			wantTap := taps[tc.wantTapRow*tapWidth : (tc.wantTapRow+1)*tapWidth]
			if !slices.Equal(gotDevice.ActiveTap, wantTap) {
				t.Fatalf("d_active_tap mismatch for row %d", tc.wantTapRow)
			}

			// Verify bit-for-bit parity with eager host-synchronized execution.
			if !slices.Equal(gotDevice.OutputTokens, gotEager.OutputTokens) ||
				gotDevice.StepMeta != gotEager.StepMeta ||
				!slices.Equal(gotDevice.ActiveTap, gotEager.ActiveTap) ||
				!slices.Equal(gotDevice.PerStepAccepted, gotEager.PerStepAccepted) {
				t.Fatalf("device twin vs eager mismatch:\ndevice=%+v\neager=%+v", gotDevice, gotEager)
			}
		})
	}
}

func TestAfmoeWholeStepStickyFaultLatchAcrossZeroWaitEpoch(t *testing.T) {
	const (
		hidden     = 8
		draftCount = 8
		initialPos = 10
		initialTok = 50
	)
	tapWidth := AfmoeSpecTapLayers * hidden
	tapsStep1 := makeVerifyTaps(draftCount+1, hidden, 1.0)
	tapsStep2 := makeVerifyTaps(draftCount+1, hidden, 2.0)
	tapsStep3 := makeVerifyTaps(draftCount+1, hidden, 3.0)
	tapsStep4 := makeVerifyTaps(draftCount+1, hidden, 4.0)

	// Step 2 (index 1, the 2nd step of the 4-step epoch) raises an MoE fault on
	// MoE layer index 5 (which is model layer 2 + 5 = 7) with fault code 2.
	step2Faults := make([]int32, 30)
	step2Faults[5] = 2

	cfg := AfmoeSpecLoopSimConfig{
		VocabSize:        AfmoeSpecDefaultVocabSize,
		HiddenSize:       hidden,
		DraftCount:       draftCount,
		NumDenseLayers:   2,
		NumMoELayers:     30,
		MaxSeqLen:        512,
		MaxOutputTokens:  128,
		InitialStepToken: initialTok,
		InitialPos:       initialPos,
	}
	steps := []AfmoeSpecStepInput{
		{
			// Step 1: 3 of 8 drafts accepted -> emits 4 tokens [100, 101, 102, 199].
			DraftTokens:  []int32{100, 101, 102, 103, 104, 105, 106, 107},
			TargetArgmax: []int32{100, 101, 102, 199, 104, 105, 106, 107, 108},
			VerifyTaps:   tapsStep1,
		},
		{
			// Step 2: raises MoE fault in layer 7 (MoE index 5); would have accepted all 8 drafts if unfaulted.
			DraftTokens:  []int32{200, 201, 202, 203, 204, 205, 206, 207},
			TargetArgmax: []int32{200, 201, 202, 203, 204, 205, 206, 207, 299},
			VerifyTaps:   tapsStep2,
			LayerFaults:  step2Faults,
		},
		{
			// Step 3: clean layer faults (cleared at start of step 3), but sticky fault is latched!
			DraftTokens:  []int32{300, 301, 302, 303, 304, 305, 306, 307},
			TargetArgmax: []int32{300, 301, 302, 303, 304, 305, 306, 307, 399},
			VerifyTaps:   tapsStep3,
		},
		{
			// Step 4: clean layer faults, sticky fault remains latched!
			DraftTokens:  []int32{400, 401, 402, 403, 404, 405, 406, 407},
			TargetArgmax: []int32{400, 401, 402, 403, 404, 405, 406, 407, 499},
			VerifyTaps:   tapsStep4,
		},
	}

	gotDevice, devErr := SimulateAfmoeWholeStepSpecLoop(cfg, steps)
	gotEager, eagerErr := SimulateAfmoeEagerSpecLoop(cfg, steps)

	const wantErr = "afmoe layer 7: moe device fault 2"
	if devErr == nil || devErr.Error() != wantErr {
		t.Fatalf("SimulateAfmoeWholeStepSpecLoop error = %v, want %q", devErr, wantErr)
	}
	if eagerErr == nil || eagerErr.Error() != wantErr {
		t.Fatalf("SimulateAfmoeEagerSpecLoop error = %v, want %q", eagerErr, wantErr)
	}

	// Verify steps 2, 3, and 4 emitted zero tokens.
	wantPerStep := []int{4, 0, 0, 0}
	if !slices.Equal(gotDevice.PerStepAccepted, wantPerStep) {
		t.Fatalf("PerStepAccepted = %v, want %v", gotDevice.PerStepAccepted, wantPerStep)
	}
	wantTokens := []int32{100, 101, 102, 199}
	if !slices.Equal(gotDevice.OutputTokens, wantTokens) {
		t.Fatalf("OutputTokens = %v, want %v", gotDevice.OutputTokens, wantTokens)
	}
	if gotDevice.StepToken() != 199 || gotDevice.Pos() != initialPos+4 {
		t.Fatalf("StepMeta after poisoned epoch = %v, want step_token=199 pos=%d", gotDevice.StepMeta, initialPos+4)
	}
	wantTap := tapsStep1[3*tapWidth : 4*tapWidth]
	if !slices.Equal(gotDevice.ActiveTap, wantTap) {
		t.Fatal("d_active_tap was corrupted by faulted or post-fault steps")
	}
	if gotDevice.StepsLaunched != 4 || gotDevice.HostSyncCount != 1 {
		t.Fatalf("StepsLaunched=%d HostSyncCount=%d, want 4 and 1", gotDevice.StepsLaunched, gotDevice.HostSyncCount)
	}
	if !slices.Equal(gotDevice.OutputTokens, gotEager.OutputTokens) ||
		gotDevice.StepMeta != gotEager.StepMeta ||
		!slices.Equal(gotDevice.ActiveTap, gotEager.ActiveTap) {
		t.Fatalf("device vs eager state mismatch on fault:\ndevice=%+v\neager=%+v", gotDevice, gotEager)
	}

	// Also verify when step index 2 (0-indexed) faults, steps 2 and 3 emit zero tokens.
	stepsIdx2Fault := []AfmoeSpecStepInput{
		steps[0],
		{
			DraftTokens:  []int32{200, 201, 202, 203, 204, 205, 206, 207},
			TargetArgmax: []int32{200, 201, 202, 203, 204, 299, 206, 207, 208},
			VerifyTaps:   tapsStep2,
		},
		{
			DraftTokens:  []int32{300, 301, 302, 303, 304, 305, 306, 307},
			TargetArgmax: []int32{300, 301, 302, 303, 304, 305, 306, 307, 399},
			VerifyTaps:   tapsStep3,
			LayerFaults:  step2Faults,
		},
		steps[3],
	}
	gotDev2, devErr2 := SimulateAfmoeWholeStepSpecLoop(cfg, stepsIdx2Fault)
	gotEag2, eagErr2 := SimulateAfmoeEagerSpecLoop(cfg, stepsIdx2Fault)
	if devErr2 == nil || devErr2.Error() != wantErr || eagErr2 == nil || eagErr2.Error() != wantErr {
		t.Fatalf("step index 2 fault errors: dev=%v eager=%v, want %q", devErr2, eagErr2, wantErr)
	}
	if !slices.Equal(gotDev2.PerStepAccepted, []int{4, 6, 0, 0}) {
		t.Fatalf("PerStepAccepted = %v, want [4 6 0 0]", gotDev2.PerStepAccepted)
	}
	if !slices.Equal(gotDev2.OutputTokens, gotEag2.OutputTokens) ||
		gotDev2.StepMeta != gotEag2.StepMeta ||
		!slices.Equal(gotDev2.ActiveTap, gotEag2.ActiveTap) {
		t.Fatalf("device vs eager mismatch on step index 2 fault:\ndevice=%+v\neager=%+v", gotDev2, gotEag2)
	}
}

func TestAfmoeWholeStepMultiStepFullVocab200192Parity(t *testing.T) {
	const (
		vocab      = AfmoeSpecDefaultVocabSize // 200,192
		hidden     = 8
		draftCount = 8
		verifyToks = draftCount + 1
	)
	makeLogitsForTargets := func(targets []int32) []float32 {
		logits := make([]float32, verifyToks*vocab)
		for i := range logits {
			logits[i] = -2.0
		}
		for r, tok := range targets {
			row := logits[r*vocab : (r+1)*vocab]
			// Set a tie at tok and vocab-1 so deterministic tie-breaking selects tok.
			row[vocab-1] = 9.5
			row[int(tok)] = 9.5
		}
		return logits
	}

	steps := []AfmoeSpecStepInput{
		{
			// Step 1: 0 of 8 drafts accepted -> 1 correction token (401)
			DraftTokens:     []int32{10, 11, 12, 13, 14, 15, 16, 17},
			VerifyLogitsF32: makeLogitsForTargets([]int32{401, 11, 12, 13, 14, 15, 16, 17, 18}),
			VerifyTaps:      makeVerifyTaps(verifyToks, hidden, 1.0),
		},
		{
			// Step 2: 5 of 8 drafts accepted -> 6 tokens emitted
			DraftTokens:     []int32{20, 21, 22, 23, 24, 25, 26, 27},
			VerifyLogitsF32: makeLogitsForTargets([]int32{20, 21, 22, 23, 24, 502, 26, 27, 28}),
			VerifyTaps:      makeVerifyTaps(verifyToks, hidden, 2.0),
		},
		{
			// Step 3: all 8 drafts accepted -> 9 tokens emitted including bonus token 603
			DraftTokens:     []int32{30, 31, 32, 33, 34, 35, 36, 37},
			VerifyLogitsF32: makeLogitsForTargets([]int32{30, 31, 32, 33, 34, 35, 36, 37, 603}),
			VerifyTaps:      makeVerifyTaps(verifyToks, hidden, 3.0),
		},
	}

	cfg := AfmoeSpecLoopSimConfig{
		VocabSize:        vocab,
		HiddenSize:       hidden,
		DraftCount:       draftCount,
		NumDenseLayers:   2,
		NumMoELayers:     30,
		MaxSeqLen:        512,
		MaxOutputTokens:  128,
		InitialStepToken: 7,
		InitialPos:       16,
	}

	gotDevice, err := SimulateAfmoeWholeStepSpecLoop(cfg, steps)
	if err != nil {
		t.Fatalf("SimulateAfmoeWholeStepSpecLoop: %v", err)
	}
	gotEager, err := SimulateAfmoeEagerSpecLoop(cfg, steps)
	if err != nil {
		t.Fatalf("SimulateAfmoeEagerSpecLoop: %v", err)
	}

	wantOut := []int32{
		401,
		20, 21, 22, 23, 24, 502,
		30, 31, 32, 33, 34, 35, 36, 37, 603,
	}
	if !slices.Equal(gotDevice.OutputTokens, wantOut) {
		t.Fatalf("OutputTokens = %v, want %v", gotDevice.OutputTokens, wantOut)
	}
	if !slices.Equal(gotDevice.PerStepAccepted, []int{1, 6, 9}) {
		t.Fatalf("PerStepAccepted = %v, want [1 6 9]", gotDevice.PerStepAccepted)
	}
	if gotDevice.StepToken() != 603 || gotDevice.Pos() != 16+16 {
		t.Fatalf("StepMeta = %v, want step_token=603 pos=32", gotDevice.StepMeta)
	}
	if !slices.Equal(gotDevice.OutputTokens, gotEager.OutputTokens) ||
		gotDevice.StepMeta != gotEager.StepMeta ||
		!slices.Equal(gotDevice.ActiveTap, gotEager.ActiveTap) {
		t.Fatalf("device vs eager mismatch:\ndevice=%+v\neager=%+v", gotDevice, gotEager)
	}
}

func TestAfmoeWholeStepEOSHaltingParity(t *testing.T) {
	const (
		hidden     = 8
		draftCount = 4
		eosToken   = 2
	)
	tapWidth := AfmoeSpecTapLayers * hidden
	taps1 := makeVerifyTaps(draftCount+1, hidden, 1.0)
	taps2 := makeVerifyTaps(draftCount+1, hidden, 2.0)

	cfg := AfmoeSpecLoopSimConfig{
		VocabSize:        AfmoeSpecDefaultVocabSize,
		HiddenSize:       hidden,
		DraftCount:       draftCount,
		NumDenseLayers:   2,
		NumMoELayers:     30,
		MaxSeqLen:        256,
		MaxOutputTokens:  64,
		InitialStepToken: 10,
		InitialPos:       5,
		EOSTokens:        []int32{eosToken},
	}
	steps := []AfmoeSpecStepInput{
		{
			// All 4 drafts match, but target_argmax[2] is EOS (2), so emission
			// truncates at index 2 (emitting [50, 51, 2]) and sets d_halted = 1.
			DraftTokens:  []int32{50, 51, eosToken, 53},
			TargetArgmax: []int32{50, 51, eosToken, 53, 54},
			VerifyTaps:   taps1,
		},
		{
			// Step 2 replays in the same zero-wait epoch but emits 0 tokens because d_halted == 1.
			DraftTokens:  []int32{60, 61, 62, 63},
			TargetArgmax: []int32{60, 61, 62, 63, 64},
			VerifyTaps:   taps2,
		},
	}

	gotDevice, err := SimulateAfmoeWholeStepSpecLoop(cfg, steps)
	if err != nil {
		t.Fatalf("SimulateAfmoeWholeStepSpecLoop: %v", err)
	}
	gotEager, err := SimulateAfmoeEagerSpecLoop(cfg, steps)
	if err != nil {
		t.Fatalf("SimulateAfmoeEagerSpecLoop: %v", err)
	}

	wantOut := []int32{50, 51, eosToken}
	if !slices.Equal(gotDevice.OutputTokens, wantOut) || !gotDevice.Halted {
		t.Fatalf("EOS output=%v halted=%v, want %v and true", gotDevice.OutputTokens, gotDevice.Halted, wantOut)
	}
	if !slices.Equal(gotDevice.PerStepAccepted, []int{3, 0}) {
		t.Fatalf("PerStepAccepted = %v, want [3 0]", gotDevice.PerStepAccepted)
	}
	wantTap := taps1[2*tapWidth : 3*tapWidth]
	if !slices.Equal(gotDevice.ActiveTap, wantTap) {
		t.Fatal("d_active_tap mismatch at EOS token index 2")
	}
	if !slices.Equal(gotDevice.OutputTokens, gotEager.OutputTokens) ||
		gotDevice.StepMeta != gotEager.StepMeta ||
		!slices.Equal(gotDevice.ActiveTap, gotEager.ActiveTap) {
		t.Fatalf("device vs eager mismatch on EOS:\ndevice=%+v\neager=%+v", gotDevice, gotEager)
	}
}

func TestAfmoeSpecGraphBuilderAndLifecycle(t *testing.T) {
	dev := new(cuda.Device)
	next := driver.DevicePtr(0x100000)

	const (
		vocab      = 256
		hidden     = 8
		draftCount = 4
		verifyToks = draftCount + 1
		tapWidth   = AfmoeSpecTapLayers * hidden
		moeLayers  = 6
		maxSeq     = 128
		maxOut     = 64
	)

	state := &AfmoeWholeStepState{
		VocabSize:        vocab,
		HiddenSize:       hidden,
		DraftCount:       draftCount,
		NumDenseLayers:   2,
		NumMoELayers:     moeLayers,
		MaxSeqLen:        maxSeq,
		MaxOutputTokens:  maxOut,
		StepMeta:         afmoeDevSlice[int32](t, dev, &next, 4),
		DraftTokens:      afmoeDevSlice[int32](t, dev, &next, draftCount),
		VerifyLogitsF32:  afmoeDevSlice[float32](t, dev, &next, verifyToks*vocab),
		VerifyLogitsBF16: afmoeDevSlice[uint16](t, dev, &next, verifyToks*vocab),
		TargetArgmax:     afmoeDevSlice[int32](t, dev, &next, verifyToks),
		VerifyTaps:       afmoeDevSlice[float32](t, dev, &next, verifyToks*tapWidth),
		ActiveTap:        afmoeDevSlice[float32](t, dev, &next, tapWidth),
		OutputTokens:     afmoeDevSlice[int32](t, dev, &next, maxOut),
		OutputLen:        afmoeDevSlice[int32](t, dev, &next, 1),
		LayerFaults:      afmoeDevSlice[int32](t, dev, &next, moeLayers),
		StickyFault:      afmoeDevSlice[int32](t, dev, &next, 3),
		Halted:           afmoeDevSlice[int32](t, dev, &next, 1),
		EOSTokens:        afmoeDevSlice[int32](t, dev, &next, 2),
	}

	kernels, err := ResolveAfmoeSpecGraphKernels(func(name string) (driver.Function, error) {
		switch name {
		case "afmoe_clear_layer_faults":
			return 101, nil
		case "afmoe_device_fault_latch_at":
			return 102, nil
		case "afmoe_argmax_tokens_f32":
			return 103, nil
		case "afmoe_device_argmax_bf16":
			return 104, nil
		case "afmoe_spec_accept_and_advance":
			return 105, nil
		case "afmoe_device_spec_accept_at":
			return 106, nil
		default:
			return 0, errors.New("unknown kernel: " + name)
		}
	})
	if err != nil {
		t.Fatalf("ResolveAfmoeSpecGraphKernels: %v", err)
	}

	builder := &AfmoeWholeStepGraphBuilder{
		Kernels:                kernels,
		State:                  state,
		EmitSeparateFaultLatch: true,
		DraftStage: func(emit afmoeKernelEmitter) error {
			return emit(cudalaunch.Kernel(201).Grid(1, 1, 1).Block(128, 1, 1), state.StepMeta, state.ActiveTap, state.DraftTokens)
		},
		VerifyStage: func(emit afmoeKernelEmitter) error {
			return emit(cudalaunch.Kernel(202).Grid(uint32(verifyToks), 1, 1).Block(256, 1, 1), state.DraftTokens, state.VerifyLogitsF32, state.VerifyTaps)
		},
	}

	var launches int
	var syncs int
	wg, err := builder.BuildWholeStepGraphWith(
		func() (*cudagraph.Graph, error) { return new(cudagraph.Graph), nil },
		func(_ *cudagraph.Graph, _ *cudalaunch.Launcher, _ []any, _ ...*cudagraph.Node) (*cudagraph.Node, error) {
			return new(cudagraph.Node), nil
		},
		func(*cudagraph.Graph) (*cudagraph.Exec, error) { return new(cudagraph.Exec), nil },
		func(*cudagraph.Exec, *cuda.Stream) error {
			launches++
			return nil
		},
		func(*cuda.Stream) error {
			syncs++
			return nil
		},
		func() (AfmoeEpochResult, error) {
			return AfmoeEpochResult{
				OutputTokens: []int32{11, 12, 13},
				OutputLen:    3,
				StepMeta:     [4]int32{13, 19, 3, 2},
			}, nil
		},
		func(*cudagraph.Exec) error { return nil },
		func(*cudagraph.Graph) error { return nil },
	)
	if err != nil {
		t.Fatalf("BuildWholeStepGraphWith: %v", err)
	}

	wantFns := []driver.Function{101, 201, 202, 103, 102, 105}
	if !slices.Equal(wg.StepFunctions(), wantFns) || wg.NodeCount() != len(wantFns) {
		t.Fatalf("graph functions = %v (count=%d), want %v", wg.StepFunctions(), wg.NodeCount(), wantFns)
	}

	res, err := RunAfmoeZeroWaitEpoch(wg, nil, 5)
	if err != nil {
		t.Fatalf("RunAfmoeZeroWaitEpoch: %v", err)
	}
	if launches != 5 || syncs != 1 || res.StepsLaunched != 5 || res.HostSyncCount != 1 {
		t.Fatalf("launches=%d syncs=%d res=%+v, want 5 launches and 1 sync", launches, syncs, res)
	}
	if err := wg.Close(); err != nil {
		t.Fatalf("wg.Close: %v", err)
	}
}
