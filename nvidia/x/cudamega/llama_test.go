package cudamega_test

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

func TestPrepareCooperativeGrid(t *testing.T) {
	grid, err := cudamega.PrepareCooperativeGrid(0, 128, 1024, 2, 48)
	if err != nil {
		t.Fatalf("PrepareCooperativeGrid(0, 128, 1024, 2, 48): %v", err)
	}
	if grid.CTAs != 96 {
		t.Fatalf("grid.CTAs = %d, want 96", grid.CTAs)
	}
	if err := grid.Admission().Validate(); err != nil {
		t.Fatalf("grid.Admission().Validate(): %v", err)
	}

	negCases := []struct {
		name          string
		ctas, threads uint32
		active, sms   int
	}{
		{"oversubscribed_ctas", 97, 128, 2, 48},
		{"non_pow2_threads", 16, 96, 2, 48},
		{"too_few_threads", 16, 16, 2, 48},
		{"zero_active", 16, 128, 0, 48},
		{"zero_sms", 16, 128, 2, 0},
	}
	for _, tc := range negCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := cudamega.PrepareCooperativeGrid(tc.ctas, tc.threads, 1024, tc.active, tc.sms)
			if !errors.Is(err, cudamega.ErrInvalidConfig) {
				t.Fatalf("err = %v, want ErrInvalidConfig", err)
			}
			if tc.name == "oversubscribed_ctas" && !errors.Is(err, cudaerrors.ErrUnsupported) {
				t.Fatalf("oversubscribed_ctas err = %v, want ErrUnsupported", err)
			}
		})
	}
}

func TestNewLlamaDecodeTaskGraph(t *testing.T) {
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       2,
		BatchM:          4,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       32,
		VocabSize:       48,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	g, ops, err := cudamega.NewLlamaDecodeTaskGraph(cfg)
	if err != nil {
		t.Fatalf("NewLlamaDecodeTaskGraph: %v", err)
	}
	grid := cudamega.Grid{CTAs: 4, ThreadsPerCTA: 128, MaxElements: 64}
	prog, err := cudamega.NewProgram(g, ops, grid, cudamega.SM80)
	if err != nil {
		t.Fatalf("NewProgram: %v", err)
	}
	if got, want := len(prog.Steps()), cfg.NumLayers*7+2; got != want {
		t.Fatalf("len(prog.Steps()) = %d, want %d", got, want)
	}
	src, err := cudamega.LlamaDecodeSource(cfg, cudamega.LlamaDecodeOptions{EnableIKET: true})
	if err != nil {
		t.Fatalf("LlamaDecodeSource: %v", err)
	}
	for _, token := range []string{
		"cudamega_ready_resolve_epoch",
		"cudamega_grid_sync",
		"IKET_STAGE_ATTN_RMSNORM",
		"IKET_STAGE_QKV_PROJ",
		"IKET_STAGE_ROPE_KV_APPEND",
		"IKET_STAGE_GQA_ATTN",
		"IKET_STAGE_O_PROJ_RESIDUAL",
		"IKET_STAGE_FFN_RMSNORM",
		"IKET_STAGE_SWIGLU_MLP",
		"IKET_STAGE_FINAL_RMSNORM",
		"IKET_STAGE_LM_HEAD_ARGMAX",
	} {
		if !strings.Contains(src, token) {
			t.Errorf("emitted source missing %q", token)
		}
	}

	badCfg := cfg
	badCfg.BatchM = 5
	if _, _, err := cudamega.NewLlamaDecodeTaskGraph(badCfg); !errors.Is(err, cudamega.ErrInvalidConfig) {
		t.Fatalf("BatchM=5 err = %v, want ErrInvalidConfig", err)
	}
}

func maxSliceAbsDiff(a, b []float32) (float32, bool) {
	if len(a) != len(b) {
		return float32(math.Inf(1)), true
	}
	var maxDiff float32
	for i := range a {
		if math.IsNaN(float64(a[i])) || math.IsNaN(float64(b[i])) || math.IsInf(float64(a[i]), 0) || math.IsInf(float64(b[i]), 0) {
			return float32(math.Inf(1)), true
		}
		d := float32(math.Abs(float64(a[i] - b[i])))
		if d > maxDiff {
			maxDiff = d
		}
	}
	return maxDiff, false
}

func TestLlamaDecodeHostEmuMultiLayerParityAndZeroMemsetReplay(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       2,
		BatchM:          4,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       16,
		MaxSlots:        1,
		VocabSize:       48,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	w, err := cudamega.NewSyntheticLlamaWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaWeights: %v", err)
	}
	grid, err := cudamega.PrepareCooperativeGrid(4, 64, 256, 2, 2)
	if err != nil {
		t.Fatalf("PrepareCooperativeGrid: %v", err)
	}
	dag, err := cudamega.LlamaDecodeIKETDAG(cfg)
	if err != nil {
		t.Fatalf("LlamaDecodeIKETDAG: %v", err)
	}

	var kCache, vCache []float32
	var readySlots []uint64

	// Execute two consecutive 4-token decode steps (epochs 1 and 2 resolved
	// automatically on the device from epoch=0 without zeroing readySlots).
	for step := 0; step < 2; step++ {
		xIn := make([]float32, cfg.BatchM*cfg.HiddenDim)
		for i := range xIn {
			xIn[i] = float32(((i*17+step*31)%29)-14) * 0.05
		}
		slots := []int32{0, 0, 0, 0}
		basePos := int32(step * cfg.BatchM)
		pos := []int32{basePos, basePos + 1, basePos + 2, basePos + 3}

		ref, err := cudamega.DecodeLlamaCPUReference(cfg, w, xIn, slots, pos, kCache, vCache)
		if err != nil {
			t.Fatalf("step %d DecodeLlamaCPUReference: %v", step, err)
		}
		got, trace, err := cudamega.TraceLlamaDecodeHostEmu(
			context.Background(),
			cfg,
			cudamega.LlamaDecodeOptions{EnableIKET: true},
			grid,
			w,
			xIn,
			slots,
			pos,
			kCache,
			vCache,
			readySlots,
			0, // epoch=0 resolves on-device without host memset
		)
		if err != nil {
			t.Fatalf("step %d TraceLlamaDecodeHostEmu: %v", step, err)
		}

		if diff, nonFinite := maxSliceAbsDiff(got.XOut, ref.XOut); nonFinite || diff > 1e-4 {
			t.Fatalf("step %d XOut maxAbsDiff=%g nonFinite=%v (want <= 1e-4)", step, diff, nonFinite)
		}
		if diff, nonFinite := maxSliceAbsDiff(got.Logits, ref.Logits); nonFinite || diff > 1e-4 {
			t.Fatalf("step %d Logits maxAbsDiff=%g nonFinite=%v (want <= 1e-4)", step, diff, nonFinite)
		}
		if diff, nonFinite := maxSliceAbsDiff(got.KCache, ref.KCache); nonFinite || diff > 1e-4 {
			t.Fatalf("step %d KCache maxAbsDiff=%g nonFinite=%v (want <= 1e-4)", step, diff, nonFinite)
		}
		if diff, nonFinite := maxSliceAbsDiff(got.VCache, ref.VCache); nonFinite || diff > 1e-4 {
			t.Fatalf("step %d VCache maxAbsDiff=%g nonFinite=%v (want <= 1e-4)", step, diff, nonFinite)
		}
		for m := 0; m < cfg.BatchM; m++ {
			if got.Tokens[m] != ref.Tokens[m] {
				t.Fatalf("step %d row %d token = %d, want %d", step, m, got.Tokens[m], ref.Tokens[m])
			}
		}

		wantEpoch := uint64(step + 1)
		if got.ReadySlots[0] != wantEpoch {
			t.Fatalf("step %d ReadySlots[0] = %d, want resolved epoch %d", step, got.ReadySlots[0], wantEpoch)
		}
		wantWord := (wantEpoch << 32) | uint64(grid.CTAs)
		for idx := 1; idx < len(got.ReadySlots); idx++ {
			if got.ReadySlots[idx] != wantWord {
				t.Fatalf("step %d ReadySlots[%d] = %#x, want %#x", step, idx, got.ReadySlots[idx], wantWord)
			}
		}

		if trace == nil {
			t.Fatalf("step %d nil IKET trace", step)
		}
		if err := dag.Validate(); err != nil {
			t.Fatalf("step %d dag.Validate(): %v", step, err)
		}
		if err := trace.Validate(); err != nil {
			t.Fatalf("step %d trace.Validate(): %v", step, err)
		}
		if len(trace.Launches) != 1 || len(trace.Launches[0].Ranges) != cfg.NumLayers*7+2 || len(trace.Launches[0].Markers) != cfg.BatchM {
			t.Fatalf("step %d trace launches=%d ranges=%d (want %d) markers=%d (want %d)",
				step, len(trace.Launches), len(trace.Launches[0].Ranges), cfg.NumLayers*7+2, len(trace.Launches[0].Markers), cfg.BatchM)
		}

		// Carry KV cache and un-zeroed readySlots directly into the next step.
		kCache = got.KCache
		vCache = got.VCache
		readySlots = got.ReadySlots
	}
}

func TestLlamaDecodeHostEmuNegativeControls(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       2,
		BatchM:          2,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       8,
		MaxSlots:        1,
		VocabSize:       32,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	w, err := cudamega.NewSyntheticLlamaWeights(cfg, 99)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaWeights: %v", err)
	}
	grid, err := cudamega.PrepareCooperativeGrid(2, 64, 256, 2, 1)
	if err != nil {
		t.Fatalf("PrepareCooperativeGrid: %v", err)
	}
	xIn := make([]float32, cfg.BatchM*cfg.HiddenDim)
	for i := range xIn {
		xIn[i] = float32((i%19)-9) * 0.08
	}
	slots := []int32{0, 0}
	pos := []int32{0, 1}

	ref, err := cudamega.DecodeLlamaCPUReference(cfg, w, xIn, slots, pos, nil, nil)
	if err != nil {
		t.Fatalf("DecodeLlamaCPUReference: %v", err)
	}

	// Negative Control 1: Omitting inter-stage grid synchronization leaves
	// staged intermediate buffers undelivered (poisoned with NaN) across CTAs.
	gotNoSync, _, err := cudamega.TraceLlamaDecodeHostEmu(
		context.Background(),
		cfg,
		cudamega.LlamaDecodeOptions{OmitInterStageGridSync: true},
		grid,
		w,
		xIn,
		slots,
		pos,
		nil,
		nil,
		nil,
		1,
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeHostEmu(OmitInterStageGridSync): %v", err)
	}
	if diff, nonFinite := maxSliceAbsDiff(gotNoSync.Logits, ref.Logits); !nonFinite && diff <= 1e-3 {
		t.Fatalf("OmitInterStageGridSync unexpectedly matched reference: maxAbsDiff=%g nonFinite=%v", diff, nonFinite)
	}

	// Negative Control 2: Omitting residual accumulation corrupts hidden state
	// and output logits across layers.
	gotNoResid, _, err := cudamega.TraceLlamaDecodeHostEmu(
		context.Background(),
		cfg,
		cudamega.LlamaDecodeOptions{OmitResidualAccumulation: true},
		grid,
		w,
		xIn,
		slots,
		pos,
		nil,
		nil,
		nil,
		1,
	)
	if err != nil {
		t.Fatalf("TraceLlamaDecodeHostEmu(OmitResidualAccumulation): %v", err)
	}
	if diff, nonFinite := maxSliceAbsDiff(gotNoResid.Logits, ref.Logits); !nonFinite && diff <= 1e-2 {
		t.Fatalf("OmitResidualAccumulation unexpectedly matched reference: maxAbsDiff=%g nonFinite=%v", diff, nonFinite)
	}
}

// TestLlamaDecodeHostEmuAbort checks that the decode kernel's barriers
// are bounded and stop the grid with a cause: a host stop request set at
// launch, or a barrier budget too short for any peer to arrive in time.
func TestLlamaDecodeHostEmuAbort(t *testing.T) {
	if _, err := cudahostemu.Compiler(); err != nil {
		t.Skipf("host C++ compiler unavailable: %v", err)
	}
	cfg := cudamega.LlamaDecodeConfig{
		NumLayers:       1,
		BatchM:          1,
		HiddenDim:       32,
		IntermediateDim: 64,
		NumQHeads:       4,
		NumKVHeads:      2,
		HeadDim:         8,
		MaxSeqLen:       8,
		MaxSlots:        1,
		VocabSize:       32,
		RMSNormEps:      1e-5,
		RoPETheta:       10000.0,
	}
	w, err := cudamega.NewSyntheticLlamaWeights(cfg, 7)
	if err != nil {
		t.Fatalf("NewSyntheticLlamaWeights: %v", err)
	}
	grid, err := cudamega.PrepareCooperativeGrid(2, 64, 256, 2, 1)
	if err != nil {
		t.Fatalf("PrepareCooperativeGrid: %v", err)
	}
	xIn := make([]float32, cfg.BatchM*cfg.HiddenDim)
	for i := range xIn {
		xIn[i] = float32((i%7)-3) * 0.1
	}
	tests := []struct {
		name string
		opts cudamega.LlamaDecodeOptions
		want uint32
	}{
		{"healthy", cudamega.LlamaDecodeOptions{}, stepdesc.AbortNone},
		{"host request", cudamega.LlamaDecodeOptions{Abort: stepdesc.AbortHostRequest}, stepdesc.AbortHostRequest},
		{"host request outlives deadline", cudamega.LlamaDecodeOptions{Abort: stepdesc.AbortShutdown, SyncBudget: time.Nanosecond}, stepdesc.AbortShutdown},
		{"deadline", cudamega.LlamaDecodeOptions{SyncBudget: time.Nanosecond}, stepdesc.AbortDeadline},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, _, err := cudamega.TraceLlamaDecodeHostEmu(context.Background(), cfg, tt.opts, grid, w,
				xIn, []int32{0}, []int32{0}, nil, nil, nil, 1)
			var ae *cudamega.AbortError
			switch {
			case tt.want == stepdesc.AbortNone && err != nil:
				t.Fatalf("TraceLlamaDecodeHostEmu: %v", err)
			case tt.want == stepdesc.AbortNone:
				if len(got.Tokens) != 1 || got.Tokens[0] < 0 || int(got.Tokens[0]) >= cfg.VocabSize {
					t.Fatalf("tokens %v, want one in [0, %d)", got.Tokens, cfg.VocabSize)
				}
			case !errors.As(err, &ae):
				t.Fatalf("TraceLlamaDecodeHostEmu = %v, want an AbortError with cause %s", err, stepdesc.AbortName(tt.want))
			case ae.Cause != tt.want:
				t.Fatalf("abort cause %s, want %s", stepdesc.AbortName(ae.Cause), stepdesc.AbortName(tt.want))
			default:
				// The grid must stop, not just report: no CTA passes the
				// last barrier or writes a token, and a cause set at
				// launch stops every CTA at the first barrier.
				last := got.ReadySlots[len(got.ReadySlots)-1]
				if full := uint64(1)<<32 | uint64(grid.CTAs); last == full {
					t.Errorf("last barrier slot %#x: the grid passed every barrier", last)
				}
				if got.Tokens[0] != -1 {
					t.Errorf("token %d written by an aborted grid, want the poison -1", got.Tokens[0])
				}
				if tt.opts.Abort != 0 && slices.ContainsFunc(got.ReadySlots[2:], func(v uint64) bool { return v != 0 }) {
					t.Errorf("ready slots %#x: CTAs went past the first barrier", got.ReadySlots)
				}
			}
		})
	}
}
