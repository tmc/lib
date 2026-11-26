//go:build linux && !tpu

package qwen35

import (
	"context"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7PairedFP8Checkpoint(t *testing.T) {
	model := os.Getenv("QWEN35_M7_FP8_CHECKPOINT")
	if model == "" {
		t.Skip("set QWEN35_M7_FP8_CHECKPOINT inside the checkpoint GPU lease")
	}
	const slots, seq = 8, 128
	e, err := NewEngine(model, EngineOptions{MaxBatch: slots, MaxSeqLen: seq, PrefillFP8MMA: true})
	invariantCheck(t, err)
	t.Cleanup(e.Close)
	c := e.cfg
	if c.NumHiddenLayers != 64 || c.NumLinearAttnLayers() != 48 || c.NumFullAttnLayers() != 16 ||
		c.HiddenSize != 5120 || c.IntermediateSize != 17408 || c.VocabSize != 248320 ||
		c.IsMoE() || c.Quant.Method != "fp8" || c.Quant.WeightBlockSize != [2]int{128, 128} ||
		!c.AttnOutputGate || e.weights.LMHead.Format != QuantBF16 {
		t.Fatal("expected the pinned dense Qwen3.8-27B block-FP8 checkpoint")
	}
	for i := range e.weights.Layers {
		l := &e.weights.Layers[i]
		matrix := []*GPUWeight{&l.GateProj, &l.UpProj, &l.DownProj}
		if l.IsLinear {
			matrix = append(matrix, &l.InProjQKV, &l.InProjZ, &l.OutProj)
			for _, w := range []*GPUWeight{&l.InProjA, &l.InProjB} {
				if w.Format != QuantBF16 || w.Rows > 64 {
					t.Fatalf("layer %d: unexpected A/B projection format or shape", i)
				}
			}
		} else {
			matrix = append(matrix, &l.QProj, &l.KProj, &l.VProj, &l.OProj)
		}
		for _, w := range matrix {
			if w.Format != QuantFP8Block || w.Cols%128 != 0 || w.ScaleCols != w.Cols/128 {
				t.Fatalf("layer %d: unsupported packed FP8 projection", i)
			}
		}
	}

	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA+m7DualBF16HeadProbeCUDA,
		nvrtc.WithName("qwen35_m7_checkpoint.cu"), nvrtc.WithDeviceArch(e.dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(e.dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	fp8, err := mod.Function("qwen35_m7_dual_fp8_probe")
	invariantCheck(t, err)
	head, err := mod.Function("qwen35_m7_dual_bf16_head_probe")
	invariantCheck(t, err)

	// Known tails make every rejected write and idle slot observable.
	invariantCheck(t, e.dKCache.MemsetAsync(0, e.stream))
	invariantCheck(t, e.dVCache.MemsetAsync(0, e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	lengths := []int32{37, 42, 39, 40, 36, 41, 42}
	prompts := make([][]int32, len(lengths))
	for row, n := range lengths {
		prompts[row] = make([]int32, n)
		for i := range prompts[row] {
			prompts[row][i] = int32((3137*i + 5219*row + 9271) % c.VocabSize)
		}
	}
	first, err := e.PrefillBatch(slotIDs, prompts)
	invariantCheck(t, err)
	invariantCheck(t, e.dSlotIDs.Slice(0, len(slotIDs)).CopyFromHost(slotIDs))

	var replicaBytes int
	replica := func() *Engine {
		r := &Engine{dev: e.dev, stream: e.stream, cfg: c, opts: e.opts, weights: e.weights, k: e.k,
			convSlotStride: e.convSlotStride, ssmSlotBytes: e.ssmSlotBytes}
		replicaBytes += m7CheckpointScratch(t, r, e)
		invariantCheck(t, r.dSlotIDs.Slice(0, len(slotIDs)).CopyFromHost(slotIDs))
		return r
	}
	r1, p0, p1 := replica(), replica(), replica()
	for _, r := range []*Engine{p0, p1} {
		invariantCheck(t, r.dConvState.CopyDeviceToDeviceAsync(e.dConvState, e.stream))
		invariantCheck(t, r.dSSMState.CopyDeviceToDeviceAsync(e.dSSMState, e.stream))
		invariantCheck(t, r.dKCache.CopyDeviceToDeviceAsync(e.dKCache, e.stream))
		invariantCheck(t, r.dVCache.CopyDeviceToDeviceAsync(e.dVCache, e.stream))
	}
	t.Logf("model weights=%d bytes; three decode-only replicas=%d bytes; prefill tokens=277 slots=7; vocab=%d",
		e.GPUWeightBytes(), replicaBytes, c.VocabSize)
	testM7HybridTarget(t, [4]*Engine{e, r1, p0, p1}, fp8, head, slotIDs, first, lengths)
}

// m7CheckpointScratch duplicates only decode scratch and state. It does not
// load the model again or allocate the engine's full prefill workspace.
func m7CheckpointScratch(t *testing.T, r, e *Engine) int {
	t.Helper()
	var total int
	for _, p := range []struct{ dst, src *cuda.Slice[float32] }{
		{&r.dHidden, &e.dHidden}, {&r.dNormed, &e.dNormed}, {&r.dMixOut, &e.dMixOut},
		{&r.dQKV, &e.dQKV}, {&r.dZ, &e.dZ}, {&r.dA, &e.dA}, {&r.dB, &e.dB},
		{&r.dGDNOut, &e.dGDNOut}, {&r.dQ, &e.dQ}, {&r.dGate, &e.dGate},
		{&r.dK, &e.dK}, {&r.dV, &e.dV}, {&r.dAttnOut, &e.dAttnOut},
		{&r.dMLPGate, &e.dMLPGate}, {&r.dMLPUp, &e.dMLPUp}, {&r.dLogits, &e.dLogits},
		{&r.dConvState, &e.dConvState},
	} {
		*p.dst = invariantAllocation[float32](t, r.dev, p.src.Len())
		total += 4 * p.src.Len()
	}
	for _, p := range []struct{ dst, src *cuda.Slice[int32] }{
		{&r.dTokenIDs, &e.dTokenIDs}, {&r.dSlotIDs, &e.dSlotIDs}, {&r.dPosIDs, &e.dPosIDs}, {&r.dOutTokens, &e.dOutTokens},
	} {
		*p.dst = invariantAllocation[int32](t, r.dev, p.src.Len())
		total += 4 * p.src.Len()
	}
	for _, p := range []struct{ dst, src *cuda.Slice[uint16] }{
		{&r.dXF16, &e.dXF16}, {&r.dKCache, &e.dKCache}, {&r.dVCache, &e.dVCache},
	} {
		*p.dst = invariantAllocation[uint16](t, r.dev, p.src.Len())
		total += 2 * p.src.Len()
	}
	r.dSSMState = invariantAllocation[byte](t, r.dev, e.dSSMState.Len())
	return total + r.dSSMState.Len()
}
