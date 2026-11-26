//go:build linux && !tpu

package qwen35

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7BatchedFP8Draft(t *testing.T) {
	model := os.Getenv("QWEN35_M7_FP8_DRAFT_CHECKPOINT")
	if model == "" {
		t.Skip("set QWEN35_M7_FP8_DRAFT_CHECKPOINT inside the checkpoint GPU lease")
	}
	const batch, seq, rounds = 7, 128, 16
	ctx := context.Background()
	f := newM7DraftFixture(t, model)
	target, draft, stream := f.target, f.draft, f.target.stream
	kv, h := target.cfg.NumKeyValueHeads*target.cfg.HeadDim, target.cfg.HiddenSize
	slotIDs, lengths, tokens := f.slots, f.lengths, f.tokens
	previous, advance := f.previous, f.advance

	var latency []time.Duration
	var hits [batch]int
	for round := range rounds {
		targetPos, draftPos := make([]int32, batch), make([]int32, batch)
		for row, n := range lengths {
			targetPos[row], draftPos[row] = int32(n+round), int32(n+round-1)
		}
		start := time.Now()
		advance(tokens, draftPos, true)
		invariantCheck(t, stream.Synchronize(ctx))
		proposal := m7HybridRead(t, draft.dOutTokens.Slice(0, batch))
		latency = append(latency, time.Since(start))
		next, _, err := target.ForwardBatch(tokens, slotIDs, targetPos, false)
		invariantCheck(t, err)
		for row, pred := range proposal {
			if pred == next[row] {
				hits[row]++
			}
			// Prediction speculates no extra KV row. Detect any write ahead,
			// including one that the next committed ordinary input could hide.
			tail := (int(slotIDs[row])*seq + int(targetPos[row])) * kv
			for _, cache := range []cuda.Slice[uint16]{draft.dKCache, draft.dVCache} {
				if !slices.ContainsFunc(m7HybridRead(t, cache.Slice(tail-kv, tail)), func(v uint16) bool { return v != 0 }) {
					t.Fatalf("round %d row %d: committed draft KV row is empty", round, row)
				}
				for _, v := range m7HybridRead(t, cache.Slice(tail, tail+kv)) {
					if v != 0 {
						t.Fatalf("round %d row %d: premature draft KV append", round, row)
					}
				}
			}
		}
		t.Logf("round=%d packed-draft=%v target-next=%v draft-wall=%s", round, proposal, next, latency[len(latency)-1])
		invariantCheck(t, previous.CopyDeviceToDeviceAsync(target.dNormed.Slice(0, batch*h), stream))
		invariantCheck(t, stream.Synchronize(ctx))
		tokens = next
	}
	for _, cache := range []cuda.Slice[uint16]{draft.dKCache, draft.dVCache} {
		for _, v := range m7HybridRead(t, cache.Slice(4*seq*kv, 5*seq*kv)) {
			if v != 0 {
				t.Fatal("inactive draft slot changed")
			}
		}
	}
	accepted := 0
	for _, n := range hits {
		accepted += n
	}
	slices.Sort(latency[1:])
	t.Logf("packed width=%d attempts=%d accepted=%d rejected=%d per-slot=%v median warm draft-wall=%s",
		batch, batch*rounds, accepted, batch*rounds-accepted, hits, latency[1+(rounds-1)/2])
}

type m7DraftFixture struct {
	target, draft *Engine
	previous      cuda.Slice[float32]
	slots, tokens []int32
	lengths       []int
	advance       func(tokens, positions []int32, predict bool)
}

func newM7DraftFixture(t *testing.T, model string) m7DraftFixture {
	t.Helper()
	const batch, slots, seq = 7, 8, 128
	ctx := context.Background()
	target, err := NewEngine(model, EngineOptions{MaxBatch: slots, MaxSeqLen: seq, PrefillFP8MMA: true})
	invariantCheck(t, err)
	t.Cleanup(target.Close)
	c, dev, stream := target.cfg, target.dev, target.stream
	if c.HiddenSize != 5120 || c.IntermediateSize != 17408 || c.VocabSize != 248320 ||
		c.NumHiddenLayers != 64 || c.HeadDim != 256 || !c.AttnOutputGate || c.IsMoE() ||
		c.Quant.Method != "fp8" || c.Quant.WeightBlockSize != [2]int{128, 128} ||
		target.weights.LMHead.Format != QuantBF16 {
		t.Fatal("expected the pinned dense 27B block-FP8 checkpoint")
	}
	h, inter, vocab := c.HiddenSize, c.IntermediateSize, c.VocabSize
	q, kv := c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
	idx, err := OpenSafetensorsIndex(model)
	invariantCheck(t, err)
	tensor := func(name, dtype string, shape ...int) []byte {
		t.Helper()
		n := 1
		for _, dim := range shape {
			n *= dim
		}
		if dtype == "BF16" {
			n *= 2
		}
		loc, ok := idx.Tensors[name]
		if !ok || loc.Entry.DType != dtype || !slices.Equal(loc.Entry.Shape, shape) ||
			loc.Entry.ByteLen() != int64(n) {
			t.Fatalf("invalid draft tensor %s, expected %s %v (%d bytes)", name, dtype, shape, n)
		}
		data, _, err := idx.ReadTensor(name)
		invariantCheck(t, err)
		return data
	}
	weightBytes := 0
	floatBuf := func(data []float32) cuda.Slice[float32] {
		b := invariantAllocation[float32](t, dev, len(data))
		invariantCheck(t, b.CopyFromHost(data))
		weightBytes += int(b.SizeBytes())
		return b
	}
	norm := func(name string, size int) cuda.Slice[float32] {
		data, err := DecodeFloatSlice("BF16", tensor(name+".weight", "BF16", size))
		invariantCheck(t, err)
		return floatBuf(data)
	}
	matrix := func(name string, rows, cols int, format QuantFormat) GPUWeight {
		dtype := "F8_E4M3"
		if format == QuantBF16 {
			dtype = "BF16"
		}
		raw := tensor(name+".weight", dtype, rows, cols)
		w := GPUWeight{Rows: rows, Cols: cols, Format: format, Data: invariantAllocation[byte](t, dev, len(raw))}
		invariantCheck(t, w.Data.CopyFromHost(raw))
		weightBytes += int(w.Data.SizeBytes())
		if format == QuantFP8Block {
			w.ScaleCols = cols / 128
			scale, err := DecodeFloatSlice("BF16", tensor(name+".weight_scale_inv", "BF16", (rows+127)/128, w.ScaleCols))
			invariantCheck(t, err)
			w.BlockScales = floatBuf(scale)
		}
		return w
	}
	const p = "mtp.layers.0."
	fusion := matrix("mtp.fc", h, 2*h, QuantBF16)
	embedNorm, hiddenNorm, finalNorm := norm("mtp.pre_fc_norm_embedding", h), norm("mtp.pre_fc_norm_hidden", h), norm("mtp.norm", h)
	l := GPULayerWeights{
		InputNorm: norm(p+"input_layernorm", h), PostNorm: norm(p+"post_attention_layernorm", h),
		QNorm: norm(p+"self_attn.q_norm", c.HeadDim), KNorm: norm(p+"self_attn.k_norm", c.HeadDim),
		QProj:    matrix(p+"self_attn.q_proj", 2*q, h, QuantFP8Block),
		KProj:    matrix(p+"self_attn.k_proj", kv, h, QuantFP8Block),
		VProj:    matrix(p+"self_attn.v_proj", kv, h, QuantFP8Block),
		OProj:    matrix(p+"self_attn.o_proj", h, q, QuantFP8Block),
		GateProj: matrix(p+"mlp.gate_proj", inter, h, QuantFP8Block),
		UpProj:   matrix(p+"mlp.up_proj", inter, h, QuantFP8Block),
		DownProj: matrix(p+"mlp.down_proj", h, inter, QuantFP8Block),
	}
	draft := &Engine{dev: dev, stream: stream, cfg: c, opts: target.opts, weights: target.weights, k: target.k}
	scratchBytes := m7CheckpointScratch(t, draft, target)
	draft.dKCache = invariantAllocation[uint16](t, dev, slots*seq*kv)
	draft.dVCache = invariantAllocation[uint16](t, dev, slots*seq*kv)
	concat := invariantAllocation[float32](t, dev, batch*2*h)
	previous := invariantAllocation[float32](t, dev, batch*h)
	invariantCheck(t, draft.dKCache.MemsetAsync(0, stream))
	invariantCheck(t, draft.dVCache.MemsetAsync(0, stream))
	t.Logf("draft added bytes=%d weights=%d decode-scratch=%d", weightBytes+scratchBytes+
		int(draft.dKCache.SizeBytes()+draft.dVCache.SizeBytes()+concat.SizeBytes()+previous.SizeBytes()), weightBytes, scratchBytes)

	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	for _, e := range []*Engine{target, draft} {
		invariantCheck(t, e.dSlotIDs.Slice(0, batch).CopyFromHostAsync(slotIDs, stream))
	}
	rms := func(in, gains, out cuda.Slice[float32], count uint32) {
		invariantCheck(t, target.k.rmsnormGemma.Grid(count, 1, 1).Block(256, 1, 1).On(stream).Launch(
			in.Ptr(), gains.Ptr(), out.Ptr(), int32(h), c.RMSNormEps))
	}
	residual := func() {
		invariantCheck(t, draft.k.residualAdd.Grid((uint32(batch*h)+255)/256, 1, 1).Block(256, 1, 1).On(stream).Launch(
			draft.dHidden.Ptr(), draft.dMixOut.Ptr(), int32(batch*h)))
	}
	advance := func(tokens, pos []int32, predict bool) {
		invariantCheck(t, draft.dTokenIDs.Slice(0, batch).CopyFromHostAsync(tokens, stream))
		invariantCheck(t, draft.dPosIDs.Slice(0, batch).CopyFromHostAsync(pos, stream))
		invariantCheck(t, draft.k.embedGather.Grid((uint32(h)+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
			draft.weights.EmbedTokens.Ptr(), draft.dTokenIDs.Ptr(), draft.dHidden.Ptr(), int32(h), int32(batch)))
		for row := range batch {
			rms(draft.dHidden.Slice(row*h, (row+1)*h), embedNorm, concat.Slice(2*row*h, (2*row+1)*h), 1)
			rms(previous.Slice(row*h, (row+1)*h), hiddenNorm, concat.Slice((2*row+1)*h, (2*row+2)*h), 1)
		}
		invariantCheck(t, draft.launchLinear(&fusion, concat, draft.dHidden, batch, false))
		rms(draft.dHidden, l.InputNorm, draft.dNormed, batch)
		invariantCheck(t, draft.launchLinear(&l.QProj, draft.dNormed, draft.dQKV, batch, false))
		invariantCheck(t, draft.launchLinear(&l.KProj, draft.dNormed, draft.dK, batch, true))
		invariantCheck(t, draft.launchLinear(&l.VProj, draft.dNormed, draft.dV, batch, true))
		invariantCheck(t, draft.k.attnQKNormRoPEKV.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
			draft.dQKV.Ptr(), draft.dK.Ptr(), draft.dV.Ptr(), l.QNorm.Ptr(), l.KNorm.Ptr(), draft.dQ.Ptr(), draft.dGate.Ptr(),
			draft.dKCache.Ptr(), draft.dVCache.Ptr(), draft.dSlotIDs.Ptr(), draft.dPosIDs.Ptr(),
			int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(1), int32(0), int32(seq),
			int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps))
		if !predict {
			return
		}
		invariantCheck(t, draft.k.attnDecodeGated.Grid(uint32(c.NumAttentionHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
			draft.dQ.Ptr(), draft.dGate.Ptr(), draft.dKCache.Ptr(), draft.dVCache.Ptr(), draft.dAttnOut.Ptr(), draft.dSlotIDs.Ptr(), draft.dPosIDs.Ptr(),
			int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(1), int32(0), int32(seq)))
		invariantCheck(t, draft.launchLinear(&l.OProj, draft.dAttnOut, draft.dMixOut, batch, false))
		residual()
		rms(draft.dHidden, l.PostNorm, draft.dNormed, batch)
		invariantCheck(t, draft.launchLinear(&l.GateProj, draft.dNormed, draft.dMLPGate, batch, false))
		invariantCheck(t, draft.launchLinear(&l.UpProj, draft.dNormed, draft.dMLPUp, batch, true))
		invariantCheck(t, draft.launchSwiGLU(draft.dMLPGate, draft.dMLPUp, batch*inter))
		invariantCheck(t, draft.launchLinear(&l.DownProj, draft.dMLPGate, draft.dMixOut, batch, false))
		residual()
		rms(draft.dHidden, finalNorm, draft.dNormed, batch)
		invariantCheck(t, draft.launchDecodeLMHead(batch))
		invariantCheck(t, draft.k.argmax.Grid(batch, 1, 1).Block(256, 1, 1).On(stream).Launch(
			draft.dLogits.Ptr(), draft.dOutTokens.Ptr(), int32(vocab)))
	}

	lengths := []int{37, 42, 39, 40, 36, 41, 42}
	prompts, offsets := make([][]int32, batch), make([]int, batch)
	total := 0
	for row, n := range lengths {
		offsets[row], total = total, total+n
		prompts[row] = make([]int32, n)
		for pos := range prompts[row] {
			prompts[row][pos] = int32((3137*pos + 5219*row + 9271) % vocab)
		}
	}
	tokens, err := target.PrefillBatch(slotIDs, prompts)
	invariantCheck(t, err)
	rms(target.dPrefillHidden, target.weights.FinalNorm, target.dPrefillNormed, uint32(total))
	// Seed the draft at position i-1 using token i and target hidden i-1.
	// Ragged padding writes only reserved last-position rows, cleared below.
	for pos := 1; pos < slices.Max(lengths); pos++ {
		ts, ps := make([]int32, batch), make([]int32, batch)
		for row, n := range lengths {
			i := offsets[row] + min(pos-1, n-1)
			invariantCheck(t, previous.Slice(row*h, (row+1)*h).CopyDeviceToDeviceAsync(target.dPrefillNormed.Slice(i*h, (i+1)*h), stream))
			ps[row] = seq - 1
			if pos < n {
				ts[row], ps[row] = prompts[row][pos], int32(pos-1)
			}
		}
		advance(ts, ps, false)
	}
	for row, slot := range slotIDs {
		i := offsets[row] + lengths[row] - 1
		invariantCheck(t, previous.Slice(row*h, (row+1)*h).CopyDeviceToDeviceAsync(target.dPrefillNormed.Slice(i*h, (i+1)*h), stream))
		last := (int(slot)*seq + seq - 1) * kv
		invariantCheck(t, draft.dKCache.Slice(last, last+kv).MemsetAsync(0, stream))
		invariantCheck(t, draft.dVCache.Slice(last, last+kv).MemsetAsync(0, stream))
	}
	invariantCheck(t, stream.Synchronize(ctx))

	return m7DraftFixture{target, draft, previous, slotIDs, tokens, lengths, advance}
}
