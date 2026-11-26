//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestM7PairedHybridTarget(t *testing.T) {
	if os.Getenv("QWEN35_M7_HYBRID_PROBE") != "1" {
		t.Skip("set QWEN35_M7_HYBRID_PROBE=1 inside the GPU lease")
	}
	const batch, slots, seq = 7, 8, 16
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, dev.Close()) })
	stream, err := dev.NewStream()
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, stream.Close()) })
	code, err := nvrtc.Compile(KernelSourceCUDA+m7DualFP8ProbeCUDA+m7DualBF16HeadProbeCUDA,
		nvrtc.WithName("qwen35_m7_hybrid.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, _, err := code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	t.Cleanup(func() { invariantCheck(t, mod.Close()) })
	fp8, err := mod.Function("qwen35_m7_dual_fp8_probe")
	invariantCheck(t, err)
	head, err := mod.Function("qwen35_m7_dual_bf16_head_probe")
	invariantCheck(t, err)

	c := &Config{
		HiddenSize: 256, IntermediateSize: 384, VocabSize: 145,
		NumHiddenLayers: 4, LayerTypes: []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"},
		NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 256,
		AttnOutputGate: true, PartialRotaryFactor: .25, RopeTheta: 10000, RMSNormEps: 1e-6,
		LinearConvKernelDim: 4, LinearNumKeyHeads: 1, LinearNumValueHeads: 2,
		LinearKeyHeadDim: 128, LinearValueHeadDim: 128,
	}
	h, inter, vocab := c.HiddenSize, c.IntermediateSize, c.VocabSize
	conv, gd := c.LinearConvDim(), c.LinearValueDim()
	q, kv := c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
	rng := rand.New(rand.NewPCG(46, 71))
	random := func() float32 { return (rng.Float32() - .5) * .4 }
	floats := func(n int) cuda.Slice[float32] {
		v := make([]float32, n)
		for i := range v {
			v[i] = random()
		}
		d := invariantAllocation[float32](t, dev, n)
		invariantCheck(t, d.CopyFromHost(v))
		return d
	}
	weight := func(rows, cols int, format QuantFormat) GPUWeight {
		w := GPUWeight{Format: format, Rows: rows, Cols: cols}
		data := make([]byte, rows*cols)
		if format == QuantBF16 {
			data = make([]byte, 2*rows*cols)
			for i := 0; i < len(data); i += 2 {
				binary.LittleEndian.PutUint16(data[i:], F32ToBF16(random()))
			}
		} else {
			for i := range data {
				data[i] = EncodeFP8E4M3(random())
			}
			w.ScaleCols = cols / 128
			scales := make([]float32, (rows+127)/128*w.ScaleCols)
			for i := range scales {
				scales[i] = .2 + random()/2
			}
			w.BlockScales = invariantAllocation[float32](t, dev, len(scales))
			invariantCheck(t, w.BlockScales.CopyFromHost(scales))
		}
		w.Data = invariantAllocation[byte](t, dev, len(data))
		invariantCheck(t, w.Data.CopyFromHost(data))
		return w
	}
	embedding := make([]uint16, vocab*h)
	for i := range embedding {
		embedding[i] = F32ToBF16(random())
	}
	w := &GPUModelWeights{
		EmbedTokens: invariantAllocation[uint16](t, dev, len(embedding)),
		Layers:      make([]GPULayerWeights, c.NumHiddenLayers),
		FinalNorm:   floats(h), LMHead: weight(vocab, h, QuantBF16),
	}
	invariantCheck(t, w.EmbedTokens.CopyFromHost(embedding))
	for i := range w.Layers {
		l := &w.Layers[i]
		l.InputNorm, l.PostNorm = floats(h), floats(h)
		l.GateProj, l.UpProj, l.DownProj = weight(inter, h, QuantFP8Block), weight(inter, h, QuantFP8Block), weight(h, inter, QuantFP8Block)
		l.IsLinear = c.LayerTypes[i] == "linear_attention"
		if l.IsLinear {
			l.InProjQKV, l.InProjZ, l.OutProj = weight(conv, h, QuantFP8Block), weight(gd, h, QuantFP8Block), weight(h, gd, QuantFP8Block)
			v := c.LinearNumValueHeads
			l.InProjA, l.InProjB = weight(v, h, QuantBF16), weight(v, h, QuantBF16)
			l.Conv1DW, l.ALog, l.DtBias, l.LinearNorm = floats(conv*4), floats(v), floats(v), floats(c.LinearValueHeadDim)
		} else {
			l.QProj, l.KProj = weight(2*q, h, QuantFP8Block), weight(kv, h, QuantFP8Block)
			l.VProj, l.OProj = weight(kv, h, QuantFP8Block), weight(h, q, QuantFP8Block)
			l.QNorm, l.KNorm = floats(c.HeadDim), floats(c.HeadDim)
		}
	}
	slotIDs := []int32{5, 3, 0, 7, 6, 1, 2}
	newEngine := func() *Engine {
		e := &Engine{cfg: c, opts: EngineOptions{MaxBatch: slots, MaxSeqLen: seq}, weights: w, dev: dev, stream: stream, mod: mod}
		t.Cleanup(func() {
			e.weights, e.dev, e.stream, e.mod = nil, nil, nil, nil
			e.Close()
		})
		invariantCheck(t, e.resolveKernels())
		invariantCheck(t, e.allocScratchAndCaches(2))
		invariantCheck(t, e.dSlotIDs.Slice(0, batch).CopyFromHost(slotIDs))
		return e
	}
	r0, r1, p0, p1 := newEngine(), newEngine(), newEngine(), newEngine()
	initialK, initialV := make([]uint16, r0.dKCache.Len()), make([]uint16, r0.dVCache.Len())
	for i := range initialK {
		initialK[i], initialV[i] = F32ToBF16(random()), F32ToBF16(random())
	}
	for _, e := range []*Engine{r0, r1, p0, p1} {
		invariantCheck(t, e.dKCache.CopyFromHost(initialK))
		invariantCheck(t, e.dVCache.CopyFromHost(initialV))
	}
	pos := []int32{1, 4, 7, 3, 8, 5, 9}
	first := []int32{1, 12, 23, 34, 45, 56, 67}
	testM7HybridTarget(t, [4]*Engine{r0, r1, p0, p1}, fp8, head, slotIDs, first, pos)
}

// testM7HybridTarget compares two complete target waves and mixed commit.
func testM7HybridTarget(t *testing.T, engines [4]*Engine, fp8, head *cuda.Kernel, slotIDs, first, pos0 []int32) {
	t.Helper()
	const batch = 7
	r0, r1, p0, p1 := engines[0], engines[1], engines[2], engines[3]
	c, seq, stream := r0.cfg, r0.opts.MaxSeqLen, r0.stream
	h, vocab := c.HiddenSize, c.VocabSize
	kv := c.NumKeyValueHeads * c.HeadDim
	nLin, nFull := c.NumLinearAttnLayers(), c.NumFullAttnLayers()
	pos1 := make([]int32, batch)
	for i := range pos0 {
		pos1[i] = pos0[i] + 1
	}
	accepted := [batch]bool{true, false, false, true, false, false, true}
	input := func(e *Engine, tokens, positions []int32) {
		invariantCheck(t, e.dTokenIDs.Slice(0, batch).CopyFromHostAsync(tokens, stream))
		invariantCheck(t, e.dPosIDs.Slice(0, batch).CopyFromHostAsync(positions, stream))
	}
	copyConv := func(dst, src *Engine, lo, hi int) {
		invariantCheck(t, dst.dConvState.Slice(lo, hi).CopyDeviceToDeviceAsync(src.dConvState.Slice(lo, hi), stream))
	}
	copySSM := func(dst, src *Engine, lo, hi int) {
		invariantCheck(t, dst.dSSMState.Slice(lo, hi).CopyDeviceToDeviceAsync(src.dSSMState.Slice(lo, hi), stream))
	}
	copyKV := func(dst, src *Engine, lo, hi int) {
		invariantCheck(t, dst.dKCache.Slice(lo, hi).CopyDeviceToDeviceAsync(src.dKCache.Slice(lo, hi), stream))
		invariantCheck(t, dst.dVCache.Slice(lo, hi).CopyDeviceToDeviceAsync(src.dVCache.Slice(lo, hi), stream))
	}
	input(r0, first, pos0)
	invariantCheck(t, r0.launchForwardGraphBody(batch))
	copyConv(r1, r0, 0, r0.dConvState.Len())
	copySSM(r1, r0, 0, r0.dSSMState.Len())
	copyKV(r1, r0, 0, r0.dKCache.Len())
	invariantCheck(t, stream.Synchronize(context.Background()))
	proposed := m7HybridRead(t, r0.dOutTokens.Slice(0, batch))
	for row := range proposed {
		if !accepted[row] {
			proposed[row] = (proposed[row] + 1) % int32(vocab)
		}
	}
	input(r1, proposed, pos1)
	invariantCheck(t, r1.launchForwardGraphBody(batch))

	pairedM7Hybrid(t, p0, p1, fp8, head, first, proposed, pos0, pos1, func(lin int) {
		for _, slot := range slotIDs {
			cw, sw := p0.convSlotStride/nLin, p0.ssmSlotBytes/nLin
			cs, ss := (int(slot)*nLin+lin)*cw, (int(slot)*nLin+lin)*sw
			copyConv(p1, p0, cs, cs+cw)
			copySSM(p1, p0, ss, ss+sw)
		}
	}, func(full int) {
		for row, slot := range slotIDs {
			start := ((int(slot)*nFull+full)*seq + int(pos0[row])) * kv
			copyKV(p1, p0, start, start+kv)
		}
	})

	check := func(got, want *Engine) []int32 {
		t.Helper()
		for _, pair := range [][2]cuda.Slice[float32]{{got.dLogits.Slice(0, batch*vocab), want.dLogits.Slice(0, batch*vocab)},
			{got.dNormed.Slice(0, batch*h), want.dNormed.Slice(0, batch*h)}, {got.dConvState, want.dConvState}} {
			x, y := m7HybridRead(t, pair[0]), m7HybridRead(t, pair[1])
			for i := range x {
				if math.Float32bits(x[i]) != math.Float32bits(y[i]) {
					t.Fatalf("FP32 buffer length %d index %d: %08x vs %08x", len(x), i, math.Float32bits(x[i]), math.Float32bits(y[i]))
				}
			}
		}
		if !slices.Equal(m7HybridRead(t, got.dSSMState), m7HybridRead(t, want.dSSMState)) ||
			!slices.Equal(m7HybridRead(t, got.dKCache), m7HybridRead(t, want.dKCache)) ||
			!slices.Equal(m7HybridRead(t, got.dVCache), m7HybridRead(t, want.dVCache)) {
			t.Fatal("recurrent or KV state differs")
		}
		x := m7HybridRead(t, got.dOutTokens.Slice(0, batch))
		if !slices.Equal(x, m7HybridRead(t, want.dOutTokens.Slice(0, batch))) {
			t.Fatal("target tokens differ")
		}
		return x
	}
	next0 := check(p0, r0)
	next1 := check(p1, r1)
	positions := slices.Clone(pos1)
	tokens := slices.Clone(next0)
	conv0, conv1 := m7HybridRead(t, r0.dConvState), m7HybridRead(t, r1.dConvState)
	ssm0, ssm1 := m7HybridRead(t, r0.dSSMState), m7HybridRead(t, r1.dSSMState)
	k0, k1 := m7HybridRead(t, r0.dKCache), m7HybridRead(t, r1.dKCache)
	v0, v1 := m7HybridRead(t, r0.dVCache), m7HybridRead(t, r1.dVCache)
	// Compare the actual first target decisions before selecting state.
	for row := range accepted {
		if keep := next0[row] == proposed[row]; keep != accepted[row] {
			t.Fatalf("row %d: acceptance %t, want %t", row, keep, accepted[row])
		}
		if !accepted[row] {
			continue
		}
		slot := int(slotIDs[row])
		positions[row]++
		tokens[row] = next1[row]
		cs, ce := slot*p0.convSlotStride, (slot+1)*p0.convSlotStride
		ss, se := slot*p0.ssmSlotBytes, (slot+1)*p0.ssmSlotBytes
		if slices.Equal(conv0[cs:ce], conv1[cs:ce]) || slices.Equal(ssm0[ss:se], ssm1[ss:se]) {
			t.Fatalf("slot %d fixture did not distinguish recurrent states", slot)
		}
		copyConv(p0, p1, cs, ce)
		copySSM(p0, p1, ss, se)
		copy(conv0[cs:ce], conv1[cs:ce])
		copy(ssm0[ss:se], ssm1[ss:se])
		for layer := 0; layer < nFull; layer++ {
			k := ((slot*nFull+layer)*seq + int(pos1[row])) * kv
			if slices.Equal(k0[k:k+kv], k1[k:k+kv]) || slices.Equal(v0[k:k+kv], v1[k:k+kv]) {
				t.Fatalf("slot %d fixture did not distinguish tentative KV", slot)
			}
			copyKV(p0, p1, k, k+kv)
			copy(k0[k:k+kv], k1[k:k+kv])
			copy(v0[k:k+kv], v1[k:k+kv])
		}
	}
	invariantCheck(t, stream.Synchronize(context.Background()))
	for i, x := range m7HybridRead(t, p0.dConvState) {
		if math.Float32bits(x) != math.Float32bits(conv0[i]) {
			t.Fatalf("committed conv state[%d] differs", i)
		}
	}
	if !slices.Equal(m7HybridRead(t, p0.dSSMState), ssm0) ||
		!slices.Equal(m7HybridRead(t, p0.dKCache), k0) || !slices.Equal(m7HybridRead(t, p0.dVCache), v0) {
		t.Fatal("mixed commit differs from host-selected state")
	}
	invariantCheck(t, r0.dConvState.CopyFromHost(conv0))
	invariantCheck(t, r0.dSSMState.CopyFromHost(ssm0))
	invariantCheck(t, r0.dKCache.CopyFromHost(k0))
	invariantCheck(t, r0.dVCache.CopyFromHost(v0))
	input(r0, tokens, positions)
	input(p0, tokens, positions)
	invariantCheck(t, r0.launchForwardGraphBody(batch))
	invariantCheck(t, p0.launchForwardGraphBody(batch))
	invariantCheck(t, stream.Synchronize(context.Background()))
	check(p0, r0)
	t.Logf("packed width %d: two exact target waves, three accepts, four rejects, exact continuation", batch)
}

// pairedM7Hybrid runs two layer-major waves. The callbacks either copy the
// first state to a distinct bank or snapshot it before shared-bank reuse.
func pairedM7Hybrid(t *testing.T, p0, p1 *Engine, fp8, head *cuda.Kernel, first, proposed, pos0, pos1 []int32,
	firstDelta, firstKV func(int),
) {
	t.Helper()
	const batch = 7
	c, w, seq, stream := p0.cfg, p0.weights, p0.opts.MaxSeqLen, p0.stream
	h, inter, vocab := c.HiddenSize, c.IntermediateSize, c.VocabSize
	conv := c.LinearConvDim()
	nLin, nFull := c.NumLinearAttnLayers(), c.NumFullAttnLayers()
	input := func(e *Engine, ts, ps []int32) {
		invariantCheck(t, e.dTokenIDs.Slice(0, batch).CopyFromHostAsync(ts, stream))
		invariantCheck(t, e.dPosIDs.Slice(0, batch).CopyFromHostAsync(ps, stream))
	}

	input(p0, first, pos0)
	input(p1, proposed, pos1)
	both := []*Engine{p0, p1}
	norm := func(e *Engine, w cuda.Slice[float32]) {
		invariantCheck(t, e.k.rmsnormGemma.Grid(batch, 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dHidden.Ptr(), w.Ptr(), e.dNormed.Ptr(), int32(h), c.RMSNormEps))
	}
	residual := func(e *Engine) {
		invariantCheck(t, e.k.residualAdd.Grid((uint32(batch*h)+255)/256, 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(batch*h)))
	}
	dual := func(w *GPUWeight, src0, src1, dst0, dst1 cuda.Slice[float32], convert bool) {
		if convert {
			invariantCheck(t, p0.convertXF32ToF16Pad8(src0, w.Cols, batch))
			invariantCheck(t, p1.convertXF32ToF16Pad8(src1, w.Cols, batch))
		}
		invariantCheck(t, fp8.Grid(uint32((w.Rows+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), p0.dXF16.Ptr(), p1.dXF16.Ptr(), dst0.Ptr(), dst1.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(w.ScaleCols)))
	}
	for _, e := range both {
		invariantCheck(t, e.k.embedGather.Grid((uint32(h)+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
			w.EmbedTokens.Ptr(), e.dTokenIDs.Ptr(), e.dHidden.Ptr(), int32(h), int32(batch)))
	}
	lin, full := 0, 0
	for i := range w.Layers {
		l := &w.Layers[i]
		for _, e := range both {
			norm(e, l.InputNorm)
		}
		if l.IsLinear {
			dual(&l.InProjQKV, p0.dNormed, p1.dNormed, p0.dQKV, p1.dQKV, true)
			dual(&l.InProjZ, p0.dNormed, p1.dNormed, p0.dZ, p1.dZ, false)
			for _, e := range both {
				invariantCheck(t, e.launchDeltaProjections(l, batch))
				invariantCheck(t, e.k.gdnConv1DSiLU.Grid((uint32(conv)+255)/256, batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dConvState.Ptr(), l.Conv1DW.Ptr(), e.dSlotIDs.Ptr(),
					int32(nLin), int32(lin), int32(conv), int32(batch)))
				invariantCheck(t, e.k.gdnRecurrenceNorm.Grid(uint32(c.LinearNumValueHeads), batch, 1).Block(128, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dZ.Ptr(), e.dA.Ptr(), e.dB.Ptr(), l.ALog.Ptr(), l.DtBias.Ptr(), l.LinearNorm.Ptr(),
					e.dSSMState.Ptr(), e.dGDNOut.Ptr(), e.dSlotIDs.Ptr(), int32(nLin), int32(lin),
					int32(c.LinearNumKeyHeads), int32(c.LinearNumValueHeads), c.RMSNormEps))
				if e == p0 {
					firstDelta(lin)
				}
			}
			dual(&l.OutProj, p0.dGDNOut, p1.dGDNOut, p0.dMixOut, p1.dMixOut, true)
			lin++
		} else {
			dual(&l.QProj, p0.dNormed, p1.dNormed, p0.dQKV, p1.dQKV, true)
			dual(&l.KProj, p0.dNormed, p1.dNormed, p0.dK, p1.dK, false)
			dual(&l.VProj, p0.dNormed, p1.dNormed, p0.dV, p1.dV, false)
			for _, e := range both {
				invariantCheck(t, e.k.attnQKNormRoPEKV.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQKV.Ptr(), e.dK.Ptr(), e.dV.Ptr(), l.QNorm.Ptr(), l.KNorm.Ptr(), e.dQ.Ptr(), e.dGate.Ptr(),
					e.dKCache.Ptr(), e.dVCache.Ptr(), e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(nFull), int32(full), int32(seq),
					int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps))
				invariantCheck(t, e.k.attnDecodeGated.Grid(uint32(c.NumAttentionHeads), batch, 1).Block(256, 1, 1).On(stream).Launch(
					e.dQ.Ptr(), e.dGate.Ptr(), e.dKCache.Ptr(), e.dVCache.Ptr(), e.dAttnOut.Ptr(), e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads), int32(nFull), int32(full), int32(seq)))
				if e == p0 {
					firstKV(full)
				}
			}
			dual(&l.OProj, p0.dAttnOut, p1.dAttnOut, p0.dMixOut, p1.dMixOut, true)
			full++
		}
		for _, e := range both {
			residual(e)
			norm(e, l.PostNorm)
		}
		dual(&l.GateProj, p0.dNormed, p1.dNormed, p0.dMLPGate, p1.dMLPGate, true)
		dual(&l.UpProj, p0.dNormed, p1.dNormed, p0.dMLPUp, p1.dMLPUp, false)
		for _, e := range both {
			invariantCheck(t, e.launchSwiGLU(e.dMLPGate, e.dMLPUp, batch*inter))
		}
		dual(&l.DownProj, p0.dMLPGate, p1.dMLPGate, p0.dMixOut, p1.dMixOut, true)
		for _, e := range both {
			residual(e)
		}
	}
	for _, e := range both {
		norm(e, w.FinalNorm)
		n := batch * h
		invariantCheck(t, e.k.f32ToBF16.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(stream).Launch(
			e.dNormed.Ptr(), e.dXF16.Ptr(), int32(n)))
	}
	invariantCheck(t, head.Grid(uint32((vocab+31)/32), 1, 1).Block(64, 1, 1).On(stream).Launch(
		w.LMHead.Data.Ptr(), p0.dXF16.Ptr(), p1.dXF16.Ptr(), p0.dLogits.Ptr(), p1.dLogits.Ptr(), int32(vocab), int32(h)))
	for _, e := range both {
		invariantCheck(t, e.k.argmax.Grid(batch, 1, 1).Block(256, 1, 1).On(stream).Launch(e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(vocab)))
	}
	invariantCheck(t, stream.Synchronize(context.Background()))
}

func m7HybridRead[T any](t *testing.T, d cuda.Slice[T]) []T {
	t.Helper()
	h := make([]T, d.Len())
	invariantCheck(t, d.CopyToHost(h))
	return h
}
