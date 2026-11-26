//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func TestNativeMTPPairDeltaNetBits(t *testing.T) {
	requireNativeMTPPair(t)
	for _, tc := range []struct {
		format     QuantFormat
		stateBytes int
	}{
		{QuantFP8Block, 2},
		{QuantBF16, 4},
	} {
		t.Run(tc.format.String(), func(t *testing.T) {
			c := mtpPairTestConfig()
			c.NumHiddenLayers = 2
			c.LayerTypes = []string{"linear_attention", "linear_attention"}
			c.LinearConvKernelDim = 4
			c.LinearKeyHeadDim, c.LinearValueHeadDim = 128, 128
			c.LinearNumKeyHeads, c.LinearNumValueHeads = 1, 2
			e, p := newMTPPairEngine(t, c, tc.stateBytes)
			testMTPPairDelta(t, e, p, tc.format, tc.stateBytes)
		})
	}
}

func (f mtpPairBlockFixture) delta(c *Config, format QuantFormat) GPULayerWeights {
	h, inter := c.HiddenSize, c.IntermediateSize
	conv, val, heads := c.LinearConvDim(), c.LinearValueDim(), c.LinearNumValueHeads
	norm := f.norm
	weight := func(r, col int) GPUWeight { return f.weight(format, r, col) }
	return GPULayerWeights{
		IsLinear: true, InputNorm: norm(h), PostNorm: norm(h),
		InProjQKV: weight(conv, h), InProjZ: weight(val, h),
		InProjA: f.weight(QuantBF16, heads, h), InProjB: f.weight(QuantBF16, heads, h),
		Conv1DW: norm(conv * c.LinearConvKernelDim), ALog: norm(heads), DtBias: norm(heads),
		LinearNorm: norm(c.LinearValueHeadDim), OutProj: weight(h, val),
		GateProj: weight(inter, h), UpProj: weight(inter, h), DownProj: weight(h, inter),
	}
}

func testMTPPairDelta(t *testing.T, e *Engine, p mtpPairProjections, format QuantFormat, stateBytes int) {
	t.Helper()
	f := newMTPPairBlockFixture(t, e)
	values := f.values
	c := e.cfg
	h := c.HiddenSize
	weights := f.delta(c, format)
	lw := &weights
	x0, x1, replacement := values(h), values(h), values(h)
	initialConv := values(e.dConvState.Len())
	initialSSM := make([]byte, e.dSSMState.Len())
	for i, v := range values(len(initialSSM) / stateBytes) {
		if stateBytes == 2 {
			binary.LittleEndian.PutUint16(initialSSM[2*i:], F32ToBF16(v))
		} else {
			binary.LittleEndian.PutUint32(initialSSM[4*i:], math.Float32bits(v))
		}
	}
	reset := func() {
		invariantCheck(t, e.dConvState.CopyFromHost(initialConv))
		invariantCheck(t, e.dSSMState.CopyFromHost(initialSSM))
	}
	readState := func() ([]float32, []byte) {
		conv := make([]float32, e.dConvState.Len())
		ssm := make([]byte, e.dSSMState.Len())
		invariantCheck(t, e.dConvState.CopyToHost(conv))
		invariantCheck(t, e.dSSMState.CopyToHost(ssm))
		return conv, ssm
	}
	requireState := func(phase string, wantConv []float32, wantSSM []byte) {
		t.Helper()
		conv, ssm := readState()
		compareProjectionRow(t, conv, wantConv, 1, 0)
		if !slices.Equal(ssm, wantSSM) {
			t.Fatalf("%s SSM differs from ordinary B1", phase)
		}
	}
	const slot, layer = 1, 1
	lin := c.NumLinearAttnLayers()
	b1 := func(input []float32) []float32 {
		invariantCheck(t, e.dHidden.Slice(0, h).CopyFromHostAsync(input, e.stream))
		invariantCheck(t, e.dSlotIDs.Slice(0, 1).CopyFromHostAsync([]int32{slot}, e.stream))
		invariantCheck(t, e.k.rmsnormGemma.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), lw.InputNorm.Ptr(), e.dNormed.Ptr(), int32(h), c.RMSNormEps,
		))
		invariantCheck(t, e.launchLinear(&lw.InProjQKV, e.dNormed, e.dQKV, 1, false))
		invariantCheck(t, e.launchLinear(&lw.InProjZ, e.dNormed, e.dZ, 1, true))
		invariantCheck(t, e.launchDeltaProjections(lw, 1))
		invariantCheck(t, e.launchDecodeDeltaState(lw, 1, lin, layer, e.dSlotIDs, e.dQKV, e.dZ, e.dA, e.dB, e.dGDNOut))
		invariantCheck(t, e.launchLinear(&lw.OutProj, e.dGDNOut, e.dMixOut, 1, false))
		invariantCheck(t, e.k.residualAdd.Grid(uint32(ceilDiv(h, 256)), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(h),
		))
		invariantCheck(t, e.launchDecodeMLP(lw, 1))
		out := make([]float32, h)
		invariantCheck(t, e.dHidden.Slice(0, h).CopyToHostAsync(out, e.stream))
		invariantCheck(t, e.stream.Synchronize(context.Background()))
		return out
	}
	reset()
	wantFirst := b1(x0)
	firstConv, firstSSM := readState()
	wantSecond := b1(x1)
	bothConv, bothSSM := readState()
	reset()
	b1(x0)
	wantReplacement := b1(replacement)
	newConv, newSSM := readState()
	reset()
	savedConv := invariantAllocation[float32](t, e.dev, e.convSlotStride/lin)
	savedSSM := invariantAllocation[byte](t, e.dev, e.ssmSlotBytes/lin)
	invariantCheck(t, e.dHidden.CopyFromHostAsync(append(slices.Clone(x0), x1...), e.stream))
	state, err := e.launchMTPPairDelta(p, lw, layer, slot, savedConv, savedSSM)
	invariantCheck(t, err)
	out := make([]float32, 2*h)
	invariantCheck(t, e.dHidden.CopyToHostAsync(out, e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	compareProjectionRow(t, out[:h], wantFirst, 2, 0)
	compareProjectionRow(t, out[h:], wantSecond, 2, 1)
	requireState("accepted", bothConv, bothSSM)

	invariantCheck(t, state.reject(e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	requireState("rejected", firstConv, firstSSM)
	next := b1(replacement)
	compareProjectionRow(t, next, wantReplacement, 1, 0)
	requireState("replacement", newConv, newSSM)
}
