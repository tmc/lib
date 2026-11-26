//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func requireNativeMTPPair(t *testing.T) {
	t.Helper()
	if os.Getenv("QWEN35_MTP_PAIR_NATIVE") != "1" {
		t.Skip("set QWEN35_MTP_PAIR_NATIVE=1 inside the GPU lease")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("native MTP pair block needs gpu-lock")
	}
}

func newMTPPairEngine(t *testing.T, cfg *Config, stateBytes int) (*Engine, mtpPairProjections) {
	t.Helper()
	return newMTPPairEngineSource(t, cfg, stateBytes, "")
}

func newMTPPairEngineSource(t *testing.T, cfg *Config, stateBytes int, extra string) (*Engine, mtpPairProjections) {
	t.Helper()
	if cfg.NumLinearAttnLayers() == 0 || cfg.NumFullAttnLayers() == 0 || cfg.LinearValueDim() == 0 {
		t.Fatal("pair block fixture needs nonempty hybrid scratch")
	}
	dev, err := cuda.NewDevice(0)
	invariantCheck(t, err)
	e := &Engine{dev: dev, cfg: cfg, opts: EngineOptions{MaxBatch: 2, MaxSeqLen: 4}}
	t.Cleanup(e.Close)
	e.stream, err = dev.NewStream()
	invariantCheck(t, err)
	opts := []nvrtc.Option{nvrtc.WithName("qwen35_mtp_pair.cu"), nvrtc.WithDeviceArch(dev)}
	if stateBytes == 2 {
		opts = append(opts, nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
	}
	code, err := nvrtc.Compile(KernelSourceCUDA+mtpPairKernelSourceCUDA+extra, opts...)
	invariantCheck(t, err)
	kind := nvrtc.OutputPTX
	if len(code.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	e.mod, _, err = code.LoadOwnedOutput(dev, kind)
	invariantCheck(t, err)
	invariantCheck(t, e.resolveKernels())
	invariantCheck(t, e.allocScratchAndCaches(stateBytes))
	p, err := resolveMTPPairProjections(e.mod)
	invariantCheck(t, err)
	return e, p
}

func mtpPairTestConfig() *Config {
	return &Config{
		HiddenSize: 512, IntermediateSize: 528, VocabSize: 32,
		// Allocate real hybrid scratch even when a test launches only
		// one block. The device allocator rejects zero-sized buffers.
		NumHiddenLayers: 2, LayerTypes: []string{"linear_attention", "full_attention"},
		NumAttentionHeads: 2, NumKeyValueHeads: 1, HeadDim: 256,
		AttnOutputGate: true, PartialRotaryFactor: 0.5, RopeTheta: 10000,
		RMSNormEps: 1e-6, LinearConvKernelDim: 4,
		LinearKeyHeadDim: 128, LinearValueHeadDim: 128,
		LinearNumKeyHeads: 1, LinearNumValueHeads: 2,
	}
}

func TestNativeMTPPairAttentionBits(t *testing.T) {
	requireNativeMTPPair(t)
	e, p := newMTPPairEngine(t, mtpPairTestConfig(), 4)
	for _, format := range []QuantFormat{QuantFP8Block, QuantBF16} {
		t.Run(format.String(), func(t *testing.T) {
			testMTPPairAttention(t, e, p, format)
		})
	}
}

type mtpPairBlockFixture struct {
	values func(int) []float32
	norm   func(int) cuda.Slice[float32]
	weight func(QuantFormat, int, int) GPUWeight
}

func newMTPPairBlockFixture(t *testing.T, e *Engine) mtpPairBlockFixture {
	t.Helper()
	rng := rand.New(rand.NewPCG(16, 29))
	values := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.IntN(2049)-1024) / 2048
		}
		return x
	}
	norm := func(n int) cuda.Slice[float32] {
		d := invariantAllocation[float32](t, e.dev, n)
		invariantCheck(t, d.CopyFromHost(values(n)))
		return d
	}
	weight := func(format QuantFormat, r, c int) GPUWeight {
		w := GPUWeight{Format: format, Rows: r, Cols: c}
		data := make([]byte, r*c)
		if format == QuantFP8Block {
			for i := range data {
				data[i] = byte(rng.IntN(48)+24) | byte(rng.IntN(2)<<7)
			}
			w.ScaleCols = ceilDiv(c, 128)
			scales := make([]float32, ceilDiv(r, 128)*w.ScaleCols)
			for i := range scales {
				scales[i] = float32(rng.IntN(7)+1) / 64
			}
			w.BlockScales = invariantAllocation[float32](t, e.dev, len(scales))
			invariantCheck(t, w.BlockScales.CopyFromHost(scales))
		} else if format == QuantFP8Tensor {
			for i := range data {
				data[i] = byte(rng.IntN(48)+24) | byte(rng.IntN(2)<<7)
			}
			w.ScaleScalar = 0.125
		} else if format == QuantNVFP4 {
			data = make([]byte, r*c/2)
			for i := range data {
				data[i] = byte(rng.IntN(256))
			}
			scales := make([]byte, r*c/16)
			for i := range scales {
				scales[i] = byte(rng.IntN(24) + 24)
			}
			w.FP4Scales = invariantAllocation[byte](t, e.dev, len(scales))
			invariantCheck(t, w.FP4Scales.CopyFromHost(scales))
			w.ScaleScalar = 0.125
		} else {
			data = make([]byte, r*c*2)
			for i, v := range values(r * c) {
				binary.LittleEndian.PutUint16(data[2*i:], F32ToBF16(v))
			}
		}
		w.Data = invariantAllocation[byte](t, e.dev, len(data))
		invariantCheck(t, w.Data.CopyFromHost(data))
		return w
	}
	return mtpPairBlockFixture{values: values, norm: norm, weight: weight}
}

func (f mtpPairBlockFixture) attention(c *Config, format, mlp QuantFormat) GPULayerWeights {
	h, inter := c.HiddenSize, c.IntermediateSize
	q, kv := c.NumAttentionHeads*c.HeadDim, c.NumKeyValueHeads*c.HeadDim
	norm := f.norm
	weight := func(r, col int) GPUWeight { return f.weight(format, r, col) }
	return GPULayerWeights{
		InputNorm: norm(h), PostNorm: norm(h), QNorm: norm(c.HeadDim), KNorm: norm(c.HeadDim),
		QProj: weight(2*q, h), KProj: weight(kv, h), VProj: weight(kv, h), OProj: weight(h, q),
		GateProj: f.weight(mlp, inter, h), UpProj: f.weight(mlp, inter, h), DownProj: f.weight(mlp, h, inter),
	}
}

func testMTPPairAttention(t *testing.T, e *Engine, p mtpPairProjections, format QuantFormat) {
	t.Helper()
	f := newMTPPairBlockFixture(t, e)
	values := f.values
	c := e.cfg
	h, kv := c.HiddenSize, c.NumKeyValueHeads*c.HeadDim
	weights := f.attention(c, format, format)
	lw := &weights
	x0, x1, replacement := values(h), values(h), values(h)
	initialK, initialV := make([]uint16, e.dKCache.Len()), make([]uint16, e.dVCache.Len())
	for i := range initialK {
		initialK[i] = F32ToBF16(values(1)[0])
		initialV[i] = F32ToBF16(values(1)[0])
	}
	reset := func() {
		invariantCheck(t, e.dKCache.CopyFromHost(initialK))
		invariantCheck(t, e.dVCache.CopyFromHost(initialV))
	}
	cache := func() (k, v []uint16) {
		k = make([]uint16, e.dKCache.Len())
		v = make([]uint16, e.dVCache.Len())
		invariantCheck(t, e.dKCache.CopyToHost(k))
		invariantCheck(t, e.dVCache.CopyToHost(v))
		return k, v
	}
	requireCache := func(phase string, wantK, wantV []uint16) {
		k, v := cache()
		if !slices.Equal(k, wantK) || !slices.Equal(v, wantV) {
			t.Fatalf("%s cache differs from ordinary B1", phase)
		}
	}
	b1 := func(input []float32, pos int32) []float32 {
		invariantCheck(t, e.dHidden.Slice(0, h).CopyFromHostAsync(input, e.stream))
		invariantCheck(t, e.dSlotIDs.Slice(0, 1).CopyFromHostAsync([]int32{1}, e.stream))
		invariantCheck(t, e.dPosIDs.Slice(0, 1).CopyFromHostAsync([]int32{pos}, e.stream))
		invariantCheck(t, e.k.rmsnormGemma.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), lw.InputNorm.Ptr(), e.dNormed.Ptr(), int32(h), c.RMSNormEps,
		))
		invariantCheck(t, e.launchDecodeAttention(lw, 1, 1, 0, e.dKCache, e.dVCache))
		invariantCheck(t, e.k.residualAdd.Grid(uint32(ceilDiv(h, 256)), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(h),
		))
		invariantCheck(t, e.launchDecodeMLP(lw, 1))
		out := make([]float32, h)
		invariantCheck(t, e.dHidden.Slice(0, h).CopyToHostAsync(out, e.stream))
		invariantCheck(t, e.stream.Synchronize(context.Background()))
		return out
	}
	const first = 1
	reset()
	wantFirst := b1(x0, first)
	firstK, firstV := cache()
	wantSecond := b1(x1, first+1)
	bothK, bothV := cache()
	reset()
	b1(x0, first)
	wantReplacement := b1(replacement, first+1)
	newK, newV := cache()
	reset()

	savedK := invariantAllocation[uint16](t, e.dev, kv)
	savedV := invariantAllocation[uint16](t, e.dev, kv)
	invariantCheck(t, e.dHidden.CopyFromHostAsync(append(slices.Clone(x0), x1...), e.stream))
	state, err := e.launchMTPPairAttention(p, lw, 0, 1, first, savedK, savedV)
	invariantCheck(t, err)
	out := make([]float32, 2*h)
	invariantCheck(t, e.dHidden.CopyToHostAsync(out, e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	compareProjectionRow(t, out[:h], wantFirst, 2, 0)
	compareProjectionRow(t, out[h:], wantSecond, 2, 1)
	requireCache("accepted", bothK, bothV)

	invariantCheck(t, state.reject(e.stream))
	invariantCheck(t, e.stream.Synchronize(context.Background()))
	requireCache("rejected", firstK, firstV)
	next := b1(replacement, first+1)
	compareProjectionRow(t, next, wantReplacement, 1, 0)
	requireCache("replacement", newK, newV)
}
