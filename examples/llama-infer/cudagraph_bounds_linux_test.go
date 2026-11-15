//go:build linux && !tpu

package main

import (
	"math"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudalock"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// TestDecodeGraphStepRejectsPosition checks that the graph step refuses a
// position outside the KV cache before it touches the device, so it needs no
// GPU: every argument the step would dereference is nil.
func TestDecodeGraphStepRejectsPosition(t *testing.T) {
	cfg := ModelConfig{MaxSeqLen: 32}
	for _, pos := range []int{-1, 32, 33, 1 << 20} {
		var g decodeGraph
		if _, err := g.step(nil, &cfg, nil, nil, nil, nil, nil, 0, pos, nil, nil); err == nil {
			t.Errorf("step(pos=%d) with MaxSeqLen %d: got nil error", pos, cfg.MaxSeqLen)
		}
		if g.exec != nil || g.replays != 0 {
			t.Errorf("step(pos=%d): captured or replayed (replays=%d)", pos, g.replays)
		}
	}
}

// TestDecodeGraphKVGuardPastMaxSeqLen steps the decode graph past
// cfg.MaxSeqLen into a KV cache allocated with guard rows beyond it. The
// guard rows are filled with a sentinel; a step at pos >= MaxSeqLen must be
// refused and leave them untouched. The rows below MaxSeqLen must have been
// overwritten, which shows the store and the readback both work.
func TestDecodeGraphKVGuardPastMaxSeqLen(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" && os.Getenv("LLAMA_SERVE_IKET_NATIVE") != "1" {
		t.Skip("native qualification pending: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	cfg := ModelConfig{
		HiddenSize:        128,
		IntermediateSize:  256,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		VocabSize:         64,
		MaxSeqLen:         32,
		RmsNormEps:        1e-5,
		RopeTheta:         10000.0,
		FuseEGraph:        true,
	}
	const guardRows = 3
	hd := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * hd
	kvDim := cfg.NumKeyValueHeads * hd

	mkHost := func(n int, scale float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(math.Sin(float64(i*7+seed))) * scale
		}
		return out
	}
	hostW := &ModelWeights{
		EmbedTokens: mkHost(cfg.VocabSize*cfg.HiddenSize, 0.05, 1),
		Norm:        mkHost(cfg.HiddenSize, 1.0, 2),
		LMHead:      mkHost(cfg.VocabSize*cfg.HiddenSize, 0.05, 3),
		Layers:      make([]LayerWeights, cfg.NumHiddenLayers),
	}
	for l := range hostW.Layers {
		hostW.Layers[l] = LayerWeights{
			InputNorm: mkHost(cfg.HiddenSize, 1.0, 10+l*10),
			PostNorm:  mkHost(cfg.HiddenSize, 1.0, 11+l*10),
			WQ:        mkHost(qDim*cfg.HiddenSize, 0.04, 12+l*10),
			WK:        mkHost(kvDim*cfg.HiddenSize, 0.04, 13+l*10),
			WV:        mkHost(kvDim*cfg.HiddenSize, 0.04, 14+l*10),
			WO:        mkHost(cfg.HiddenSize*qDim, 0.04, 15+l*10),
			WGate:     mkHost(cfg.IntermediateSize*cfg.HiddenSize, 0.04, 16+l*10),
			WUp:       mkHost(cfg.IntermediateSize*cfg.HiddenSize, 0.04, 17+l*10),
			WDown:     mkHost(cfg.HiddenSize*cfg.IntermediateSize, 0.04, 18+l*10),
		}
	}

	tracker := &cudamem.Tracker{}
	gpuW, err := UploadModelToGPU(dev, tracker, hostW, &cfg)
	if err != nil {
		t.Fatalf("UploadModelToGPU: %v", err)
	}
	defer gpuW.Free()

	gm, err := CompileGPUModules(dev)
	if err != nil {
		t.Fatalf("CompileGPUModules: %v", err)
	}
	defer gm.Close()

	const argmaxSrc = `
extern "C" __global__ void TestArgmaxSample(const float* __restrict__ logits, int* __restrict__ out, int vocab) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float best = logits[0];
        int best_i = 0;
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best) {
                best = logits[i];
                best_i = i;
            }
        }
        out[0] = best_i;
    }
}
`
	sampleCompiled, err := nvrtcx.Compile(argmaxSrc, nvrtcx.WithName("sample.cu"), nvrtcx.WithDeviceArch(dev))
	if err != nil {
		t.Fatalf("Compile sample.cu: %v", err)
	}
	sampleMod, err := loadCUDAProgram(dev, sampleCompiled)
	if err != nil {
		t.Fatalf("loadCUDAProgram(sample): %v", err)
	}
	defer sampleMod.Close()
	sampleFn, err := sampleMod.Function("TestArgmaxSample")
	if err != nil {
		t.Fatalf("Function(TestArgmaxSample): %v", err)
	}

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	// The cache holds guardRows positions past cfg.MaxSeqLen, so an
	// unbounded store lands in memory the test owns and can read back.
	kv, err := cudakv.NewTracked(dev, tracker, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, hd, cfg.MaxSeqLen+guardRows)
	if err != nil {
		t.Fatalf("NewTracked: %v", err)
	}
	defer kv.Close()

	const sentinel = float32(-12345.5)
	rowsTotal := cfg.MaxSeqLen + guardRows
	fill := make([]float32, rowsTotal*kvDim)
	for i := range fill {
		fill[i] = sentinel
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		layer, err := kv.Layer(l)
		if err != nil {
			t.Fatalf("kv.Layer(%d): %v", l, err)
		}
		for _, buf := range []cudamem.Slice[float32]{layer.K, layer.V} {
			if err := buf.CopyFromHost(fill); err != nil {
				t.Fatalf("fill layer %d: %v", l, err)
			}
		}
	}

	sp, err := NewGPUScratchpad(dev, tracker, &cfg)
	if err != nil {
		t.Fatalf("NewGPUScratchpad: %v", err)
	}
	defer sp.Free()
	sp.graph = &decodeGraph{}

	tok := int32(3)
	refused := 0
	for pos := 0; pos < rowsTotal; pos++ {
		next, err := sp.graph.step(gpuW, &cfg, kv, sp, gm, nil, sampleFn, tok, pos, stream, nil)
		if pos < cfg.MaxSeqLen {
			if err != nil {
				t.Fatalf("step(pos=%d): %v", pos, err)
			}
			tok = next
			continue
		}
		if err == nil {
			t.Errorf("step(pos=%d) with MaxSeqLen %d: got nil error, want refusal", pos, cfg.MaxSeqLen)
			continue
		}
		refused++
	}
	if err := stream.Synchronize(t.Context()); err != nil {
		t.Fatalf("Synchronize: %v", err)
	}
	if want := uint64(cfg.MaxSeqLen); sp.graph.replays != want {
		t.Errorf("replays = %d, want %d", sp.graph.replays, want)
	}

	got := make([]float32, rowsTotal*kvDim)
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		layer, err := kv.Layer(l)
		if err != nil {
			t.Fatalf("kv.Layer(%d): %v", l, err)
		}
		for name, buf := range map[string]cudamem.Slice[float32]{"K": layer.K, "V": layer.V} {
			if err := buf.CopyToHost(got); err != nil {
				t.Fatalf("read layer %d %s: %v", l, name, err)
			}
			for row := 0; row < rowsTotal; row++ {
				written := 0
				for _, v := range got[row*kvDim : (row+1)*kvDim] {
					if v != sentinel {
						written++
					}
				}
				switch {
				case row < cfg.MaxSeqLen && written == 0:
					t.Errorf("layer %d %s row %d: never written (store or readback broken)", l, name, row)
				case row >= cfg.MaxSeqLen && written != 0:
					t.Errorf("layer %d %s guard row %d: %d of %d elements overwritten past MaxSeqLen %d", l, name, row, written, kvDim, cfg.MaxSeqLen)
				}
			}
		}
	}
	t.Logf("refused %d of %d steps past MaxSeqLen %d", refused, guardRows, cfg.MaxSeqLen)
}
