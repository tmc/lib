//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

// fp8GPUTestConfig is small enough to write to disk and wide enough for
// the serving step's kernels.
var fp8GPUTestConfig = ModelConfig{ModelType: "llama", HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 2,
	NumAttentionHeads: 8, NumKeyValueHeads: 2, VocabSize: 256, MaxSeqLen: 256, RmsNormEps: 1e-5, RopeTheta: 500000}

// writeBF16Checkpoint writes a BF16 checkpoint of cfg with its config.json
// to dir. The norms are drawn around 1 so that some gains fall below the
// smoothing floor and some above.
func writeBF16Checkpoint(t *testing.T, dir string, cfg ModelConfig) {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	var all []safetensors.Tensor
	for _, e := range expectedCheckpointTensors(&cfg) {
		n, _ := elemCount(e.shape)
		v := make([]float32, n)
		for i := range v {
			if len(e.shape) == 1 {
				v[i] = float32(0.6 * rng.ExpFloat64())
			} else {
				v[i] = float32(0.05 * rng.NormFloat64())
			}
		}
		all = append(all, safetensors.Tensor{Name: e.name, Dtype: safetensors.BF16, Shape: e.shape, Data: bf16Bytes(v...)})
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), all, nil); err != nil {
		t.Fatal(err)
	}
	js, err := json.Marshal(map[string]any{
		"model_type": "llama", "hidden_size": cfg.HiddenSize, "intermediate_size": cfg.IntermediateSize,
		"num_hidden_layers": cfg.NumHiddenLayers, "num_attention_heads": cfg.NumAttentionHeads,
		"num_key_value_heads": cfg.NumKeyValueHeads, "vocab_size": cfg.VocabSize,
		"max_position_embeddings": cfg.MaxSeqLen, "rms_norm_eps": cfg.RmsNormEps, "rope_theta": cfg.RopeTheta,
		"tie_word_embeddings": false,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), js, 0o644); err != nil {
		t.Fatal(err)
	}
}

func readDevice(t *testing.T, dev *cuda.Device, p driver.DevicePtr, n int) []byte {
	t.Helper()
	b := make([]byte, n)
	if err := dev.WithContext(func() error { return p.CopyToHostPtr(unsafe.Pointer(&b[0]), uint(n)) }); err != nil {
		t.Fatal(err)
	}
	return b
}

// TestFP8StreamMatchesInStepGPU builds the fp8 step twice from one BF16
// checkpoint, once quantizing the uploaded bfloat16 weights inside
// newServeStep as 1B and 8B always have, and once from loadFP8Weights,
// and requires the same fp8 bytes, the same scales, and the same logits.
func TestFP8StreamMatchesInStepGPU(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	dir := t.TempDir()
	writeBF16Checkpoint(t, dir, fp8GPUTestConfig)
	retained, cfg, err := LoadRetainedModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	cfg.MaxSeqLen = 64

	bulk, err := UploadRetainedModelToGPUAs(dev, new(cudamem.Tracker), retained, cfg, WeightBF16)
	if err != nil {
		t.Fatal(err)
	}
	defer bulk.Free()
	bulk.fp8 = true
	streamed, _, err := loadFP8Weights(dev, new(cudamem.Tracker), dir, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer streamed.Free()

	a, err := newServeStep(dev, new(cudamem.Tracker), bulk, *cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer a.close()
	b, err := newServeStep(dev, new(cudamem.Tracker), streamed, *cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer b.close()

	l := newFP8Layout(cfg)
	for i := range a.layers {
		la, lb := a.layers[i], b.layers[i]
		for _, c := range []struct {
			name   string
			pa, pb driver.DevicePtr
			n      int
		}{
			{"qkv", la.qkv, lb.qkv, l.rows(fp8QKV) * l.cols(fp8QKV)},
			{"o", la.o, lb.o, l.rows(fp8O) * l.cols(fp8O)},
			{"gate-up", la.gateUp, lb.gateUp, l.rows(fp8GateUp) * l.cols(fp8GateUp)},
			{"down", la.down, lb.down, l.rows(fp8Down) * l.cols(fp8Down)},
			{"qkv scales", la.qkvScale, lb.qkvScale, 4 * l.rows(fp8QKV)},
			{"o scales", la.oScale, lb.oScale, 4 * l.hidden},
			{"gate-up scales", la.gateUpScale, lb.gateUpScale, 4 * 2 * l.inter},
			{"down scales", la.downScale, lb.downScale, 4 * l.hidden},
		} {
			if !bytes.Equal(readDevice(t, dev, c.pa, c.n), readDevice(t, dev, c.pb, c.n)) {
				t.Errorf("layer %d %s differ", i, c.name)
			}
		}
		if la.inMinW != lb.inMinW || la.postMinW != lb.postMinW {
			t.Errorf("layer %d floors %g %g, want %g %g", i, lb.inMinW, lb.postMinW, la.inMinW, la.postMinW)
		}
	}
	if !bytes.Equal(readDevice(t, dev, a.lmHead, l.vocab*l.hidden), readDevice(t, dev, b.lmHead, l.vocab*l.hidden)) {
		t.Error("lm head differs")
	}
	if !bytes.Equal(readDevice(t, dev, a.headScale, 4*l.vocab), readDevice(t, dev, b.headScale, 4*l.vocab)) {
		t.Error("lm head scales differ")
	}

	rows := []serveRow{{token: 3, pos: 0}, {token: 17, pos: 1}, {token: 200, pos: 2}}
	logits := func(s *serveStep) []byte {
		if err := s.setScaleLogits(true); err != nil {
			t.Fatal(err)
		}
		if _, err := s.run(context.Background(), rows, []int{len(rows) - 1}); err != nil {
			t.Fatal(err)
		}
		return readDevice(t, dev, s.logits.Ptr(), 4*cfg.VocabSize)
	}
	if !bytes.Equal(logits(a), logits(b)) {
		t.Error("logits differ between the in-step and streamed fp8 weights")
	}
}

// TestFP8StreamPeakTracked loads a checkpoint through loadFP8Weights and
// compares the tracker's peak with the accounting of TestStreamFP8PeakMemory:
// the result and one staging buffer.
func TestFP8StreamPeakTracked(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	dir := t.TempDir()
	cfg := fp8GPUTestConfig
	writeBF16Checkpoint(t, dir, cfg)
	tracker := new(cudamem.Tracker)
	w, _, err := loadFP8Weights(dev, tracker, dir, &cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Free()
	l := newFP8Layout(&cfg)
	current, peak := tracker.Snapshot()
	result := uint64(l.weightBytes() + l.residentBytes())
	stage := uint64(2 * l.stageElems())
	// The arena aligns each allocation; allow 256 bytes for each of them.
	slack := uint64(256 * (int(fp8Matrices) + 3 + 2*cfg.NumHiddenLayers))
	if current < result || current > result+slack {
		t.Errorf("after load %d bytes tracked, want %d", current, result)
	}
	if peak < result+stage || peak > result+stage+slack+256 {
		t.Errorf("peak %d bytes tracked, want %d + staging %d", peak, result, stage)
	}
	t.Logf("tracked current %d peak %d; accounted result %d staging %d", current, peak, result, stage)
}

// TestServeSwiGLUFP8WideGPU is TestServeSwiGLUFP8WidePathMatchesRegisterPath
// on the device, where the fp8 rounding is cvt.rn.satfinite.
func TestServeSwiGLUFP8WideGPU(t *testing.T) {
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Skipf("CUDA device unavailable: %v", err)
	}
	defer dev.Close()
	compiled, err := compileServeKernels(dev, true)
	if err != nil {
		t.Fatal(err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		t.Fatal(err)
	}
	defer mod.Close()
	var k struct {
		SwiGLU *cuda.Kernel `cuda:"ServeSwiGLUFP8"`
	}
	if err := cudalaunch.BindOwned(mod, &k); err != nil {
		t.Fatal(err)
	}
	run := func(in swigluInput, block int) []byte {
		a := cudamem.NewArena(dev)
		defer a.Free()
		gu := cudamem.AllocIn[float32](a, "gu", len(in.gu))
		slots := cudamem.AllocIn[int32](a, "slots", in.rows)
		xs := cudamem.AllocIn[float32](a, "x-scale", in.rows)
		ws := cudamem.AllocIn[float32](a, "w-scale", len(in.wScale))
		out := cudamem.AllocIn[byte](a, "out", in.rows*in.inter)
		scale := cudamem.AllocIn[float32](a, "scale", in.rows)
		if err := a.Err(); err != nil {
			t.Fatal(err)
		}
		for _, c := range []error{gu.CopyFromHost(in.gu), slots.CopyFromHost(in.slots), xs.CopyFromHost(in.xScale), ws.CopyFromHost(in.wScale)} {
			if c != nil {
				t.Fatal(c)
			}
		}
		err := dev.WithContext(func() error {
			s := dev.DefaultStream()
			if err := cudalaunch.OwnedKernel(k.SwiGLU).On(s).Grid(uint32(in.rows), 1, 1).Block(uint32(block), 1, 1).
				Launch(gu, slots, xs, ws, out, scale, int32(in.inter)); err != nil {
				return err
			}
			return s.Synchronize(context.Background())
		})
		if err != nil {
			t.Fatal(err)
		}
		q := make([]byte, in.rows*in.inter)
		if err := out.CopyToHost(q); err != nil {
			t.Fatal(err)
		}
		s := make([]float32, in.rows)
		if err := scale.CopyToHost(s); err != nil {
			t.Fatal(err)
		}
		return append(q, fmt.Sprint(s)...)
	}
	for _, tc := range []struct{ inter, a, b int }{
		{8192, 512, 128},   // register path at 512, wide at 128
		{28672, 1024, 256}, // Llama 3.x 70B: wide at both
	} {
		in := newSwiGLUInput(4, tc.inter, uint64(tc.inter))
		if !bytes.Equal(run(in, tc.a), run(in, tc.b)) {
			t.Errorf("inter %d: block %d and block %d store different bytes", tc.inter, tc.a, tc.b)
		}
	}
}
