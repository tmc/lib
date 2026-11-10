//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// separateProjections returns a copy of w whose query, key, value, gate and
// up weights each have their own allocation, as tensor-parallel shards do,
// so a serving step over it must copy them.
func separateProjections(t *testing.T, dev *cuda.Device, w *GPUModelWeights) (*GPUModelWeights, func()) {
	t.Helper()
	arena := cudamem.NewArena(dev)
	v := *w
	v.arena = nil
	v.Layers = append([]GPULayerWeights(nil), w.Layers...)
	for i := range v.Layers {
		l := &v.Layers[i]
		for _, p := range []*WeightSlice{&l.WQ, &l.WK, &l.WV, &l.WGate, &l.WUp} {
			s := cudamem.AllocIn[uint16](arena, "separate-weight", p.elems)
			if err := arena.Err(); err != nil {
				t.Fatal(err)
			}
			if err := s.CopyDeviceToDevice(p.half); err != nil {
				t.Fatal(err)
			}
			p.half = s
		}
	}
	return &v, func() { _ = arena.Free() }
}

// TestServeStepReadsUploadedProjectionsInPlace builds a serving step over
// uploaded bfloat16 weights, whose query-key-value and gate-up tensors the
// upload stores adjacently, and over a copy of them in separate
// allocations. The first must point its layers at the engine's weights and
// allocate exactly the concatenated copies fewer bytes, and both must give
// the same logits, in bfloat16 and quantized to fp8 at start.
func TestServeStepReadsUploadedProjectionsInPlace(t *testing.T) {
	dev := requireCUDAHardware(t)
	dir := t.TempDir()
	writeBF16Checkpoint(t, dir, fp8GPUTestConfig)
	retained, cfg, err := LoadRetainedModel(dir)
	if err != nil {
		t.Fatal(err)
	}
	cfg.MaxSeqLen = 64
	w, err := UploadRetainedModelToGPUAs(dev, new(cudamem.Tracker), retained, cfg, WeightBF16)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Free()
	sep, free := separateProjections(t, dev, w)
	defer free()

	hd := cfg.HeadDim()
	qkvDim := (cfg.NumAttentionHeads + 2*cfg.NumKeyValueHeads) * hd
	copies := uint64(cfg.NumHiddenLayers * (qkvDim + 2*cfg.IntermediateSize) * cfg.HiddenSize * 2)
	staging := uint64((qkvDim + 2*cfg.IntermediateSize) * cfg.HiddenSize * 2)

	for _, tt := range []struct {
		name  string
		fp8   bool
		saved uint64
	}{
		{"bf16", false, copies},
		{"fp8 quantized at start", true, staging},
	} {
		t.Run(tt.name, func(t *testing.T) {
			build := func(w *GPUModelWeights) (*serveStep, uint64) {
				w.fp8 = tt.fp8
				var tracker cudamem.Tracker
				s, err := newServeStep(dev, &tracker, w, *cfg, 1)
				if err != nil {
					t.Fatal(err)
				}
				cur, _ := tracker.Snapshot()
				return s, cur
			}
			a, inPlace := build(w)
			defer a.close()
			b, copied := build(sep)
			defer b.close()
			if copied-inPlace != tt.saved {
				t.Errorf("separate weights step allocates %d bytes more, want %d", copied-inPlace, tt.saved)
			}
			for i := range a.layers {
				if tt.fp8 {
					break
				}
				l := w.Layers[i]
				if a.layers[i].qkv != l.WQ.Ptr() || a.layers[i].gateUp != l.WGate.Ptr() {
					t.Errorf("layer %d: step reads %#x and %#x, want the engine's %#x and %#x",
						i, a.layers[i].qkv, a.layers[i].gateUp, l.WQ.Ptr(), l.WGate.Ptr())
				}
				if b.layers[i].qkv == sep.Layers[i].WQ.Ptr() {
					t.Errorf("layer %d: step over separate weights reads them in place", i)
				}
			}
			rows := []serveRow{{token: 3, pos: 0}, {token: 17, pos: 1}, {token: 200, pos: 2}}
			logits := func(s *serveStep) []byte {
				if _, err := s.run(context.Background(), rows, []int{len(rows) - 1}); err != nil {
					t.Fatal(err)
				}
				return readDevice(t, dev, s.logits.Ptr(), 4*cfg.VocabSize)
			}
			if !bytes.Equal(logits(a), logits(b)) {
				t.Error("logits differ between in-place and copied weights")
			}
		})
	}
}
