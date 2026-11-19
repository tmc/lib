//go:build !darwin && !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// newServeStepLayerRange builds a serving step restricted to the half-open
// layer range [lo, hi) of cfg.NumHiddenLayers. Only stage lo==0 runs embed;
// only stage hi==cfg.NumHiddenLayers runs final-norm, lm-head and argmax.
// KV cache and per-layer weight buffers are allocated for [lo, hi) only.
func newServeStepLayerRange(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, lo, hi int, extra ...serveStepOption) (*serveStep, error) {
	opts := make([]serveStepOption, 0, 1+len(extra))
	opts = append(opts, serveWithLayerRange(lo, hi))
	opts = append(opts, extra...)
	return newServeStepWithSettings(dev, tracker, w, cfg, slots, snapshot, opts...)
}

// copyHiddenFrom copies the padded hidden-state rows written by src into s.x
// on the same device. Item 6 uses this synchronous single-device copy to test
// layer-range split equivalence; Item 7 adds the event-ordered async/peer
// hand-off.
func (s *serveStep) copyHiddenFrom(src *serveStep, rows int) error {
	if s == nil || src == nil {
		return fmt.Errorf("serve pp: nil stage in hidden-state copy")
	}
	if rows <= 0 || rows > s.maxRows || rows > src.maxRows {
		return fmt.Errorf("serve pp: copy %d rows outside [1,%d]", rows, min(s.maxRows, src.maxRows))
	}
	if s.cfg.HiddenSize != src.cfg.HiddenSize {
		return fmt.Errorf("serve pp: hidden size mismatch %d vs %d", s.cfg.HiddenSize, src.cfg.HiddenSize)
	}
	n := mega.PadRows(rows) * s.cfg.HiddenSize
	return s.dev.WithContext(func() error {
		return s.x.Slice(0, n).CopyDeviceToDevice(src.x.Slice(0, n))
	})
}

// readLogits copies the first outputs rows of s.logits to the host.
func (s *serveStep) readLogits(outputs int) ([]float32, error) {
	if !s.hasHead() {
		return nil, fmt.Errorf("serve pp: stage %s has no lm-head", s.layerRange)
	}
	if outputs <= 0 || outputs > serveOutputRows {
		return nil, fmt.Errorf("serve pp: read %d output rows outside [1,%d]", outputs, serveOutputRows)
	}
	n := outputs * s.cfg.VocabSize
	out := make([]float32, n)
	if err := s.dev.WithContext(func() error {
		return s.logits.Slice(0, n).CopyToHost(out)
	}); err != nil {
		return nil, err
	}
	return out, nil
}
