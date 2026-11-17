//go:build linux && !tpu

package main

import "github.com/tmc/lib/nvidia/x/cuda"

// newServeStep is newServeStepIKET without forcing IKET on.
func newServeStep(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int) (*serveStep, error) {
	return newServeStepIKET(dev, tracker, w, cfg, slots, false)
}
