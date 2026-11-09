//go:build linux && !tpu

package main

import (
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// newServeStep is newServeStepIKET without forcing IKET on.
func newServeStep(dev *cuda.Device, tracker *cudamem.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int) (*serveStep, error) {
	return newServeStepIKET(dev, tracker, w, cfg, slots, false)
}
