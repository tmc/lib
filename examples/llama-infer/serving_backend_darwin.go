//go:build darwin

package main

import (
	"errors"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// servingBatchWait gathers concurrent requests into shared Metal prefill and
// decode waves.
const servingBatchWait = 10 * time.Millisecond

// servingBatchWindow returns servingBatchWait.
func servingBatchWindow(Config) (time.Duration, error) { return servingBatchWait, nil }

func newPlatformServingBackend(engine *ModelEngine, cfg Config, capacity int) (servingBackend, error) {
	if cfg.Settings != nil && cfg.Settings.Snapshot().Compiler.FP8Exact {
		return nil, errors.New("serve.fp8_exact requires the CUDA M8 backend")
	}
	if cfg.FlightRecorder.Dir != "" || cfg.Settings != nil && cfg.Settings.Snapshot().Compiler.FlightDir != "" {
		return nil, errors.New("flight recording requires the CUDA bfloat16 serving backend")
	}
	if cfg.Settings != nil && cfg.Settings.Snapshot().Model.TensorParallel > 1 {
		return nil, errors.New("serve.tensor_parallel > 1 requires CUDA serving backend")
	}
	return newScheduledEngineAdapter(engine, cfg, capacity)
}

// servingDeviceMemory reports no devices: Metal shares memory with the
// host, and slot sizing does not bound it.
func servingDeviceMemory(*ModelEngine, Config, *servesettings.Snapshot) ([]deviceMemory, func(), error) {
	return nil, func() {}, nil
}
