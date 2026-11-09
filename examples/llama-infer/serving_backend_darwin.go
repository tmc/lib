//go:build darwin

package main

import (
	"errors"
	"time"
)

// servingBatchWait gathers concurrent requests into shared Metal prefill and
// decode waves.
const servingBatchWait = 10 * time.Millisecond

func newPlatformServingBackend(engine *ModelEngine, cfg Config, capacity int) (servingBackend, error) {
	if cfg.FlightRecorder.Dir != "" || cfg.Settings != nil && cfg.Settings.Snapshot().Compiler.FlightDir != "" {
		return nil, errors.New("flight recording requires the CUDA bfloat16 serving backend")
	}
	return newScheduledEngineAdapter(engine, cfg, capacity)
}
