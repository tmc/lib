//go:build darwin

package main

import "time"

// servingBatchWait gathers concurrent requests into shared Metal prefill and
// decode waves.
const servingBatchWait = 10 * time.Millisecond

func newPlatformServingBackend(engine *ModelEngine, cfg Config, capacity int) (servingBackend, error) {
	return newScheduledEngineAdapter(engine, cfg, capacity)
}
