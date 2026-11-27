//go:build linux && !tpu

package main

import (
	"errors"
	"testing"
)

func TestBatchArgmaxEngineCloseDrainsThenReleasesService(t *testing.T) {
	waitErr := errors.New("stage wait incomplete")
	serviceErr := errors.New("stage unload incomplete")
	service := &batchArgmaxCloseRuntime{err: serviceErr}
	control := &batchArgmaxControl{service: service}
	pending := &testBatchArgmaxStage{waitErr: waitErr}
	engine := &ModelEngine{batchArgmaxPending: pending, batchArgmaxControl: control}

	if err := engine.close(); !errors.Is(err, waitErr) || service.calls != 0 || engine.closed {
		t.Fatalf("pending wait failure: %v, service close calls %d, engine closed %t", err, service.calls, engine.closed)
	}
	pending.waitErr = nil
	if err := engine.close(); !errors.Is(err, serviceErr) || engine.batchArgmaxControl != control || engine.closed ||
		engine.batchArgmaxPending != nil || service.calls != 1 {
		t.Fatalf("service close failure: %v, service close calls %d, engine closed %t", err, service.calls, engine.closed)
	}
	service.err = nil
	if err := engine.close(); err != nil || engine.batchArgmaxControl != nil || !engine.closed || service.calls != 2 {
		t.Fatalf("engine close retry: %v, service close calls %d, engine closed %t", err, service.calls, engine.closed)
	}
}

func TestBatchArgmaxCachedEngineRetainsFailedServiceClose(t *testing.T) {
	hold := errors.New("stage service still owns modules")
	service := &batchArgmaxCloseRuntime{err: hold}
	engine := &ModelEngine{batchArgmaxControl: &batchArgmaxControl{service: service}}
	cfg := Config{Name: t.Name()}
	key := cudaEngineCacheKey(cfg)
	cudaEngineMu.Lock()
	cudaEngineCache[key] = engine
	cudaEngineMu.Unlock()
	t.Cleanup(func() {
		cudaEngineMu.Lock()
		defer cudaEngineMu.Unlock()
		delete(cudaEngineCache, key)
	})

	if err := closeCUDAEngine(cfg); !errors.Is(err, hold) {
		t.Fatalf("initial cache close = %v", err)
	}
	cudaEngineMu.Lock()
	got := cudaEngineCache[key]
	cudaEngineMu.Unlock()
	if got != engine || engine.closed {
		t.Fatal("cache lost the engine before service cleanup")
	}
	service.err = nil
	if err := closeCUDAEngine(cfg); err != nil {
		t.Fatal(err)
	}
	cudaEngineMu.Lock()
	_, retained := cudaEngineCache[key]
	cudaEngineMu.Unlock()
	if retained || !engine.closed || service.calls != 2 {
		t.Fatalf("cache retry: retained %t, engine closed %t, service close calls %d", retained, engine.closed, service.calls)
	}
}
