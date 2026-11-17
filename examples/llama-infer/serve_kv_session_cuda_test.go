//go:build linux && !tpu

package main

import (
	"context"
	"testing"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// TestServePrefixEvictionSetting checks that LLAMA_INFER_PREFIX_EVICTION
// reaches the CUDA backend's prefix cache through the startup settings: a
// block a live branch references survives a pool's worth of unreferenced
// stores only under branch-lru, and an unknown order is refused at startup.
func TestServePrefixEvictionSetting(t *testing.T) {
	path := requirePrefixCacheNativeGate(t)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	cfg.ServeSlots = 2
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatalf("GetOrCompileEngine: %v", err)
	}
	tests := []struct {
		env      string
		wantKept bool
		wantErr  bool
	}{
		{"", false, false},
		{"branch-lru", true, false},
		{"mru", false, true},
	}
	for _, tt := range tests {
		t.Run("env="+tt.env, func(t *testing.T) {
			t.Setenv("LLAMA_INFER_PREFIX_EVICTION", tt.env)
			mgr, err := newRuntimeSettings(cfg)
			if (err != nil) != tt.wantErr {
				t.Fatalf("newRuntimeSettings = %v, want error %v", err, tt.wantErr)
			}
			if err != nil {
				return
			}
			runCfg := cfg
			runCfg.Settings = mgr
			backend, err := newTestServeBackend(t, eng, runCfg, mgr.Snapshot().Model.ServeSlots)
			if err != nil {
				t.Fatalf("newTestServeBackend: %v", err)
			}
			defer backend.Close()
			state := backend.step.prefixGPU.state
			block := func(seed int32) []int32 { return makeServePrefixTokens(servePrefixBlockTokens, seed) }
			paused := block(100000)
			state.attachBranch(withKVSession(context.Background(), &KVSession{SessionID: "paused"}), paused)
			state.storeBlocks(paused, len(paused))
			for i := range int32(servePrefixPoolBlocks) {
				other := block(200000 + 100*i)
				state.storeBlocks(other, len(other))
			}
			_, kept := state.cache.LookupBlock(cudakv.HashPrefixBlocks(paused, servePrefixBlockTokens)[0])
			if kept != tt.wantKept {
				t.Errorf("referenced block kept after %d stores = %v, want %v", servePrefixPoolBlocks, kept, tt.wantKept)
			}
		})
	}
}
