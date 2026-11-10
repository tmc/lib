//go:build linux && !tpu

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/examples/internal/memplan"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// TestServeMemoryPlan checks the plan llama-infer builds from its own
// constants matches memplan's Llama-3.2-1B bound (7058556044 bytes at 64
// slots of 2048, from memplan/testdata/expect.py) and refuses one byte
// past the device's free memory less the reserve. It needs no GPU.
func TestServeMemoryPlan(t *testing.T) {
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	m := llama32_1BShape
	m.TieWordEmbeddings = true
	const bound = 7058556044
	snapshot := defaultServeSettingsSnapshot()
	for _, tt := range []struct {
		name  string
		slots int
		free  uint64
		fits  bool
		want  uint64
	}{
		{"fits exactly", 64, bound + servingMemoryReserve, true, bound},
		{"one byte short", 64, bound + servingMemoryReserve - 1, false, bound},
		// The default slot count is fitted later and planned as one slot,
		// 63 slots of 64 MiB of KV and their prefix pairs fewer.
		{"default slots", 0, bound + servingMemoryReserve - 1, true, bound - 63*64<<20 - 16*(64*128-256)},
	} {
		p, err := serveMemoryPlan(m, Config{ServeSlots: tt.slots}, snapshot, false, tt.free)
		if err != nil {
			t.Fatal(err)
		}
		if got := p.Bound(); got != tt.want {
			t.Errorf("%s: bound %d, want %d", tt.name, got, tt.want)
		}
		err = p.Check()
		var oe *memplan.OverflowError
		if tt.fits != (err == nil) || err != nil && !errors.As(err, &oe) {
			t.Errorf("%s: Check = %v, want fits=%v", tt.name, err, tt.fits)
		}
	}
}

// TestServeMemoryPlanRefusesBeforeAllocating starts an engine whose plan
// cannot fit any device and requires the refusal to come before cudamem
// allocated anything.
func TestServeMemoryPlanRefusesBeforeAllocating(t *testing.T) {
	requireCUDAHardware(t)
	t.Setenv("LLAMA_INFER_MEMPLAN", "1")
	cfg := Config{Name: "MemplanRefusal", Dim: 4096, HiddenDim: 14336, NumLayers: 32, NumHeads: 32, NumKVHeads: 8,
		HeadDim: 128, VocabSize: 1024, MaxSeqLen: 131072, Eps: 1e-5, RopeTheta: 500000, Precision: "bf16",
		TestMode: true, ServeSlots: 64}
	before := cudamem.Allocations()
	_, err := GetOrCompileEngine(cfg)
	var oe *memplan.OverflowError
	if !errors.As(err, &oe) {
		t.Fatalf("GetOrCompileEngine = %v, want a memory plan refusal", err)
	}
	if n := cudamem.Allocations() - before; n != 0 {
		t.Errorf("%d device allocations before the refusal, want 0", n)
	}
	t.Log(err)
}
