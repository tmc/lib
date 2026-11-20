package main

import "testing"

func TestKVCacheBytes(t *testing.T) {
	for _, tt := range []struct {
		dt   DType
		want int64
	}{
		{DTypeBF16, 2048},
		{DTypeF32, 4096},
		{DTypeFP8E4M3, 1024 + 32}, // a ue8m0 scale byte per 32 elements
		{"", 2048},
	} {
		if got := kvCacheBytes(1024, tt.dt); got != tt.want {
			t.Errorf("kvCacheBytes(1024, %q) = %d, want %d", tt.dt, got, tt.want)
		}
	}
}

// TestFootprintKVDType checks that the footprint holds KV in the dtype the
// step does: f32 compute doubles it.
func TestFootprintKVDType(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	topo.DType, topo.Quant = DTypeBF16, nil
	bf16 := topo.EstimateFootprint("", 1, 1, 256, 1<<40)
	topo.ComputeDType = DTypeF32
	f32 := topo.EstimateFootprint("", 1, 1, 256, 1<<40)
	if bf16.KVDType != DTypeBF16 || f32.KVDType != DTypeF32 || f32.KVCacheBytes != 2*bf16.KVCacheBytes {
		t.Errorf("bf16 KV %d bytes (%s), f32 compute KV %d bytes (%s); want twice", bf16.KVCacheBytes, bf16.KVDType, f32.KVCacheBytes, f32.KVDType)
	}
}
