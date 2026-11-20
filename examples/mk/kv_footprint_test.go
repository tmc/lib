package main

import (
	"strings"
	"testing"
)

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

func TestPagedKVCacheDType(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	kv := topo.NumKeyValueHeads * topo.HeadDim
	for _, tt := range []struct {
		dt         DType
		tablesOnly bool
	}{{DTypeFP8E4M3, false}, {DTypeBF16, true}, {DTypeF32, true}} {
		c, err := NewPagedKVCache(topo, 16, tt.dt, 8)
		if err != nil {
			t.Fatalf("%s: %v", tt.dt, err)
		}
		if c.Pool.TablesOnly() != tt.tablesOnly {
			t.Errorf("%s: TablesOnly %v, want %v", tt.dt, c.Pool.TablesOnly(), tt.tablesOnly)
		}
		seq, err := c.EnsureSequence("s")
		if err != nil {
			t.Fatal(err)
		}
		if err := seq.AppendTokens(make([]float32, 3*kv), make([]float32, 3*kv), 3); err != nil {
			t.Fatalf("%s: append: %v", tt.dt, err)
		}
		if seq.NumPages() != 1 {
			t.Errorf("%s: %d pages after 3 tokens, want 1", tt.dt, seq.NumPages())
		}
		if _, _, err := seq.ReadToken(0); (err != nil) != tt.tablesOnly {
			t.Errorf("%s: ReadToken err %v; a table-only pool must refuse, an fp8 pool must not", tt.dt, err)
		}
	}
	if _, err := NewPagedKVCache(topo, 16, DTypeMXFP8, 8); err == nil {
		t.Error("mxfp8 KV: nil error")
	}
}

func TestPolicySearchPinsKVDType(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	cond, contract := DefaultEquivalenceCondition(), DefaultNumericalContract()
	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatal(err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatal(err)
	}
	budget := DefaultResourceBudget()
	budget.AllowFP8KVCache = true
	kvDTypes := func(topo *Topology) map[DType]bool {
		_, cands, err := SearchBatchAndCachePolicies(winners, topo, 1024, budget, cond, contract)
		if err != nil {
			t.Fatal(err)
		}
		m := make(map[DType]bool)
		for _, c := range cands {
			m[c.KVDType] = true
		}
		return m
	}
	if m := kvDTypes(topo); !m[DTypeBF16] || !m[DTypeFP8E4M3] {
		t.Errorf("unpinned search kv dtypes %v, want bf16 and fp8_e4m3", m)
	}
	topo.KVDType = DTypeBF16
	if m := kvDTypes(topo); len(m) != 1 || !m[DTypeBF16] {
		t.Errorf("kv_dtype bf16: search kv dtypes %v, want only bf16", m)
	}
	sel, _, err := SearchBatchAndCachePolicies(winners, topo, 1024, budget, cond, contract)
	if err != nil {
		t.Fatal(err)
	}
	pinned := *topo
	pinned.KVDType = DTypeFP8E4M3
	if _, err := NewLivePolicyRuntime(sel, &pinned); err == nil || !strings.Contains(err.Error(), "contradicts") {
		t.Errorf("bf16 policy on an fp8 topology: err = %v, want a refusal", err)
	}
}
