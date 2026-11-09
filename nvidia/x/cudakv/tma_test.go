package cudakv

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaptx"
	"github.com/tmc/lib/nvidia/x/cudatma"
)

func auditKVRetargetPTX(t *testing.T, inst string, wantClass cudatma.AllocClass) {
	t.Helper()
	wantToken := "." + string(wantClass) + "."
	if !strings.Contains(inst, wantToken) {
		t.Fatalf("retarget instruction %q missing qualifier %q", inst, wantToken)
	}
	src := fmt.Sprintf(`.version 9.5
.target sm_121a
.address_size 64

.visible .entry kv_block_retarget() {
	.reg .b64 %%rd<4>;
	%s
	ret;
}
`, inst)
	m, err := cudaptx.ParseString(src)
	if err != nil {
		t.Fatalf("cudaptx.ParseString failed: %v\nPTX:\n%s", err, src)
	}
	if err := m.AuditVersion(""); err != nil {
		t.Fatalf("Module.AuditVersion failed: %v", err)
	}
	if err := m.AuditArchitecture(""); err != nil {
		t.Fatalf("Module.AuditArchitecture failed: %v", err)
	}
	if err := cudatma.AuditTensormapReplaceAllocClass(m); err != nil {
		t.Fatalf("cudatma.AuditTensormapReplaceAllocClass failed: %v", err)
	}
	wantOpcode := fmt.Sprintf("tensormap.replace.tile.global_address.%s.shared::cta.b1024.b64", wantClass)
	if err := m.AssertOpcodes("kv_block_retarget", []string{wantOpcode}, nil); err != nil {
		t.Fatalf("AssertOpcodes(%q) failed: %v", wantOpcode, err)
	}
}

func TestEmitTMABlockRetarget(t *testing.T) {
	inst, err := EmitTMABlockRetarget("%rd1", "%rd2")
	if err != nil {
		t.Fatalf("EmitTMABlockRetarget failed: %v", err)
	}
	const want = "tensormap.replace.tile.global_address.alloc_same.shared::cta.b1024.b64 [%rd1], %rd2;"
	if inst != want {
		t.Fatalf("EmitTMABlockRetarget = %q, want %q", inst, want)
	}
	auditKVRetargetPTX(t, inst, cudatma.AllocSame)

	if _, err := EmitTMABlockRetarget("", "%rd2"); err == nil {
		t.Fatal("expected error for empty descriptor operand")
	}
	if _, err := EmitTMABlockRetarget("%rd1", ""); err == nil {
		t.Fatal("expected error for empty blockAddress operand")
	}
}

func TestEmitTMABlockRetargetForPoolThreshold(t *testing.T) {
	tests := []struct {
		name      string
		poolBytes uint64
		wantClass cudatma.AllocClass
	}{
		{
			name:      "zero_allocation_uses_alloc_same",
			poolBytes: 0,
			wantClass: cudatma.AllocSame,
		},
		{
			name:      "exact_4GiB_boundary_uses_alloc_same",
			poolBytes: LargeAllocationThresholdBytes,
			wantClass: cudatma.AllocSame,
		},
		{
			name:      "4GiB_plus_one_byte_uses_alloc_large",
			poolBytes: LargeAllocationThresholdBytes + 1,
			wantClass: cudatma.AllocLarge,
		},
		{
			name:      "8GiB_single_allocation_uses_alloc_large",
			poolBytes: 8 << 30,
			wantClass: cudatma.AllocLarge,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if gotClass := AllocClassForPoolBytes(tc.poolBytes); gotClass != tc.wantClass {
				t.Fatalf("AllocClassForPoolBytes(%d) = %q, want %q", tc.poolBytes, gotClass, tc.wantClass)
			}
			inst, err := EmitTMABlockRetargetForPool("%rd1", "%rd2", tc.poolBytes)
			if err != nil {
				t.Fatalf("EmitTMABlockRetargetForPool(%d) failed: %v", tc.poolBytes, err)
			}
			auditKVRetargetPTX(t, inst, tc.wantClass)
		})
	}
}

func TestPagedCacheTMABlockRetargetAllocClass(t *testing.T) {
	var nilCache *PagedCache
	if got := nilCache.LayerBufferBytes(); got != 0 {
		t.Fatalf("nil PagedCache.LayerBufferBytes() = %d, want 0", got)
	}
	if got := nilCache.PoolBytes(); got != 0 {
		t.Fatalf("nil PagedCache.PoolBytes() = %d, want 0", got)
	}
	if got := nilCache.TMABlockRetargetAllocClass(); got != cudatma.AllocSame {
		t.Fatalf("nil PagedCache.TMABlockRetargetAllocClass() = %q, want %q", got, cudatma.AllocSame)
	}

	testCache, err := NewTestPagedCache(2, 4, 32, 8, 16)
	if err != nil {
		t.Fatalf("NewTestPagedCache failed: %v", err)
	}
	if got, want := testCache.LayerBufferBytes(), uint64(16*8*4*32*4); got != want {
		t.Fatalf("testCache.LayerBufferBytes() = %d, want %d", got, want)
	}
	if got := testCache.TMABlockRetargetAllocClass(); got != cudatma.AllocSame {
		t.Fatalf("testCache.TMABlockRetargetAllocClass() = %q, want %q", got, cudatma.AllocSame)
	}

	// Multi-layer cache with 8 GiB aggregate pool made of separate 128 MiB per-layer
	// K and V allocations: 32 layers * 2 (K+V) * (2048 blocks * 16 tokens * 8 heads * 128 dim * 4B = 128 MiB).
	// Because each layer's K and V buffer is a separate 128 MiB allocation (<= 4 GiB),
	// TMABlockRetargetAllocClass must return AllocSame, NOT AllocLarge.
	var allocatedBytes128MiB uint64
	multiLayer128MiB, err := newPagedCache(nil, nil, 32, 8, 128, 16, 2048, func(n int) (cudamem.Slice[float32], error) {
		allocatedBytes128MiB = uint64(n) * 4
		return cudamem.Slice[float32]{}, nil
	})
	if err != nil {
		t.Fatalf("newPagedCache(multiLayer128MiB) failed: %v", err)
	}
	if got := multiLayer128MiB.LayerBufferBytes(); got != allocatedBytes128MiB || got != 128<<20 {
		t.Fatalf("multiLayer128MiB.LayerBufferBytes() = %d (allocated %d), want %d (128 MiB)", got, allocatedBytes128MiB, 128<<20)
	}
	if got := multiLayer128MiB.PoolBytes(); got != 8<<30 {
		t.Fatalf("multiLayer128MiB.PoolBytes() = %d, want %d (8 GiB)", got, uint64(8)<<30)
	}
	if got := multiLayer128MiB.TMABlockRetargetAllocClass(); got != cudatma.AllocSame {
		t.Fatalf("multiLayer128MiB.TMABlockRetargetAllocClass() = %q, want %q for 128 MiB per-layer allocations", got, cudatma.AllocSame)
	}
	multiLayerInst, err := multiLayer128MiB.EmitTMABlockRetarget("%rd1", "%rd2")
	if err != nil {
		t.Fatalf("multiLayer128MiB.EmitTMABlockRetarget failed: %v", err)
	}
	auditKVRetargetPTX(t, multiLayerInst, cudatma.AllocSame)

	// Single per-layer K (and V) buffer allocation exceeding 4 GiB:
	// 131072 blocks * 16 tokens * 8 heads * 128 dim * 4 bytes = 8 GiB per single K/V buffer (> 4 GiB).
	var allocatedBytes8GiB uint64
	largeSingleBufferCache, err := newPagedCache(nil, nil, 1, 8, 128, 16, 131072, func(n int) (cudamem.Slice[float32], error) {
		allocatedBytes8GiB = uint64(n) * 4
		return cudamem.Slice[float32]{}, nil
	})
	if err != nil {
		t.Fatalf("newPagedCache(largeSingleBufferCache) failed: %v", err)
	}
	if got := largeSingleBufferCache.LayerBufferBytes(); got != allocatedBytes8GiB || got != 8<<30 {
		t.Fatalf("largeSingleBufferCache.LayerBufferBytes() = %d (allocated %d), want %d (8 GiB)", got, allocatedBytes8GiB, uint64(8)<<30)
	}
	if got := largeSingleBufferCache.TMABlockRetargetAllocClass(); got != cudatma.AllocLarge {
		t.Fatalf("largeSingleBufferCache.TMABlockRetargetAllocClass() = %q, want %q", got, cudatma.AllocLarge)
	}
	largeInst, err := largeSingleBufferCache.EmitTMABlockRetarget("%rd1", "%rd2")
	if err != nil {
		t.Fatalf("largeSingleBufferCache.EmitTMABlockRetarget failed: %v", err)
	}
	auditKVRetargetPTX(t, largeInst, cudatma.AllocLarge)
}
