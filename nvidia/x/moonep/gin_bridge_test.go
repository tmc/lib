//go:build !windows

package moonep

import (
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func TestGINLayoutPlanGINWindows(t *testing.T) {
	l, err := NewLayout(Config{
		S:      64,
		H:      1024,
		K:      4,
		E:      32,
		R:      8,
		NumSMs: 32,
	}, 1<<21, 1<<21)
	if err != nil {
		t.Fatalf("NewLayout: %v", err)
	}

	plan, err := l.PlanGINWindows(4, true)
	if err != nil {
		t.Fatalf("PlanGINWindows: %v", err)
	}
	wantSizes := []uint{uint(l.HiddenChunkBytes()), uint(l.MetaChunkBytes())}
	if !reflect.DeepEqual(plan.WindowSizes, wantSizes) {
		t.Fatalf("WindowSizes = %v, want %v", plan.WindowSizes, wantSizes)
	}
	wantNames := []string{"hidden_buf", "meta_buf"}
	if !reflect.DeepEqual(plan.WindowNames, wantNames) {
		t.Fatalf("WindowNames = %v, want %v", plan.WindowNames, wantNames)
	}
	if !plan.Requirements.GinForceEnable || !plan.Requirements.Multimem {
		t.Fatalf("unexpected Requirements flags: %+v", plan.Requirements)
	}
	if plan.Requirements.GinContexts != 4 || plan.Requirements.GinSignals != 4 || plan.Requirements.GinCounters != 2 {
		t.Fatalf("unexpected GIN counts in Requirements: %+v", plan.Requirements)
	}
	if len(plan.Descriptors) != 2 {
		t.Fatalf("len(Descriptors) = %d, want 2", len(plan.Descriptors))
	}
	for i, d := range plan.Descriptors {
		if d.WindowIndex != i {
			t.Fatalf("Descriptors[%d].WindowIndex = %d, want %d", i, d.WindowIndex, i)
		}
		b, err := d.Bytes()
		if err != nil {
			t.Fatalf("Descriptors[%d].Bytes: %v", i, err)
		}
		roundTrip, err := nccldev.DecodeGinDescriptor(b)
		if err != nil {
			t.Fatalf("DecodeGinDescriptor[%d]: %v", i, err)
		}
		if roundTrip != d {
			t.Fatalf("roundTrip[%d] = %+v, want %+v", i, roundTrip, d)
		}
	}

	var nilLayout *Layout
	if _, err := nilLayout.PlanGINWindows(4, true); err == nil {
		t.Fatal("expected error for nil Layout")
	}
	if _, err := l.PlanGINWindows(0, true); err == nil {
		t.Fatal("expected error for contexts < 1")
	}
	zeroLayout := &Layout{}
	if _, err := zeroLayout.PlanGINWindows(2, false); err == nil {
		t.Fatal("expected error for zero-sized Layout")
	}
}

func TestGINSymmBufferManagerPlanGINWindows(t *testing.T) {
	mgr := NewSymmBufferManager()
	if _, err := mgr.PlanGINWindows(2, true); err == nil {
		t.Fatal("expected error when SymmBufferManager has no planned groups")
	}

	_, err := mgr.PlanAllocations([]SymmBufferKey{
		{GroupName: "ep_decode", MaxBytes: 16384, AlignBytes: 256},
		{GroupName: "ep_prefill", MaxBytes: 65536, AlignBytes: 256},
		{GroupName: "cp_ring", MaxBytes: 32768, AlignBytes: 256},
	})
	if err != nil {
		t.Fatalf("PlanAllocations: %v", err)
	}

	plan, err := mgr.PlanGINWindows(2, true)
	if err != nil {
		t.Fatalf("PlanGINWindows: %v", err)
	}
	wantSizes := []uint{65536, 32768, 16384}
	wantNames := []string{"ep_prefill", "cp_ring", "ep_decode"}
	if !reflect.DeepEqual(plan.WindowSizes, wantSizes) {
		t.Fatalf("WindowSizes = %v, want %v", plan.WindowSizes, wantSizes)
	}
	if !reflect.DeepEqual(plan.WindowNames, wantNames) {
		t.Fatalf("WindowNames = %v, want %v", plan.WindowNames, wantNames)
	}
	if plan.Requirements.GinSignals != 6 || plan.Requirements.GinCounters != 3 || plan.Requirements.GinContexts != 2 {
		t.Fatalf("unexpected Requirements: %+v", plan.Requirements)
	}
	for i, d := range plan.Descriptors {
		if d.WindowIndex != i || d.Context != i%2 || d.Signal0 != nccl.GinSignal(i*2) {
			t.Fatalf("Descriptors[%d] = %+v", i, d)
		}
		if _, err := d.Bytes(); err != nil {
			t.Fatalf("Descriptors[%d].Bytes: %v", i, err)
		}
	}

	var nilMgr *SymmBufferManager
	if _, err := nilMgr.PlanGINWindows(2, true); err == nil {
		t.Fatal("expected error for nil SymmBufferManager")
	}
	if _, err := mgr.PlanGINWindows(0, true); err == nil {
		t.Fatal("expected error for contexts < 1")
	}
}
