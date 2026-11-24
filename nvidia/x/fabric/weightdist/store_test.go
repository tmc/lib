package weightdist

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"
)

func float64Ptr(v float64) *float64          { return &v }
func statusPtr(s SourceStatus) *SourceStatus { return &s }
func uint32Ptr(v uint32) *uint32             { return &v }
func uint64Ptr(v uint64) *uint64             { return &v }

func TestMemoryStoreLifecycleAndFreshness(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	store := NewMemoryStore(func() time.Time { return now })
	ctx := context.Background()

	id := baseIdentity()
	srcID, err := store.Publish(ctx, id, "worker-0", WorkerMetadata{
		WorkerRank:  0,
		Status:      StatusInitializing,
		Accelerator: "cuda",
		SourceLoad:  float64Ptr(1.5), // clamped to 1.0
		Tensors: []TensorDescriptor{
			{Name: "w0", Addr: 0x7f0000001000, Size: 4096, DeviceID: 0, DType: "bfloat16", MemType: MemTypeVRAM},
		},
	})
	if err != nil {
		t.Fatalf("Publish: %v", err)
	}
	if srcID != "e0d1bc7459cb4cde" {
		t.Fatalf("Publish returned sourceID %q, want e0d1bc7459cb4cde", srcID)
	}

	rec, err := store.Get(ctx, srcID, "worker-0")
	if err != nil {
		t.Fatalf("Get: %v", err)
	}
	if rec.Metadata.SourceLoad == nil || *rec.Metadata.SourceLoad != 1.0 {
		t.Fatalf("SourceLoad = %v, want 1.0", rec.Metadata.SourceLoad)
	}
	if rec.Metadata.UpdatedAtMillis != now.UnixMilli() {
		t.Fatalf("UpdatedAtMillis = %d, want %d", rec.Metadata.UpdatedAtMillis, now.UnixMilli())
	}

	// Update status to READY with NaN load -> sanitized to nil.
	nan := math.NaN()
	if err := store.UpdateStatus(ctx, srcID, "worker-0", 0, StatusReady, &nan); err != nil {
		t.Fatalf("UpdateStatus: %v", err)
	}
	list, err := store.List(ctx, ListFilter{
		SourceID:         srcID,
		Status:           statusPtr(StatusReady),
		WorkerRank:       uint32Ptr(0),
		HeartbeatTimeout: 90 * time.Second,
	})
	if err != nil {
		t.Fatalf("List: %v", err)
	}
	if len(list) != 1 {
		t.Fatalf("List len = %d, want 1", len(list))
	}
	if list[0].SourceLoad != nil {
		t.Fatalf("NaN load should sanitize to nil, got %v", *list[0].SourceLoad)
	}

	// Advance clock past heartbeat timeout: READY source must be filtered out before reaper runs.
	now = now.Add(91 * time.Second)
	list, err = store.List(ctx, ListFilter{
		SourceID:         srcID,
		Status:           statusPtr(StatusReady),
		HeartbeatTimeout: 90 * time.Second,
	})
	if err != nil {
		t.Fatalf("List expired: %v", err)
	}
	if len(list) != 0 {
		t.Fatalf("List returned %d expired READY sources, want 0", len(list))
	}
}

func TestReapOnce(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	store := NewMemoryStore(func() time.Time { return now })
	ctx := context.Background()
	id := baseIdentity()

	// Publish an UNKNOWN worker (default status) and a READY worker.
	srcID, err := store.Publish(ctx, id, "worker-unknown", WorkerMetadata{WorkerRank: 0, Status: StatusUnknown})
	if err != nil {
		t.Fatalf("Publish unknown: %v", err)
	}
	if _, err := store.Publish(ctx, id, "worker-ready", WorkerMetadata{WorkerRank: 1, Status: StatusReady}); err != nil {
		t.Fatalf("Publish ready: %v", err)
	}

	// Immediate reap: both are fresh.
	stale, removed, err := ReapOnce(ctx, store, now, 90*time.Second, time.Hour)
	if err != nil {
		t.Fatalf("ReapOnce fresh: %v", err)
	}
	if stale != 0 || removed != 0 {
		t.Fatalf("fresh reap = (%d, %d), want (0, 0)", stale, removed)
	}

	// Advance past heartbeat timeout: both UNKNOWN and READY must become STALE.
	now = now.Add(120 * time.Second)
	stale, removed, err = ReapOnce(ctx, store, now, 90*time.Second, time.Hour)
	if err != nil {
		t.Fatalf("ReapOnce stale: %v", err)
	}
	if stale != 2 || removed != 0 {
		t.Fatalf("stale reap = (%d, %d), want (2, 0)", stale, removed)
	}

	rec, err := store.Get(ctx, srcID, "worker-unknown")
	if err != nil {
		t.Fatalf("Get unknown after stale: %v", err)
	}
	if rec.Metadata.Status != StatusStale {
		t.Fatalf("worker-unknown status = %v, want StatusStale", rec.Metadata.Status)
	}

	// Advance past GC timeout: both STALE workers are removed.
	now = now.Add(2 * time.Hour)
	stale, removed, err = ReapOnce(ctx, store, now, 90*time.Second, time.Hour)
	if err != nil {
		t.Fatalf("ReapOnce gc: %v", err)
	}
	if stale != 0 || removed != 2 {
		t.Fatalf("gc reap = (%d, %d), want (0, 2)", stale, removed)
	}
	if _, err := store.Get(ctx, srcID, "worker-unknown"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("Get after GC = %v, want ErrNotFound", err)
	}
}

func TestDonorLease(t *testing.T) {
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	store := NewMemoryStore(func() time.Time { return now })
	ctx := context.Background()

	// Invalid TTL rejected.
	if _, err := store.DonorLease(ctx, "src1", "tok-a", LeaseAcquire, 0); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Acquire TTL=0 err = %v, want ErrInvalidArgument", err)
	}
	if _, err := store.DonorLease(ctx, "src1", "tok-a", LeaseAcquire, 601*time.Second); !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Acquire TTL=601s err = %v, want ErrInvalidArgument", err)
	}

	// Acquire succeeds for tok-a, fails for tok-b.
	ok, err := store.DonorLease(ctx, "src1", "tok-a", LeaseAcquire, 60*time.Second)
	if err != nil || !ok {
		t.Fatalf("Acquire tok-a = (%v, %v), want (true, nil)", ok, err)
	}
	ok, err = store.DonorLease(ctx, "src1", "tok-b", LeaseAcquire, 60*time.Second)
	if err != nil || ok {
		t.Fatalf("Acquire tok-b while held = (%v, %v), want (false, nil)", ok, err)
	}

	// Non-owner cannot renew or release.
	if ok, err := store.DonorLease(ctx, "src1", "tok-b", LeaseRenew, 60*time.Second); err != nil || ok {
		t.Fatalf("Renew non-owner = (%v, %v), want (false, nil)", ok, err)
	}
	if ok, err := store.DonorLease(ctx, "src1", "tok-b", LeaseRelease, 0); err != nil || ok {
		t.Fatalf("Release non-owner = (%v, %v), want (false, nil)", ok, err)
	}

	// Owner renews, then expires, then tok-b acquires.
	now = now.Add(30 * time.Second)
	if ok, err := store.DonorLease(ctx, "src1", "tok-a", LeaseRenew, 60*time.Second); err != nil || !ok {
		t.Fatalf("Renew owner = (%v, %v), want (true, nil)", ok, err)
	}
	now = now.Add(61 * time.Second)
	if ok, err := store.DonorLease(ctx, "src1", "tok-b", LeaseAcquire, 60*time.Second); err != nil || !ok {
		t.Fatalf("Acquire tok-b after expiry = (%v, %v), want (true, nil)", ok, err)
	}
	if ok, err := store.DonorLease(ctx, "src1", "tok-b", LeaseRelease, 0); err != nil || !ok {
		t.Fatalf("Release tok-b = (%v, %v), want (true, nil)", ok, err)
	}
}
