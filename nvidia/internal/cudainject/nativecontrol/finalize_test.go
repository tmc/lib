package nativecontrol_test

import "testing"

// TestFinalizeWaitsForRingSpace finalizes with the ring full and the drain
// held, released 20 ms later. Finalization writes its own records after
// callbacks close: the final api_calls set, one per domain. They must wait
// for the drain, as any record does during the run, rather than be dropped
// because callbacks have closed. On GB10 that drop cost one api_calls
// record of 294,931 in one capture of 24 and marked the run failed.
func TestFinalizeWaitsForRingSpace(t *testing.T) {
	result, status, captures := runEnv(t, nil, "finalize-ring-full")
	if status.ExitStatus() != 0 || result.FinalizeRC != 0 {
		t.Fatalf("harness exited %v, finalize returned %d", status, result.FinalizeRC)
	}
	// The drain stops between batches, so it may take a few records before
	// the hold applies; the ring is full when finalization starts.
	if result.Capacity == 0 || result.Pending != result.Capacity || result.Offered < uint64(result.Capacity) {
		t.Fatalf("ring held %d of %d after %d offers; want it full", result.Pending, result.Capacity, result.Offered)
	}
	c := only(t, captures)
	fin := c.finalized
	if fin == nil {
		t.Fatal("no finalized record")
	}
	calls := fin.ByKind["api_calls"]
	if calls.Offered != 2 || calls.Retained != 2 || calls.Dropped != 0 {
		t.Errorf("api_calls offered %d retained %d dropped %d; want both final sets retained", calls.Offered, calls.Retained, calls.Dropped)
	}
	if fin.State != "collected" || fin.Dropped != 0 || fin.QueueCapacityDropped != 0 {
		t.Errorf("finalized state %q, dropped %d (capacity %d); want collected with nothing dropped", fin.State, fin.Dropped, fin.QueueCapacityDropped)
	}
	if fin.BackpressureWaits == 0 {
		t.Error("no admission waited: the ring was not full when finalization wrote")
	}
	checkReconciles(t, c, result.Offered)
}
