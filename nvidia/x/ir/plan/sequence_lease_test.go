package plan_test

import (
	"bytes"
	"context"
	"errors"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
	"strings"
	"sync"
	"testing"
)

func TestSequencePlanScopeMultiSequenceIsolation(t *testing.T) {
	scopeA, err := cudaplan.NewSequencePlanScope("seq-A", 1024)
	if err != nil {
		t.Fatalf("NewSequencePlanScope(seq-A): %v", err)
	}
	defer func() {
		if closeErr := scopeA.Close(); closeErr != nil {
			t.Errorf("scopeA.Close(): %v", closeErr)
		}
	}()

	scopeB, err := cudaplan.NewSequencePlanScope("seq-B", 1024)
	if err != nil {
		t.Fatalf("NewSequencePlanScope(seq-B): %v", err)
	}
	defer func() {
		if closeErr := scopeB.Close(); closeErr != nil {
			t.Errorf("scopeB.Close(): %v", closeErr)
		}
	}()

	sharedInitialWeights := []byte{0x10, 0x20, 0x30, 0x40}
	initialKVA := []byte{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08}
	initialKVB := []byte{0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22}

	if err := scopeA.RegisterBuffer("weights", cudaplan.RoleReadOnly, sharedInitialWeights, nil); err != nil {
		t.Fatalf("scopeA.RegisterBuffer(weights): %v", err)
	}
	if err := scopeA.RegisterBuffer("kv_cache", cudaplan.RoleReadWriteTransactional, initialKVA, nil); err != nil {
		t.Fatalf("scopeA.RegisterBuffer(kv_cache): %v", err)
	}

	if err := scopeB.RegisterBuffer("weights", cudaplan.RoleReadOnly, sharedInitialWeights, nil); err != nil {
		t.Fatalf("scopeB.RegisterBuffer(weights): %v", err)
	}
	if err := scopeB.RegisterBuffer("kv_cache", cudaplan.RoleReadWriteTransactional, initialKVB, nil); err != nil {
		t.Fatalf("scopeB.RegisterBuffer(kv_cache): %v", err)
	}

	txA, err := scopeA.BeginStep()
	if err != nil {
		t.Fatalf("scopeA.BeginStep: %v", err)
	}
	txB, err := scopeB.BeginStep()
	if err != nil {
		t.Fatalf("scopeB.BeginStep: %v", err)
	}

	leaseA, err := txA.AcquireEphemeral("act_q", 256, nil)
	if err != nil {
		t.Fatalf("txA.AcquireEphemeral: %v", err)
	}
	ephemeralBReleased := 0
	leaseB, err := txB.AcquireEphemeral("act_q", 256, func() error {
		ephemeralBReleased++
		return nil
	})
	if err != nil {
		t.Fatalf("txB.AcquireEphemeral: %v", err)
	}
	rawSliceB := leaseB.Bytes()
	for i := range rawSliceB {
		rawSliceB[i] = 0x5a
	}

	wantCommittedKVA := []byte{0x91, 0x92, 0x93, 0x94, 0x05, 0x06, 0x07, 0x08}
	if err := scopeA.MutateBuffer("kv_cache", 0, wantCommittedKVA[:4]); err != nil {
		t.Fatalf("scopeA.MutateBuffer: %v", err)
	}
	if err := scopeB.MutateBuffer("kv_cache", 0, []byte{0xde, 0xad, 0xbe, 0xef}); err != nil {
		t.Fatalf("scopeB.MutateBuffer: %v", err)
	}

	if err := leaseA.Release(); err != nil {
		t.Fatalf("leaseA.Release: %v", err)
	}
	if err := txA.Commit(); err != nil {
		t.Fatalf("txA.Commit: %v", err)
	}

	// Simulate context cancellation / kernel fault on seq-B and roll back without releasing leaseB first.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if ctx.Err() == nil {
		t.Fatal("expected cancelled context")
	}
	if err := txB.Rollback(); err != nil {
		t.Fatalf("txB.Rollback: %v", err)
	}

	if got := scopeA.CommittedSteps(); got != 1 {
		t.Fatalf("scopeA.CommittedSteps() = %d, want 1", got)
	}
	if got := scopeB.CommittedSteps(); got != 0 {
		t.Fatalf("scopeB.CommittedSteps() = %d, want 0", got)
	}

	gotKVA, ok := scopeA.BufferBytes("kv_cache")
	if !ok || !bytes.Equal(gotKVA, wantCommittedKVA) {
		t.Fatalf("scopeA kv_cache = %x, want %x", gotKVA, wantCommittedKVA)
	}
	gotKVB, ok := scopeB.BufferBytes("kv_cache")
	if !ok || !bytes.Equal(gotKVB, initialKVB) {
		t.Fatalf("scopeB kv_cache after rollback = %x, want restored %x", gotKVB, initialKVB)
	}
	if !leaseB.Released() || ephemeralBReleased != 1 {
		t.Fatalf("leaseB.Released() = %v, ephemeralBReleased = %d; want true, 1", leaseB.Released(), ephemeralBReleased)
	}
	for i, b := range rawSliceB {
		if b != 0 {
			t.Fatalf("rawSliceB[%d] = 0x%x after Rollback release, want 0", i, b)
		}
	}

	// Concurrent multi-sequence isolation under -race.
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			sc, err := cudaplan.NewSequencePlanScope("concurrent-seq", 512)
			if err != nil {
				t.Errorf("NewSequencePlanScope: %v", err)
				return
			}
			if err := sc.RegisterBuffer("state", cudaplan.RoleReadWriteTransactional, []byte{1, 2, 3, 4}, nil); err != nil {
				t.Errorf("RegisterBuffer: %v", err)
				return
			}
			tx, err := sc.BeginStep()
			if err != nil {
				t.Errorf("BeginStep: %v", err)
				return
			}
			if err := sc.MutateBuffer("state", 0, []byte{9, 9}); err != nil {
				t.Errorf("MutateBuffer: %v", err)
				return
			}
			if idx%2 == 0 {
				if err := tx.Commit(); err != nil {
					t.Errorf("Commit: %v", err)
				}
			} else {
				if err := tx.Rollback(); err != nil {
					t.Errorf("Rollback: %v", err)
				}
			}
			if err := sc.Close(); err != nil {
				t.Errorf("Close: %v", err)
			}
		}(i)
	}
	wg.Wait()
}

func TestSequencePlanScopeReadOnlyMutationDetection(t *testing.T) {
	scope, err := cudaplan.NewSequencePlanScope("seq-ro-guard", 1024)
	if err != nil {
		t.Fatalf("NewSequencePlanScope: %v", err)
	}
	defer func() {
		if closeErr := scope.Close(); closeErr != nil {
			t.Errorf("scope.Close(): %v", closeErr)
		}
	}()

	initialWeights := []byte{0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88}
	initialKV := []byte{0x00, 0x00, 0x00, 0x01}

	if err := scope.RegisterBuffer("w_gate", cudaplan.RoleReadOnly, initialWeights, nil); err != nil {
		t.Fatalf("RegisterBuffer(w_gate): %v", err)
	}
	if err := scope.RegisterBuffer("kv_pos", cudaplan.RoleReadWriteTransactional, initialKV, nil); err != nil {
		t.Fatalf("RegisterBuffer(kv_pos): %v", err)
	}

	tx, err := scope.BeginStep()
	if err != nil {
		t.Fatalf("BeginStep: %v", err)
	}

	// Mutate transactional buffer and corrupt the read-only weight buffer.
	if err := scope.MutateBuffer("kv_pos", 3, []byte{0x02}); err != nil {
		t.Fatalf("MutateBuffer(kv_pos): %v", err)
	}
	if err := scope.MutateBuffer("w_gate", 2, []byte{0xff}); err != nil {
		t.Fatalf("MutateBuffer(w_gate): %v", err)
	}

	commitErr := tx.Commit()
	if commitErr == nil {
		t.Fatal("expected Commit to fail when RoleReadOnly buffer w_gate was mutated")
	}
	if !strings.Contains(commitErr.Error(), "w_gate") || !strings.Contains(commitErr.Error(), "sha256") {
		t.Fatalf("unexpected commit error message: %v", commitErr)
	}
	if got := scope.CommittedSteps(); got != 0 {
		t.Fatalf("CommittedSteps() = %d after failed Commit, want 0", got)
	}

	// Both the transactional buffer and the read-only buffer must be restored to pre-step state.
	gotKV, ok := scope.BufferBytes("kv_pos")
	if !ok || !bytes.Equal(gotKV, initialKV) {
		t.Fatalf("kv_pos after failed Commit = %x, want rolled back %x", gotKV, initialKV)
	}
	gotWeights, ok := scope.BufferBytes("w_gate")
	if !ok || !bytes.Equal(gotWeights, initialWeights) {
		t.Fatalf("w_gate after failed Commit = %x, want restored %x", gotWeights, initialWeights)
	}

	// A subsequent clean step on the same scope must succeed.
	tx2, err := scope.BeginStep()
	if err != nil {
		t.Fatalf("second BeginStep: %v", err)
	}
	if err := scope.MutateBuffer("kv_pos", 3, []byte{0x02}); err != nil {
		t.Fatalf("MutateBuffer(kv_pos) in step 2: %v", err)
	}
	if err := tx2.Commit(); err != nil {
		t.Fatalf("tx2.Commit: %v", err)
	}
	if got := scope.CommittedSteps(); got != 1 {
		t.Fatalf("CommittedSteps() = %d, want 1", got)
	}
}

func TestSequencePlanScopeEphemeralLeaseLeakAndBudget(t *testing.T) {
	scope, err := cudaplan.NewSequencePlanScope("seq-ephemeral", 512)
	if err != nil {
		t.Fatalf("NewSequencePlanScope: %v", err)
	}
	defer func() {
		if closeErr := scope.Close(); closeErr != nil {
			t.Errorf("scope.Close(): %v", closeErr)
		}
	}()

	initialKV := []byte{0x10, 0x20, 0x30, 0x40}
	if err := scope.RegisterBuffer("kv_state", cudaplan.RoleReadWriteTransactional, initialKV, nil); err != nil {
		t.Fatalf("RegisterBuffer(kv_state): %v", err)
	}

	tx, err := scope.BeginStep()
	if err != nil {
		t.Fatalf("BeginStep: %v", err)
	}

	lease1, err := tx.AcquireEphemeral("act_q", 384, nil)
	if err != nil {
		t.Fatalf("AcquireEphemeral(act_q): %v", err)
	}
	if lease1.Name() != "act_q" || lease1.Role() != cudaplan.RoleEphemeralStep {
		t.Fatalf("lease1 Name=%q Role=%v, want act_q, RoleEphemeralStep", lease1.Name(), lease1.Role())
	}

	// Exceeding the 512-byte ephemeral budget must fail with ErrWorkspaceBudgetExceeded.
	if _, err := tx.AcquireEphemeral("overflow_scratch", 256, nil); !errors.Is(err, cudaplan.ErrWorkspaceBudgetExceeded) {
		t.Fatalf("AcquireEphemeral exceeding budget: got %v, want ErrWorkspaceBudgetExceeded", err)
	}

	// Mutate transactional buffer and attempt Commit without releasing lease1.
	if err := scope.MutateBuffer("kv_state", 0, []byte{0x99, 0x88}); err != nil {
		t.Fatalf("MutateBuffer: %v", err)
	}

	commitErr := tx.Commit()
	if commitErr == nil {
		t.Fatal("expected Commit to fail when ephemeral lease act_q was not released")
	}
	if !strings.Contains(commitErr.Error(), "act_q") {
		t.Fatalf("expected Commit error to mention unreleased lease act_q, got: %v", commitErr)
	}
	if got := scope.CommittedSteps(); got != 0 {
		t.Fatalf("CommittedSteps() = %d after leaked-lease Commit, want 0", got)
	}

	// Transactional buffer must have been automatically rolled back on rejected Commit.
	gotKV, ok := scope.BufferBytes("kv_state")
	if !ok || !bytes.Equal(gotKV, initialKV) {
		t.Fatalf("kv_state after rejected Commit = %x, want rolled back %x", gotKV, initialKV)
	}

	// Rollback cleans up the still-held lease1 and restores the ephemeral budget.
	if err := tx.Rollback(); err != nil {
		t.Fatalf("tx.Rollback after failed Commit: %v", err)
	}
	if !lease1.Released() {
		t.Fatal("expected lease1 to be released after tx.Rollback()")
	}
}

func TestSequencePlanScopeHoldOnFailedRelease(t *testing.T) {
	// 1. OwnedBufferLease hold-on-failed-release and retry.
	scope, err := cudaplan.NewSequencePlanScope("seq-hold-release", 1024)
	if err != nil {
		t.Fatalf("NewSequencePlanScope: %v", err)
	}

	var closeCalls = map[string]int{}
	failB2Close := true
	errCloseFailed := errors.New("simulated device free failure")

	for _, name := range []string{"b1", "b2", "b3"} {
		bufName := name
		if err := scope.RegisterBuffer(bufName, cudaplan.RoleReadWriteTransactional, []byte{1, 2, 3, 4}, func() error {
			closeCalls[bufName]++
			if bufName == "b2" && failB2Close {
				return errCloseFailed
			}
			return nil
		}); err != nil {
			t.Fatalf("RegisterBuffer(%s): %v", bufName, err)
		}
	}

	tx, err := scope.BeginStep()
	if err != nil {
		t.Fatalf("BeginStep: %v", err)
	}

	releaseCalls := 0
	failLeaseRelease := true
	errLeaseFailed := errors.New("simulated scratch unmap failure")
	lease, err := tx.AcquireEphemeral("scratch_q", 128, func() error {
		releaseCalls++
		if failLeaseRelease {
			return errLeaseFailed
		}
		return nil
	})
	if err != nil {
		t.Fatalf("AcquireEphemeral: %v", err)
	}
	raw := lease.Bytes()
	raw[0] = 0x7f

	// First Release attempt fails and must retain unreleased ownership.
	if err := lease.Release(); !errors.Is(err, errLeaseFailed) {
		t.Fatalf("first lease.Release() = %v, want %v", err, errLeaseFailed)
	}
	if lease.Released() {
		t.Fatal("lease marked Released() after failed onRelease callback")
	}
	if releaseCalls != 1 {
		t.Fatalf("releaseCalls = %d, want 1", releaseCalls)
	}
	if raw[0] != 0 {
		t.Fatalf("expected buffer slice to be zeroed on Release attempt, got 0x%x", raw[0])
	}

	// Second Release attempt succeeds.
	failLeaseRelease = false
	if err := lease.Release(); err != nil {
		t.Fatalf("second lease.Release() = %v, want nil", err)
	}
	if !lease.Released() {
		t.Fatal("expected lease.Released() == true after successful retry")
	}
	if lease.Bytes() != nil {
		t.Fatal("expected lease.Bytes() == nil after successful release")
	}
	// Third Release call is a no-op and must not invoke onRelease again.
	if err := lease.Release(); err != nil {
		t.Fatalf("third lease.Release() = %v, want nil", err)
	}
	if releaseCalls != 2 {
		t.Fatalf("releaseCalls after idempotent third call = %d, want 2", releaseCalls)
	}

	if err := tx.Commit(); err != nil {
		t.Fatalf("tx.Commit: %v", err)
	}

	// 2. SequencePlanScope.Close() hold-on-failed-close and retry without double-closing b1.
	if err := scope.Close(); !errors.Is(err, errCloseFailed) {
		t.Fatalf("first scope.Close() = %v, want %v", err, errCloseFailed)
	}
	if closeCalls["b1"] != 1 || closeCalls["b2"] != 1 || closeCalls["b3"] != 0 {
		t.Fatalf("closeCalls after first Close = %v, want b1:1 b2:1 b3:0", closeCalls)
	}
	if _, ok := scope.BufferBytes("b1"); ok {
		t.Fatal("expected b1 to be removed after its onClose succeeded")
	}
	if _, ok := scope.BufferBytes("b2"); !ok {
		t.Fatal("expected b2 to be retained after its onClose failed")
	}
	if _, ok := scope.BufferBytes("b3"); !ok {
		t.Fatal("expected b3 to be retained after b2 onClose failed")
	}
	if _, err := scope.BeginStep(); !errors.Is(err, cudaplan.ErrClosed) {
		t.Fatalf("BeginStep after failed Close = %v, want ErrClosed", err)
	}

	// Retry Close(): b1 must not be called again, b2 is retried and succeeds, b3 is closed once.
	failB2Close = false
	if err := scope.Close(); err != nil {
		t.Fatalf("second scope.Close() = %v, want nil", err)
	}
	if closeCalls["b1"] != 1 || closeCalls["b2"] != 2 || closeCalls["b3"] != 1 {
		t.Fatalf("closeCalls after second Close = %v, want b1:1 b2:2 b3:1", closeCalls)
	}

	// Third Close() is idempotent.
	if err := scope.Close(); err != nil {
		t.Fatalf("third scope.Close() = %v, want nil", err)
	}
	if closeCalls["b1"] != 1 || closeCalls["b2"] != 2 || closeCalls["b3"] != 1 {
		t.Fatalf("closeCalls after third Close = %v, want b1:1 b2:2 b3:1", closeCalls)
	}
}

func TestSequencePlanScopeValidationAndEdgeCases(t *testing.T) {
	if _, err := cudaplan.NewSequencePlanScope("", 1024); err == nil {
		t.Fatal("expected error for empty seqID")
	}
	if _, err := cudaplan.NewSequencePlanScope("seq-neg", -1); err == nil {
		t.Fatal("expected error for negative maxEphemeralBytes")
	}

	scope, err := cudaplan.NewSequencePlanScope("seq-valid", 256)
	if err != nil {
		t.Fatalf("NewSequencePlanScope: %v", err)
	}
	defer func() {
		if closeErr := scope.Close(); closeErr != nil {
			t.Errorf("scope.Close(): %v", closeErr)
		}
	}()

	if scope.SeqID() != "seq-valid" {
		t.Fatalf("SeqID() = %q, want seq-valid", scope.SeqID())
	}

	roles := []struct {
		role  cudaplan.BufferRole
		valid bool
		str   string
	}{
		{cudaplan.RoleReadOnly, true, "read_only"},
		{cudaplan.RoleWriteOnly, true, "write_only"},
		{cudaplan.RoleReadWriteTransactional, true, "read_write_transactional"},
		{cudaplan.RoleEphemeralStep, true, "ephemeral_step"},
		{cudaplan.BufferRole(99), false, "BufferRole(99)"},
	}
	for _, tc := range roles {
		if got := tc.role.Valid(); got != tc.valid {
			t.Fatalf("role %v Valid() = %v, want %v", tc.role, got, tc.valid)
		}
		if got := tc.role.String(); got != tc.str {
			t.Fatalf("role %v String() = %q, want %q", tc.role, got, tc.str)
		}
	}

	if err := scope.RegisterBuffer("nil_buf", cudaplan.RoleReadOnly, nil, nil); !errors.Is(err, cudaplan.ErrNilBuffer) {
		t.Fatalf("RegisterBuffer(nil): got %v, want ErrNilBuffer", err)
	}
	if err := scope.RegisterBuffer("ephem_persistent", cudaplan.RoleEphemeralStep, []byte{1}, nil); err == nil {
		t.Fatal("expected error registering RoleEphemeralStep as persistent buffer")
	}
	if err := scope.RegisterBuffer("out", cudaplan.RoleWriteOnly, []byte{1, 2, 3, 4}, nil); err != nil {
		t.Fatalf("RegisterBuffer(out): %v", err)
	}
	if err := scope.RegisterBuffer("out", cudaplan.RoleWriteOnly, []byte{1, 2, 3, 4}, nil); err == nil {
		t.Fatal("expected error registering duplicate buffer name")
	}
	if err := scope.MutateBuffer("missing", 0, []byte{1}); !errors.Is(err, cudaplan.ErrMissingBinding) {
		t.Fatalf("MutateBuffer(missing): got %v, want ErrMissingBinding", err)
	}
	if err := scope.MutateBuffer("out", 3, []byte{1, 2}); !errors.Is(err, cudaplan.ErrShapeMismatch) {
		t.Fatalf("MutateBuffer out of bounds: got %v, want ErrShapeMismatch", err)
	}

	tx, err := scope.BeginStep()
	if err != nil {
		t.Fatalf("BeginStep: %v", err)
	}
	if _, err := scope.BeginStep(); !errors.Is(err, cudaplan.ErrInvocationInFlight) {
		t.Fatalf("concurrent BeginStep: got %v, want ErrInvocationInFlight", err)
	}
	if err := scope.RegisterBuffer("late", cudaplan.RoleReadOnly, []byte{1}, nil); !errors.Is(err, cudaplan.ErrInvocationInFlight) {
		t.Fatalf("RegisterBuffer during active step: got %v, want ErrInvocationInFlight", err)
	}
	if err := tx.Rollback(); err != nil {
		t.Fatalf("tx.Rollback: %v", err)
	}
}
