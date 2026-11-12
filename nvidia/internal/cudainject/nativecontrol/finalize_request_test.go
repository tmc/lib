package nativecontrol_test

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

// TestFinalizeRequest covers CUDAPROF_FINALIZE_REQUEST, the finalize route
// owned by whoever runs the capture. The harness stages records the way a
// run whose buffers never fill leaves them inside CUPTI, reaches no exit
// path, and ends itself with SIGKILL, so its journal is finalized only if
// the request watcher finalized it before the kill.
//
// Three arms. Asked: the request file appears and the journal ends in a
// finalized record naming the controller, written while the process was
// still running. Armed and not asked: the same process, the same kill, no
// file, and no finalized record, which is kill-before-finalize. Unarmed:
// the variable unset, the file created anyway, and nothing finalizes, so
// the watcher is what the first arm measured.
func TestFinalizeRequest(t *testing.T) {
	request := filepath.Join(t.TempDir(), "finalize.request")
	armed := []string{"CUDAPROF_FINALIZE_REQUEST=" + request}

	t.Run("asked", func(t *testing.T) {
		result, status, captures := runEnv(t, armed, "finalize-request", "1", "4", "0", "0", "50", "600")
		if !status.Signaled() || status.Signal() != syscall.SIGKILL {
			t.Fatalf("status = %v, want termination by SIGKILL", status)
		}
		c := only(t, captures)
		if !c.capability.FinalizeRequest {
			t.Error("capability finalize_request = false with the variable set")
		}
		if c.finalized == nil {
			t.Fatal("no finalized record: the request did not finalize the journal before the kill")
		}
		if c.finalized.Trigger != "controller" {
			t.Errorf("finalized by %q, want %q", c.finalized.Trigger, "controller")
		}
		if c.finalized.State != "collected" {
			t.Errorf("state = %q, want collected", c.finalized.State)
		}
		if result.Offered == 0 {
			t.Fatal("the finalize delivered no staged record, so the arm proves nothing")
		}
		if n := c.counts[kindActivity] + c.counts[kindAPI] - uint64(c.deviceActive); n != result.Offered {
			t.Errorf("journal holds %d of the %d records the finalize delivered", n, result.Offered)
		}
		if result.After != 0 {
			t.Errorf("the producer accepted %d records after finalizing", result.After)
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(c.path), "finalize.done")); err != nil {
			t.Errorf("finalize.done marker: %v", err)
		}
		checkReconciles(t, c, result.Offered)
	})
	if err := os.Remove(request); err != nil {
		t.Fatalf("the asked arm left no request file: %v", err)
	}

	t.Run("not asked", func(t *testing.T) {
		result, status, captures := runEnv(t, armed, "finalize-request", "1", "4", "0", "0", "0", "300")
		if !status.Signaled() || status.Signal() != syscall.SIGKILL {
			t.Fatalf("status = %v, want termination by SIGKILL", status)
		}
		c := only(t, captures)
		if !c.capability.FinalizeRequest {
			t.Error("capability finalize_request = false with the variable set")
		}
		if c.finalized != nil {
			t.Fatalf("finalized by %q with no request and no exit path", c.finalized.Trigger)
		}
		if result.Offered != 0 {
			t.Errorf("%d staged records were delivered with nothing to flush them", result.Offered)
		}
		if _, err := os.Stat(filepath.Join(filepath.Dir(c.path), "finalize.done")); err == nil {
			t.Error("finalize.done exists beside an unfinalized journal")
		}
	})

	t.Run("unarmed", func(t *testing.T) {
		// The harness creates the file only when the variable names it, so
		// the file is put there first: a watcher that existed would see it.
		if err := os.WriteFile(request, nil, 0600); err != nil {
			t.Fatal(err)
		}
		defer os.Remove(request)
		_, status, captures := run(t, "finalize-request", "1", "4", "0", "0", "0", "300")
		if !status.Signaled() || status.Signal() != syscall.SIGKILL {
			t.Fatalf("status = %v, want termination by SIGKILL", status)
		}
		c := only(t, captures)
		if c.capability.FinalizeRequest {
			t.Error("capability finalize_request = true with the variable unset")
		}
		if c.finalized != nil {
			t.Fatalf("finalized by %q with no watcher armed", c.finalized.Trigger)
		}
	})
}

// TestFinalizeRequestMutation runs the asked arm against a build whose
// watcher never looks at the file. It must lose the finalized record, or
// the asked arm above would pass on any finalize at all.
func TestFinalizeRequestMutation(t *testing.T) {
	request := filepath.Join(t.TempDir(), "finalize.request")
	bin := controlBinary(t, "-DCUDAPROF_TEST_IGNORE_FINALIZE_REQUEST=1")
	_, status, captures := runBuilt(t, bin, []string{"CUDAPROF_FINALIZE_REQUEST=" + request}, "finalize-request", "1", "4", "0", "0", "50", "400")
	if !status.Signaled() || status.Signal() != syscall.SIGKILL {
		t.Fatalf("status = %v, want termination by SIGKILL", status)
	}
	c := only(t, captures)
	if c.finalized != nil {
		t.Fatalf("a watcher that ignores the request still finalized, by %q", c.finalized.Trigger)
	}
}
