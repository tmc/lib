package nativecontrol_test

import "testing"

func TestEmptyActivityBufferAccountsForNativeDrops(t *testing.T) {
	_, status, captures := run(t, "empty-buffer-drops")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	if c.finalized == nil || c.finalized.NativeDropped != 7 {
		t.Fatalf("finalized record %+v, want 7 native drops", c.finalized)
	}
}
