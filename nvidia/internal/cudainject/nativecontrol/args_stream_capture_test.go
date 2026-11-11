package nativecontrol_test

import "testing"

// TestArgsStreamCapture checks that each args record says whether its launch's
// stream was capturing, asked of cuStreamIsCapturing at the launch: a
// launch into a capturing stream runs nothing, so its record is one no
// kernel record will name. The legacy stream, which cannot capture, is
// never asked; the per-thread one is asked for a _ptsz launch on NULL.
func TestArgsStreamCapture(t *testing.T) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1"}, "args-capture")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Fired != 20 || result.Offered != 1 {
		t.Fatalf("stub delivered %d callbacks and %d kernels, want 20 and 1", result.Fired, result.Offered)
	}
	// One query per launch but the legacy one; 409's nested launch is the
	// same launch and is not asked again.
	if result.CaptureQueries != 8 || result.LegacyQueried != 0 || result.IdleQueried != 1 {
		t.Errorf("capture queries %d, legacy asked %d, idle asked %d; want 8, 0, 1", result.CaptureQueries, result.LegacyQueried, result.IdleQueried)
	}
	launches := assembleArgs(t, only(t, captures).args)
	tests := []struct {
		correlation uint32
		capture     string
		result      int // capture_result, or 0 for none
		domain      string
	}{
		{401, "", 0, "driver"},
		{402, "active", 0, "driver"},
		{403, "active", 0, "runtime"},
		{404, "unknown", 400, "driver"},
		{405, "active", 0, "driver"},
		{406, "", 0, "driver"},
		{407, "", 0, "driver"},
		{408, "invalidated", 0, "driver"},
		{409, "active", 0, "driver"},
	}
	if len(launches) != len(tests) {
		t.Errorf("args records for %d correlations, want %d", len(launches), len(tests))
	}
	for _, tt := range tests {
		l := launches[tt.correlation]
		if l == nil {
			t.Errorf("correlation %d: no args record", tt.correlation)
			continue
		}
		h := l.head
		got := 0
		if h.CaptureResult != nil {
			got = *h.CaptureResult
		}
		if h.Capture != tt.capture || got != tt.result || h.Domain != tt.domain || h.Absent != "" || len(l.image) != 4 {
			t.Errorf("correlation %d: capture %q result %d domain %s absent %q image %x; want capture %q result %d domain %s and 4 bytes",
				tt.correlation, h.Capture, got, h.Domain, h.Absent, l.image, tt.capture, tt.result, tt.domain)
		}
	}
}
