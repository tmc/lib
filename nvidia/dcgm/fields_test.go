package dcgm

import "testing"

// TestGpuUtilRatioIsPercentField pins FieldDevGpuUtilRatio to field 203.
//
// The pinned DCGM 4.6.1 headers name field 203 DCGM_FI_DEV_GPU_UTIL_RATIO,
// and field 203 reports GPU utilization as a percentage from 0 to 100.
// DCGM 4.7.0-2 renames 203 back to DCGM_FI_DEV_GPU_UTIL and gives the
// _RATIO name to a new field, 1613, that reports a fraction from 0.0 to 1.0.
// Regenerating fields.gen.go from 4.7 headers would therefore move
// FieldDevGpuUtilRatio to 1613 and silently divide every reading a caller
// takes through it by 100. If this test fails after a regeneration, callers
// must be audited for the change of units before the new value is kept.
func TestGpuUtilRatioIsPercentField(t *testing.T) {
	if FieldDevGpuUtilRatio != 203 {
		t.Errorf("FieldDevGpuUtilRatio = %d, want 203 (percent 0-100)", FieldDevGpuUtilRatio)
	}
	if FieldDevGpuUtil != FieldDevGpuUtilRatio {
		t.Errorf("FieldDevGpuUtil = %d, want FieldDevGpuUtilRatio (%d)", FieldDevGpuUtil, FieldDevGpuUtilRatio)
	}
	if got, want := FieldDevGpuUtilRatio.String(), "DCGM_FI_DEV_GPU_UTIL_RATIO"; got != want {
		t.Errorf("FieldDevGpuUtilRatio.String() = %q, want %q", got, want)
	}
}
