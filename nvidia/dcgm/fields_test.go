package dcgm

import "testing"

// TestGpuUtilFields pins the two GPU utilization fields to their DCGM 4.7
// meanings.
//
// DCGM 4.6.1 named field 203, a percentage from 0 to 100,
// DCGM_FI_DEV_GPU_UTIL_RATIO. DCGM 4.7 names 203 DCGM_FI_DEV_GPU_UTIL again
// and gives the _RATIO name to field 1613, a fraction from 0 to 1. So
// FieldDevGpuUtilRatio moved from 203 to 1613 and its readings shrank by a
// factor of 100. A caller that wants the percentage reads FieldDevGpuUtil.
// If this test fails after a regeneration, audit the callers for a change of
// units before keeping the new value.
func TestGpuUtilFields(t *testing.T) {
	for _, tt := range []struct {
		field FieldID
		id    FieldID
		name  string
	}{
		{FieldDevGpuUtil, 203, "DCGM_FI_DEV_GPU_UTIL"},
		{FieldDevGpuUtilRatio, 1613, "DCGM_FI_DEV_GPU_UTIL_RATIO"},
	} {
		if tt.field != tt.id {
			t.Errorf("%s = %d, want %d", tt.name, tt.field, tt.id)
		}
		if got := tt.field.String(); got != tt.name {
			t.Errorf("FieldID(%d).String() = %q, want %q", tt.field, got, tt.name)
		}
	}
}
