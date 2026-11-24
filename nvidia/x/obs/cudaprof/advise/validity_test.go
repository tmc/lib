package advise

import (
	"strings"
	"testing"
)

func TestValidityClockTelemetry(t *testing.T) {
	tests := []struct {
		name string
		data ValidityClockThrottle
		want string
	}{
		{"missing", ValidityClockThrottle{}, "telemetry unavailable"},
		{"clocks only", ValidityClockThrottle{StartSMClockMHz: 2411}, "no throttle reasons recorded"},
		{"mask only", ValidityClockThrottle{ThrottleReasonsBitmask: 0x20}, "throttled mask=0x20"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			got := (Validity{ClockThrottle: test.data}).Normalized().ClockThrottle.Status
			if !strings.HasSuffix(got, "("+test.want+")") {
				t.Fatalf("clock status %q, want suffix %q", got, test.want)
			}
		})
	}
	if got := BuildValidity().ClockThrottle.Status; !strings.HasSuffix(got, "(telemetry unavailable)") {
		t.Fatalf("capture without clock evidence reported %q", got)
	}
}

func TestExtractGPUTelemetryClocks(t *testing.T) {
	status := map[string]any{
		"gpu_telemetry": map[string]any{
			"sample_count": float64(4),
			"throttled":    true,
			"devices": []any{
				map[string]any{
					"index":                    float64(0),
					"start_sm_clock_mhz":       float64(2100),
					"end_sm_clock_mhz":         float64(2400),
					"max_sm_clock_mhz":         float64(2522),
					"throttle_reasons_bitmask": float64(0x4),
				},
			},
		},
	}
	start, end, maxClk, mask, ok := extractGPUTelemetryClocks(status)
	if !ok || start != 2100 || end != 2400 || maxClk != 2522 || mask != 0x4 {
		t.Fatalf("extractGPUTelemetryClocks = (%d, %d, %d, 0x%x, %v), want (2100, 2400, 2522, 0x4, true)", start, end, maxClk, mask, ok)
	}
	if _, _, _, _, ok := extractGPUTelemetryClocks(map[string]any{}); ok {
		t.Fatal("extractGPUTelemetryClocks(empty) = ok, want false")
	}
}
