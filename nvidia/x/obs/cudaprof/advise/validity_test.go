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
