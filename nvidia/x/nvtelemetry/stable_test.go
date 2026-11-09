package nvtelemetry

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
)

func TestStableEvidenceFloors(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*SpanWindow)
		want   string
	}{
		{"zero clocks", func(w *SpanWindow) { w.SMClockMHz = FieldSummary{Samples: 5} }, "invalid_sm_clock"},
		{"NaN clock", func(w *SpanWindow) { w.SMClockMHz.Mean = math.NaN() }, "invalid_sm_clock"},
		{"infinite clock", func(w *SpanWindow) { w.SMClockMHz.Mean = math.Inf(1) }, "invalid_sm_clock"},
		{"negative clock", func(w *SpanWindow) { w.SMClockMHz.Mean = -1 }, "invalid_sm_clock"},
		{"all missing clocks", func(w *SpanWindow) { w.SMClockMHz = FieldSummary{} }, "no_sm_clock_samples"},
		{"one sample", func(w *SpanWindow) { w.Samples = 1; w.SMClockMHz.Samples = 1 }, "insufficient_clock_samples"},
		{"four samples", func(w *SpanWindow) { w.Samples = 4; w.SMClockMHz.Samples = 4 }, "insufficient_clock_samples"},
		{"one percent coverage", func(w *SpanWindow) { w.Coverage = .01 }, "insufficient_clock_coverage"},
		{"below coverage boundary", func(w *SpanWindow) { w.Coverage = .799 }, "insufficient_clock_coverage"},
		{"NaN coverage", func(w *SpanWindow) { w.Coverage = math.NaN() }, "insufficient_clock_coverage"},
		{"missing SM readings", func(w *SpanWindow) { w.Samples = 10 }, "insufficient_clock_coverage"},
		{"thermal throttle", func(w *SpanWindow) { w.ClocksEventReasons.Value = nvml.ClocksEventReasonSwThermalSlowdown }, "sw_thermal_slowdown"},
		{"power cap", func(w *SpanWindow) { w.ClocksEventReasons.Value = nvml.ClocksEventReasonSwPowerCap }, "sw_power_cap"},
		{"unknown reason", func(w *SpanWindow) { w.ClocksEventReasons.Value = 1 << 50 }, "0x"},
		{"missing reasons", func(w *SpanWindow) { w.ClocksEventReasons.Unavailable = ReasonUnsupported }, "clock_event_reasons_unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := clockWindow(2000)
			tc.mutate(&w)
			// Every arm is defective: a valid other arm must not mask a NaN or
			// missing-reading failure by producing an unrelated spread failure.
			err := Stable([]SpanWindow{w, w, w, w}, 0)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("Stable = %v, want %s", err, tc.want)
			}
		})
	}
	w := clockWindow(2000)
	w.Coverage = .8
	if err := Stable([]SpanWindow{w, w}, 0); err != nil {
		t.Fatalf("five samples at 80%%: %v", err)
	}
	if err := Stable(nil, 0); err == nil {
		t.Fatal("accepted no windows")
	}
	for _, tol := range []float64{math.NaN(), math.Inf(1), -1} {
		if err := Stable([]SpanWindow{w, w}, tol); err == nil {
			t.Fatalf("accepted tolerance %v", tol)
		}
	}
}

func TestStableMeanCannotHideThrottle(t *testing.T) {
	w := clockWindow(1800)
	w.SMClockMHz.Min = 1500
	w.SMClockMHz.Max = 2100
	if err := Stable([]SpanWindow{w, w, w, w}, 0); err == nil {
		t.Fatal("identical means hid within-arm clock drop")
	}
	w = clockWindow(2000)
	w.SMClockMHz.Min = 1980
	w.SMClockMHz.Max = 2010
	if err := Stable([]SpanWindow{w, w}, 0); err != nil {
		t.Fatalf("bounded within-arm fluctuation: %v", err)
	}
}
