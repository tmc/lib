package nvtelemetry_test

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// TestWindowCounterDelta checks that a cumulative counter is summarized as
// its increase and rate over the window, never as a mean.
func TestWindowCounterDelta(t *testing.T) {
	const sec = int64(1_000_000_000)
	legacy := func(vals ...uint64) []nvtelemetry.Sample {
		var out []nvtelemetry.Sample
		for i, v := range vals {
			out = append(out, nvtelemetry.Sample{QueryStartNanos: int64(i) * sec, Readings: []nvtelemetry.Reading{{
				Name: "ecc_corrected_errors", Unit: "count", DeviceUUID: "GPU-ctr",
				Evidence: nvtelemetry.EvidenceMeasured, Value: float64(v), IntValue: v, IsInt: true,
			}}})
		}
		return out
	}
	tests := []struct {
		name   string
		vals   []uint64
		delta  uint64
		rate   float64
		reason string
	}{
		{"increase", []uint64{100, 100, 100, 160}, 60, 20, ""},
		{"flat", []uint64{7, 7}, 0, 0, ""},
		{"reset", []uint64{100, 5, 9}, 0, 0, nvtelemetry.ReasonCounterReset},
		{"single", []uint64{4}, 0, 0, "insufficient_samples"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ws, _ := nvtelemetry.AggregateWindow("w", 0, 4*sec, legacy(tt.vals...), nvtelemetry.WindowOptions{})
			if len(ws) != 1 {
				t.Fatalf("%d summaries, want 1", len(ws))
			}
			s := ws[0]
			if s.Aggregation != nvtelemetry.AggregationDelta {
				t.Errorf("Aggregation = %q, want %q", s.Aggregation, nvtelemetry.AggregationDelta)
			}
			if s.TimeWeightedMean != 0 || s.ArithmeticMean != 0 {
				t.Errorf("counter averaged: time-weighted %v, arithmetic %v", s.TimeWeightedMean, s.ArithmeticMean)
			}
			if s.Delta != tt.delta || s.RatePerSecond != tt.rate || s.DeltaReason != tt.reason {
				t.Errorf("delta %d, rate %v, reason %q; want %d, %v, %q", s.Delta, s.RatePerSecond, s.DeltaReason, tt.delta, tt.rate, tt.reason)
			}
		})
	}
}

// TestWindowGaugeIsNotDelta checks that gauges keep their means.
func TestWindowGaugeIsNotDelta(t *testing.T) {
	samples := []nvtelemetry.Sample{
		{QueryStartNanos: 0, Readings: []nvtelemetry.Reading{{Name: nvtelemetry.MetricGPUUtilization, Unit: nvtelemetry.UnitPercent, DeviceUUID: "GPU-g", Evidence: nvtelemetry.EvidenceMeasured, Value: 10}}},
		{QueryStartNanos: 10, Readings: []nvtelemetry.Reading{{Name: nvtelemetry.MetricGPUUtilization, Unit: nvtelemetry.UnitPercent, DeviceUUID: "GPU-g", Evidence: nvtelemetry.EvidenceMeasured, Value: 30}}},
	}
	ws, _ := nvtelemetry.AggregateWindow("w", 0, 10, samples, nvtelemetry.WindowOptions{})
	if len(ws) != 1 || ws[0].Aggregation != "" || ws[0].TimeWeightedMean != 20 || ws[0].Delta != 0 {
		t.Fatalf("gauge summary = %+v, want time-weighted mean 20 and no delta", ws)
	}
}
