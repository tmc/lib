package telemetry_test

import (
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"testing"
)

// TestWindowCounterDelta checks that a cumulative counter is summarized as
// its increase and rate over the window, never as a mean.
func TestWindowCounterDelta(t *testing.T) {
	const sec = int64(1_000_000_000)
	legacy := func(vals ...uint64) []telemetry.Sample {
		var out []telemetry.Sample
		for i, v := range vals {
			out = append(out, telemetry.Sample{QueryStartNanos: int64(i) * sec, Readings: []telemetry.Reading{{
				Name: "ecc_corrected_errors", Unit: "count", DeviceUUID: "GPU-ctr",
				Evidence: telemetry.EvidenceMeasured, Value: float64(v), IntValue: v, IsInt: true,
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
		{"reset", []uint64{100, 5, 9}, 0, 0, telemetry.ReasonCounterReset},
		{"single", []uint64{4}, 0, 0, "insufficient_samples"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ws, _ := telemetry.AggregateWindow("w", 0, 4*sec, legacy(tt.vals...), telemetry.WindowOptions{})
			if len(ws) != 1 {
				t.Fatalf("%d summaries, want 1", len(ws))
			}
			s := ws[0]
			if s.Aggregation != telemetry.AggregationDelta {
				t.Errorf("Aggregation = %q, want %q", s.Aggregation, telemetry.AggregationDelta)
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
	samples := []telemetry.Sample{
		{QueryStartNanos: 0, Readings: []telemetry.Reading{{Name: telemetry.MetricGPUUtilization, Unit: telemetry.UnitPercent, DeviceUUID: "GPU-g", Evidence: telemetry.EvidenceMeasured, Value: 10}}},
		{QueryStartNanos: 10, Readings: []telemetry.Reading{{Name: telemetry.MetricGPUUtilization, Unit: telemetry.UnitPercent, DeviceUUID: "GPU-g", Evidence: telemetry.EvidenceMeasured, Value: 30}}},
	}
	ws, _ := telemetry.AggregateWindow("w", 0, 10, samples, telemetry.WindowOptions{})
	if len(ws) != 1 || ws[0].Aggregation != "" || ws[0].TimeWeightedMean != 20 || ws[0].Delta != 0 {
		t.Fatalf("gauge summary = %+v, want time-weighted mean 20 and no delta", ws)
	}
}
