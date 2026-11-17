package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func TestTypedTriggerDetails(t *testing.T) {
	f, i, u, zero := 200.5, int64(-20), uint64(1<<53+1), float64(0)
	for _, tt := range []struct {
		name string
		r    telemetry.Reading
		want float64
	}{
		{"float", telemetry.Reading{Number: &telemetry.Number{Float: &f}}, f},
		{"signed", telemetry.Reading{Number: &telemetry.Number{Int: &i}}, float64(i)},
		{"unsigned", telemetry.Reading{Number: &telemetry.Number{Uint: &u}}, float64(u)},
		{"zero", telemetry.Reading{Number: &telemetry.Number{Float: &zero}}, 0},
		{"legacy float", telemetry.Reading{Value: f}, f},
		{"legacy integer", telemetry.Reading{IsInt: true, IntValue: u}, float64(u)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.r
			r.Name, r.Evidence = "detail_metric", telemetry.EvidenceMeasured
			sampler := telemetry.NewFakeSampler(telemetry.DeviceMetadata{UUID: "GPU-test"})
			sampler.Enqueue([]telemetry.Reading{r})
			c := telemetry.NewCollector("details", sampler, telemetry.NewFakeClock(1, 1), telemetry.CollectorConfig{SchemaVersion: telemetry.SchemaVersionV3}, nil)
			called := false
			c.SetSampleHook(func(s telemetry.Sample) {
				policy := telemetry.TriggerPolicy{MetricName: r.Name, Comparison: ">=", Threshold: tt.want}
				got, _, ok := telemetry.EvaluateSample(s, []telemetry.TriggerPolicy{policy})
				if !ok {
					t.Fatal("typed trigger not admitted")
				}
				called = true
				if value := triggerMetricValue(got); value != tt.want {
					t.Fatalf("CLI trigger detail = %v, want %v", value, tt.want)
				}
			})
			if err := c.Step(t.Context()); err != nil {
				t.Fatal(err)
			}
			if !called {
				t.Fatal("sample hook not called")
			}
		})
	}
}
