package telemetry_test

import (
	"context"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"math"
	"testing"
)

func triggerFloat(v float64) *float64 { return &v }
func triggerInt(v int64) *int64       { return &v }
func triggerUint(v uint64) *uint64    { return &v }

func TestTypedTriggerCollectorContract(t *testing.T) {
	for _, tt := range []struct {
		name    string
		version int
		reading telemetry.Reading
		compare string
		limit   float64
		want    bool
	}{
		{"float", 3, telemetry.Reading{Number: &telemetry.Number{Float: triggerFloat(200.5)}}, ">", 100, true},
		{"signed", 3, telemetry.Reading{Number: &telemetry.Number{Int: triggerInt(-20)}}, "<", -10, true},
		{"unsigned", 3, telemetry.Reading{Number: &telemetry.Number{Uint: triggerUint(200)}}, ">=", 200, true},
		{"zero", 3, telemetry.Reading{Number: &telemetry.Number{Float: triggerFloat(0)}}, ">=", 0, true},
		{"typed below", 3, telemetry.Reading{Number: &telemetry.Number{Uint: triggerUint(200)}}, "<", 100, false},
		{"unavailable", 3, telemetry.Reading{UnavailableReason: telemetry.ReasonUnsupported}, "<=", 0, false},
		{"histogram", 3, telemetry.Reading{Observation: &telemetry.Observation{Kind: "histogram", Histogram: &telemetry.Histogram{Bounds: []string{"+Inf"}, Counts: []uint64{1}}}}, "<=", 0, false},
		{"legacy float", 2, telemetry.Reading{Value: 200.5}, ">", 100, true},
		{"legacy integer", 2, telemetry.Reading{IsInt: true, IntValue: 200}, ">=", 200, true},
		{"normalized float", 3, telemetry.Reading{Value: 200.5}, ">", 100, true},
		{"normalized integer", 3, telemetry.Reading{IsInt: true, IntValue: 200}, ">=", 200, true},
		{"rounded integer", 3, telemetry.Reading{Number: &telemetry.Number{Uint: triggerUint(1<<53 + 1)}}, ">", 1 << 53, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.reading
			r.Name, r.Evidence = "test_metric", telemetry.EvidenceMeasured
			sampler := telemetry.NewFakeSampler(telemetry.DeviceMetadata{UUID: "GPU-test"})
			sampler.Enqueue([]telemetry.Reading{r})
			c := telemetry.NewCollector("typed-trigger", sampler, telemetry.NewFakeClock(1, 1), telemetry.CollectorConfig{SchemaVersion: tt.version}, nil)
			calls := 0
			c.SetSampleHook(func(s telemetry.Sample) {
				calls++
				policy := telemetry.TriggerPolicy{MetricName: r.Name, Threshold: tt.limit, Comparison: tt.compare}
				matched, _, ok := telemetry.EvaluateSample(s, []telemetry.TriggerPolicy{policy})
				if ok != tt.want {
					t.Fatalf("EvaluateSample = %v, want %v: %+v", ok, tt.want, s.Readings)
				}
				if tt.version >= 3 && ok && (matched.Number == nil || matched.Value != 0 || matched.IsInt || matched.IntValue != 0) {
					t.Fatalf("hook did not receive normalized Number: %+v", matched)
				}
				if tt.name == "rounded integer" && *s.Readings[0].Number.Uint != 1<<53+1 {
					t.Fatal("threshold rounding changed the exact reading")
				}
			})
			if err := c.Step(context.Background()); err != nil {
				t.Fatal(err)
			}
			if calls != 1 {
				t.Fatalf("sample hook calls = %d", calls)
			}
		})
	}
}

func TestTypedTriggerMalformedScalars(t *testing.T) {
	for _, tt := range []struct {
		name string
		r    telemetry.Reading
	}{
		{"empty number", telemetry.Reading{Number: &telemetry.Number{}}},
		{"two arms", telemetry.Reading{Number: &telemetry.Number{Float: triggerFloat(0), Uint: triggerUint(0)}}},
		{"conflicting legacy", telemetry.Reading{Value: 1, Number: &telemetry.Number{Float: triggerFloat(0)}}},
		{"absent scalar", telemetry.Reading{Observation: &telemetry.Observation{Kind: "gauge"}}},
		{"histogram kind", telemetry.Reading{Number: &telemetry.Number{Float: triggerFloat(0)}, Observation: &telemetry.Observation{Kind: "histogram"}}},
		{"nonfinite legacy", telemetry.Reading{Value: math.Inf(1)}},
		{"nonfinite typed", telemetry.Reading{Number: &telemetry.Number{Float: triggerFloat(math.NaN())}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.r
			r.Name, r.Evidence = "test_metric", telemetry.EvidenceMeasured
			for _, op := range []string{">", ">=", "<", "<="} {
				p := telemetry.TriggerPolicy{MetricName: r.Name, Comparison: op}
				if p.Matches(r) {
					t.Fatalf("malformed scalar matched %q: %+v", op, r)
				}
			}
		})
	}
}
