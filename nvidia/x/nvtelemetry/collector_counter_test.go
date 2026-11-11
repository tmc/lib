package nvtelemetry_test

import (
	"bytes"
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// TestCollectorCounterMetadata runs the collector over a legacy sampler on
// each versioned stream and checks that the cumulative energy counter it
// emits yields a valid energy summary, both from the retained samples and
// from a replay of the written stream.
func TestCollectorCounterMetadata(t *testing.T) {
	energy := []uint64{1_000, 1_500, 2_500}
	for _, version := range []int{nvtelemetry.SchemaVersionV3, nvtelemetry.SchemaVersionV4, nvtelemetry.SchemaVersionV5} {
		t.Run(map[int]string{3: "v3", 4: "v4", 5: "v5"}[version], func(t *testing.T) {
			sampler := nvtelemetry.NewFakeSampler(nvtelemetry.DeviceMetadata{UUID: "GPU-energy"})
			for _, mj := range energy {
				sampler.Enqueue([]nvtelemetry.Reading{{
					Name: nvtelemetry.MetricTotalEnergyMJ, Unit: nvtelemetry.UnitMillijoules, DeviceUUID: "GPU-energy",
					Evidence: nvtelemetry.EvidenceMeasured, Value: float64(mj), IntValue: mj, IsInt: true,
				}, {
					Name: nvtelemetry.MetricPowerUsageMW, Unit: nvtelemetry.UnitMilliwatts, DeviceUUID: "GPU-energy",
					Evidence: nvtelemetry.EvidenceMeasured, Value: 500, IntValue: 500, IsInt: true,
				}})
			}
			clock := nvtelemetry.NewFakeClock(1_000_000_000, 1_700_000_000_000_000_000)
			cfg := nvtelemetry.CollectorConfig{SchemaVersion: version, IntervalNanos: int64(time.Second)}
			var b bytes.Buffer
			c := nvtelemetry.NewCollector("counter-meta", sampler, clock, cfg, nvtelemetry.NewWriter(&b, cfg))
			if err := c.InitStream(); err != nil {
				t.Fatal(err)
			}
			start := clock.NowMonotonic()
			for range energy {
				if err := c.Step(context.Background()); err != nil {
					t.Fatal(err)
				}
				clock.Advance(time.Second)
			}
			end := clock.NowMonotonic()
			for _, r := range c.Samples()[0].Readings {
				o := r.Observation
				switch r.Name {
				case nvtelemetry.MetricTotalEnergyMJ:
					if o == nil || o.Kind != nvtelemetry.KindCounter || o.CounterEpoch == "" {
						t.Fatalf("energy reading observation = %+v, want counter with epoch", o)
					}
				default:
					if o != nil {
						t.Fatalf("gauge %s observation = %+v, want none", r.Name, o)
					}
				}
			}

			_, es := nvtelemetry.AggregateWindow("w", start, end, c.Samples(), nvtelemetry.WindowOptions{})
			checkEnergy(t, "samples", es, 1_500)

			if _, err := c.Stop(); err != nil {
				t.Fatal(err)
			}
			_, _, replayed, err := nvtelemetry.Replay(&b, 0, nvtelemetry.WindowOptions{})
			if err != nil {
				t.Fatalf("replay: %v", err)
			}
			checkEnergy(t, "replay", replayed["full_run"], 1_500)
		})
	}
}

func checkEnergy(t *testing.T, src string, es []nvtelemetry.EnergySummary, want uint64) {
	t.Helper()
	if len(es) != 1 {
		t.Fatalf("%s: %d energy summaries, want 1", src, len(es))
	}
	if !es[0].Valid || es[0].EnergyConsumedMJ != want {
		t.Fatalf("%s: energy = valid %v %d mJ (reason %q), want valid %d mJ", src, es[0].Valid, es[0].EnergyConsumedMJ, es[0].Reason, want)
	}
}
