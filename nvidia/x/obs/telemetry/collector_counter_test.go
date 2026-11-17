package telemetry_test

import (
	"bytes"
	"context"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"testing"
	"time"
)

// TestCollectorCounterMetadata runs the collector over a legacy sampler on
// each versioned stream and checks that the cumulative energy counter it
// emits yields a valid energy summary, both from the retained samples and
// from a replay of the written stream.
func TestCollectorCounterMetadata(t *testing.T) {
	energy := []uint64{1_000, 1_500, 2_500}
	for _, version := range []int{telemetry.SchemaVersionV3, telemetry.SchemaVersionV4, telemetry.SchemaVersionV5} {
		t.Run(map[int]string{3: "v3", 4: "v4", 5: "v5"}[version], func(t *testing.T) {
			sampler := telemetry.NewFakeSampler(telemetry.DeviceMetadata{UUID: "GPU-energy"})
			for _, mj := range energy {
				sampler.Enqueue([]telemetry.Reading{{
					Name: telemetry.MetricTotalEnergyMJ, Unit: telemetry.UnitMillijoules, DeviceUUID: "GPU-energy",
					Evidence: telemetry.EvidenceMeasured, Value: float64(mj), IntValue: mj, IsInt: true,
				}, {
					Name: telemetry.MetricPowerUsageMW, Unit: telemetry.UnitMilliwatts, DeviceUUID: "GPU-energy",
					Evidence: telemetry.EvidenceMeasured, Value: 500, IntValue: 500, IsInt: true,
				}})
			}
			clock := telemetry.NewFakeClock(1_000_000_000, 1_700_000_000_000_000_000)
			cfg := telemetry.CollectorConfig{SchemaVersion: version, IntervalNanos: int64(time.Second)}
			var b bytes.Buffer
			c := telemetry.NewCollector("counter-meta", sampler, clock, cfg, telemetry.NewWriter(&b, cfg))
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
				case telemetry.MetricTotalEnergyMJ:
					if o == nil || o.Kind != telemetry.KindCounter || o.CounterEpoch == "" {
						t.Fatalf("energy reading observation = %+v, want counter with epoch", o)
					}
				default:
					if o != nil {
						t.Fatalf("gauge %s observation = %+v, want none", r.Name, o)
					}
				}
			}

			_, es := telemetry.AggregateWindow("w", start, end, c.Samples(), telemetry.WindowOptions{})
			checkEnergy(t, "samples", es, 1_500)

			if _, err := c.Stop(); err != nil {
				t.Fatal(err)
			}
			_, _, replayed, err := telemetry.Replay(&b, 0, telemetry.WindowOptions{})
			if err != nil {
				t.Fatalf("replay: %v", err)
			}
			checkEnergy(t, "replay", replayed["full_run"], 1_500)
		})
	}
}

func checkEnergy(t *testing.T, src string, es []telemetry.EnergySummary, want uint64) {
	t.Helper()
	if len(es) != 1 {
		t.Fatalf("%s: %d energy summaries, want 1", src, len(es))
	}
	if !es[0].Valid || es[0].EnergyConsumedMJ != want {
		t.Fatalf("%s: energy = valid %v %d mJ (reason %q), want valid %d mJ", src, es[0].Valid, es[0].EnergyConsumedMJ, es[0].Reason, want)
	}
}
