package telemetry_test

import (
	"bytes"
	"context"
	"encoding/json"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"math"
	"testing"
	"time"
)

const precisionDevice = "GPU-window-precision"

type precisionSampler struct {
	devices []telemetry.DeviceMetadata
	batches [][]telemetry.Reading
	next    int
}

func (s *precisionSampler) Devices() []telemetry.DeviceMetadata {
	return s.devices
}

func (s *precisionSampler) Sample(context.Context) ([]telemetry.Reading, error) {
	if s.next == len(s.batches) {
		return nil, nil
	}
	readings := s.batches[s.next]
	s.next++
	return readings, nil
}

type precisionMetric struct {
	name  string
	unit  string
	first *telemetry.Number
	last  *telemetry.Number
	kind  string
}

func replayV3Precision(t *testing.T, metrics []precisionMetric) ([]telemetry.Sample, map[string][]telemetry.WindowSummary, map[string][]telemetry.EnergySummary) {
	t.Helper()
	batches := make([][]telemetry.Reading, 2)
	for _, metric := range metrics {
		for i, number := range []*telemetry.Number{metric.first, metric.last} {
			observation := &telemetry.Observation{Kind: metric.kind}
			if metric.kind == "counter" {
				observation.CounterEpoch = "boot-1"
			}
			batches[i] = append(batches[i], telemetry.Reading{
				Name: metric.name, Unit: metric.unit, DeviceUUID: precisionDevice,
				Evidence: telemetry.EvidenceMeasured, Number: number, Observation: observation,
			})
		}
	}

	clock := telemetry.NewFakeClock(100, 1_000)
	sampler := &precisionSampler{
		devices: []telemetry.DeviceMetadata{{UUID: precisionDevice}},
		batches: batches,
	}
	var stream bytes.Buffer
	cfg := telemetry.CollectorConfig{SchemaVersion: telemetry.SchemaVersionV3}
	writer := telemetry.NewWriter(&stream, cfg)
	collector := telemetry.NewCollector("window-precision", sampler, clock, cfg, writer)
	if err := collector.InitStream(); err != nil {
		t.Fatalf("init collector: %v", err)
	}
	for i := range batches {
		if err := collector.Step(context.Background()); err != nil {
			t.Fatalf("collect sample %d: %v", i, err)
		}
		clock.Advance(10 * time.Nanosecond)
	}
	if _, err := collector.Stop(); err != nil {
		t.Fatalf("stop collector: %v", err)
	}
	raw := append([]byte(nil), stream.Bytes()...)
	manifest, _, samples, err := telemetry.ReadStreamStrict(bytes.NewReader(raw), 0)
	if err != nil {
		t.Fatalf("read V3 stream strictly: %v", err)
	}
	if manifest.SchemaVersion != telemetry.SchemaVersionV3 {
		t.Fatalf("schema version = %d, want V3", manifest.SchemaVersion)
	}
	for _, sample := range samples {
		for _, reading := range sample.Readings {
			if reading.Number == nil {
				t.Fatalf("reader lost canonical number for %s", reading.Name)
			}
		}
	}
	_, windows, energy, err := telemetry.Replay(bytes.NewReader(raw), 0, telemetry.WindowOptions{})
	if err != nil {
		t.Fatalf("replay V3 stream: %v", err)
	}
	return samples, windows, energy
}

func TestIndependentV3WindowSummaryPreservesUintAbove2Pow53(t *testing.T) {
	const two53 = uint64(1) << 53
	const large = two53 + 1
	const largeNext = large + 10
	negLarge, negLargeNext := -int64(large), -int64(large+2)
	minInt, maxInt := int64(math.MinInt64), int64(math.MaxInt64)
	maxUint, maxUintPrev := uint64(math.MaxUint64), uint64(math.MaxUint64-1)
	energyLast := large + 10
	metrics := []precisionMetric{
		{name: "precision_uint", unit: "count", first: &telemetry.Number{Uint: u64ptr(large)}, last: &telemetry.Number{Uint: u64ptr(largeNext)}, kind: "gauge"},
		{name: "precision_int", unit: "count", first: &telemetry.Number{Int: i64ptr(negLarge)}, last: &telemetry.Number{Int: i64ptr(negLargeNext)}, kind: "gauge"},
		{name: "precision_max_int", unit: "count", first: &telemetry.Number{Int: i64ptr(maxInt)}, last: &telemetry.Number{Int: i64ptr(maxInt)}, kind: "gauge"},
		{name: "precision_max_uint", unit: "count", first: &telemetry.Number{Uint: u64ptr(maxUintPrev)}, last: &telemetry.Number{Uint: u64ptr(maxUint)}, kind: "gauge"},
		{name: "precision_min_int", unit: "count", first: &telemetry.Number{Int: i64ptr(minInt)}, last: &telemetry.Number{Int: i64ptr(minInt)}, kind: "gauge"},
		{name: "precision_exact", unit: "count", first: &telemetry.Number{Uint: u64ptr(two53)}, last: &telemetry.Number{Uint: u64ptr(two53 + 2)}, kind: "gauge"},
		{name: "precision_zero", unit: "count", first: &telemetry.Number{Uint: u64ptr(0)}, last: &telemetry.Number{Uint: u64ptr(0)}, kind: "gauge"},
		{name: telemetry.MetricTotalEnergyMJ, unit: telemetry.UnitMillijoules, first: &telemetry.Number{Uint: u64ptr(large)}, last: &telemetry.Number{Uint: u64ptr(energyLast)}, kind: "counter"},
	}
	samples, windows, energy := replayV3Precision(t, metrics)
	if len(samples) != 2 {
		t.Fatalf("got %d V3 samples, want 2", len(samples))
	}
	gotNumbers := make(map[string][]*telemetry.Number)
	for _, sample := range samples {
		for _, reading := range sample.Readings {
			gotNumbers[reading.Name] = append(gotNumbers[reading.Name], reading.Number)
		}
	}
	if got := gotNumbers["precision_uint"]; len(got) != 2 || *got[0].Uint != large || *got[1].Uint != largeNext {
		t.Fatalf("uint64 Number arm changed in reader: %+v", got)
	}
	if got := gotNumbers["precision_int"]; len(got) != 2 || *got[0].Int != negLarge || *got[1].Int != negLargeNext {
		t.Fatalf("int64 Number arm changed in reader: %+v", got)
	}
	if got := gotNumbers["precision_max_uint"]; len(got) != 2 || *got[0].Uint != maxUintPrev || *got[1].Uint != maxUint {
		t.Fatalf("MaxUint64 Number arm changed in reader: %+v", got)
	}
	if got := gotNumbers["precision_min_int"]; len(got) != 2 || *got[0].Int != minInt || *got[1].Int != minInt {
		t.Fatalf("MinInt64 Number arm changed in reader: %+v", got)
	}

	rows := make(map[string]telemetry.WindowSummary)
	for _, summary := range windows["full_run"] {
		rows[summary.MetricName] = summary
	}
	for _, name := range []string{"precision_uint", "precision_int", "precision_max_int", "precision_max_uint", telemetry.MetricTotalEnergyMJ} {
		summary, ok := rows[name]
		if !ok {
			t.Fatalf("inexact metric row %q disappeared from replay", name)
		}
		if summary.SampleValuesStatus != telemetry.WindowSampleValuesUnavailable || summary.SampleValuesReason != telemetry.ReasonIntegerPrecision {
			t.Fatalf("%s status/reason = %q/%q", name, summary.SampleValuesStatus, summary.SampleValuesReason)
		}
		if summary.Min != 0 || summary.Max != 0 || summary.StartValue != 0 || summary.EndValue != 0 {
			t.Fatalf("%s exposed rounded extrema/endpoints: %+v", name, summary)
		}
		if summary.SampleCount != 2 || summary.TotalDurationNanos != 20 {
			t.Fatalf("%s lost row metadata: %+v", name, summary)
		}
		if name == telemetry.MetricTotalEnergyMJ {
			// A counter is never averaged; its exact delta survives above 2^53.
			if summary.Aggregation != telemetry.AggregationDelta || summary.Delta != energyLast-large || summary.ArithmeticMean != 0 || summary.TimeWeightedMean != 0 {
				t.Fatalf("%s counter delta or means: %+v", name, summary)
			}
		} else if summary.ArithmeticMean == 0 || summary.TimeWeightedMean == 0 {
			t.Fatalf("%s lost floating means: %+v", name, summary)
		}
	}
	for _, name := range []string{"precision_exact", "precision_zero", "precision_min_int"} {
		summary, ok := rows[name]
		if !ok || summary.SampleValuesStatus != "" || summary.SampleValuesReason != "" {
			t.Fatalf("exact sample values changed legacy status for %q: %+v", name, summary)
		}
	}
	if got := rows["precision_exact"]; got.StartValue != float64(two53) || got.EndValue != float64(two53+2) {
		t.Fatalf("exact binary64 boundary values changed: %+v", got)
	}
	if got := rows["precision_min_int"]; got.Min != float64(minInt) || got.Max != float64(minInt) {
		t.Fatalf("exact MinInt64 values refused: %+v", got)
	}
	if len(energy["full_run"]) != 1 {
		t.Fatalf("got %d energy summaries, want 1", len(energy["full_run"]))
	}
	e := energy["full_run"][0]
	if !e.Valid || e.ResetDetected || e.StartEnergyMJ != large || e.EndEnergyMJ != energyLast || e.EnergyConsumedMJ != 10 {
		t.Fatalf("exact EnergySummary changed: %+v", e)
	}
	encoded, err := json.Marshal(rows["precision_uint"])
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(encoded, []byte(`"sample_values_status":"unavailable"`)) || !bytes.Contains(encoded, []byte(telemetry.ReasonIntegerPrecision)) {
		t.Fatalf("precision refusal missing from public JSON summary: %s", encoded)
	}
}

func u64ptr(value uint64) *uint64 { return &value }
func i64ptr(value int64) *int64   { return &value }

func TestV3PrecisionStatusDoesNotClaimMetricUnavailable(t *testing.T) {
	const inexact = uint64(1)<<53 + 1
	metrics := []precisionMetric{{
		name: "inexact-with-gap", unit: "count",
		first: &telemetry.Number{Uint: u64ptr(inexact)}, last: &telemetry.Number{Uint: u64ptr(inexact + 2)}, kind: "gauge",
	}}
	samples, windows, _ := replayV3Precision(t, metrics)
	if len(samples) != 2 || len(windows["full_run"]) != 1 {
		t.Fatal("inexact sample values removed the metric row")
	}
	s := windows["full_run"][0]
	if s.SampleValuesStatus != telemetry.WindowSampleValuesUnavailable || s.SampleCount != 2 || s.CoveredDurationNanos != 10 {
		t.Fatalf("sample-value refusal was confused with metric availability: %+v", s)
	}
	if s.SampleValuesReason != telemetry.ReasonIntegerPrecision {
		t.Fatalf("sample-value reason = %q", s.SampleValuesReason)
	}
}

func TestV3CounterMetadataControlsEnergy(t *testing.T) {
	value := func(n uint64, epoch string, reset bool) telemetry.Reading {
		return telemetry.Reading{
			Name: telemetry.MetricTotalEnergyMJ, Unit: telemetry.UnitMillijoules,
			DeviceUUID: precisionDevice, Evidence: telemetry.EvidenceMeasured,
			Number:      &telemetry.Number{Uint: u64ptr(n)},
			Observation: &telemetry.Observation{Kind: "counter", CounterEpoch: epoch, CounterReset: reset},
		}
	}
	unavailable := func(epoch string) telemetry.Reading {
		return telemetry.Reading{
			Name: telemetry.MetricTotalEnergyMJ, Unit: telemetry.UnitMillijoules,
			DeviceUUID: precisionDevice, Evidence: telemetry.EvidenceUnavailable,
			UnavailableReason: telemetry.ReasonUnsupported,
			Observation:       &telemetry.Observation{Kind: "counter", CounterEpoch: epoch},
		}
	}
	tests := []struct {
		name   string
		points []telemetry.Reading
		valid  bool
		reset  bool
		reason string
	}{
		{"zero-delta", []telemetry.Reading{value(0, "boot-1", false), value(0, "boot-1", false)}, true, false, ""},
		{"counter-reset", []telemetry.Reading{value(100, "boot-1", false), value(110, "boot-1", true)}, false, true, telemetry.ReasonCounterReset},
		{"epoch-change", []telemetry.Reading{value(100, "boot-1", false), value(110, "boot-2", false)}, false, true, telemetry.ReasonCounterReset},
		{"missing-epoch", []telemetry.Reading{value(100, "", false), value(110, "", false)}, false, false, "missing_counter_epoch"},
		{"unavailable-gap", []telemetry.Reading{value(100, "boot-1", false), unavailable("boot-1"), value(110, "boot-1", false)}, false, false, telemetry.ReasonGapExceeded},
		{"invalid-kind", []telemetry.Reading{value(100, "boot-1", false), value(110, "boot-1", false)}, false, false, "invalid_counter_type"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			points := append([]telemetry.Reading(nil), tt.points...)
			if tt.name == "invalid-kind" {
				points[0].Observation.Kind = "gauge"
				points[1].Observation.Kind = "gauge"
			}
			var stream bytes.Buffer
			writer := telemetry.NewWriter(&stream, telemetry.CollectorConfig{})
			manifest := telemetry.Manifest{
				RunID: "v3-counter-metadata", SchemaVersion: telemetry.SchemaVersionV3,
				Devices: []telemetry.DeviceMetadata{{UUID: precisionDevice}}, StartTimeMonotonic: 100,
			}
			if err := writer.WriteManifest(&manifest); err != nil {
				t.Fatalf("write V3 manifest: %v", err)
			}
			for i := range points {
				sample := telemetry.Sample{
					Seq: uint64(i + 1), QueryStartNanos: int64(100 + i*10), QueryEndNanos: int64(100 + i*10),
					Readings: []telemetry.Reading{points[i]},
				}
				if err := writer.WriteSample(&sample); err != nil {
					t.Fatalf("write V3 sample %d: %v", i, err)
				}
			}
			manifest.TotalSamples = uint64(len(points))
			manifest.EndTimeMonotonic = int64(100 + (len(points)-1)*10)
			manifest.IsComplete = true
			if err := writer.WriteManifest(&manifest); err != nil {
				t.Fatalf("write V3 completion: %v", err)
			}
			_, _, energies, err := telemetry.Replay(bytes.NewReader(stream.Bytes()), 0, telemetry.WindowOptions{})
			if err != nil {
				t.Fatalf("replay V3 energy stream: %v", err)
			}
			if len(energies["full_run"]) != 1 {
				t.Fatalf("got %d V3 energy summaries, want 1", len(energies["full_run"]))
			}
			got := energies["full_run"][0]
			if got.Valid != tt.valid || got.ResetDetected != tt.reset || got.Reason != tt.reason {
				t.Fatalf("energy = %+v; want valid=%v reset=%v reason=%q", got, tt.valid, tt.reset, tt.reason)
			}
		})
	}
}
