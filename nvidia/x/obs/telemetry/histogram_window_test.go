package telemetry_test

import (
	"bytes"
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"math"
	"reflect"
	"strconv"
	"sync"
	"testing"
)

func hwU(v uint64) *uint64   { return &v }
func hwF(v float64) *float64 { return &v }
func hwI(v int64) *int64     { return &v }
func hwReading(start, end int64, counts []uint64, temp string) telemetry.Reading {
	return telemetry.Reading{Name: "window_latency", Unit: telemetry.UnitSeconds, Backend: "fixture", DeviceUUID: "GPU-hw", Evidence: telemetry.EvidenceMeasured, TimestampMonotonic: end, Observation: &telemetry.Observation{Family: "histograms", SourceClass: "synthetic", Producer: "constructed", ProducerVersion: "1", ProducerSchema: "fixture.v5", Kind: "histogram", ClockEpoch: "epoch", UncertaintyNS: hwI(0), Interval: &tracecontract.Interval{Clock: "fixture", Start: start, End: end}, Observer: telemetry.Observer{SamplingCoverage: &telemetry.SamplingCoverage{Status: "unknown"}}, Histogram: &telemetry.Histogram{Bounds: []string{"1", "+Inf"}, Counts: counts, Count: hwU(counts[len(counts)-1]), Temporality: temp}}}
}
func hwSamples(readings ...telemetry.Reading) []telemetry.Sample {
	out := make([]telemetry.Sample, len(readings))
	for i, r := range readings {
		out[i] = telemetry.Sample{Seq: uint64(i + 1), QueryStartNanos: int64(i + 1), QueryEndNanos: int64(i + 2), Readings: []telemetry.Reading{r}}
	}
	return out
}
func hwManifest(samples []telemetry.Sample, version int) *telemetry.Manifest {
	return &telemetry.Manifest{RunID: "histogram-window-control", SchemaVersion: version, Devices: []telemetry.DeviceMetadata{{UUID: "GPU-hw"}}, ClockMonotonicDomain: "fixture", ClockMonotonicEpochID: "epoch", ClockWallDomain: "unix_utc", HasClockCalibration: true, ClockMappingValidFrom: 1, ClockMappingValidUntil: 100000, StartTimeMonotonic: 1, EndTimeMonotonic: 100000, StartTimeUnix: 101, EndTimeUnix: 100100, IsComplete: true, TotalSamples: uint64(len(samples))}
}
func hwCanonical(t *testing.T, samples []telemetry.Sample, version int) (*telemetry.Manifest, []telemetry.Sample) {
	t.Helper()
	var b bytes.Buffer
	m := hwManifest(samples, version)
	m.IsComplete = false
	m.TotalSamples = 0
	w := telemetry.NewWriter(&b, telemetry.CollectorConfig{})
	if e := w.WriteManifest(m); e != nil {
		t.Fatal(e)
	}
	for i := range samples {
		if e := w.WriteSample(&samples[i]); e != nil {
			t.Fatal(e)
		}
	}
	m.IsComplete = true
	m.TotalSamples = uint64(len(samples))
	m.LostRecordsByFamily = w.FamilyLoss()
	if e := w.WriteManifest(m); e != nil {
		t.Fatal(e)
	}
	decoded, _, out, e := telemetry.ReadStreamStrict(bytes.NewReader(b.Bytes()), 0)
	if e != nil {
		t.Fatal(e)
	}
	return decoded, out
}
func hwOptions(m *telemetry.Manifest, p telemetry.HistogramWindowPolicy) telemetry.HistogramWindowOptions {
	return telemetry.HistogramWindowOptions{Manifest: m, Policy: p, ClockDomain: "fixture", ClockEpoch: "epoch"}
}
func hwAggregate(t *testing.T, readings []telemetry.Reading, p telemetry.HistogramWindowPolicy) telemetry.HistogramWindowSummary {
	t.Helper()
	m, s := hwCanonical(t, hwSamples(readings...), telemetry.SchemaVersionV5)
	out, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, hwOptions(m, p))
	if e != nil || len(out) != 1 {
		t.Fatalf("aggregate %v %v", out, e)
	}
	return out[0]
}

func TestHistogramWindowAvailable(t *testing.T) {
	for _, policy := range []telemetry.HistogramWindowPolicy{telemetry.HistogramWindowDelta, telemetry.HistogramWindowCumulativeDifference} {
		t.Run(string(policy), func(t *testing.T) {
			a, b := hwReading(10, 20, []uint64{1, 2}, "delta"), hwReading(20, 30, []uint64{2, 3}, "delta")
			want := []uint64{3, 5}
			if policy == telemetry.HistogramWindowCumulativeDifference {
				a = hwReading(1, 10, []uint64{1, 2}, "cumulative")
				b = hwReading(1, 30, []uint64{3, 5}, "cumulative")
				want = []uint64{2, 3}
			}
			a.Observation.Histogram.Sum = hwF(-2)
			b.Observation.Histogram.Sum = hwF(0)
			a.Observation.Histogram.Min = hwF(-2)
			a.Observation.Histogram.Max = hwF(1)
			b.Observation.Histogram.Min = hwF(-1)
			b.Observation.Histogram.Max = hwF(1)
			out := hwAggregate(t, []telemetry.Reading{a, b}, policy)
			if out.Status != telemetry.HistogramWindowAvailable || !reflect.DeepEqual(out.Histogram.Counts, want) || *out.Histogram.Count != want[1] || out.CoverageStatus != telemetry.HistogramWindowCompleteDeclaredIntervals || out.CoveredDurationNanos != 20 || out.ObserverCoverage.Status != "unknown" {
				t.Fatalf("result %+v", out)
			}
			if out.SumStatus != telemetry.HistogramWindowFieldAvailable {
				t.Fatal(out)
			}
			if policy == telemetry.HistogramWindowCumulativeDifference && (out.Histogram.Min != nil || out.MinStatus != telemetry.HistogramWindowFieldNotDerivable) {
				t.Fatal("cumulative extrema", out)
			}
		})
	}
}

func TestHistogramWindowRefusals(t *testing.T) {
	rows := []struct {
		name   string
		mutate func(*telemetry.Reading, *telemetry.Reading)
		reason telemetry.HistogramWindowReason
	}{
		{"gap", func(a, b *telemetry.Reading) { b.Observation.Interval.Start = 21 }, telemetry.HistogramWindowReasonGap},
		{"overlap", func(a, b *telemetry.Reading) { b.Observation.Interval.Start = 19 }, telemetry.HistogramWindowReasonOverlap},
		{"straddle", func(a, b *telemetry.Reading) { a.Observation.Interval.Start = 9 }, telemetry.HistogramWindowReasonStraddlingInterval},
		{"duplicate", func(a, b *telemetry.Reading) {
			b.Observation.Interval.Start = 10
			b.Observation.Interval.End = 20
			b.TimestampMonotonic = 20
		}, telemetry.HistogramWindowReasonDuplicateInterval},
		{"missing interval", func(a, b *telemetry.Reading) { b.Observation.Interval = nil }, telemetry.HistogramWindowReasonMissingInterval},
		{"unknown uncertainty", func(a, b *telemetry.Reading) { b.Observation.UncertaintyNS = nil }, telemetry.HistogramWindowReasonUnknownUncertainty},
		{"positive uncertainty", func(a, b *telemetry.Reading) { b.Observation.UncertaintyNS = hwI(1) }, telemetry.HistogramWindowReasonBoundaryUncertainty},
		{"clock", func(a, b *telemetry.Reading) { b.Observation.Interval.Clock = "other" }, telemetry.HistogramWindowReasonClockMismatch},
		{"epoch", func(a, b *telemetry.Reading) { b.Observation.ClockEpoch = "other" }, telemetry.HistogramWindowReasonClockMismatch},
		{"bounds", func(a, b *telemetry.Reading) { b.Observation.Histogram.Bounds[0] = "2" }, telemetry.HistogramWindowReasonSchemaChanged},
		{"producer", func(a, b *telemetry.Reading) { b.Observation.ProducerVersion = "2" }, telemetry.HistogramWindowReasonIdentityChanged},
		{"observer pass", func(a, b *telemetry.Reading) { b.Observation.Observer.Pass = "other" }, telemetry.HistogramWindowReasonIdentityChanged},
		{"temporal", func(a, b *telemetry.Reading) { b.Observation.Histogram.Temporality = "cumulative" }, telemetry.HistogramWindowReasonTemporalityMismatch},
		{"count-only", func(a, b *telemetry.Reading) {
			a.Observation.Histogram.Bounds = []string{}
			a.Observation.Histogram.Counts = []uint64{}
			b.Observation.Histogram.Bounds = []string{}
			b.Observation.Histogram.Counts = []uint64{}
		}, telemetry.HistogramWindowReasonMissingBuckets},
		{"no-recorded", func(a, b *telemetry.Reading) {
			h := b.Observation.Histogram
			h.Bounds = []string{}
			h.Counts = []uint64{}
			h.Count = hwU(0)
			h.Flags = 1
			b.Evidence = telemetry.EvidenceUnavailable
			b.UnavailableReason = "no_recorded_value"
		}, telemetry.HistogramWindowReasonNoRecordedValue},
		{"unavailable", func(a, b *telemetry.Reading) {
			b.Observation.Histogram = nil
			b.Evidence = telemetry.EvidenceUnavailable
			b.UnavailableReason = "missing"
		}, telemetry.HistogramWindowReasonSourceUnavailable},
		{"overflow", func(a, b *telemetry.Reading) {
			a.Observation.Histogram.Counts = []uint64{math.MaxUint64, math.MaxUint64}
			a.Observation.Histogram.Count = hwU(math.MaxUint64)
		}, telemetry.HistogramWindowReasonCountOverflow},
	}
	for _, row := range rows {
		t.Run(row.name, func(t *testing.T) {
			a := hwReading(10, 20, []uint64{1, 2}, "delta")
			b := hwReading(20, 30, []uint64{2, 3}, "delta")
			row.mutate(&a, &b)
			x := hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowDelta)
			if x.Reason != row.reason || x.Histogram != nil || x.Status == telemetry.HistogramWindowAvailable {
				t.Fatalf("%+v want %s", x, row.reason)
			}
		})
	}
}

func TestHistogramWindowCumulativeRefusals(t *testing.T) {
	for _, row := range []struct {
		name   string
		mutate func(*telemetry.Reading, *telemetry.Reading)
		reason telemetry.HistogramWindowReason
	}{
		{"origin", func(a, b *telemetry.Reading) { b.Observation.Interval.Start = 2 }, telemetry.HistogramWindowReasonAggregationEpochChanged},
		{"missing endpoint", func(a, b *telemetry.Reading) { a.Observation.Interval.End = 11; a.TimestampMonotonic = 11 }, telemetry.HistogramWindowReasonMissingEndpoint},
		{"decrease", func(a, b *telemetry.Reading) {
			b.Observation.Histogram.Counts = []uint64{0, 1}
			b.Observation.Histogram.Count = hwU(1)
		}, telemetry.HistogramWindowReasonCounterDecrease},
		{"invalid interval cdf", func(a, b *telemetry.Reading) {
			a.Observation.Histogram.Counts = []uint64{5, 10}
			a.Observation.Histogram.Count = hwU(10)
			b.Observation.Histogram.Counts = []uint64{9, 11}
			b.Observation.Histogram.Count = hwU(11)
		}, telemetry.HistogramWindowReasonInvalidIntervalCDF},
	} {
		t.Run(row.name, func(t *testing.T) {
			a := hwReading(1, 10, []uint64{1, 2}, "cumulative")
			b := hwReading(1, 30, []uint64{3, 5}, "cumulative")
			row.mutate(&a, &b)
			x := hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowCumulativeDifference)
			if x.Reason != row.reason {
				t.Fatalf("%+v want%s", x, row.reason)
			}
		})
	}
	// A recovered endpoint does not hide an observed intermediate decrease.
	a := hwReading(1, 10, []uint64{5, 10}, "cumulative")
	mid := hwReading(1, 20, []uint64{1, 2}, "cumulative")
	b := hwReading(1, 30, []uint64{9, 15}, "cumulative")
	if x := hwAggregate(t, []telemetry.Reading{a, mid, b}, telemetry.HistogramWindowCumulativeDifference); x.Reason != telemetry.HistogramWindowReasonCounterDecrease {
		t.Fatal(x)
	}
}

func TestHistogramWindowOptionalAndEmpty(t *testing.T) {
	for _, policy := range []telemetry.HistogramWindowPolicy{telemetry.HistogramWindowDelta, telemetry.HistogramWindowCumulativeDifference} {
		a, b := hwReading(10, 20, []uint64{0, 0}, "delta"), hwReading(20, 30, []uint64{0, 0}, "delta")
		if policy == telemetry.HistogramWindowCumulativeDifference {
			a = hwReading(1, 10, []uint64{0, 0}, "cumulative")
			b = hwReading(1, 30, []uint64{0, 0}, "cumulative")
		}
		for _, r := range []*telemetry.Reading{&a, &b} {
			r.Observation.Histogram.Bounds = []string{}
			r.Observation.Histogram.Counts = []uint64{}
		}
		x := hwAggregate(t, []telemetry.Reading{a, b}, policy)
		if x.Status != telemetry.HistogramWindowAvailable || *x.Histogram.Count != 0 || len(x.Histogram.Counts) != 0 {
			t.Fatal("empty schema", x)
		}
	}

	a := hwReading(10, 20, []uint64{0, 0}, "delta")
	b := hwReading(20, 30, []uint64{0, 0}, "delta")
	a.Observation.Histogram.Sum = hwF(0)
	b.Observation.Histogram.Sum = hwF(0)
	x := hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowDelta)
	if x.Status != telemetry.HistogramWindowAvailable || *x.Histogram.Count != 0 || x.Histogram.Sum == nil || *x.Histogram.Sum != 0 || x.MinStatus != telemetry.HistogramWindowFieldEmpty {
		t.Fatal(x)
	}
	b.Observation.Histogram.Sum = nil
	x = hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowDelta)
	if x.Histogram.Sum != nil || x.SumStatus != telemetry.HistogramWindowFieldMissing {
		t.Fatal(x)
	}
	a = hwReading(10, 20, []uint64{1, 2}, "delta")
	b = hwReading(20, 30, []uint64{2, 3}, "delta")
	a.Observation.Histogram.Sum = hwF(math.MaxFloat64)
	b.Observation.Histogram.Sum = hwF(math.MaxFloat64)
	a.Observation.Histogram.Min = hwF(0)
	b.Observation.Histogram.Min = hwF(1)
	x = hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowDelta)
	if x.Status != telemetry.HistogramWindowAvailable || x.SumStatus != telemetry.HistogramWindowFieldNonfinite || x.Histogram.Sum != nil || x.MinStatus != telemetry.HistogramWindowFieldAvailable || x.MaxStatus != telemetry.HistogramWindowFieldMissing {
		t.Fatal(x)
	}
	a.Observation.Histogram.Counts = []uint64{1<<53 + 1, 1<<53 + 1}
	a.Observation.Histogram.Count = hwU(1<<53 + 1)
	b.Observation.Histogram.Counts = []uint64{math.MaxUint64 - (1<<53 + 1), math.MaxUint64 - (1<<53 + 1)}
	b.Observation.Histogram.Count = hwU(math.MaxUint64 - (1<<53 + 1))
	x = hwAggregate(t, []telemetry.Reading{a, b}, telemetry.HistogramWindowDelta)
	if *x.Histogram.Count != math.MaxUint64 || x.Histogram.Counts[0] != math.MaxUint64 {
		t.Fatal("precision", x)
	}
}

func TestHistogramWindowImportedDirect(t *testing.T) {
	for _, temp := range []string{"delta", "cumulative"} {
		t.Run(temp, func(t *testing.T) {
			a := hwReading(10, 20, []uint64{1, 2}, temp)
			b := hwReading(20, 30, []uint64{2, 3}, temp)
			policy := telemetry.HistogramWindowDelta
			if temp == "cumulative" {
				a = hwReading(1, 10, []uint64{1, 2}, temp)
				b = hwReading(1, 30, []uint64{3, 5}, temp)
				policy = telemetry.HistogramWindowCumulativeDifference
			}
			// Direct imported fixture exercises the actual restricted importer separately
			// from the mapped export/import cell, which is blocked by its attribute cap.
			scope := "github.com/tmc/lib/nvidia/x/nvtelemetry"
			for _, p := range []*telemetry.Reading{&a, &b} {
				o := p.Observation
				o.UncertaintyNS = nil
				o.SourceClass = "imported"
				o.ClockEpoch = "unix"
				o.OTLPScopeName = &scope
				o.OTLPClock = &telemetry.OTLPClockMetadata{ClockDomain: "fixture", HasClockCalibration: true}
				p.TimestampUnix = p.TimestampMonotonic + 100
				p.TimestampMonotonic = 0
				o.Interval.Clock = "unix"
				o.Interval.Start += 100
				o.Interval.End += 100
			}
			mapping := &telemetry.UnixTimeMapping{SourceClockDomain: "fixture", SourceClockEpoch: "epoch", SourceValidFromNanos: 1, SourceValidUntilNanos: 40, UnixOffsetNanos: 100, Provenance: "constructed"}
			var importedReadings []telemetry.Reading
			for _, reading := range []telemetry.Reading{a, b} {
				var raw bytes.Buffer
				if e := telemetry.WriteOTLPMetrics(&raw, []telemetry.Reading{reading}, telemetry.ExportOptions{HistogramBindings: []telemetry.HistogramBinding{{Name: "window_latency", Unit: telemetry.UnitSeconds}}}); e != nil {
					t.Fatal(e)
				}
				imported, e := telemetry.ReadOTLPHistogramMetrics(context.Background(), bytes.NewReader(raw.Bytes()), telemetry.OTLPReadOptions{HistogramBindings: []telemetry.HistogramBinding{{Name: "window_latency", Unit: telemetry.UnitSeconds}}})
				if e != nil {
					t.Fatal(e)
				}
				importedReadings = append(importedReadings, imported.Readings...)
			}
			m, s := hwCanonical(t, hwSamples(importedReadings...), telemetry.SchemaVersionV5)
			opts := hwOptions(m, policy)
			opts.ClockDomain = "unix"
			opts.ClockEpoch = "unix"
			x, e := telemetry.AggregateHistogramWindow("window", 110, 130, s, opts)
			if e != nil || len(x) != 1 || x[0].Status != telemetry.HistogramWindowAvailable || x[0].Sources[0].SourceClass != "imported" || x[0].ObserverCoverage.Status != "unknown" {
				t.Fatalf("%+v %v", x, e)
			}
			opts.UnixTimeMapping = mapping
			x, e = telemetry.AggregateHistogramWindow("window", 110, 130, s, opts)
			if e != nil || x[0].Reason != telemetry.HistogramWindowReasonClockMismatch {
				t.Fatal(x, e)
			}
		})
	}
}

func TestHistogramWindowLegacyAndOwnership(t *testing.T) {
	for _, version := range []int{telemetry.SchemaVersionV3, telemetry.SchemaVersionV4} {
		a := hwReading(10, 30, []uint64{1, 2}, "")
		a.Observation.Histogram.Count = nil
		if version == telemetry.SchemaVersionV3 {
			a.Observation.Observer = telemetry.Observer{}
		}
		m, s := hwCanonical(t, hwSamples(a), version)
		x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, hwOptions(m, telemetry.HistogramWindowDelta))
		if e != nil || x[0].Reason != telemetry.HistogramWindowReasonTemporalUnknown {
			t.Fatal(x, e)
		}
	}
	m, s := hwCanonical(t, hwSamples(hwReading(10, 30, []uint64{1, 2}, "delta")), telemetry.SchemaVersionV5)
	opts := hwOptions(m, telemetry.HistogramWindowDelta)
	x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, opts)
	if e != nil {
		t.Fatal(e)
	}
	x[0].Histogram.Counts[0] = 99
	*x[0].Histogram.Count = 99
	x[0].Sources[0].Interval.Start = 0
	x[0].Sources[0].Observer.SamplingCoverage.Status = "fake"
	again, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, opts)
	if e != nil || again[0].Histogram.Counts[0] != 1 || *again[0].Histogram.Count != 2 || again[0].Sources[0].Interval.Start != 10 || again[0].ObserverCoverage.Status != "unknown" {
		t.Fatal(again, e)
	}
	for _, row := range []struct {
		name   string
		mutate func(*telemetry.HistogramWindowOptions)
		reason telemetry.HistogramWindowReason
	}{
		{"missing manifest", func(o *telemetry.HistogramWindowOptions) { o.Manifest = nil }, telemetry.HistogramWindowReasonMissingManifest},
		{"incomplete", func(o *telemetry.HistogramWindowOptions) { copy := *m; copy.IsComplete = false; o.Manifest = &copy }, telemetry.HistogramWindowReasonIncompleteStream},
		{"unknown loss", func(o *telemetry.HistogramWindowOptions) {
			copy := *m
			copy.LostRecordsByFamily = map[string]tracecontract.Loss{"histograms": {Unknown: true, Total: 1}}
			o.Manifest = &copy
		}, telemetry.HistogramWindowReasonUnknownLoss},
		{"loss", func(o *telemetry.HistogramWindowOptions) {
			copy := *m
			copy.LostRecordsByFamily = map[string]tracecontract.Loss{"histograms": {Total: 2, Dropped: 1}}
			o.Manifest = &copy
		}, telemetry.HistogramWindowReasonLostReadings},
	} {
		t.Run(row.name, func(t *testing.T) {
			o := opts
			row.mutate(&o)
			x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, o)
			if e != nil || x[0].Reason != row.reason {
				t.Fatal(x, e)
			}
		})
	}
	for _, limit := range []int{-1, 65537} {
		o := opts
		o.MaxReadings = limit
		if _, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, o); e == nil {
			t.Fatal("reading option limit", limit)
		}
	}
	for _, field := range []string{"readings", "series", "bounds"} {
		o := opts
		switch field {
		case "readings":
			o.MaxReadings = 1
		case "series":
			o.MaxSeries = 1
		case "bounds":
			o.MaxBounds = 1
		}
		_, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, o)
		if field == "bounds" && e == nil {
			t.Fatal("bound limit")
		}
		if field != "bounds" && e != nil {
			t.Fatal(e)
		}
	}
	t.Run("omitted samples", func(t *testing.T) {
		copy := *m
		copy.TotalSamples = 2
		if _, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, hwOptions(&copy, telemetry.HistogramWindowDelta)); e == nil {
			t.Fatal("accounting")
		}
	})
}

func TestHistogramWindowLocalMappingAndMalformedReset(t *testing.T) {
	m, s := hwCanonical(t, hwSamples(hwReading(10, 20, []uint64{1, 2}, "delta"), hwReading(20, 30, []uint64{2, 3}, "delta")), telemetry.SchemaVersionV5)
	opts := hwOptions(m, telemetry.HistogramWindowDelta)
	opts.ClockDomain = "unix"
	opts.ClockEpoch = "unix"
	opts.UnixTimeMapping = &telemetry.UnixTimeMapping{SourceClockDomain: "fixture", SourceClockEpoch: "epoch", SourceValidFromNanos: 1, SourceValidUntilNanos: 40, UnixOffsetNanos: 100, Provenance: "constructed"}
	x, e := telemetry.AggregateHistogramWindow("window", 110, 130, s, opts)
	if e != nil || x[0].Status != telemetry.HistogramWindowAvailable || x[0].Sources[0].AppliedUnixTimeMapping == nil || x[0].Sources[0].Interval.Clock != "fixture" || x[0].Sources[0].SourceClass != "synthetic" {
		t.Fatal(x, e)
	}
	for _, row := range []struct {
		name   string
		mutate func(*telemetry.HistogramWindowOptions)
		reason telemetry.HistogramWindowReason
	}{
		{"range", func(o *telemetry.HistogramWindowOptions) {
			copy := *o.UnixTimeMapping
			copy.SourceValidUntilNanos = 29
			o.UnixTimeMapping = &copy
		}, telemetry.HistogramWindowReasonClockMismatch},
		{"offset overflow", func(o *telemetry.HistogramWindowOptions) {
			copy := *o.UnixTimeMapping
			copy.UnixOffsetNanos = math.MaxInt64
			o.UnixTimeMapping = &copy
		}, telemetry.HistogramWindowReasonClockMismatch},
		{"calibration range", func(o *telemetry.HistogramWindowOptions) {
			copy := *m
			copy.ClockMappingValidUntil = 29
			o.Manifest = &copy
		}, telemetry.HistogramWindowReasonClockMismatch},
		{"unknown calibration", func(o *telemetry.HistogramWindowOptions) {
			copy := *m
			copy.HasClockCalibration = false
			copy.ClockCalibrationBoundsNanos = 0
			o.Manifest = &copy
		}, telemetry.HistogramWindowReasonUnknownUncertainty},
		{"nonzero calibration", func(o *telemetry.HistogramWindowOptions) {
			copy := *m
			copy.ClockCalibrationBoundsNanos = 1
			o.Manifest = &copy
		}, telemetry.HistogramWindowReasonBoundaryUncertainty},
	} {
		t.Run(row.name, func(t *testing.T) {
			o := opts
			row.mutate(&o)
			x, e := telemetry.AggregateHistogramWindow("window", 110, 130, s, o)
			if e != nil || x[0].Reason != row.reason {
				t.Fatal(x, e)
			}
		})
	}
	rUnix := hwReading(10, 30, []uint64{1, 2}, "delta")
	rUnix.TimestampUnix = 129
	mu, su := hwCanonical(t, hwSamples(rUnix), telemetry.SchemaVersionV5)
	ou := opts
	ou.Manifest = mu
	xu, eu := telemetry.AggregateHistogramWindow("window", 110, 130, su, ou)
	if eu != nil || xu[0].Reason != telemetry.HistogramWindowReasonClockMismatch {
		t.Fatal(xu, eu)
	}
	r := hwReading(1, 30, []uint64{1, 2}, "cumulative")
	r.Observation.CounterReset = true
	var raw bytes.Buffer
	w := telemetry.NewWriter(&raw, telemetry.CollectorConfig{})
	if e := w.WriteManifest(hwManifest(nil, telemetry.SchemaVersionV5)); e != nil {
		t.Fatal(e)
	}
	if e := w.WriteSample(&telemetry.Sample{Seq: 1, Readings: []telemetry.Reading{r}}); e == nil {
		t.Fatal("illegal histogram reset flag serialized")
	}
}

func TestHistogramWindowLimits(t *testing.T) {
	// Canonical individual Sample.Readings is independently capped at4096.
	// Many bounded samples reach the new total-readings/series maxima.
	for _, row := range []struct {
		name                          string
		count, readLimit, seriesLimit int
		unique                        bool
		wantError                     bool
	}{
		{"default readings", 4096, 0, 0, false, false},
		{"default one over", 4097, 0, 0, false, true},
		{"custom readings", 4097, 4097, 0, false, false},
		{"maximum readings", 65536, 65536, 0, false, false},
		{"maximum one over", 65537, 65536, 0, false, true},
		{"default series", 4096, 4096, 0, true, false},
		{"default series one over", 4097, 4097, 0, true, true},
		{"custom series", 4097, 4097, 4097, true, false},
		{"maximum series", 65536, 65536, 65536, true, false},
	} {
		t.Run(row.name, func(t *testing.T) {
			var samples []telemetry.Sample
			for i := 0; i < row.count; i++ {
				if i%4096 == 0 {
					samples = append(samples, telemetry.Sample{Seq: uint64(len(samples) + 1), QueryStartNanos: int64(len(samples) + 1), QueryEndNanos: int64(len(samples) + 2)})
				}
				r := hwReading(10+int64(i), 11+int64(i), []uint64{0, 0}, "delta")
				if row.unique {
					r.Name = fmt.Sprintf("window_%d", i)
					r.Observation.Interval.Start = 10
					r.Observation.Interval.End = 30
					r.TimestampMonotonic = 30
				}
				samples[len(samples)-1].Readings = append(samples[len(samples)-1].Readings, r)
			}
			m, s := hwCanonical(t, samples, telemetry.SchemaVersionV5)
			o := hwOptions(m, telemetry.HistogramWindowDelta)
			o.MaxReadings = row.readLimit
			o.MaxSeries = row.seriesLimit
			end := int64(10 + row.count)
			if row.unique {
				end = 30
			}
			x, e := telemetry.AggregateHistogramWindow("window", 10, end, s, o)
			if (e != nil) != row.wantError {
				t.Fatalf("limit error %v want%v", e, row.wantError)
			}
			if e == nil {
				if len(x) == 0 || x[0].Status != telemetry.HistogramWindowAvailable {
					t.Fatal("reachable positive", x[0])
				}
				if row.unique && len(x) != row.count {
					t.Fatal(len(x))
				}
			}
		})
	}
	for _, row := range []struct {
		name         string
		count, limit int
		wantError    bool
	}{
		{"default bounds", 257, 0, false}, {"default bound one over", 258, 0, true}, {"custom bounds", 258, 258, false}, {"maximum bounds", 4097, 4097, false}, {"custom one over", 258, 257, true},
	} {
		t.Run(row.name, func(t *testing.T) {
			r := hwReading(10, 30, []uint64{0, 0}, "delta")
			h := r.Observation.Histogram
			h.Bounds = make([]string, row.count)
			h.Counts = make([]uint64, row.count)
			for i := 0; i < row.count-1; i++ {
				h.Bounds[i] = strconv.Itoa(i)
			}
			h.Bounds[row.count-1] = "+Inf"
			m, s := hwCanonical(t, hwSamples(r), telemetry.SchemaVersionV5)
			o := hwOptions(m, telemetry.HistogramWindowDelta)
			o.MaxBounds = row.limit
			x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, o)
			if (e != nil) != row.wantError {
				t.Fatal(e, row.wantError)
			}
			if e == nil && x[0].Status != telemetry.HistogramWindowAvailable {
				t.Fatal(x)
			}
		})
	}
}

func TestHistogramWindowIdentityAndMissing(t *testing.T) {
	for _, foreign := range []bool{false, true} {
		r := hwReading(10, 30, []uint64{1, 2}, "delta")
		clock := "fixture"
		if foreign {
			clock = "foreign"
		}
		r.Observation.Assignment = &telemetry.EntityAssignment{Source: "constructed", SourceRevision: "1", State: "unknown", ClockDomain: clock, ClockEpoch: "epoch", StartNanos: 1, EndNanos: 40, Sharing: "unknown"}
		x := hwAggregate(t, []telemetry.Reading{r}, telemetry.HistogramWindowDelta)
		if foreign && x.Reason != telemetry.HistogramWindowReasonClockMismatch || !foreign && x.Status != telemetry.HistogramWindowAvailable {
			t.Fatal("assignment clock", x)
		}
	}

	for _, row := range []struct {
		name   string
		mutate func(*telemetry.Reading)
		reason telemetry.HistogramWindowReason
	}{
		{"name collision", func(r *telemetry.Reading) { r.Name = telemetry.MetricGPUUtilization; r.Unit = telemetry.UnitPercent }, telemetry.HistogramWindowReasonScalarNameCollision},
		{"missing producer", func(r *telemetry.Reading) { r.Observation.Producer = "" }, telemetry.HistogramWindowReasonMissingIdentity},
		{"missing clock", func(r *telemetry.Reading) { r.Observation.Interval.Clock = "" }, telemetry.HistogramWindowReasonMissingClock},
		{"missing epoch", func(r *telemetry.Reading) { r.Observation.ClockEpoch = "" }, telemetry.HistogramWindowReasonMissingEpoch},
	} {
		t.Run(row.name, func(t *testing.T) {
			r := hwReading(10, 30, []uint64{1, 2}, "delta")
			row.mutate(&r)
			x := hwAggregate(t, []telemetry.Reading{r}, telemetry.HistogramWindowDelta)
			if x.Reason != row.reason {
				t.Fatal(x)
			}
		})
	}
	for _, version := range []int{telemetry.SchemaVersionV3, telemetry.SchemaVersionV4} {
		r := hwReading(10, 30, []uint64{1, 2}, "")
		r.Name = telemetry.MetricGPUUtilization
		r.Unit = telemetry.UnitPercent
		r.Observation.Histogram.Count = nil
		if version == telemetry.SchemaVersionV3 {
			r.Observation.Observer = telemetry.Observer{}
		}
		m, s := hwCanonical(t, hwSamples(r), version)
		x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, hwOptions(m, telemetry.HistogramWindowDelta))
		if e != nil || x[0].Reason != telemetry.HistogramWindowReasonTemporalUnknown {
			t.Fatal(x, e)
		}
	}
}

func hwProjected(r telemetry.Reading) telemetry.Reading {
	o := r.Observation
	i := o.Interval
	o.OTLPSourceTime = &telemetry.OTLPSourceTime{SourceClass: o.SourceClass, SourceClockEpoch: o.ClockEpoch, SourceMonotonicEndNanos: r.TimestampMonotonic, SourceIntervalPresent: true, SourceIntervalClock: i.Clock, SourceIntervalStartNanos: i.Start, SourceIntervalEndNanos: i.End, MappingDomain: i.Clock, MappingEpoch: o.ClockEpoch, MappingValidFromNanos: 1, MappingValidUntilNanos: 100000, MappingUnixOffsetNanos: 100, MappingProvenance: "constructed"}
	o.UncertaintyNS = nil
	o.SourceClass = "imported"
	o.ClockEpoch = "unix"
	scope := "github.com/tmc/lib/nvidia/x/nvtelemetry"
	o.OTLPScopeName = &scope
	o.OTLPClock = &telemetry.OTLPClockMetadata{ClockDomain: "fixture", HasClockCalibration: true}
	r.TimestampUnix = r.TimestampMonotonic + 100
	r.TimestampMonotonic = 0
	i.Start += 100
	i.End += 100
	i.Clock = "unix"
	return r
}

func TestHistogramWindowProjectedCanonicalEpoch(t *testing.T) {
	a := hwProjected(hwReading(1, 10, []uint64{1, 2}, "cumulative"))
	b := hwProjected(hwReading(1, 30, []uint64{3, 5}, "cumulative"))
	m, s := hwCanonical(t, hwSamples(a, b), telemetry.SchemaVersionV5)
	o := hwOptions(m, telemetry.HistogramWindowCumulativeDifference)
	o.ClockDomain = "unix"
	o.ClockEpoch = "unix"
	x, e := telemetry.AggregateHistogramWindow("window", 110, 130, s, o)
	if e != nil || x[0].Status != telemetry.HistogramWindowAvailable || x[0].Sources[0].OTLPSourceTime == nil {
		t.Fatal(x, e)
	}
	// Constructed canonical projected fields are not credit for the blocked OTLP export/import cell.
	b.Observation.OTLPSourceTime.SourceClockEpoch = "other"
	b.Observation.OTLPSourceTime.MappingEpoch = "other"
	m, s = hwCanonical(t, hwSamples(a, b), telemetry.SchemaVersionV5)
	o.Manifest = m
	x, e = telemetry.AggregateHistogramWindow("window", 110, 130, s, o)
	if e != nil || x[0].Reason != telemetry.HistogramWindowReasonEpochMismatch {
		t.Fatal(x, e)
	}
}

func TestHistogramWindowConcurrentOwnership(t *testing.T) {
	m, s := hwCanonical(t, hwSamples(hwReading(10, 30, []uint64{1, 2}, "delta")), telemetry.SchemaVersionV5)
	o := hwOptions(m, telemetry.HistogramWindowDelta)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 20; j++ {
				x, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, o)
				if e != nil || *x[0].Histogram.Count != 2 {
					t.Error(x, e)
					return
				}
				x[0].Histogram.Counts[0] = 99
				x[0].Sources[0].Interval.Start = 99
			}
		}()
	}
	wg.Wait()
	if s[0].Readings[0].Observation.Histogram.Counts[0] != 1 {
		t.Fatal("input changed")
	}
}

func TestHistogramWindowIntermediateCDFAndDiscontinuity(t *testing.T) {
	a := hwReading(1, 10, []uint64{5, 10}, "cumulative")
	mid := hwReading(1, 20, []uint64{9, 11}, "cumulative")
	b := hwReading(1, 30, []uint64{10, 20}, "cumulative")
	x := hwAggregate(t, []telemetry.Reading{a, mid, b}, telemetry.HistogramWindowCumulativeDifference)
	if x.Reason != telemetry.HistogramWindowReasonInvalidIntervalCDF {
		t.Fatal(x)
	}
	samples := hwSamples(hwReading(10, 30, []uint64{1, 2}, "delta"))
	samples[0].ClockDiscontinuity = true
	samples[0].ClockDiscontinuityReason = "constructed step"
	m, s := hwCanonical(t, samples, telemetry.SchemaVersionV5)
	out, e := telemetry.AggregateHistogramWindow("window", 10, 30, s, hwOptions(m, telemetry.HistogramWindowDelta))
	if e != nil || out[0].Reason != telemetry.HistogramWindowReasonClockMismatch {
		t.Fatal(out, e)
	}
}
