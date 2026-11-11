package autotune

import (
	"bytes"
	"encoding/json"
	"math"
	"testing"
)

func observationCandidate(name string, cost float64) ScheduleCandidate {
	return ScheduleCandidate{Name: name, Target: "sm_90a", Stages: 2, CTAGroup: 1, AnalyticalCostUS: cost}
}
func recordTiming(t *testing.T, m *OnlineCostModel, c ScheduleCandidate, ns uint64) {
	t.Helper()
	if err := m.RecordObservation("shape", c, StallProfile{}, RangeMetrics{DurationNS: ns}); err != nil {
		t.Fatal(err)
	}
}
func selectedObservation(t *testing.T, m *OnlineCostModel, c []ScheduleCandidate) string {
	t.Helper()
	best, _, err := m.SelectBest("shape", HardwareTwin{}, c)
	if err != nil {
		t.Fatal(err)
	}
	return best.Name
}
func TestObservationMissingTimingPreservesRanking(t *testing.T) {
	m := NewOnlineCostModel()
	a, b := observationCandidate("a", 10), observationCandidate("b", 20)
	recordTiming(t, m, a, 50000)
	recordTiming(t, m, b, 30000)
	if got := selectedObservation(t, m, []ScheduleCandidate{a, b}); got != "b" {
		t.Fatal(got)
	}
	recordTiming(t, m, a, 0)
	r := m.shapes["shape"].Candidates["a"]
	if r.EMALatencyUS != 50 || r.LatencyObservations != 1 || r.Observations != 2 || selectedObservation(t, m, []ScheduleCandidate{a, b}) != "b" {
		t.Fatalf("missing timing changed measured evidence: %+v", r)
	}
	recordTiming(t, m, a, 10000)
	if r.EMALatencyUS != 30 || r.LatencyObservations != 2 || selectedObservation(t, m, []ScheduleCandidate{a, b}) != "a" {
		t.Fatalf("real timing not learned: %+v", r)
	}
}
func TestObservationCountersBeforeFirstTiming(t *testing.T) {
	m := NewOnlineCostModel()
	c := observationCandidate("a", 0)
	stalls := StallProfile{TotalSamples: 100, StallLongScoreboard: 80, StallNotSelected: 20}
	if err := m.RecordObservation("shape", c, stalls, RangeMetrics{RegisterCount: 98}); err != nil {
		t.Fatal(err)
	}
	r := m.shapes["shape"].Candidates["a"]
	if r.LatencyObservations != 0 || r.EMALatencyUS != 0 || r.LastMetrics.RegisterCount != 98 {
		t.Fatalf("counter became timing: %+v", r)
	}
	_, rec, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{c})
	if err == nil || rec.Bottleneck != BottleneckMemoryLatency {
		t.Fatalf("want unavailable cost with independent guidance: %+v %v", rec, err)
	}
	recordTiming(t, m, c, 23000)
	if r.EMALatencyUS != 23 || r.LatencyObservations != 1 || r.Observations != 2 {
		t.Fatalf("first timing not initialized: %+v", r)
	}
	if got := selectedObservation(t, m, []ScheduleCandidate{c}); got != "a" {
		t.Fatal(got)
	}
}
func TestObservationRejectsInvalidAnalyticalCost(t *testing.T) {
	for _, v := range []float64{-1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		t.Run(stringCost(v), func(t *testing.T) {
			m := NewOnlineCostModel()
			c := observationCandidate("a", 10)
			recordTiming(t, m, c, 50000)
			before, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			bad := c
			bad.AnalyticalCostUS = v
			if err := m.RecordObservation("shape", bad, StallProfile{}, RangeMetrics{}); err == nil {
				t.Fatal("invalid estimate accepted")
			}
			after, err := json.Marshal(m)
			if err != nil || !bytes.Equal(before, after) {
				t.Fatalf("rejected observation mutated model: %v", err)
			}
			recordTiming(t, m, c, 10000)
			if r := m.shapes["shape"].Candidates["a"]; r.EMALatencyUS != 30 || r.LatencyObservations != 2 {
				t.Fatalf("later valid timing poisoned: %+v", r)
			}
		})
	}
}
func stringCost(v float64) string {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "positive_inf"
	case math.IsInf(v, -1):
		return "negative_inf"
	default:
		return "negative"
	}
}
func TestObservationNoArbitraryCostFallback(t *testing.T) {
	m := NewOnlineCostModel()
	c := []ScheduleCandidate{observationCandidate("zero", 0), observationCandidate("negative", -1), observationCandidate("NaN", math.NaN()), observationCandidate("inf", math.Inf(1))}
	if got, _, err := m.SelectBest("shape", HardwareTwin{}, c); err == nil || got.Name != "" {
		t.Fatalf("unusable cost selected: %+v %v", got, err)
	}
	good := observationCandidate("finite", 20)
	if got := selectedObservation(t, m, append(c, good)); got != "finite" {
		t.Fatal(got)
	}
}
func cacheObject(t *testing.T, m *OnlineCostModel) map[string]any {
	t.Helper()
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var v map[string]any
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatal(err)
	}
	return v
}
func cachedRecord(v map[string]any) map[string]any {
	return v["shapes"].(map[string]any)["shape"].(map[string]any)["candidates"].(map[string]any)["a"].(map[string]any)
}
func TestObservationCacheRoundTripAndLegacy(t *testing.T) {
	m := NewOnlineCostModel()
	c := observationCandidate("a", 10)
	recordTiming(t, m, c, 50000)
	recordTiming(t, m, c, 0)
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var back OnlineCostModel
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	r := back.shapes["shape"].Candidates["a"]
	if r.Observations != 2 || r.LatencyObservations != 1 || r.EMALatencyUS != 50 || r.LastMetrics.DurationNS != 0 {
		t.Fatalf("counts conflated: %+v", r)
	}
	for _, lastNS := range []float64{0, 50000} {
		v := cacheObject(t, m)
		old := cachedRecord(v)
		delete(old, "latency_observations")
		old["ema_latency_us"] = 30.
		old["last_metrics"].(map[string]any)["duration_ns"] = lastNS
		old["last_stalls"].(map[string]any)["stall_barrier"] = uint64(7)
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &back); err != nil {
			t.Fatal(err)
		}
		r = back.shapes["shape"].Candidates["a"]
		if r.LatencyObservations != 0 || r.EMALatencyUS != 0 || r.Observations != 2 || r.LastMetrics.DurationNS != uint64(lastNS) || r.LastStalls.StallBarrier != 7 {
			t.Fatalf("legacy provenance invented or counters lost: %+v", r)
		}
		recordTiming(t, &back, c, 17000)
		if r.EMALatencyUS != 17 || r.LatencyObservations != 1 {
			t.Fatalf("first post-legacy timing blended with estimate: %+v", r)
		}
	}
}
func TestObservationCacheRejectsMalformedAtomically(t *testing.T) {
	m := NewOnlineCostModel()
	c := observationCandidate("a", 10)
	recordTiming(t, m, c, 50000)
	for _, tc := range []struct {
		name   string
		change func(map[string]any)
	}{
		{"nil_shape", func(v map[string]any) { v["shapes"].(map[string]any)["shape"] = nil }},
		{"nil_record", func(v map[string]any) {
			v["shapes"].(map[string]any)["shape"].(map[string]any)["candidates"].(map[string]any)["a"] = nil
		}},
		{"negative_count", func(v map[string]any) { cachedRecord(v)["observations"] = -1 }},
		{"zero_count", func(v map[string]any) { cachedRecord(v)["observations"] = 0 }},
		{"timing_gt_total", func(v map[string]any) { cachedRecord(v)["latency_observations"] = 2 }},
		{"negative_timing", func(v map[string]any) { cachedRecord(v)["latency_observations"] = -1 }},
		{"null_timing", func(v map[string]any) { cachedRecord(v)["latency_observations"] = nil }},
		{"fractional_timing", func(v map[string]any) { cachedRecord(v)["latency_observations"] = .5 }},
		{"missing_timing_with_new_ema", func(v map[string]any) { cachedRecord(v)["latency_observations"] = 0 }},
		{"negative_ema", func(v map[string]any) { cachedRecord(v)["ema_latency_us"] = -1 }},
		{"negative_estimate", func(v map[string]any) { cachedRecord(v)["candidate"].(map[string]any)["analytical_cost_us"] = -1 }},
		{"wrong_name", func(v map[string]any) { cachedRecord(v)["candidate"].(map[string]any)["name"] = "other" }},
		{"bad_rate", func(v map[string]any) { cachedRecord(v)["ema_math_rate"] = 2 }},
		{"negative_resource", func(v map[string]any) { cachedRecord(v)["last_metrics"].(map[string]any)["register_count"] = -1 }},
		{"bad_alpha", func(v map[string]any) { v["alpha"] = 2 }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			v := cacheObject(t, m)
			tc.change(v)
			bad, err := json.Marshal(v)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(bad, m); err == nil {
				t.Fatalf("malformed cache admitted: %s", bad)
			}
			after, err := json.Marshal(m)
			if err != nil || !bytes.Equal(before, after) {
				t.Fatalf("failed load mutated live model: %v", err)
			}
		})
	}
	for _, raw := range []string{`{"shapes":{"shape":null}}`, `{"shapes":{"shape":{"candidates":{"a":null}}}}`, `{"alpha":1e999}`, `{"shapes":`} {
		before, _ := json.Marshal(m)
		if err := json.Unmarshal([]byte(raw), m); err == nil {
			t.Fatal("malformed JSON accepted")
		}
		after, _ := json.Marshal(m)
		if !bytes.Equal(before, after) {
			t.Fatal("partial load")
		}
	}
	var empty OnlineCostModel
	if err := json.Unmarshal([]byte(`{"shapes":{"shape":{}}}`), &empty); err != nil {
		t.Fatal(err)
	}
	recordTiming(t, &empty, c, 1000)
}

func TestObservationRejectsMalformedTelemetry(t *testing.T) {
	for _, tc := range []struct {
		name    string
		stalls  StallProfile
		metrics RangeMetrics
	}{
		{name: "negative_registers", metrics: RangeMetrics{RegisterCount: -1}},
		{name: "negative_spill", metrics: RangeMetrics{LocalSpillLoadBytes: -1}},
		{name: "overflow_spill", metrics: RangeMetrics{LocalSpillLoadBytes: math.MaxInt64, LocalSpillStoreBytes: 1}},
		{name: "nonfinite_rate", metrics: RangeMetrics{AchievedTFLOPS: math.NaN()}},
		{name: "overflow_samples", stalls: StallProfile{StallBarrier: math.MaxUint64, StallNotSelected: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := NewOnlineCostModel()
			before, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.RecordObservation("shape", observationCandidate("a", 10), tc.stalls, tc.metrics); err == nil {
				t.Fatal("malformed observation accepted")
			}
			after, err := json.Marshal(m)
			if err != nil || !bytes.Equal(before, after) {
				t.Fatalf("invalid telemetry mutated model: %v", err)
			}
		})
	}
}

func TestObservationCacheRejectsImpossibleAllTimedCount(t *testing.T) {
	for _, total := range []int{1, 2} {
		m := NewOnlineCostModel()
		a, b := observationCandidate("a", 100), observationCandidate("b", 20)
		for range total {
			recordTiming(t, m, a, 0)
		}
		recordTiming(t, m, b, 30000)
		before, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if selectedObservation(t, m, []ScheduleCandidate{a, b}) != "b" {
			t.Fatal("baseline selection differs")
		}
		v := cacheObject(t, m)
		row := cachedRecord(v)
		row["latency_observations"] = total
		row["ema_latency_us"] = 5
		corrupt, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(corrupt, m); err == nil {
			t.Fatalf("counter-only history admitted as all timed: %s", corrupt)
		}
		after, err := json.Marshal(m)
		if err != nil || !bytes.Equal(before, after) {
			t.Fatalf("rejected cache partially mutated model: %v", err)
		}
		if selectedObservation(t, m, []ScheduleCandidate{a, b}) != "b" {
			t.Fatal("rejected cache changed ranking")
		}
	}
}
func TestObservationCacheLastTimingHealthyBoundaries(t *testing.T) {
	for _, tc := range []struct {
		name      string
		durations []uint64
	}{
		{"counter_only", []uint64{0}},
		{"all_timed", []uint64{10000, 20000}},
		{"timed_then_missing", []uint64{10000, 0}},
		{"multiple_timed_then_missing", []uint64{10000, 20000, 0}},
		{"counter_then_first_timing", []uint64{0, 10000}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			m := NewOnlineCostModel()
			c := observationCandidate("a", 10)
			count := 0
			ema := 0.
			for _, ns := range tc.durations {
				recordTiming(t, m, c, ns)
				if ns > 0 {
					if count == 0 {
						ema = float64(ns) / 1000
					} else {
						ema = .5*float64(ns)/1000 + .5*ema
					}
					count++
				}
			}
			raw, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			var back OnlineCostModel
			if err := json.Unmarshal(raw, &back); err != nil {
				t.Fatalf("healthy history rejected: %v", err)
			}
			rec := back.shapes["shape"].Candidates["a"]
			if rec.Observations != len(tc.durations) || rec.LatencyObservations != count || rec.EMALatencyUS != ema {
				t.Fatalf("healthy history changed: %+v", rec)
			}
		})
	}
}
