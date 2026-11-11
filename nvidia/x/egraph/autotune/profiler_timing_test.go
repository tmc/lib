package autotune

import (
	"encoding/json"
	"math"
	"testing"
)

// Durations and stall samples below are supplied CPU data, not GPU measurements.
// The 16/56 compiler spill-byte pair is static metadata, not runtime traffic.
func TestMeasuredTimingPrecedence(t *testing.T) {
	for _, tt := range []struct {
		name                 string
		aUS, bUS             uint64
		aEstimate, bEstimate float64
		stalls               StallProfile
		metrics              RangeMetrics
		sparseB              bool
		want                 string
	}{
		{name: "faster with compiler spills", aUS: 10, bUS: 20, aEstimate: 20, bEstimate: 20, metrics: RangeMetrics{RegisterCount: 96, LocalSpillStoreBytes: 16, LocalSpillLoadBytes: 56}, want: "a"},
		{name: "slower with compiler spills", aUS: 30, bUS: 20, aEstimate: 20, bEstimate: 20, metrics: RangeMetrics{RegisterCount: 96, LocalSpillStoreBytes: 16, LocalSpillLoadBytes: 56}, want: "b"},
		{name: "misleading estimates", aUS: 10, bUS: 20, aEstimate: 10000, bEstimate: 1, want: "a"},
		{name: "missing estimate", aUS: 10, bUS: 20, aEstimate: 0, bEstimate: 0, want: "a"},
		{name: "scoreboard already in elapsed time", aUS: 10, bUS: 20, aEstimate: 20, bEstimate: 20, stalls: StallProfile{TotalSamples: 100, StallLongScoreboard: 100}, want: "a"},
		{name: "math feature already in elapsed time", aUS: 10, bUS: 20, aEstimate: 20, bEstimate: 20, stalls: StallProfile{TotalSamples: 100, StallMathPipeThrottle: 100}, sparseB: true, want: "a"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m := NewOnlineCostModel()
			a, b := observationCandidate("a", tt.aEstimate), observationCandidate("b", tt.bEstimate)
			a.TileM, a.TileN, a.TileK = 128, 4096, 14336
			b.TileM, b.TileN, b.TileK = a.TileM, a.TileN, a.TileK
			b.UseSparse2to4 = tt.sparseB
			metrics := tt.metrics
			metrics.DurationNS = tt.aUS * 1000
			if err := m.RecordObservation("shape", a, tt.stalls, metrics); err != nil {
				t.Fatal(err)
			}
			recordTiming(t, m, b, tt.bUS*1000)
			best, rec, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{a, b})
			if err != nil || best.Name != tt.want {
				t.Fatalf("synthetic timed selection = %q, want %q: %v", best.Name, tt.want, err)
			}
			sh := m.shapes["shape"]
			if got := m.scoreCandidate("shape", a, HardwareTwin{}, sh, rec); got != float64(tt.aUS) {
				t.Fatalf("timed score = %g, want measured EMA %d", got, tt.aUS)
			}
			if tt.metrics.LocalSpillLoadBytes > 0 && rec.Bottleneck != BottleneckRegisterSpill {
				t.Fatal("independent compiler/telemetry diagnosis lost")
			}
			raw, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			restored := NewOnlineCostModel()
			if err := json.Unmarshal(raw, restored); err != nil {
				t.Fatal(err)
			}
			if got := selectedObservation(t, restored, []ScheduleCandidate{a, b}); got != tt.want {
				t.Fatalf("round-trip selection = %q", got)
			}
		})
	}
}

func TestMeasuredTimingMissingObservationAndExploration(t *testing.T) {
	m := NewOnlineCostModel()
	a, b := observationCandidate("a", 10), observationCandidate("b", 20)
	telemetry := RangeMetrics{RegisterCount: 96, LocalSpillStoreBytes: 16, LocalSpillLoadBytes: 56}
	if err := m.RecordObservation("shape", a, StallProfile{}, telemetry); err != nil {
		t.Fatal(err)
	}
	if got := selectedObservation(t, m, []ScheduleCandidate{a, b}); got != "b" {
		t.Fatalf("unmeasured analytical/resource path changed: %s", got)
	}
	r := m.shapes["shape"].Candidates["a"]
	if r.LatencyObservations != 0 || r.EMALatencyUS != 0 {
		t.Fatal("telemetry fabricated timing")
	}
	recordTiming(t, m, a, 10000)
	recordTiming(t, m, b, 20000)
	if got := selectedObservation(t, m, []ScheduleCandidate{a, b}); got != "a" {
		t.Fatal(got)
	}
	telemetry.RegisterCount = 240
	if err := m.RecordObservation("shape", a, StallProfile{TotalSamples: 100, StallLongScoreboard: 100}, telemetry); err != nil {
		t.Fatal(err)
	}
	if r.LatencyObservations != 1 || r.EMALatencyUS != 10 || r.Observations != 3 {
		t.Fatalf("timing presence changed: %+v", r)
	}
	if got := selectedObservation(t, m, []ScheduleCandidate{a, b}); got != "a" {
		t.Fatalf("missing timing re-priced known time: %s", got)
	}
	// Unmeasured analytical candidates may still be explored; this is not a rule
	// that every timed candidate defeats every untimed estimate.
	c := observationCandidate("unmeasured", 1)
	if got := selectedObservation(t, m, []ScheduleCandidate{a, b, c}); got != "unmeasured" {
		t.Fatalf("exploration changed: %s", got)
	}
	empty := NewOnlineCostModel()
	missing := observationCandidate("missing", 0)
	if _, _, err := empty.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{missing}); err == nil {
		t.Fatal("missing estimate/timing became a cost")
	}
	for _, cost := range []float64{-1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		invalid := a
		invalid.AnalyticalCostUS = cost
		if got := selectedObservation(t, m, []ScheduleCandidate{invalid, b}); got != "b" {
			t.Fatal("invalid analytical input bypassed validation")
		}
	}
}
