package autotune

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

// Durations in these controls are supplied CPU data, not GPU measurements.
func identityCandidate() ScheduleCandidate {
	return ScheduleCandidate{Name: "a", Target: "sm_90a", TileM: 128, TileN: 64, TileK: 32, Stages: 2, CTAGroup: 1, ProducerMaxRegs: 48, ConsumerMaxRegs: 192, AnalyticalCostUS: 10}
}

type descriptorChange struct {
	field  string
	change func(*ScheduleCandidate)
}

func descriptorChanges() []descriptorChange {
	return []descriptorChange{
		{"Target", func(c *ScheduleCandidate) { c.Target = "sm_100a" }},
		{"TileM", func(c *ScheduleCandidate) { c.TileM = 256 }},
		{"TileN", func(c *ScheduleCandidate) { c.TileN = 128 }},
		{"TileK", func(c *ScheduleCandidate) { c.TileK = 64 }},
		{"Stages", func(c *ScheduleCandidate) { c.Stages = 3 }},
		{"CTAGroup", func(c *ScheduleCandidate) { c.CTAGroup = 2 }},
		{"UseLUTB", func(c *ScheduleCandidate) { c.UseLUTB = true }},
		{"UseSparse2to4", func(c *ScheduleCandidate) { c.UseSparse2to4 = true }},
		{"UseEarlyRelease", func(c *ScheduleCandidate) { c.UseEarlyRelease = true }},
		{"ProducerMaxRegs", func(c *ScheduleCandidate) { c.ProducerMaxRegs = 56 }},
		{"ConsumerMaxRegs", func(c *ScheduleCandidate) { c.ConsumerMaxRegs = 168 }},
		{"Swizzle128B", func(c *ScheduleCandidate) { c.Swizzle128B = true }},
		{"DoubleBufferTMEM", func(c *ScheduleCandidate) { c.DoubleBufferTMEM = true }},
	}
}

func identityBytes(t *testing.T, m *OnlineCostModel) []byte {
	t.Helper()
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestObservationScheduleIdentityCoversDescriptor(t *testing.T) {
	covered := map[string]bool{"Name": true, "AnalyticalCostUS": true}
	for _, change := range descriptorChanges() {
		covered[change.field] = true
	}
	typ := reflect.TypeFor[ScheduleCandidate]()
	if len(covered) != typ.NumField() {
		t.Fatal("schedule field added without an identity regression control")
	}
	for i := range typ.NumField() {
		if !covered[typ.Field(i).Name] {
			t.Fatal("uncovered descriptor field", typ.Field(i).Name)
		}
	}
}

func TestObservationScheduleIdentityRejectsReuseAtomically(t *testing.T) {
	for _, tc := range descriptorChanges() {
		t.Run(tc.field, func(t *testing.T) {
			m := NewOnlineCostModel()
			a, b := identityCandidate(), observationCandidate("b", 20)
			recordTiming(t, m, a, 10000)
			recordTiming(t, m, b, 20000)
			before := identityBytes(t, m)
			changed := a
			tc.change(&changed)
			// Conflicting telemetry cannot overwrite the timed descriptor, counts,
			// last metrics, shape-wide diagnostics or latency history.
			err := m.RecordObservation("shape", changed, StallProfile{TotalSamples: 100, StallLongScoreboard: 100}, RangeMetrics{RegisterCount: 240})
			if err == nil || !strings.Contains(err.Error(), "conflicts") {
				t.Fatalf("conflicting descriptor accepted: %v", err)
			}
			if after := identityBytes(t, m); !bytes.Equal(before, after) {
				t.Fatalf("rejected observation changed model\nbefore %s\nafter %s", before, after)
			}
			if selected, _, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{changed, b}); err == nil || selected.Name != "" {
				t.Fatalf("old timing selected for changed descriptor: %+v %v", selected, err)
			}
			if after := identityBytes(t, m); !bytes.Equal(before, after) {
				t.Fatal("rejected selection changed model")
			}
			if got := selectedObservation(t, m, []ScheduleCandidate{a, b}); got != "a" {
				t.Fatal("rejection damaged original timing", got)
			}
		})
	}
}

func TestSelectBestRecordedDescriptorConflict(t *testing.T) {
	m := NewOnlineCostModel()
	a, b := identityCandidate(), observationCandidate("b", 20)
	recordTiming(t, m, a, 10000)
	recordTiming(t, m, b, 20000)
	changed := a
	changed.Stages = 3
	before := identityBytes(t, m)
	if got, _, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{changed, b}); err == nil || got.Name != "" {
		t.Fatalf("changed caller descriptor inherited old timing: %+v %v", got, err)
	}
	if !bytes.Equal(before, identityBytes(t, m)) {
		t.Fatal("selection conflict changed model")
	}
	if err := m.RecordObservation("shape", changed, StallProfile{}, RangeMetrics{DurationNS: 5000}); err == nil {
		t.Fatal("conflicting timed observation accepted")
	}
	if !bytes.Equal(before, identityBytes(t, m)) {
		t.Fatal("conflicting timing changed model")
	}
}

func TestObservationScheduleIdentityEstimateOnlyUpdate(t *testing.T) {
	m := NewOnlineCostModel()
	a, b := identityCandidate(), observationCandidate("b", 20)
	recordTiming(t, m, a, 10000)
	recordTiming(t, m, b, 20000)
	for _, estimate := range []float64{0, 1, 10000} {
		a.AnalyticalCostUS = estimate
		if err := m.RecordObservation("shape", a, StallProfile{}, RangeMetrics{}); err != nil {
			t.Fatal("estimate update treated as a new schedule", err)
		}
		if selectedObservation(t, m, []ScheduleCandidate{a, b}) != "a" {
			t.Fatal("estimate update overrode measured precedence")
		}
	}
	r := m.shapes["shape"].Candidates["a"]
	if r.LatencyObservations != 1 || r.EMALatencyUS != 10 || r.Observations != 4 || r.LastMetrics.DurationNS != 0 {
		t.Fatalf("telemetry/estimate update changed measured timing: %+v", r)
	}
	var restored OnlineCostModel
	if err := json.Unmarshal(identityBytes(t, m), &restored); err != nil || selectedObservation(t, &restored, []ScheduleCandidate{a, b}) != "a" {
		t.Fatalf("healthy estimate-only cache failed: %v", err)
	}
}

func TestObservationScheduleIdentityDistinctNameAndShape(t *testing.T) {
	m := NewOnlineCostModel()
	a := identityCandidate()
	recordTiming(t, m, a, 10000)
	changed := a
	changed.Name, changed.Stages, changed.AnalyticalCostUS = "stage3", 3, 0
	if err := m.RecordObservation("shape", changed, StallProfile{}, RangeMetrics{}); err != nil {
		t.Fatal("new name rejected", err)
	}
	if r := m.shapes["shape"].Candidates[changed.Name]; r.LatencyObservations != 0 || r.EMALatencyUS != 0 {
		t.Fatal("new name inherited timing")
	}
	if _, _, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{changed}); err == nil {
		t.Fatal("unmeasured new name with unavailable estimate acquired a cost")
	}
	changed.Name = a.Name
	if err := m.RecordObservation("other shape", changed, StallProfile{}, RangeMetrics{DurationNS: 30000}); err != nil {
		t.Fatal("separate shape rejected", err)
	}
	if r := m.shapes["other shape"].Candidates[a.Name]; r.EMALatencyUS != 30 || r.LatencyObservations != 1 {
		t.Fatal("shape timing inherited old duration")
	}
}

func TestSelectBestDuplicateDescriptorNames(t *testing.T) {
	m := NewOnlineCostModel()
	a := identityCandidate()
	b := a
	b.Stages = 3
	if selected, _, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{a, b}); err == nil || selected.Name != "" {
		t.Fatal("conflicting duplicate names accepted")
	}
	b = a
	b.AnalyticalCostUS = 1
	if selected, _, err := m.SelectBest("shape", HardwareTwin{}, []ScheduleCandidate{a, b}); err != nil || selected.AnalyticalCostUS != 1 {
		t.Fatalf("same descriptor estimates should remain usable: %+v %v", selected, err)
	}
}

func TestObservationScheduleIdentityRejectsLossyStrings(t *testing.T) {
	for _, field := range []string{"shape", "name", "target"} {
		t.Run(field, func(t *testing.T) {
			m := NewOnlineCostModel()
			c := identityCandidate()
			shape := "shape"
			recordTiming(t, m, c, 10000)
			before := identityBytes(t, m)
			switch field {
			case "shape":
				shape = "\xff"
			case "name":
				c.Name = "\xff"
			case "target":
				c.Target = "\xff"
			}
			if err := m.RecordObservation(shape, c, StallProfile{}, RangeMetrics{}); err == nil {
				t.Fatal("lossy string accepted")
			}
			if got, _, err := m.SelectBest(shape, HardwareTwin{}, []ScheduleCandidate{c}); err == nil || got.Name != "" {
				t.Fatal("lossy identity selected")
			}
			if !bytes.Equal(before, identityBytes(t, m)) {
				t.Fatal("invalid string changed model")
			}
		})
	}
}
