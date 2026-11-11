package autotune

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

func TestObservationScheduleBindingCacheTamper(t *testing.T) {
	m := NewOnlineCostModel()
	a := identityCandidate()
	recordTiming(t, m, a, 10000)
	before := identityBytes(t, m)
	for _, tc := range descriptorChanges() {
		t.Run(tc.field, func(t *testing.T) {
			v := cacheObject(t, m)
			var changed ScheduleCandidate
			raw, _ := json.Marshal(cachedRecord(v)["candidate"])
			if err := json.Unmarshal(raw, &changed); err != nil {
				t.Fatal(err)
			}
			tc.change(&changed)
			cachedRecord(v)["candidate"] = changed
			bad, err := json.Marshal(v)
			if err != nil {
				t.Fatal(err)
			}
			saved := bytes.Clone(bad)
			if err := json.Unmarshal(bad, m); err == nil {
				t.Fatal("changed cached descriptor inherited old timing")
			}
			if !bytes.Equal(before, identityBytes(t, m)) || !bytes.Equal(saved, bad) {
				t.Fatal("rejected cache changed live model or input bytes")
			}
		})
	}
	for _, tc := range []struct {
		name   string
		change func(map[string]any)
	}{
		{"missing binding", func(v map[string]any) { delete(cachedRecord(v), "schedule_binding") }},
		{"empty binding", func(v map[string]any) { cachedRecord(v)["schedule_binding"] = "" }},
		{"null binding", func(v map[string]any) { cachedRecord(v)["schedule_binding"] = nil }},
		{"wrong digest", func(v map[string]any) { cachedRecord(v)["schedule_binding"] = strings.Repeat("0", 64) }},
		{"renamed candidate", func(v map[string]any) {
			row := cachedRecord(v)
			row["candidate"].(map[string]any)["name"] = "renamed"
			rows := v["shapes"].(map[string]any)["shape"].(map[string]any)["candidates"].(map[string]any)
			rows["renamed"] = row
			delete(rows, "a")
		}},
		{"wrong shape key", func(v map[string]any) {
			shapes := v["shapes"].(map[string]any)
			shapes["other"] = shapes["shape"]
			delete(shapes, "shape")
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := cacheObject(t, m)
			tc.change(v)
			bad, err := json.Marshal(v)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(bad, m); err == nil {
				t.Fatal("missing/mismatched cache binding admitted")
			}
			if !bytes.Equal(before, identityBytes(t, m)) {
				t.Fatal("failed cache admission changed model")
			}
		})
	}
}

func TestObservationScheduleBindingRejectsLegacyHistory(t *testing.T) {
	for _, timing := range []uint64{0, 10000} {
		m := NewOnlineCostModel()
		a := identityCandidate()
		recordTiming(t, m, a, timing)
		before := identityBytes(t, m)
		v := cacheObject(t, m)
		old := cachedRecord(v)
		delete(old, "schedule_binding")
		// The old code could overwrite Candidate while preserving timing and
		// stall EMAs. Hashing this final Candidate cannot recover the history.
		old["candidate"].(map[string]any)["stages"] = 3
		if timing > 0 {
			old["observations"] = 2
			old["last_metrics"].(map[string]any)["duration_ns"] = 0
		}
		raw, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		original := bytes.Clone(raw)
		if err := json.Unmarshal(raw, m); err == nil || !strings.Contains(err.Error(), "missing schedule binding") {
			t.Fatalf("legacy history silently promoted: %v", err)
		}
		if !bytes.Equal(raw, original) || !bytes.Equal(before, identityBytes(t, m)) {
			t.Fatal("legacy load rewrote input or model")
		}
		fresh := NewOnlineCostModel()
		a.Stages = 3
		recordTiming(t, fresh, a, 0)
		if r := fresh.shapes["shape"].Candidates[a.Name]; r.LatencyObservations != 0 || r.EMALatencyUS != 0 {
			t.Fatal("fresh telemetry initialized timing")
		}
	}
}

func TestObservationScheduleBindingCacheEstimateUpdate(t *testing.T) {
	m := NewOnlineCostModel()
	a := identityCandidate()
	recordTiming(t, m, a, 10000)
	v := cacheObject(t, m)
	cachedRecord(v)["candidate"].(map[string]any)["analytical_cost_us"] = 10000
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var back OnlineCostModel
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal("estimate-only change invalidated descriptor", err)
	}
	a.AnalyticalCostUS = 10000
	if selectedObservation(t, &back, []ScheduleCandidate{a}) != "a" {
		t.Fatal("timing lost after estimate-only cache update")
	}
	if r := back.shapes["shape"].Candidates[a.Name]; r.EMALatencyUS != 10 || r.LatencyObservations != 1 {
		t.Fatalf("measured history changed: %+v", r)
	}
	// The digest is a binding, not authentication. It is ordinary cache data;
	// no source/device/case or hostile-writer authority is asserted here.
	binding, ok := cachedRecord(v)["schedule_binding"].(string)
	if !ok || len(binding) != 64 || cachedRecord(cacheObject(t, &back))["schedule_binding"] != binding {
		t.Fatal("estimate-only update changed persisted binding")
	}
}

func TestObservationScheduleBindingActualOldCache(t *testing.T) {
	raw, err := os.ReadFile("testdata/schedule-identity/legacy-overwritten.json")
	if err != nil {
		t.Fatal(err)
	}
	var origin struct {
		FixtureSHA256 string `json:"fixture_sha256"`
	}
	ref, err := os.ReadFile("testdata/schedule-identity/ORIGIN.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(ref, &origin); err != nil {
		t.Fatal(err)
	}
	if fmt.Sprintf("%x", sha256.Sum256(raw)) != origin.FixtureSHA256 {
		t.Fatal("actual old cache bytes changed")
	}
	var old map[string]any
	if err := json.Unmarshal(raw, &old); err != nil {
		t.Fatal(err)
	}
	record := cachedRecord(old)
	if record["candidate"].(map[string]any)["stages"] != float64(3) || record["ema_latency_us"] != float64(10) || record["latency_observations"] != float64(1) || record["schedule_binding"] != nil {
		t.Fatal("old overwritten history fixture differs")
	}
	m := NewOnlineCostModel()
	recordTiming(t, m, identityCandidate(), 12000)
	before, input := identityBytes(t, m), bytes.Clone(raw)
	if err := json.Unmarshal(raw, m); err == nil || !strings.Contains(err.Error(), "missing schedule binding") {
		t.Fatalf("actual old overwritten cache admitted: %v", err)
	}
	if !bytes.Equal(before, identityBytes(t, m)) || !bytes.Equal(input, raw) {
		t.Fatal("legacy rejection rewrote input or live model")
	}
}

func TestObservationScheduleBindingCacheRejectsLossyUTF8(t *testing.T) {
	m := NewOnlineCostModel()
	c := identityCandidate()
	c.Target = "replacement-\ufffd"
	recordTiming(t, m, c, 10000)
	before := identityBytes(t, m)
	bad := bytes.Replace(before, []byte("replacement-\ufffd"), []byte{'r', 'e', 'p', 'l', 'a', 'c', 'e', 'm', 'e', 'n', 't', '-', 0xff}, 1)
	if bytes.Equal(before, bad) {
		t.Fatal("test did not create malformed UTF-8")
	}
	if err := json.Unmarshal(bad, m); err == nil {
		t.Fatal("malformed UTF-8 normalized into a valid binding")
	}
	if !bytes.Equal(before, identityBytes(t, m)) {
		t.Fatal("rejected cache mutated model")
	}
}
