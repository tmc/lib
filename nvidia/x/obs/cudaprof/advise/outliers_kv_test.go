package advise

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestParseKVTelemetryAndAliases(t *testing.T) {
	jsonl := strings.Join([]string{
		`# startup capacity breakdown`,
		`{"kind":"capacity","total_bytes":17179869184,"target_bytes":15032385536,"draft_bytes":2147483648,"total_tokens":65536,"target_tokens":57344,"draft_tokens":8192,"page_size":16}`,
		`{"ts_ns":20000000,"sglang:token_usage":0.984,"sglang:num_evictions_total":3,"sglang:num_preemptions_total":1,"sglang:num_retracted_reqs":2}`,
		`{"ts_ns":10000000,"kv_occupancy_pct":75.0,"evictions":0,"preemptions":0,"retractions":0}`,
	}, "\n")

	tel, err := ParseKVTelemetry(strings.NewReader(jsonl), "test.jsonl")
	if err != nil {
		t.Fatalf("ParseKVTelemetry: %v", err)
	}
	if tel.Source != "test.jsonl" {
		t.Errorf("Source = %q, want test.jsonl", tel.Source)
	}
	if tel.Capacity == nil {
		t.Fatal("expected non-nil Capacity")
	}
	if tel.Capacity.TotalBytes != 17179869184 || tel.Capacity.TargetBytes != 15032385536 || tel.Capacity.DraftBytes != 2147483648 {
		t.Errorf("Capacity bytes = %+v", tel.Capacity)
	}
	if math.Abs(tel.Capacity.DraftSharePct-12.5) > 1e-6 {
		t.Errorf("DraftSharePct = %v, want 12.5", tel.Capacity.DraftSharePct)
	}
	if len(tel.Samples) != 2 {
		t.Fatalf("len(Samples) = %d, want 2", len(tel.Samples))
	}
	// Samples must be sorted ascending by TimestampNanos.
	if tel.Samples[0].TimestampNanos != 10_000_000 || tel.Samples[1].TimestampNanos != 20_000_000 {
		t.Fatalf("Samples order = %+v", tel.Samples)
	}
	if math.Abs(tel.Samples[1].KVOccupancyPct-98.4) > 1e-6 {
		t.Errorf("Sample[1].KVOccupancyPct = %v, want 98.4", tel.Samples[1].KVOccupancyPct)
	}
	if tel.Samples[1].Evictions != 3 || tel.Samples[1].Preemptions != 1 || tel.Samples[1].Retractions != 2 {
		t.Errorf("Sample[1] counters = %+v", tel.Samples[1])
	}

	// Error cases: invalid JSON and missing timestamp.
	if _, err := ParseKVTelemetry(strings.NewReader("{bad json"), "bad.jsonl"); err == nil {
		t.Error("expected error for invalid JSON")
	}
	if _, err := ParseKVTelemetry(strings.NewReader(`{"kv_occupancy_pct":50}`), "notime.jsonl"); err == nil {
		t.Error("expected error for missing timestamp")
	}
}

func TestAnalyzeOutliersKVPressureJoin(t *testing.T) {
	const us = uint64(1_000)

	// 20 normal steps + 2 p99 spikes on GraphID 1:
	//   - Step i starts at 10ms + i*10ms.
	//   - Step 20: [210ms, 211.9ms] (p99 spike, TP2 python-gc).
	//   - Step 21: [220ms, 221.5ms] (p95 spike, TP1 eager-launch).
	plans := make([]outlierStepPlan, 22)
	for i := range plans {
		plans[i] = outlierStepPlan{graphID: 1, computeNs: 500 * us, idleNs: 50 * us, commNs: 150 * us}
	}
	spikes := []outlierSpikeSpec{
		{step: 20, straggler: 2, lagNs: 1_200 * us, cause: HostStragglerPythonGC},
		{step: 21, straggler: 1, lagNs: 800 * us, cause: HostStragglerEagerLaunch},
	}
	ranks := buildOutlierRanks(plans, spikes)

	tel := &KVTelemetry{
		Source: "metrics.jsonl",
		Capacity: &KVCapacityBreakdown{
			TotalBytes:    16 * 1024 * 1024 * 1024,
			TargetBytes:   14 * 1024 * 1024 * 1024,
			DraftBytes:    2 * 1024 * 1024 * 1024,
			DraftSharePct: 12.5,
		},
		Samples: []KVTelemetrySample{
			// Preceding baseline before step 20.
			{TimestampNanos: 205_000_000, KVOccupancyPct: 82.0, Evictions: 10, Preemptions: 2, Retractions: 1},
			// Overlapping sample inside step 20 [210ms, 211.9ms].
			{TimestampNanos: 211_000_000, KVOccupancyPct: 98.4, Evictions: 13, Preemptions: 3, Retractions: 1},
			// Bracketing sample after step 21 [220ms, 221.5ms]: step 21 falls in (215ms, 225ms].
			{TimestampNanos: 215_000_000, KVOccupancyPct: 91.0, Evictions: 13, Preemptions: 3, Retractions: 1},
			{TimestampNanos: 225_000_000, KVOccupancyPct: 95.2, Evictions: 13, Preemptions: 3, Retractions: 3},
		},
	}

	rep, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{
		Top:         10,
		KVTelemetry: tel,
	})
	if err != nil {
		t.Fatalf("AnalyzeOutliers: %v", err)
	}
	if rep.KVCapacity == nil || rep.KVCapacity.DraftBytes != 2*1024*1024*1024 {
		t.Fatalf("KVCapacity = %+v", rep.KVCapacity)
	}
	if rep.KVTelemetrySource != "metrics.jsonl" {
		t.Errorf("KVTelemetrySource = %q, want metrics.jsonl", rep.KVTelemetrySource)
	}
	if len(rep.Outliers) != 2 {
		t.Fatalf("len(Outliers) = %d, want 2", len(rep.Outliers))
	}

	// Outlier #1: step 20 -> overlapping sample with occupancy=98.4%, evictions=+3, preemptions=+1.
	p0 := rep.Outliers[0].KVPressure
	if p0 == nil {
		t.Fatal("outlier[0].KVPressure is nil")
	}
	if math.Abs(p0.KVOccupancyPct-98.4) > 1e-6 || p0.EvictionsDelta != 3 || p0.PreemptionsDelta != 1 || p0.RetractionsDelta != 0 {
		t.Errorf("outlier[0].KVPressure = %+v, want occ=98.4 evict=+3 preempt=+1 retract=0", p0)
	}
	if got := p0.String(); got != "kv_pressure: occupancy=98.4% evictions=+3 preemptions=+1" {
		t.Errorf("outlier[0].KVPressure.String() = %q", got)
	}

	// Outlier #2: step 21 -> bracketing interval (215ms, 225ms] with occ=95.2%, retractions=+2.
	p1 := rep.Outliers[1].KVPressure
	if p1 == nil {
		t.Fatal("outlier[1].KVPressure is nil")
	}
	if math.Abs(p1.KVOccupancyPct-95.2) > 1e-6 || p1.EvictionsDelta != 0 || p1.PreemptionsDelta != 0 || p1.RetractionsDelta != 2 {
		t.Errorf("outlier[1].KVPressure = %+v, want occ=95.2 evict=0 preempt=0 retract=+2", p1)
	}
	if got := p1.String(); got != "kv_pressure: occupancy=95.2% retractions=+2" {
		t.Errorf("outlier[1].KVPressure.String() = %q", got)
	}

	// Verify Table() renders KV capacity and kv_pressure lines.
	table := rep.Table()
	for _, want := range []string{
		"KV capacity:",
		"draft_share=12.5%",
		"kv_pressure: occupancy=98.4% evictions=+3 preemptions=+1",
		"kv_pressure: occupancy=95.2% retractions=+2",
	} {
		if !strings.Contains(table, want) {
			t.Errorf("Table() missing %q:\n%s", want, table)
		}
	}

	// Verify JSON round-trip preserves KV fields.
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var decoded OutlierReport
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if decoded.KVCapacity == nil || decoded.Outliers[0].KVPressure == nil || decoded.Outliers[0].KVPressure.EvictionsDelta != 3 {
		t.Errorf("JSON round-trip lost KV telemetry: cap=%+v p0=%+v", decoded.KVCapacity, decoded.Outliers[0].KVPressure)
	}
}

func TestAnalyzeOutliersKVAutoDiscoverSidecar(t *testing.T) {
	const us = uint64(1_000)

	for _, sidecarName := range []string{"sglang-metrics.jsonl", "kv-telemetry.jsonl"} {
		t.Run(sidecarName, func(t *testing.T) {
			plans := make([]outlierStepPlan, 6)
			for i := range plans {
				plans[i] = outlierStepPlan{graphID: 1, computeNs: 500 * us, idleNs: 50 * us, commNs: 150 * us}
			}
			spikes := []outlierSpikeSpec{
				{step: 5, straggler: 1, lagNs: 900 * us, cause: HostStragglerPythonGC},
			}
			ranks := buildOutlierRanks(plans, spikes)
			// Step 5 starts at 10ms + 5*10ms = 60ms.
			sidecar := strings.Join([]string{
				`{"kind":"capacity","total_tokens":32768,"target_tokens":28672,"draft_tokens":4096}`,
				`{"ts_ns":55000000,"kv_occupancy_pct":88.0,"evictions":1,"preemptions":0}`,
				`{"ts_ns":60500000,"kv_occupancy_pct":97.6,"evictions":5,"preemptions":2}`,
			}, "\n")
			ranks[0].Capture.Files[sidecarName] = []byte(sidecar)

			rep, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{Top: 5})
			if err != nil {
				t.Fatalf("AnalyzeOutliers: %v", err)
			}
			if rep.KVTelemetrySource != sidecarName {
				t.Errorf("KVTelemetrySource = %q, want %q", rep.KVTelemetrySource, sidecarName)
			}
			if rep.KVCapacity == nil || rep.KVCapacity.DraftTokens != 4096 {
				t.Errorf("KVCapacity = %+v, want draft_tokens=4096", rep.KVCapacity)
			}
			if len(rep.Outliers) != 1 || rep.Outliers[0].KVPressure == nil {
				t.Fatalf("Outliers = %+v, want 1 outlier with KVPressure", rep.Outliers)
			}
			p := rep.Outliers[0].KVPressure
			if math.Abs(p.KVOccupancyPct-97.6) > 1e-6 || p.EvictionsDelta != 4 || p.PreemptionsDelta != 2 {
				t.Errorf("KVPressure = %+v, want occ=97.6 evict=+4 preempt=+2", p)
			}
		})
	}
}

func TestJoinOutlierKVPressureEdgeCases(t *testing.T) {
	// 1. All telemetry strictly after step -> nil.
	samples := []KVTelemetrySample{
		{TimestampNanos: 500, KVOccupancyPct: 90, Evictions: 1},
	}
	if p := joinOutlierKVPressure(samples, 100, 200); p != nil {
		t.Errorf("expected nil when all samples follow step, got %+v", p)
	}

	// 2. Only preceding samples -> uses latest preceding sample & its interval delta.
	prec := []KVTelemetrySample{
		{TimestampNanos: 100, KVOccupancyPct: 80, Evictions: 2, Preemptions: 0},
		{TimestampNanos: 200, KVOccupancyPct: 94.5, Evictions: 5, Preemptions: 1},
	}
	p := joinOutlierKVPressure(prec, 300, 350)
	if p == nil || math.Abs(p.KVOccupancyPct-94.5) > 1e-6 || p.EvictionsDelta != 3 || p.PreemptionsDelta != 1 {
		t.Errorf("preceding-only join = %+v", p)
	}

	// 3. Counter reset (after < before) clamps delta to 0.
	reset := []KVTelemetrySample{
		{TimestampNanos: 100, KVOccupancyPct: 90, Evictions: 10},
		{TimestampNanos: 200, KVOccupancyPct: 92, Evictions: 2},
	}
	pr := joinOutlierKVPressure(reset, 150, 180)
	if pr == nil || pr.EvictionsDelta != 0 {
		t.Errorf("counter reset join = %+v, want EvictionsDelta=0", pr)
	}

	// 4. Delta-only samples (no cumulative counters).
	deltaOnly := []KVTelemetrySample{
		{TimestampNanos: 120, KVOccupancyPct: 96.0, EvictionsDelta: 2, PreemptionsDelta: 1},
		{TimestampNanos: 140, KVOccupancyPct: 99.1, EvictionsDelta: 1, RetractionsDelta: 3},
	}
	pd := joinOutlierKVPressure(deltaOnly, 100, 200)
	if pd == nil || math.Abs(pd.KVOccupancyPct-99.1) > 1e-6 || pd.EvictionsDelta != 3 || pd.PreemptionsDelta != 1 || pd.RetractionsDelta != 3 {
		t.Errorf("delta-only join = %+v", pd)
	}
}
