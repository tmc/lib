package advise

import (
	"bytes"
	"errors"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestRankStepReportOTLPSummarySpansHierarchyAndBudget(t *testing.T) {
	const us = int64(1_000)

	// Build 100 steps across 4 ranks: 4 prefill steps followed by 96 decode
	// steps (with 2 slow outlier decode steps). Per-step mode would emit
	// 100 * (1 + 4) = 500 spans; summary mode should emit < 30 spans.
	steps := make([]StepBreakdown, 0, 100)
	phases := make([]string, 0, 100)
	for i := range 100 {
		phase := "decode"
		if i < 4 {
			phase = "prefill"
		}
		phases = append(phases, phase)

		start := int64(10_000+i*5_000) * us
		dur := int64(2_000) * us
		skew := int64(50) * us
		straggler := "TP1"
		if i == 25 {
			dur = 8_000 * us
			skew = 1_500 * us
			straggler = "TP2"
		} else if i == 70 {
			dur = 6_000 * us
			skew = 900 * us
			straggler = "TP1"
		}
		tok := 1
		if phase == "prefill" {
			tok = 256
		}
		ranks := make([]RankStepMetrics, 4)
		for r := range 4 {
			rName := fmt.Sprintf("TP%d", r)
			wait := skew
			arrivedLast := rName == straggler
			if arrivedLast {
				wait = 0
			}
			ranks[r] = RankStepMetrics{
				Name:                rName,
				StartNanos:          start,
				EndNanos:            start + dur,
				SpanNanos:           dur,
				BusyNanos:           dur - 100*us,
				IdleNanos:           100 * us,
				CollectiveWaitNanos: wait,
				ArrivedLast:         arrivedLast,
				GraphID:             42,
			}
		}
		steps = append(steps, StepBreakdown{
			Index:          i,
			StepID:         fmt.Sprintf("%s_step_%d", phase, i),
			Boundary:       StepBoundaryGraphReplay,
			SkewNanos:      skew,
			SkewBasis:      "collective_arrival",
			Collectives:    2,
			Straggler:      straggler,
			AcceptedTokens: &tok,
			Ranks:          ranks,
		})
	}

	rep := &RankStepReport{
		Alignment:    AlignClock,
		Boundary:     StepBoundaryGraphReplay,
		Steps:        steps,
		SkewP50Nanos: 50 * us,
		SkewP95Nanos: 50 * us,
		SkewP99Nanos: 900 * us,
		SkewMaxNanos: 1_500 * us,
		Straggler:    "TP1",
	}

	outliers := &OutlierReport{
		Outliers: []OutlierStep{
			{
				StepIndex:     25,
				GraphID:       42,
				StartNanos:    steps[25].Ranks[0].StartNanos,
				EndNanos:      steps[25].Ranks[0].EndNanos,
				StepNanos:     8_000 * us,
				MedianNanos:   2_000 * us,
				ExcessNanos:   6_000 * us,
				Ratio:         4.0,
				AboveP95:      true,
				AboveP99:      true,
				SkewNanos:     1_500 * us,
				Straggler:     "TP2",
				DominantCause: HostStragglerPythonGC,
			},
			{
				StepIndex:     70,
				GraphID:       42,
				StartNanos:    steps[70].Ranks[0].StartNanos,
				EndNanos:      steps[70].Ranks[0].EndNanos,
				StepNanos:     6_000 * us,
				MedianNanos:   2_000 * us,
				ExcessNanos:   4_000 * us,
				Ratio:         3.0,
				AboveP95:      true,
				AboveP99:      true,
				SkewNanos:     900 * us,
				Straggler:     "TP1",
				DominantCause: HostStragglerEagerLaunch,
			},
		},
	}

	loopPasses := &timeline.GraphLoopPassBreakdown{
		Sections: []timeline.GraphLoopSectionStat{
			{Name: "Prefix", Kind: "prefix", LayerStart: 0, LayerEnd: 5, VisitCount: 5, ReplayCount: 96, TotalNanos: 100 * us, MeanReplayNanos: 100 * us, GraphPct: 10},
			{Name: "Pass 1", Kind: "pass", Pass: 1, LayerStart: 5, LayerEnd: 15, VisitCount: 10, ReplayCount: 96, TotalNanos: 300 * us, MeanReplayNanos: 300 * us, GraphPct: 30},
			{Name: "Pass 2", Kind: "pass", Pass: 2, LayerStart: 5, LayerEnd: 15, VisitCount: 10, ReplayCount: 96, TotalNanos: 260 * us, MeanReplayNanos: 260 * us, GraphPct: 26},
			{Name: "Pass 3", Kind: "pass", Pass: 3, LayerStart: 5, LayerEnd: 15, VisitCount: 10, ReplayCount: 96, TotalNanos: 240 * us, MeanReplayNanos: 240 * us, GraphPct: 24},
			{Name: "Suffix", Kind: "suffix", LayerStart: 15, LayerEnd: 20, VisitCount: 5, ReplayCount: 96, TotalNanos: 100 * us, MeanReplayNanos: 100 * us, GraphPct: 10},
		},
	}
	passRoofline := &timeline.PassRoofline{
		Sections: []timeline.PassRooflineSection{
			{Name: "Pass 1", Kind: "pass", Pass: 1, SMActivePct: &timeline.PMRooflineMetric{Mean: 72.5}, TensorPipePct: &timeline.PMRooflineMetric{Mean: 41.2}, L2HitPct: &timeline.PMRooflineMetric{Mean: 65.0}},
			{Name: "Pass 2", Kind: "pass", Pass: 2, SMActivePct: &timeline.PMRooflineMetric{Mean: 78.0}, TensorPipePct: &timeline.PMRooflineMetric{Mean: 48.5}, L2HitPct: &timeline.PMRooflineMetric{Mean: 82.4}},
			{Name: "Pass 3", Kind: "pass", Pass: 3, SMActivePct: &timeline.PMRooflineMetric{Mean: 79.1}, TensorPipePct: &timeline.PMRooflineMetric{Mean: 49.0}, L2HitPct: &timeline.PMRooflineMetric{Mean: 84.1}},
		},
	}

	perStepSpans, err := rep.OTLPSpans(&RankStepOTLPOptions{CaptureID: "c32", Window: "C32"})
	if err != nil {
		t.Fatalf("OTLPSpans: %v", err)
	}
	summarySpans, err := rep.OTLPSummarySpans(&RankSummaryOTLPOptions{
		CaptureID: "c32",
		Window:    "C32",
		RunIdentity: RankSummaryRunIdentity{
			RunID:         "run-c32-01",
			GenerationID:  "3",
			ProfilerMode:  "graph",
			PodUID:        "pod-xyz",
			HarnessCommit: "abcdef012345",
		},
		StepPhases: phases,
		Outliers:   outliers,
		OutlierTop: 10,
		RankTelemetry: map[string]RankPhaseTelemetry{
			"TP1": {LaunchCadenceMeanNanos: 12_000, LaunchCadenceP95Nanos: 45_000, LateArrivalLagNanos: 900_000, TopHostCause: "eager-launch"},
			"TP2": {LaunchCadenceMeanNanos: 18_000, LaunchCadenceP95Nanos: 60_000, LateArrivalLagNanos: 1_500_000, TopHostCause: "python-gc"},
		},
		LoopPasses:   loopPasses,
		PassRoofline: passRoofline,
	})
	if err != nil {
		t.Fatalf("OTLPSummarySpans: %v", err)
	}

	// 1 root + 2 phase bursts + 8 rank spans (4 per burst) + 2 outliers + 5 loop passes = 18 spans vs 500 per-step spans!
	if len(perStepSpans) != 500 {
		t.Fatalf("perStepSpans = %d, want 500", len(perStepSpans))
	}
	if len(summarySpans) != 18 {
		t.Fatalf("summarySpans = %d, want 18", len(summarySpans))
	}
	if len(summarySpans)*10 >= len(perStepSpans) {
		t.Fatalf("expected summary spans (%d) << per-step spans (%d)", len(summarySpans), len(perStepSpans))
	}

	// Verify JSONL round-trip and OTLP protobuf marshaling.
	var buf bytes.Buffer
	if err := otlp.WriteSpansJSONL(&buf, summarySpans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	wire, err := otlp.MarshalTraces(summarySpans, nil)
	if err != nil || len(wire) == 0 {
		t.Fatalf("MarshalTraces: len=%d err=%v", len(wire), err)
	}

	byName := make(map[string]otlp.Span, len(summarySpans))
	for _, sp := range summarySpans {
		byName[sp.Name] = sp
	}

	// 1. Root window span carries run_identity.
	root, ok := byName["window.C32"]
	if !ok {
		t.Fatal("missing root span window.C32")
	}
	if root.ParentID != "" {
		t.Errorf("root.ParentID = %q, want empty", root.ParentID)
	}
	for k, want := range map[string]string{
		"run_id":         "run-c32-01",
		"generation_id":  "3",
		"profiler_mode":  "graph",
		"pod_uid":        "pod-xyz",
		"harness_commit": "abcdef012345",
	} {
		if root.Attrs[k] != want {
			t.Errorf("root.Attrs[%q] = %v, want %q", k, root.Attrs[k], want)
		}
	}

	// 2. Phase bursts have aggregate stats + skew peak events (not child spans).
	prefill, ok := byName["phase.prefill.0"]
	if !ok {
		t.Fatal("missing phase.prefill.0")
	}
	if prefill.ParentID != root.SpanID {
		t.Errorf("prefill.ParentID = %q, want root %q", prefill.ParentID, root.SpanID)
	}
	if got := mustInt64Attr(t, prefill.Attrs, "step_count"); got != 4 {
		t.Errorf("prefill step_count = %d, want 4", got)
	}
	if got := mustInt64Attr(t, prefill.Attrs, "tokens"); got != 1024 {
		t.Errorf("prefill tokens = %d, want 1024", got)
	}

	decode, ok := byName["phase.decode.0"]
	if !ok {
		t.Fatal("missing phase.decode.0")
	}
	if decode.ParentID != root.SpanID {
		t.Errorf("decode.ParentID = %q, want root %q", decode.ParentID, root.SpanID)
	}
	if got := mustInt64Attr(t, decode.Attrs, "step_count"); got != 96 {
		t.Errorf("decode step_count = %d, want 96", got)
	}
	if len(decode.Events) == 0 || len(decode.Events) > maxSkewPeakEventsPerBurst {
		t.Errorf("decode.Events len = %d, want 1..%d", len(decode.Events), maxSkewPeakEventsPerBurst)
	}
	if _, ok := decode.Attrs["allreduce_wait_p50_ns"]; !ok {
		t.Error("decode missing allreduce_wait_p50_ns")
	}
	if _, ok := decode.Attrs["allreduce_wait_p99_ns"]; !ok {
		t.Error("decode missing allreduce_wait_p99_ns")
	}
	if _, ok := decode.Attrs["busy_pct"]; !ok {
		t.Error("decode missing busy_pct")
	}

	// 3. Per-rank child spans under decode carry cadence + lag + top_host_cause.
	var foundDecodeTP2 bool
	for _, sp := range summarySpans {
		if sp.Name == "rank.TP2" && sp.ParentID == decode.SpanID {
			foundDecodeTP2 = true
			if got := mustInt64Attr(t, sp.Attrs, "launch_cadence_mean_ns"); got != 18_000 {
				t.Errorf("rank.TP2 launch_cadence_mean_ns = %d, want 18000", got)
			}
			if got := mustInt64Attr(t, sp.Attrs, "launch_cadence_p95_ns"); got != 60_000 {
				t.Errorf("rank.TP2 launch_cadence_p95_ns = %d, want 60000", got)
			}
			if got := mustInt64Attr(t, sp.Attrs, "late_arrival_lag_ns"); got != 1_500_000 {
				t.Errorf("rank.TP2 late_arrival_lag_ns = %d, want 1500000", got)
			}
			if sp.Attrs["top_host_cause"] != "python-gc" {
				t.Errorf("rank.TP2 top_host_cause = %v, want python-gc", sp.Attrs["top_host_cause"])
			}
		}
	}
	if !foundDecodeTP2 {
		t.Error("missing rank.TP2 child under phase.decode.0")
	}

	// 4. Outlier spans carry cause, graph_id, median_diff_ns, ratio, straggler_rank.
	o25, ok := byName["outlier.step.25"]
	if !ok {
		t.Fatal("missing outlier.step.25")
	}
	if o25.ParentID != decode.SpanID {
		t.Errorf("outlier.step.25 ParentID = %q, want decode %q", o25.ParentID, decode.SpanID)
	}
	if o25.Attrs["cause"] != "python-gc" {
		t.Errorf("outlier.step.25 cause = %v, want python-gc", o25.Attrs["cause"])
	}
	if got := mustInt64Attr(t, o25.Attrs, "graph_id"); got != 42 {
		t.Errorf("outlier.step.25 graph_id = %d, want 42", got)
	}
	if got := mustInt64Attr(t, o25.Attrs, "median_diff_ns"); got != 6_000*us {
		t.Errorf("outlier.step.25 median_diff_ns = %d, want %d", got, 6_000*us)
	}
	if o25.Attrs["straggler_rank"] != "TP2" {
		t.Errorf("outlier.step.25 straggler_rank = %v, want TP2", o25.Attrs["straggler_rank"])
	}

	// 5. Looped 3x pass spans under decode carry PM counters.
	for _, name := range []string{"prefix", "pass.1", "pass.2", "pass.3", "suffix"} {
		sp, ok := byName[name]
		if !ok {
			t.Fatalf("missing loop pass span %q", name)
		}
		if sp.ParentID != decode.SpanID {
			t.Errorf("%s ParentID = %q, want decode %q", name, sp.ParentID, decode.SpanID)
		}
		if sp.Start < decode.Start || sp.End > decode.End || sp.End < sp.Start {
			t.Errorf("%s [%d,%d] out of decode [%d,%d]", name, sp.Start, sp.End, decode.Start, decode.End)
		}
	}
	p2 := byName["pass.2"]
	if p2.Attrs["sm_active_pct"] != 78.0 || p2.Attrs["tensor_pipe_pct"] != 48.5 || p2.Attrs["l2_hit_pct"] != 82.4 {
		t.Errorf("pass.2 PM attrs = (sm=%v tensor=%v l2=%v), want (78, 48.5, 82.4)",
			p2.Attrs["sm_active_pct"], p2.Attrs["tensor_pipe_pct"], p2.Attrs["l2_hit_pct"])
	}
}

func TestRankStepReportOTLPSummarySpansControls(t *testing.T) {
	if _, err := (*RankStepReport)(nil).OTLPSummarySpans(nil); !errors.Is(err, otlp.ErrEmptyOTLPBatch) {
		t.Fatalf("nil report err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := (&RankStepReport{}).OTLPSummarySpans(nil); !errors.Is(err, otlp.ErrEmptyOTLPBatch) {
		t.Fatalf("empty report err = %v, want ErrEmptyOTLPBatch", err)
	}
	inv := &RankStepReport{
		Alignment: AlignClock,
		Steps: []StepBreakdown{{
			Index: 0,
			Ranks: []RankStepMetrics{{Name: "r0", StartNanos: 500, EndNanos: 400}},
		}},
	}
	if _, err := inv.OTLPSummarySpans(nil); !errors.Is(err, otlp.ErrInvertedStageSpan) {
		t.Fatalf("inverted report err = %v, want ErrInvertedStageSpan", err)
	}
}
