package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestAnalyzeSpecDecodeSyntheticK4A0To4(t *testing.T) {
	// Synthetic 5-step speculative decoding trace with K=4 and a=0..4.
	// Each step has:
	//   - draft:      40_000 ns (draft_model_forward)
	//   - verify:    120_000 ns (verify_tree_greedy + neutral target forward)
	//   - SpecTpSync: 10_000 ns (SpecTpSync_broadcast)
	//   - rollback:   (4 - a) * 5_000 ns (kv_cache_rollback_kernel; 0 when a==4)
	// Baseline T_1tok = 100_000 ns.
	// Mean verify overhead = (120_000 - 100_000) + 10_000 = 30_000 ns.
	// Mean rollback = (20_000 + 15_000 + 10_000 + 5_000 + 0) / 5 = 10_000 ns.
	// Mean draft = 40_000 ns.
	// alpha_min = (40_000 + 30_000 + 10_000) / 100_000 = 0.80.
	// alpha = (0 + 1 + 2 + 3 + 4) / 5 = 2.00.
	// acceptance_rate = 10 / 20 = 0.50.
	const (
		kVal        = 4
		draftDur    = int64(40_000)
		verifyDur   = int64(120_000)
		tpSyncDur   = int64(10_000)
		rollbackPer = int64(5_000)
		t1Tok       = 100_000.0
	)

	var recs timeline.Records
	ts := int64(1_000_000)
	for step := range 5 {
		a := step // a = 0, 1, 2, 3, 4
		stepStart := ts
		recs.Activities = append(recs.Activities,
			timeline.Activity{Journal: "j0", Subtype: "kernel", Name: "eagle_draft_model_forward", Start: ts, End: ts + draftDur, GraphID: 1},
		)
		ts += draftDur
		recs.Activities = append(recs.Activities,
			timeline.Activity{Journal: "j0", Subtype: "kernel", Name: "rmsnorm_target", Start: ts, End: ts + 90_000, GraphID: 2},
			timeline.Activity{Journal: "j0", Subtype: "kernel", Name: "verify_tree_greedy", Start: ts + 90_000, End: ts + verifyDur, GraphID: 2},
		)
		ts += verifyDur
		recs.Activities = append(recs.Activities,
			timeline.Activity{Journal: "j0", Subtype: "kernel", Name: "SpecTpSync_broadcast", Start: ts, End: ts + tpSyncDur, GraphID: 2},
		)
		ts += tpSyncDur
		if rb := int64(kVal-a) * rollbackPer; rb > 0 {
			recs.Activities = append(recs.Activities,
				timeline.Activity{Journal: "j0", Subtype: "kernel", Name: "kv_cache_rollback_kernel", Start: ts, End: ts + rb},
			)
			ts += rb
		}
		stepEnd := ts
		recs.Ranges = append(recs.Ranges, timeline.Range{
			Journal: "j0",
			Name:    fmt.Sprintf(`cudaprof:v1 {"phase":"decode","draft_tokens":%d,"accepted_tokens":%d,"spec_algo":"eagle","spec_stage":"verify"}`, kVal, a),
			Start:   stepStart,
			End:     stepEnd,
		})
		ts += 50_000 // inter-step gap
	}

	rep := AnalyzeSpecDecode(recs, SpecDecodeOptions{
		BaselineTokenNanos: t1Tok,
	})

	if rep.Steps != 5 {
		t.Fatalf("Steps = %d, want 5", rep.Steps)
	}
	if rep.SpecAlgo != "eagle" {
		t.Errorf("SpecAlgo = %q, want eagle", rep.SpecAlgo)
	}
	if math.Abs(rep.MeanDraftNanos-40_000) > 1e-6 {
		t.Errorf("MeanDraftNanos = %v, want 40000", rep.MeanDraftNanos)
	}
	if math.Abs(rep.MeanVerifyNanos-120_000) > 1e-6 {
		t.Errorf("MeanVerifyNanos = %v, want 120000", rep.MeanVerifyNanos)
	}
	if math.Abs(rep.MeanSpecTpSyncNanos-10_000) > 1e-6 {
		t.Errorf("MeanSpecTpSyncNanos = %v, want 10000", rep.MeanSpecTpSyncNanos)
	}
	if math.Abs(rep.MeanRollbackNanos-10_000) > 1e-6 {
		t.Errorf("MeanRollbackNanos = %v, want 10000", rep.MeanRollbackNanos)
	}
	if rep.MeanVerifyOverheadNanos == nil || math.Abs(*rep.MeanVerifyOverheadNanos-30_000) > 1e-6 {
		t.Errorf("MeanVerifyOverheadNanos = %v, want 30000", rep.MeanVerifyOverheadNanos)
	}
	if rep.Alpha == nil || math.Abs(*rep.Alpha-2.0) > 1e-6 {
		t.Errorf("Alpha = %v, want 2.0", rep.Alpha)
	}
	if rep.AcceptanceRate == nil || math.Abs(*rep.AcceptanceRate-0.5) > 1e-6 {
		t.Errorf("AcceptanceRate = %v, want 0.5", rep.AcceptanceRate)
	}
	if rep.AlphaMin == nil || math.Abs(*rep.AlphaMin-0.8) > 1e-6 {
		t.Errorf("AlphaMin = %v, want 0.8", rep.AlphaMin)
	}
	// TotalNanos = 5*(40k + 120k + 10k) + (20k+15k+10k+5k+0) = 850k + 50k = 900_000 ns
	// TotalAcceptedTokens = 0+1+2+3+4 = 10 -> ns/accepted_token = 90_000.
	if rep.TotalNanos != 900_000 {
		t.Errorf("TotalNanos = %d, want 900000", rep.TotalNanos)
	}
	if rep.NSPerAcceptedToken == nil || math.Abs(*rep.NSPerAcceptedToken-90_000) > 1e-6 {
		t.Errorf("NSPerAcceptedToken = %v, want 90000", rep.NSPerAcceptedToken)
	}

	// Verify per-step a=0..4 details: a=0 has nil ns_per_accepted_token; a=4 has 0 rollback.
	if rep.StepCosts[0].AcceptedTokens == nil || *rep.StepCosts[0].AcceptedTokens != 0 {
		t.Errorf("step 0 accepted_tokens = %v, want 0", rep.StepCosts[0].AcceptedTokens)
	}
	if rep.StepCosts[0].NSPerAcceptedToken != nil {
		t.Errorf("step 0 (a=0) ns_per_accepted_token = %v, want nil", *rep.StepCosts[0].NSPerAcceptedToken)
	}
	if rep.StepCosts[4].RollbackNanos != 0 {
		t.Errorf("step 4 (a=4) rollback_ns = %d, want 0", rep.StepCosts[4].RollbackNanos)
	}
	wantStep4PerAcc := float64(40_000+120_000+10_000) / 4.0
	if rep.StepCosts[4].NSPerAcceptedToken == nil || math.Abs(*rep.StepCosts[4].NSPerAcceptedToken-wantStep4PerAcc) > 1e-6 {
		t.Errorf("step 4 ns_per_accepted_token = %v, want %v", rep.StepCosts[4].NSPerAcceptedToken, wantStep4PerAcc)
	}

	// FA52 amendment #4: report numbers only — must NOT emit verdict/pass/fail threshold keys.
	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	s := string(raw)
	for _, forbidden := range []string{`"verdict"`, `"pass"`, `"fail"`, `"threshold"`} {
		if strings.Contains(strings.ToLower(s), forbidden) {
			t.Errorf("SpecDecodeReport JSON unexpectedly contains %s: %s", forbidden, s)
		}
	}
}

func TestAnalyzeSpecDecodeAutoCycleSegmentation(t *testing.T) {
	// Without NVTX step ranges, AnalyzeSpecDecode segments draft -> verify cycles.
	k := 4
	a0, a1 := 1, 3
	recs := timeline.Records{
		Activities: []timeline.Activity{
			{Journal: "j0", Subtype: "kernel", Name: "draft_model_gemv", Start: 100, End: 200},
			{Journal: "j0", Subtype: "kernel", Name: "tree_speculative_sampling", Start: 200, End: 400},
			{Journal: "j0", Subtype: "kernel", Name: "draft_model_gemv", Start: 500, End: 600},
			{Journal: "j0", Subtype: "kernel", Name: "tree_speculative_sampling", Start: 600, End: 800},
		},
	}
	rep := AnalyzeSpecDecode(recs, SpecDecodeOptions{
		BaselineTokenNanos: 200,
		StepMetadata: []SpecStepMetadata{
			{DraftTokens: &k, AcceptedTokens: &a0, SpecAlgo: "mtp"},
			{DraftTokens: &k, AcceptedTokens: &a1, SpecAlgo: "mtp"},
		},
	})
	if rep.Steps != 2 {
		t.Fatalf("Steps = %d, want 2", rep.Steps)
	}
	if rep.Alpha == nil || math.Abs(*rep.Alpha-2.0) > 1e-6 {
		t.Errorf("Alpha = %v, want 2.0", rep.Alpha)
	}
	// T_draft = 100, T_verify = 200 (overhead = 0), T_rollback = 0, T_1tok = 200 -> alpha_min = 0.5.
	if rep.AlphaMin == nil || math.Abs(*rep.AlphaMin-0.5) > 1e-6 {
		t.Errorf("AlphaMin = %v, want 0.5", rep.AlphaMin)
	}
}

func TestSpecMetadataOmittedByteIdenticalWhenAbsent(t *testing.T) {
	// 1. obsprofcore.Metadata roundtrip without spec fields must contain no spec keys.
	encoded, err := obsprofcore.Encode(obsprofcore.Metadata{Phase: "decode"})
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	if encoded != `cudaprof:v1 {"phase":"decode"}` {
		t.Errorf("Encode without spec fields = %q, want exact %q", encoded, `cudaprof:v1 {"phase":"decode"}`)
	}

	// 2. StepBreakdown without spec fields must omit all four spec keys.
	sb := StepBreakdown{Index: 0, Boundary: StepBoundaryGraphReplay, SkewBasis: "collective_arrival"}
	sbJSON, err := json.Marshal(sb)
	if err != nil {
		t.Fatalf("Marshal StepBreakdown: %v", err)
	}
	for _, key := range []string{"draft_tokens", "accepted_tokens", "spec_algo", "spec_stage"} {
		if strings.Contains(string(sbJSON), key) {
			t.Errorf("StepBreakdown JSON contains %q when absent: %s", key, sbJSON)
		}
	}

	// 3. FleetSample without SGLangMetrics must omit sglang_metrics.
	fs := FleetSample{Name: "tray0", Ranks: 8}
	fsJSON, err := json.Marshal(fs)
	if err != nil {
		t.Fatalf("Marshal FleetSample: %v", err)
	}
	if strings.Contains(string(fsJSON), "sglang_metrics") {
		t.Errorf("FleetSample JSON contains sglang_metrics when absent: %s", fsJSON)
	}

	// 4. WhatIfReport without accepted tokens must omit ns_per_accepted_token and ns_per_step.
	wi := WhatIfReport{Alignment: AlignClock, RankCount: 2}
	wiJSON, err := json.Marshal(wi)
	if err != nil {
		t.Fatalf("Marshal WhatIfReport: %v", err)
	}
	for _, key := range []string{"accepted_tokens", "ns_per_step", "ns_per_accepted_token"} {
		if strings.Contains(string(wiJSON), key) {
			t.Errorf("WhatIfReport JSON contains %q when absent: %s", key, wiJSON)
		}
	}
}
