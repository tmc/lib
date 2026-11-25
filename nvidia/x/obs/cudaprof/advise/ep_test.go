package advise

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestParseEPDistribution(t *testing.T) {
	tests := []struct {
		name              string
		input             string
		wantSteps         int
		wantFirst         []int64
		wantNumRanks      int
		wantExpertsPerRk  int
		wantHiddenBytes   int64
		wantErrSubstr     string
	}{
		{
			name: "steps wrapper with metadata",
			input: `{
				"num_ranks": 4,
				"experts_per_rank": 2,
				"hidden_bytes_per_token": 14336,
				"steps": [
					{"step": 0, "tokens_per_expert": [10, 20, 30, 40, 50, 60, 70, 80]},
					{"step": 1, "tokens_per_expert": [12, 18, 28, 42, 48, 62, 68, 82]}
				]
			}`,
			wantSteps:        2,
			wantFirst:        []int64{10, 20, 30, 40, 50, 60, 70, 80},
			wantNumRanks:     4,
			wantExpertsPerRk: 2,
			wantHiddenBytes:  14336,
		},
		{
			name: "records wrapper prefers physical_count over logical_count",
			input: `{
				"ep_size": 2,
				"records": [
					{"step": 0, "logical_count": [100, 10, 10, 10], "physical_count": [50, 50, 10, 10]}
				]
			}`,
			wantSteps:    1,
			wantFirst:    []int64{50, 50, 10, 10},
			wantNumRanks: 2,
		},
		{
			name: "2D layer-by-expert logical_count flattens to steps",
			input: `{
				"steps": [
					{"step": 0, "logical_count": [[10, 20, 30, 40], [5, 15, 25, 35]]}
				]
			}`,
			wantSteps: 2,
			wantFirst: []int64{10, 20, 30, 40},
		},
		{
			name:      "JSON array of step objects",
			input:     `[{"step":0,"tokens_per_expert":[1,2,3,4]},{"step":1,"tokens_per_expert":[4,3,2,1]}]`,
			wantSteps: 2,
			wantFirst: []int64{1, 2, 3, 4},
		},
		{
			name:      "JSON array of 1D arrays",
			input:     `[[8, 8, 8, 8], [16, 4, 4, 8]]`,
			wantSteps: 2,
			wantFirst: []int64{8, 8, 8, 8},
		},
		{
			name: "JSONL stream",
			input: "{\"step\":0,\"ep_size\":2,\"hidden_bytes_per_token\":7168,\"tokens_per_expert\":[10,20,30,40]}\n" +
				"{\"step\":1,\"tokens_per_expert\":[15,25,35,45]}\n",
			wantSteps:       2,
			wantFirst:       []int64{10, 20, 30, 40},
			wantNumRanks:    2,
			wantHiddenBytes: 7168,
		},
		{
			name:          "empty input",
			input:         "   \n",
			wantErrSubstr: "empty",
		},
		{
			name:          "no steps",
			input:         `{"steps": []}`,
			wantErrSubstr: "no steps",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := ParseEPDistribution([]byte(tt.input))
			if tt.wantErrSubstr != "" {
				if err == nil || !strings.Contains(strings.ToLower(err.Error()), tt.wantErrSubstr) {
					t.Fatalf("err = %v, want substring %q", err, tt.wantErrSubstr)
				}
				return
			}
			if err != nil {
				t.Fatalf("ParseEPDistribution: %v", err)
			}
			if len(got.Steps) != tt.wantSteps {
				t.Fatalf("len(Steps) = %d, want %d", len(got.Steps), tt.wantSteps)
			}
			if got.NumRanks != tt.wantNumRanks {
				t.Errorf("NumRanks = %d, want %d", got.NumRanks, tt.wantNumRanks)
			}
			if got.ExpertsPerRank != tt.wantExpertsPerRk {
				t.Errorf("ExpertsPerRank = %d, want %d", got.ExpertsPerRank, tt.wantExpertsPerRk)
			}
			if got.HiddenBytesPerToken != tt.wantHiddenBytes {
				t.Errorf("HiddenBytesPerToken = %d, want %d", got.HiddenBytesPerToken, tt.wantHiddenBytes)
			}
			for i, want := range tt.wantFirst {
				if got.Steps[0].TokensPerExpert[i] != want {
					t.Errorf("Steps[0].TokensPerExpert[%d] = %d, want %d", i, got.Steps[0].TokensPerExpert[i], want)
				}
			}
		})
	}
}

func TestReadEPDistributionPTError(t *testing.T) {
	p := filepath.Join(t.TempDir(), "expert_dist.pt")
	if err := os.WriteFile(p, []byte("PK\x03\x04fake-pt-archive"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := ReadEPDistribution(p)
	if err == nil {
		t.Fatal("expected error reading .pt file")
	}
	if !strings.Contains(err.Error(), "JSON") || !strings.Contains(err.Error(), "torch.load") {
		t.Errorf("error should explain how to export JSON from .pt, got: %v", err)
	}
}

// epRankCapture builds a synthetic rank capture with DeepEP mangled dispatch
// and combine kernels. dispatchDur and combineDur are per-step durations in ns.
func epRankCapture(steps int, dispatchDur, combineDur uint64) *obsprofcore.Capture {
	const (
		dispatchName = "_ZN7deep_ep12internode_ll8dispatchILi128ELi32EEEvPvPKvPKlPiii"
		combineName  = "_ZN7deep_ep12internode_ll7combineILi128ELi32EEEvPvPKvPKfi"
	)
	var samples []*profile.Sample
	for s := 0; s < steps; s++ {
		base := uint64(1_000_000) + uint64(s)*2_000_000
		samples = append(samples,
			microKernelSample("gemm_bf16_tn", 7, base, base+100_000, 3*s+1),
			microKernelSample(dispatchName, 7, base+110_000, base+110_000+dispatchDur, 3*s+2),
			microKernelSample(combineName, 7, base+900_000, base+900_000+combineDur, 3*s+3),
		)
	}
	return &obsprofcore.Capture{Profile: &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     samples,
	}}
}

func TestAnalyzeRanksEPSkewed(t *testing.T) {
	// 4 ranks, 4 steps, 2 experts per rank (8 experts total).
	// Rank 2 (experts 4 and 5) gets 400 tokens (expert 5 gets 350), while
	// ranks 0, 1, 3 get 100 tokens each. Duration scales linearly with tokens.
	ranks := []Rank{
		{Name: "rank0", Capture: epRankCapture(4, 100_000, 100_000)},
		{Name: "rank1", Capture: epRankCapture(4, 100_000, 100_000)},
		{Name: "rank2", Capture: epRankCapture(4, 400_000, 400_000)},
		{Name: "rank3", Capture: epRankCapture(4, 100_000, 100_000)},
	}
	dist := &EPDistribution{
		NumRanks:            4,
		ExpertsPerRank:      2,
		HiddenBytesPerToken: 14336,
		Steps: []EPStepDistribution{
			{Step: 0, TokensPerExpert: []int64{50, 50, 50, 50, 50, 350, 50, 50}},
			{Step: 1, TokensPerExpert: []int64{50, 50, 50, 50, 50, 350, 50, 50}},
			{Step: 2, TokensPerExpert: []int64{50, 50, 50, 50, 50, 350, 50, 50}},
			{Step: 3, TokensPerExpert: []int64{50, 50, 50, 50, 50, 350, 50, 50}},
		},
	}

	report, err := AnalyzeRanksWithOptions(ranks, RankOptions{
		Alignment:      AlignClock,
		EPDistribution: dist,
	})
	if err != nil {
		t.Fatalf("AnalyzeRanksWithOptions: %v", err)
	}
	ep := report.Ranks.EP
	if ep == nil {
		t.Fatal("expected RankTimeline.EP to be populated")
	}
	if ep.DispatchCollectives != 4 || ep.CombineCollectives != 4 {
		t.Errorf("dispatch=%d combine=%d, want 4, 4", ep.DispatchCollectives, ep.CombineCollectives)
	}
	if ep.JoinedSteps != 4 {
		t.Errorf("JoinedSteps = %d, want 4", ep.JoinedSteps)
	}
	if ep.BusiestRank != "rank2" {
		t.Errorf("BusiestRank = %q, want rank2", ep.BusiestRank)
	}
	if ep.HottestExpertID != 5 {
		t.Errorf("HottestExpertID = %d, want 5", ep.HottestExpertID)
	}
	if ep.TokenImbalanceRatio < 2.2 || ep.TokenImbalanceRatio > 2.4 {
		// 400 / 175 = 2.2857
		t.Errorf("TokenImbalanceRatio = %.3f, want ~2.286", ep.TokenImbalanceRatio)
	}
	if ep.TokenSkewNanos <= 0 || ep.TokenSkewSharePct < 80 {
		t.Errorf("TokenSkewNanos=%d (%.1f%%), want dominant token skew", ep.TokenSkewNanos, ep.TokenSkewSharePct)
	}
	if ep.BytesProvenance != EPBytesEstimated {
		t.Errorf("BytesProvenance = %q, want %q", ep.BytesProvenance, EPBytesEstimated)
	}
	wantBytesPerStep := uint64(700 * 14336)
	if ep.EstimatedBytesPerStep != wantBytesPerStep {
		t.Errorf("EstimatedBytesPerStep = %d, want %d", ep.EstimatedBytesPerStep, wantBytesPerStep)
	}

	var epItem *Item
	for i := range report.Items {
		if report.Items[i].Rule == "ep-skew" {
			epItem = &report.Items[i]
			break
		}
	}
	if epItem == nil {
		t.Fatalf("missing ep-skew finding; items:\n%s", report.Markdown())
	}
	if epItem.Category != CategoryCommunication {
		t.Errorf("Category = %q, want %q", epItem.Category, CategoryCommunication)
	}
	for _, want := range []string{"rank2", "expert 5", "2.29x", "token skew", "transfer"} {
		if !strings.Contains(strings.ToLower(epItem.Finding), strings.ToLower(want)) {
			t.Errorf("ep-skew finding missing %q:\n%s", want, epItem.Finding)
		}
	}
	if !strings.Contains(epItem.ActionableRecommendation, "EPLB") {
		t.Errorf("ep-skew recommendation should mention EPLB:\n%s", epItem.ActionableRecommendation)
	}

	// Verify JSON round-trip and Markdown rendering.
	rawJSON, err := report.JSON()
	if err != nil {
		t.Fatalf("report.JSON: %v", err)
	}
	var decoded Report
	if err := json.Unmarshal([]byte(rawJSON), &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if decoded.Ranks == nil || decoded.Ranks.EP == nil || decoded.Ranks.EP.BusiestRank != "rank2" {
		t.Errorf("JSON round-trip lost EP summary: %+v", decoded.Ranks)
	}
	md := report.Markdown()
	for _, want := range []string{"### Expert-parallel dispatch/combine", "rank2", "estimated"} {
		if !strings.Contains(strings.ToLower(md), strings.ToLower(want)) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
}

func TestAnalyzeRanksEPBalanced(t *testing.T) {
	// Perfectly balanced tokens across all 4 ranks, but rank3 has a 200 us
	// network/transfer delay on every dispatch and combine.
	ranks := []Rank{
		{Name: "rank0", Capture: epRankCapture(4, 100_000, 100_000)},
		{Name: "rank1", Capture: epRankCapture(4, 100_000, 100_000)},
		{Name: "rank2", Capture: epRankCapture(4, 100_000, 100_000)},
		{Name: "rank3", Capture: epRankCapture(4, 300_000, 300_000)},
	}
	dist := &EPDistribution{
		NumRanks:       4,
		ExpertsPerRank: 2,
		Steps: []EPStepDistribution{
			{Step: 0, TokensPerExpert: []int64{64, 64, 64, 64, 64, 64, 64, 64}},
			{Step: 1, TokensPerExpert: []int64{64, 64, 64, 64, 64, 64, 64, 64}},
			{Step: 2, TokensPerExpert: []int64{64, 64, 64, 64, 64, 64, 64, 64}},
			{Step: 3, TokensPerExpert: []int64{64, 64, 64, 64, 64, 64, 64, 64}},
		},
	}

	report, err := AnalyzeRanksWithOptions(ranks, RankOptions{
		Alignment:      AlignClock,
		EPDistribution: dist,
	})
	if err != nil {
		t.Fatalf("AnalyzeRanksWithOptions: %v", err)
	}
	ep := report.Ranks.EP
	if ep == nil {
		t.Fatal("expected RankTimeline.EP")
	}
	if ep.TokenSkewNanos != 0 {
		t.Errorf("TokenSkewNanos = %d, want 0 for balanced tokens", ep.TokenSkewNanos)
	}
	if ep.TransferResidualNanos <= 0 {
		t.Errorf("TransferResidualNanos = %d, want > 0 for network spread", ep.TransferResidualNanos)
	}
	if ep.TokenImbalanceRatio != 1.0 {
		t.Errorf("TokenImbalanceRatio = %.3f, want 1.0", ep.TokenImbalanceRatio)
	}
	if ep.BytesProvenance != EPBytesUnavailable {
		t.Errorf("BytesProvenance = %q, want %q", ep.BytesProvenance, EPBytesUnavailable)
	}
}

func TestAnalyzeRanksEPMeasuredP2PBytes(t *testing.T) {
	// Capture with explicit CUPTI P2P memcpy2 activities carrying src_device,
	// dst_device, and bytes alongside EP kernels.
	makeP2PCapture := func(dev, peer uint32, bytes uint64) *obsprofcore.Capture {
		acts := []map[string]any{
			{
				"device":    dev,
				"stream":    7,
				"subtype":   "kernel",
				"name":      "_ZN7deep_ep9intranode8dispatchILi32ELb0EEEvPiiPKvS4_Pfi",
				"start":     1_000_000,
				"end":       1_200_000,
			},
			{
				"device":        dev,
				"stream":        7,
				"subtype":       "memcpy",
				"name":          "memcpyPtoP",
				"copy_kind":     uint8(cupti.ActivityMemcpyKindPtop),
				"bytes":         bytes,
				"src_device_id": dev,
				"dst_device_id": peer,
				"start":         1_210_000,
				"end":           1_310_000,
			},
		}
		raw, _ := json.Marshal(map[string]any{"activities": acts})
		return &obsprofcore.Capture{
			Files: map[string][]byte{"activities.json": raw},
		}
	}

	ranks := []Rank{
		{Name: "rank0", Capture: makeP2PCapture(0, 1, 2_097_152)},
		{Name: "rank1", Capture: makeP2PCapture(1, 0, 1_048_576)},
	}
	report, err := AnalyzeRanksWithOptions(ranks, RankOptions{Alignment: AlignClock})
	if err != nil {
		t.Fatalf("AnalyzeRanksWithOptions: %v", err)
	}
	ep := report.Ranks.EP
	if ep == nil {
		t.Fatal("expected RankTimeline.EP")
	}
	if ep.BytesProvenance != EPBytesMeasured {
		t.Errorf("BytesProvenance = %q, want %q", ep.BytesProvenance, EPBytesMeasured)
	}
	if len(ep.PeerBytes) != 2 {
		t.Fatalf("len(PeerBytes) = %d, want 2: %+v", len(ep.PeerBytes), ep.PeerBytes)
	}
	if ep.PeerBytes[0].SrcDevice != 0 || ep.PeerBytes[0].DstDevice != 1 || ep.PeerBytes[0].TotalBytes != 2_097_152 {
		t.Errorf("PeerBytes[0] = %+v, want 0->1 2097152", ep.PeerBytes[0])
	}
}

func TestAnalyzeEPFlashInferTRTLLMAndProvenanceNote(t *testing.T) {
	makeRankCapture := func(extraNS uint64) *obsprofcore.Capture {
		var samples []*profile.Sample
		start := uint64(1_000_000)
		// Each step has PrepareDispatch (must NOT be counted), Dispatch,
		// PrepareCombine (must NOT be counted), and Combine.
		samples = append(samples,
			microKernelSample("_ZN12tensorrt_llm7kernels7moe_a2a27moeA2APrepareDispatchKernelEv", 7, start, start+20_000, 1),
			microKernelSample("_ZN12tensorrt_llm7kernels7moe_a2a20moeA2ADispatchKernelILi128EEEvPv", 7, start+30_000, start+230_000+extraNS, 2),
			microKernelSample("_ZN12tensorrt_llm7kernels7moe_a2a26moeA2APrepareCombineKernelEv", 7, start+240_000+extraNS, start+260_000+extraNS, 3),
			microKernelSample("_ZN12tensorrt_llm7kernels7moe_a2a19moeA2ACombineKernelILNS1_22MoeA2ACombineQuantModeE1ELi128EEEvPv", 7, start+270_000+extraNS, start+470_000+2*extraNS, 4),
		)
		return &obsprofcore.Capture{Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		}}
	}
	ranks := []Rank{
		{Name: "rank0", Capture: makeRankCapture(0)},
		{Name: "rank1", Capture: makeRankCapture(150_000)},
	}
	dist := &EPDistribution{
		NumRanks:            2,
		ExpertsPerRank:      2,
		HiddenBytesPerToken: 14336,
		Steps: []EPStepDistribution{
			{Step: 0, TokensPerExpert: []int64{10, 10, 40, 40}},
		},
	}
	report, err := AnalyzeRanksWithOptions(ranks, RankOptions{
		Alignment:      AlignClock,
		EPDistribution: dist,
	})
	if err != nil {
		t.Fatalf("AnalyzeRanksWithOptions: %v", err)
	}
	ep := report.Ranks.EP
	if ep == nil {
		t.Fatal("expected RankTimeline.EP")
	}
	// PrepareDispatch and PrepareCombine must NOT be double-counted.
	if ep.DispatchCollectives != 1 || ep.CombineCollectives != 1 {
		t.Errorf("EP collectives = %d dispatch / %d combine, want 1/1 (PrepareDispatch/PrepareCombine must be excluded)", ep.DispatchCollectives, ep.CombineCollectives)
	}
	if ep.BytesProvenance != EPBytesEstimated {
		t.Errorf("BytesProvenance = %q, want %q", ep.BytesProvenance, EPBytesEstimated)
	}
	for _, want := range []string{"FlashInfer/TRT-LLM/DeepEP", "NVLink P2P loads/stores", "MEMCPY2"} {
		if !strings.Contains(ep.BytesProvenanceNote, want) {
			t.Errorf("BytesProvenanceNote = %q, missing %q", ep.BytesProvenanceNote, want)
		}
	}
	md := report.Markdown()
	if !strings.Contains(md, "FlashInfer/TRT-LLM/DeepEP") || !strings.Contains(md, "MEMCPY2") {
		t.Errorf("markdown report missing NVLink P2P MEMCPY2 provenance explanation:\n%s", md)
	}
}
