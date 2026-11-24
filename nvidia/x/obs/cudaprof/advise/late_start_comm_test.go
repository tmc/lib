package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func makeCustomRankCapture(steps []struct{ start, end uint64 }) *obsprofcore.Capture {
	var samples []*profile.Sample
	for i, st := range steps {
		samples = append(samples,
			microKernelSample("gemm_bf16_tn", 7, st.start-100_000, st.start-5_000, 2*i+1),
			microKernelSample("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 7, st.start, st.end, 2*i+2),
		)
	}
	return &obsprofcore.Capture{Profile: &profile.Profile{
		SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		Sample:     samples,
	}}
}

func TestLateStartCommAgreesWithRankSkew(t *testing.T) {
	// 4 ranks, 5 collectives: r2 always starts 60us late, ends together.
	var ranks []Rank
	for i := 0; i < 4; i++ {
		extra := uint64(0)
		if i == 2 {
			extra = 60_000
		}
		ranks = append(ranks, Rank{Name: "r" + string(rune('0'+i)), Capture: rankCapture(0, extra)})
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	ls := report.Ranks.LateStartComm
	if ls == nil {
		t.Fatal("LateStartComm = nil")
	}
	if ls.MatchedCollectives != 5 || ls.SignificantCollectives != 5 {
		t.Fatalf("collectives = (%d, %d), want (5, 5)", ls.MatchedCollectives, ls.SignificantCollectives)
	}
	if ls.Straggler != "r2" || ls.RankSkewStraggler != "r2" || ls.Agreement != "agrees" {
		t.Fatalf("straggler=%q rankSkew=%q agreement=%q, want r2/r2/agrees", ls.Straggler, ls.RankSkewStraggler, ls.Agreement)
	}
	if ls.Ranks[2].LateStartCount != 5 || ls.Ranks[2].MeanStartDelayNanos != 60_000 || ls.Ranks[2].P95StartDelayNanos != 60_000 {
		t.Errorf("r2 stats = %+v", ls.Ranks[2])
	}

	var found *Item
	for i := range report.Items {
		if report.Items[i].Rule == "late-start-comm-kernel" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatal("missing late-start-comm-kernel finding")
	}
	if found.EvidenceLevel != EvidenceObserved {
		t.Errorf("EvidenceLevel = %q, want %q", found.EvidenceLevel, EvidenceObserved)
	}
	if !strings.Contains(found.Finding, "Agrees with rank-skew") || !strings.Contains(found.Finding, "p95 60.0 us") {
		t.Errorf("unexpected finding: %s", found.Finding)
	}

	md := report.Markdown()
	if !strings.Contains(md, "### Late-start comm kernel") || !strings.Contains(md, "late-start straggler r2 (agrees with rank-skew)") {
		t.Errorf("markdown missing late-start section:\n%s", md)
	}
}

func TestLateStartCommDivergesFromRankSkew(t *testing.T) {
	// 3 ranks, 5 collectives:
	// Collectives 0,1,2: r0 starts last by only 2us (below 10us threshold) -> rank-skew counts r0 3/5 (majority).
	// Collectives 3,4: r2 starts last by 120us and 180us -> late-start-comm-kernel identifies r2 (2/2 significant).
	mk := func(delays []uint64) *obsprofcore.Capture {
		steps := make([]struct{ start, end uint64 }, len(delays))
		for k, d := range delays {
			base := uint64(1_000_000) + uint64(k)*1_000_000
			steps[k] = struct{ start, end uint64 }{start: base + d, end: base + 500_000}
		}
		return makeCustomRankCapture(steps)
	}

	ranks := []Rank{
		{Name: "r0", Capture: mk([]uint64{2_000, 2_000, 2_000, 0, 0})},
		{Name: "r1", Capture: mk([]uint64{0, 0, 0, 0, 0})},
		{Name: "r2", Capture: mk([]uint64{0, 0, 0, 120_000, 180_000})},
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	if report.Ranks.Straggler != "r0" {
		t.Fatalf("rank-skew Straggler = %q, want r0", report.Ranks.Straggler)
	}
	ls := report.Ranks.LateStartComm
	if ls == nil {
		t.Fatal("LateStartComm = nil")
	}
	if ls.SignificantCollectives != 2 || ls.Straggler != "r2" || ls.Agreement != "diverges" {
		t.Fatalf("LateStartComm = %+v, want significant=2 straggler=r2 agreement=diverges", ls)
	}
	if ls.Ranks[2].LateStartCount != 2 || ls.Ranks[2].P95StartDelayNanos != 180_000 {
		t.Errorf("r2 stats = %+v", ls.Ranks[2])
	}

	var found *Item
	for i := range report.Items {
		if report.Items[i].Rule == "late-start-comm-kernel" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatal("missing late-start-comm-kernel finding")
	}
	if !strings.Contains(found.Finding, "Diverges from rank-skew") {
		t.Errorf("finding should report divergence: %s", found.Finding)
	}
}

func TestLateStartCommNoMajorityAndBalanced(t *testing.T) {
	mk := func(delays []uint64) *obsprofcore.Capture {
		steps := make([]struct{ start, end uint64 }, len(delays))
		for k, d := range delays {
			base := uint64(1_000_000) + uint64(k)*1_000_000
			steps[k] = struct{ start, end uint64 }{start: base + d, end: base + 500_000}
		}
		return makeCustomRankCapture(steps)
	}

	// Case 1: rank-skew has no majority (2/4 for r2, 1/4 for r0, 1/4 for r1),
	// while r2 owns 2/2 significant (>=10us) late starts.
	ranks := []Rank{
		{Name: "r0", Capture: mk([]uint64{1_000, 0, 0, 0})},
		{Name: "r1", Capture: mk([]uint64{0, 1_000, 0, 0})},
		{Name: "r2", Capture: mk([]uint64{0, 0, 80_000, 100_000})},
	}
	report, err := AnalyzeRanks(ranks, AlignCollective)
	if err != nil {
		t.Fatal(err)
	}
	if report.Ranks.Straggler != "" {
		t.Fatalf("rank-skew Straggler = %q, want empty", report.Ranks.Straggler)
	}
	ls := report.Ranks.LateStartComm
	if ls == nil || ls.Straggler != "r2" || ls.Agreement != "rank-skew-no-majority" {
		t.Fatalf("LateStartComm = %+v, want r2 / rank-skew-no-majority", ls)
	}
	var found *Item
	for i := range report.Items {
		if report.Items[i].Rule == "late-start-comm-kernel" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil || found.EvidenceLevel != EvidenceSuspected {
		t.Fatalf("expected suspected late-start-comm-kernel finding, got %+v", found)
	}

	// Case 2: All spreads below 10us -> no late-start-comm-kernel finding.
	balanced := []Rank{
		{Name: "r0", Capture: mk([]uint64{2_000, 0, 2_000, 0})},
		{Name: "r1", Capture: mk([]uint64{0, 2_000, 0, 2_000})},
	}
	rep2, err := AnalyzeRanks(balanced, AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	if rep2.Ranks.LateStartComm == nil || rep2.Ranks.LateStartComm.Straggler != "" || rep2.Ranks.LateStartComm.Agreement != "none" {
		t.Fatalf("balanced LateStartComm = %+v, want empty straggler", rep2.Ranks.LateStartComm)
	}
	for _, it := range rep2.Items {
		if it.Rule == "late-start-comm-kernel" {
			t.Errorf("unexpected late-start-comm-kernel finding on balanced capture: %+v", it)
		}
	}
}

func TestLateStartCommLatenessWeightedDivergence(t *testing.T) {
	// 3 ranks, 6 significant collectives (>=10 us spread):
	// - TP2 starts last 4/6 times by 15 us (60 us total).
	// - TP1 starts last 2/6 times by 3 ms (6 ms total = 99% of start delay).
	mk := func(delays []uint64) *obsprofcore.Capture {
		steps := make([]struct{ start, end uint64 }, len(delays))
		for k, d := range delays {
			base := uint64(10_000_000) + uint64(k)*10_000_000
			steps[k] = struct{ start, end uint64 }{start: base + d, end: base + 5_000_000}
		}
		return makeCustomRankCapture(steps)
	}
	ranks := []Rank{
		{Name: "TP0", Capture: mk([]uint64{0, 0, 0, 0, 0, 0})},
		{Name: "TP1", Capture: mk([]uint64{0, 0, 0, 0, 3_000_000, 3_000_000})},
		{Name: "TP2", Capture: mk([]uint64{15_000, 15_000, 15_000, 15_000, 0, 0})},
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatal(err)
	}
	ls := report.Ranks.LateStartComm
	if ls == nil {
		t.Fatal("LateStartComm = nil")
	}
	if ls.Straggler != "TP2" {
		t.Fatalf("LateStartComm.Straggler = %q, want TP2", ls.Straggler)
	}
	if ls.LatenessStraggler != "TP1" {
		t.Fatalf("LateStartComm.LatenessStraggler = %q, want TP1", ls.LatenessStraggler)
	}
	if ls.LatenessStragglerSharePct < 98.5 {
		t.Errorf("LatenessStragglerSharePct = %.2f%%, want >98.5%%", ls.LatenessStragglerSharePct)
	}
	if ls.Ranks[1].TotalStartDelayNanos != 6_000_000 || ls.Ranks[2].TotalStartDelayNanos != 60_000 {
		t.Errorf("TotalStartDelayNanos: TP1=%d TP2=%d, want 6000000 and 60000",
			ls.Ranks[1].TotalStartDelayNanos, ls.Ranks[2].TotalStartDelayNanos)
	}

	var found *Item
	for i := range report.Items {
		if report.Items[i].Rule == "late-start-comm-kernel" {
			found = &report.Items[i]
			break
		}
	}
	if found == nil {
		t.Fatal("missing late-start-comm-kernel finding")
	}
	for _, want := range []string{"arrival-count ranking diverges from lateness-cost ranking", "rank TP1 accounts for 6.000 ms total start delay"} {
		if !strings.Contains(found.Finding, want) {
			t.Errorf("finding missing %q:\n%s", want, found.Finding)
		}
	}
	md := report.Markdown()
	for _, want := range []string{"top lateness-cost rank TP1", "total delay ms", "delay share %"} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
}
