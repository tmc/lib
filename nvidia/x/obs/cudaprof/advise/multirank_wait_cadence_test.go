package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	testCBIDCuLaunchKernel     = 307 // cuLaunchKernel
	testCBIDCudaLaunchKernel   = 211 // cudaLaunchKernel
	testCBIDCuGraphLaunch      = 514 // cuGraphLaunch
	testCBIDCudaGraphLaunch    = 315 // cudaGraphLaunch
)

func TestAnalyzeRanksWaitInKernel(t *testing.T) {
	t.Run("detects wait inside kernel overlapping collectives", func(t *testing.T) {
		// 4 ranks modeled on TP decode: fa4_attention runs the exact same
		// launch count (10) on every rank, ranging from 20 us/launch on r0 to
		// 600 us/launch on r3 (30x spread), overlapping custom_all_reduce_bf16.
		durs := []uint64{20_000, 120_000, 350_000, 600_000}
		var ranks []Rank
		for i, dur := range durs {
			var samples []*profile.Sample
			for step := uint64(0); step < 10; step++ {
				t0 := 1_000_000 + step*1_000_000
				// Attention on stream 7; collective on stream 8 overlapping it.
				samples = append(samples,
					microKernelSample("fa4_attention_kernel", 7, t0, t0+dur, int(2*step+1)),
					microKernelSample("custom_all_reduce_bf16", 8, t0+10_000, t0+700_000, int(2*step+2)),
				)
			}
			ranks = append(ranks, Rank{
				Name: "r" + string(rune('0'+i)),
				Capture: &obsprofcore.Capture{Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
					Sample:     samples,
				}},
			})
		}

		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		if len(report.Ranks.WaitKernels) != 1 {
			t.Fatalf("WaitKernels = %d, want 1: %+v", len(report.Ranks.WaitKernels), report.Ranks.WaitKernels)
		}
		wk := report.Ranks.WaitKernels[0]
		if wk.Kernel != "fa4_attention_kernel" || wk.FastestRank != "r0" || wk.SlowestRank != "r3" {
			t.Fatalf("unexpected WaitKernelSummary: %+v", wk)
		}
		if wk.MinLaunches != 10 || wk.MaxLaunches != 10 {
			t.Errorf("launches %d..%d, want 10..10", wk.MinLaunches, wk.MaxLaunches)
		}
		if wk.SpreadRatio < 29.9 || wk.SpreadRatio > 30.1 {
			t.Errorf("SpreadRatio = %.2f, want ~30.0", wk.SpreadRatio)
		}
		if wk.OverlapNanos <= 0 || wk.OverlapLaunches == 0 {
			t.Errorf("expected positive collective overlap, got %+v", wk)
		}

		var found *Item
		for i := range report.Items {
			if report.Items[i].Rule == "wait-in-kernel" {
				found = &report.Items[i]
				break
			}
		}
		if found == nil {
			t.Fatalf("missing wait-in-kernel finding in %+v", report.Items)
		}
		if found.EvidenceLevel != EvidenceObserved || found.Severity != SeverityCost || found.Category != CategoryCommunication {
			t.Errorf("unexpected item metadata: %+v", found)
		}
		if !strings.Contains(found.Finding, "wait, not compute cost") {
			t.Errorf("finding must explicitly label wait, not compute cost: %q", found.Finding)
		}
		if strings.Contains(found.Finding, "PDL") || strings.Contains(found.Finding, "spin-wait") {
			t.Errorf("finding must not guess wait mechanism: %q", found.Finding)
		}
		md := report.Markdown()
		if !strings.Contains(md, "### Wait inside kernels") || !strings.Contains(md, "fa4_attention_kernel") {
			t.Errorf("markdown missing Wait inside kernels table:\n%s", md)
		}
	})

	t.Run("does not fire without collective overlap", func(t *testing.T) {
		durs := []uint64{20_000, 200_000}
		var ranks []Rank
		for i, dur := range durs {
			var samples []*profile.Sample
			for step := uint64(0); step < 5; step++ {
				t0 := 1_000_000 + step*2_000_000
				// Both ranks finish gemm by t0+200_000; collective starts at t0+500_000 (no overlap).
				samples = append(samples,
					microKernelSample("gemm_bf16_tn", 7, t0, t0+dur, int(2*step+1)),
					microKernelSample("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", 7, t0+500_000, t0+600_000, int(2*step+2)),
				)
			}
			ranks = append(ranks, Rank{
				Name: "r" + string(rune('0'+i)),
				Capture: &obsprofcore.Capture{Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
					Sample:     samples,
				}},
			})
		}
		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		if len(report.Ranks.WaitKernels) != 0 {
			t.Fatalf("expected 0 WaitKernels without collective overlap, got %+v", report.Ranks.WaitKernels)
		}
		for _, it := range report.Items {
			if it.Rule == "wait-in-kernel" {
				t.Fatalf("unexpected wait-in-kernel item: %+v", it)
			}
		}
	})

	t.Run("does not fire when launch counts differ sharply", func(t *testing.T) {
		counts := []int{2, 20}
		durs := []uint64{20_000, 200_000}
		var ranks []Rank
		for i := range counts {
			var samples []*profile.Sample
			for k := 0; k < counts[i]; k++ {
				t0 := 1_000_000 + uint64(k)*250_000
				samples = append(samples, microKernelSample("moe_expert_kernel", 7, t0, t0+durs[i], k+1))
			}
			samples = append(samples, microKernelSample("multimem_all_reduce", 8, 1_000_000, 6_000_000, 99))
			ranks = append(ranks, Rank{
				Name: "r" + string(rune('0'+i)),
				Capture: &obsprofcore.Capture{Profile: &profile.Profile{
					SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
					Sample:     samples,
				}},
			})
		}
		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		if len(report.Ranks.WaitKernels) != 0 {
			t.Fatalf("expected 0 WaitKernels for unequal launch counts, got %+v", report.Ranks.WaitKernels)
		}
	})
}

func makeHostCadenceRank(name string, gapNanos uint64, launches int, includeEnclosedDriver bool) Rank {
	b := obsjournaltest.New()
	t := uint64(1_000_000)
	for i := 1; i <= launches; i++ {
		corr := uint32(i)
		apiStart := t
		apiEnd := t + 2_000
		if includeEnclosedDriver {
			b.Call("runtime", testCBIDCudaLaunchKernel, 7, apiStart, apiEnd, corr)
			b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart+200, apiEnd-200, corr)
		} else {
			b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart, apiEnd, corr)
		}
		b.Named("kernel", "gemm_bf16", apiEnd+1_000, apiEnd+6_000, corr)
		t = apiEnd + gapNanos
	}
	b.Named("kernel", "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", t+10_000, t+60_000, uint32(launches+1))
	cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	return Rank{Name: name, Capture: cap}
}

func TestAnalyzeRanksHostLaunchCadence(t *testing.T) {
	t.Run("one slow rank", func(t *testing.T) {
		ranks := []Rank{
			makeHostCadenceRank("r0", 10_000, 20, true),
			makeHostCadenceRank("r1", 10_000, 20, false),
			makeHostCadenceRank("r2", 120_000, 20, false),
			makeHostCadenceRank("r3", 10_000, 20, false),
		}
		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		// Verify dedup on r0 (20 launches, not 40) and exact gap values.
		if got := report.Ranks.Ranks[0].HostLaunches; got != 20 {
			t.Errorf("r0 HostLaunches = %d, want 20 (runtime encloses driver)", got)
		}
		if got := report.Ranks.Ranks[0].HostLaunchGapMeanNanos; got != 10_000 {
			t.Errorf("r0 mean gap = %d ns, want 10000", got)
		}
		if got := report.Ranks.Ranks[2].HostLaunchGapMeanNanos; got != 120_000 {
			t.Errorf("r2 mean gap = %d ns, want 120000", got)
		}
		if got := report.Ranks.Ranks[2].HostLaunchGapP95Nanos; got != 120_000 {
			t.Errorf("r2 p95 gap = %d ns, want 120000", got)
		}
		if report.Ranks.Ranks[0].HostLaunchRatePerSec <= report.Ranks.Ranks[2].HostLaunchRatePerSec*5 {
			t.Errorf("expected r0 launch rate >> r2: r0=%.1f r2=%.1f",
				report.Ranks.Ranks[0].HostLaunchRatePerSec, report.Ranks.Ranks[2].HostLaunchRatePerSec)
		}

		var cadence *Item
		for i := range report.Items {
			if report.Items[i].Rule == "rank-launch-cadence" {
				cadence = &report.Items[i]
				break
			}
		}
		if cadence == nil {
			t.Fatalf("missing rank-launch-cadence item in %+v", report.Items)
		}
		if !strings.Contains(cadence.Finding, "one slow rank") || !strings.Contains(cadence.Finding, "r2") {
			t.Errorf("unexpected cadence finding: %q", cadence.Finding)
		}
		md := report.Markdown()
		if !strings.Contains(md, "### Host launch cadence") {
			t.Errorf("markdown missing Host launch cadence table:\n%s", md)
		}
	})

	t.Run("systemic launch overhead", func(t *testing.T) {
		ranks := []Rank{
			makeHostCadenceRank("r0", 60_000, 20, false),
			makeHostCadenceRank("r1", 62_000, 20, false),
			makeHostCadenceRank("r2", 58_000, 20, false),
			makeHostCadenceRank("r3", 61_000, 20, false),
		}
		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		var cadence *Item
		for i := range report.Items {
			if report.Items[i].Rule == "rank-launch-cadence" {
				cadence = &report.Items[i]
				break
			}
		}
		if cadence == nil {
			t.Fatalf("missing rank-launch-cadence item for systemic overhead")
		}
		if !strings.Contains(cadence.Finding, "Systemic host launch overhead") {
			t.Errorf("expected systemic launch overhead finding, got %q", cadence.Finding)
		}
	})
}

func makeGraphNodeRank(name string, clock uint64, attnDur uint64, hostGap uint64, replays int) Rank {
	b := obsjournaltest.New()
	hostT := clock + 500_000
	for step := 0; step < replays; step++ {
		corr := uint32(step + 1)
		// Host issues cuGraphLaunch (no NVTX inside captured graph on replay).
		b.Call("driver", testCBIDCuGraphLaunch, 7, hostT, hostT+5_000, corr)
		devStart := clock + 1_000_000 + uint64(step)*1_000_000
		arStart := devStart + 10_000
		arEnd := devStart + 500_000
		if attnDur > 500_000 {
			arEnd = devStart + attnDur + 50_000
		}
		// Replay envelope + individual graph node records (including collective).
		b.GraphTrace(0, devStart, max(devStart+attnDur, arEnd), 7, corr)
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "fa4_attention_kernel", "stream": 7, "device": 0, "context": 1,
			"start": devStart, "end": devStart + attnDur,
			"correlation": corr, "graph_id": 7, "graph_node_id": 101,
		})
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "all_reduce_2shot_pull_kernel", "stream": 8, "device": 0, "context": 1,
			"start": arStart, "end": arEnd,
			"correlation": corr, "graph_id": 7, "graph_node_id": 102,
		})
		hostT += 5_000 + hostGap
	}
	cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	return Rank{Name: name, Capture: cap}
}

func TestAnalyzeRanksCUDAGraphs(t *testing.T) {
	t.Run("4-rank graph nodes with collective wait-in-kernel and launch cadence", func(t *testing.T) {
		ranks := []Rank{
			makeGraphNodeRank("r0", 0, 20_000, 15_000, 8),
			makeGraphNodeRank("r1", 0, 80_000, 15_000, 8),
			makeGraphNodeRank("r2", 0, 150_000, 150_000, 8),
			makeGraphNodeRank("r3", 0, 400_000, 15_000, 8),
		}
		for _, align := range []Alignment{AlignClock, AlignCollective} {
			report, err := AnalyzeRanks(ranks, align)
			if err != nil {
				t.Fatalf("align=%s: %v", align, err)
			}
			if report.Ranks.Collectives != 8 {
				t.Errorf("align=%s: matched collectives = %d, want 8", align, report.Ranks.Collectives)
			}
			for _, rs := range report.Ranks.Ranks {
				if rs.GraphNodes != 16 || rs.GraphReplays != 8 || rs.GraphsOpaque {
					t.Errorf("align=%s rank %s: graph stats nodes=%d replays=%d opaque=%v",
						align, rs.Name, rs.GraphNodes, rs.GraphReplays, rs.GraphsOpaque)
				}
				if rs.HostLaunches != 8 {
					t.Errorf("align=%s rank %s: HostLaunches = %d, want 8", align, rs.Name, rs.HostLaunches)
				}
			}
			var hasWait, hasCadence bool
			for _, it := range report.Items {
				switch it.Rule {
				case "wait-in-kernel":
					hasWait = true
					if !strings.Contains(it.Finding, "all_reduce_2shot_pull_kernel") {
						t.Errorf("align=%s: wait-in-kernel should name all_reduce_2shot_pull_kernel: %q", align, it.Finding)
					}
				case "rank-launch-cadence":
					hasCadence = true
					if !strings.Contains(it.Finding, "r2") {
						t.Errorf("align=%s: rank-launch-cadence should name r2: %q", align, it.Finding)
					}
				}
			}
			if !hasWait {
				t.Errorf("align=%s: missing wait-in-kernel finding", align)
			}
			if !hasCadence {
				t.Errorf("align=%s: missing rank-launch-cadence finding", align)
			}
		}
	})

	t.Run("2-rank opaque graph replay envelopes", func(t *testing.T) {
		makeOpaque := func(name string, hostGap uint64) Rank {
			b := obsjournaltest.New()
			// One init kernel so Decode sees a device activity beside opaque envelopes.
			b.Named("kernel", "init_kernel", 100_000, 110_000, 1)
			hostT := uint64(500_000)
			for step := 0; step < 6; step++ {
				corr := uint32(step + 2)
				b.Call("runtime", testCBIDCudaGraphLaunch, 7, hostT, hostT+3_000, corr)
				devStart := 1_000_000 + uint64(step)*1_000_000
				b.GraphTrace(0, devStart, devStart+400_000, 9, corr)
				hostT += 3_000 + hostGap
			}
			cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
			return Rank{Name: name, Capture: cap}
		}
		ranks := []Rank{
			makeOpaque("r0", 10_000),
			makeOpaque("r1", 90_000),
		}
		report, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		for _, rs := range report.Ranks.Ranks {
			if !rs.GraphsOpaque || rs.GraphReplays != 6 || rs.HostLaunches != 6 {
				t.Errorf("rank %s: opaque=%v replays=%d hostLaunches=%d",
					rs.Name, rs.GraphsOpaque, rs.GraphReplays, rs.HostLaunches)
			}
		}
		var hasOpaque, hasCadence bool
		for _, it := range report.Items {
			if it.Rule == "opaque-graph-replays" {
				hasOpaque = true
			}
			if it.Rule == "rank-launch-cadence" {
				hasCadence = true
			}
		}
		if !hasOpaque || !hasCadence {
			t.Errorf("expected opaque-graph-replays (%v) and rank-launch-cadence (%v)", hasOpaque, hasCadence)
		}
	})
}

func TestAnalyzeRanksHostLaunchCadenceWindow(t *testing.T) {
	// Build two ranks with two distinct phases in one journal:
	// - Window 1 [1_000_000, 1_500_000]: 4 regular launches + 2 graph replays
	//   (6 launches total, 4 graph nodes), uniform 10 us host gap on both ranks.
	// - Quiet gap [3_000_000, 3_500_000]: only a non-launch API call (cbid 131,
	//   cudaStreamSynchronize) and no launches or graph replays.
	// - Window 2 [5_000_000, 7_000_000]: 6 regular launches + 3 graph replays
	//   (9 launches total, 6 graph nodes), 15 us gap on r0 vs 90 us gap on r1.
	const testCBIDCudaStreamSync = 131
	buildRank := func(name string, w2Gap uint64, encloseDriver bool) Rank {
		b := obsjournaltest.New()
		var corr uint32 = 1

		// Window 1: start at 1_000_000, 10 us gap between consecutive launches.
		ht := uint64(1_000_000)
		for i := 0; i < 4; i++ {
			apiStart, apiEnd := ht, ht+2_000
			if encloseDriver {
				b.Call("runtime", testCBIDCudaLaunchKernel, 7, apiStart, apiEnd, corr)
				b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart+200, apiEnd-200, corr)
			} else {
				b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart, apiEnd, corr)
			}
			b.Named("kernel", "gemm_bf16", apiEnd+500, apiEnd+3_500, corr)
			corr++
			ht = apiEnd + 10_000
		}
		for i := 0; i < 2; i++ {
			apiStart, apiEnd := ht, ht+2_000
			b.Call("driver", testCBIDCuGraphLaunch, 7, apiStart, apiEnd, corr)
			devStart := apiEnd + 500
			b.GraphTrace(0, devStart, devStart+8_000, 11, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "graph_gemm", "stream": 7, "device": 0, "context": 1,
				"start": devStart, "end": devStart + 3_000,
				"correlation": corr, "graph_id": 11, "graph_node_id": 1,
			})
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "stream": 7, "device": 0, "context": 1,
				"start": devStart + 3_500, "end": devStart + 8_000,
				"correlation": corr, "graph_id": 11, "graph_node_id": 2,
			})
			corr++
			ht = apiEnd + 10_000
		}

		// Quiet region: non-launch host API call only.
		b.Call("runtime", testCBIDCudaStreamSync, 7, 3_100_000, 3_105_000, corr)
		corr++

		// Window 2: start at 5_000_000, w2Gap between consecutive launches.
		ht = 5_000_000
		for i := 0; i < 6; i++ {
			apiStart, apiEnd := ht, ht+2_000
			if encloseDriver {
				b.Call("runtime", testCBIDCudaLaunchKernel, 7, apiStart, apiEnd, corr)
				b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart+200, apiEnd-200, corr)
			} else {
				b.Call("driver", testCBIDCuLaunchKernel, 7, apiStart, apiEnd, corr)
			}
			b.Named("kernel", "gemm_bf16", apiEnd+500, apiEnd+3_500, corr)
			corr++
			ht = apiEnd + w2Gap
		}
		for i := 0; i < 3; i++ {
			apiStart, apiEnd := ht, ht+2_000
			b.Call("driver", testCBIDCuGraphLaunch, 7, apiStart, apiEnd, corr)
			devStart := apiEnd + 500
			b.GraphTrace(0, devStart, devStart+8_000, 12, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "graph_gemm", "stream": 7, "device": 0, "context": 1,
				"start": devStart, "end": devStart + 3_000,
				"correlation": corr, "graph_id": 12, "graph_node_id": 1,
			})
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "stream": 7, "device": 0, "context": 1,
				"start": devStart + 3_500, "end": devStart + 8_000,
				"correlation": corr, "graph_id": 12, "graph_node_id": 2,
			})
			corr++
			ht = apiEnd + w2Gap
		}

		cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		return Rank{Name: name, Capture: cap}
	}

	base := []Rank{
		buildRank("r0", 15_000, true),
		buildRank("r1", 90_000, false),
	}
	inRange := func(lo, hi uint64) func(start, end uint64) bool {
		return func(start, end uint64) bool { return start >= lo && end <= hi }
	}
	withKeep := func(keep func(start, end uint64) bool) []Rank {
		out := make([]Rank, len(base))
		copy(out, base)
		for i := range out {
			out[i].Keep = keep
		}
		return out
	}

	// Full capture (no Keep): 6 + 9 = 15 launches, 2 + 3 = 5 replays, 4 + 6 = 10 graph nodes.
	full, err := AnalyzeRanks(base, AlignClock)
	if err != nil {
		t.Fatalf("full: %v", err)
	}
	for _, rs := range full.Ranks.Ranks {
		if rs.HostLaunches != 15 || rs.GraphReplays != 5 || rs.GraphNodes != 10 {
			t.Errorf("full rank %s: launches=%d replays=%d nodes=%d, want 15/5/10",
				rs.Name, rs.HostLaunches, rs.GraphReplays, rs.GraphNodes)
		}
	}

	// Window 1: 6 launches, 2 graph replays, 4 graph nodes, 10 us mean & p95 gap on both ranks.
	w1, err := AnalyzeRanks(withKeep(inRange(1_000_000, 1_500_000)), AlignClock)
	if err != nil {
		t.Fatalf("window 1: %v", err)
	}
	for _, rs := range w1.Ranks.Ranks {
		if rs.HostLaunches != 6 || rs.GraphReplays != 2 || rs.GraphNodes != 4 {
			t.Errorf("w1 rank %s: launches=%d replays=%d nodes=%d, want 6/2/4",
				rs.Name, rs.HostLaunches, rs.GraphReplays, rs.GraphNodes)
		}
		if rs.HostLaunchGapMeanNanos != 10_000 || rs.HostLaunchGapP95Nanos != 10_000 {
			t.Errorf("w1 rank %s: mean=%d p95=%d, want 10000/10000",
				rs.Name, rs.HostLaunchGapMeanNanos, rs.HostLaunchGapP95Nanos)
		}
	}
	for _, it := range w1.Items {
		if it.Rule == "rank-launch-cadence" {
			t.Errorf("w1 should not emit rank-launch-cadence on uniform 10 us gaps: %+v", it)
		}
	}

	// Window 2: 9 launches, 3 graph replays, 6 graph nodes, 15 us vs 90 us gaps.
	w2, err := AnalyzeRanks(withKeep(inRange(5_000_000, 7_000_000)), AlignClock)
	if err != nil {
		t.Fatalf("window 2: %v", err)
	}
	wantGaps := []int64{15_000, 90_000}
	for i, rs := range w2.Ranks.Ranks {
		if rs.HostLaunches != 9 || rs.GraphReplays != 3 || rs.GraphNodes != 6 {
			t.Errorf("w2 rank %s: launches=%d replays=%d nodes=%d, want 9/3/6",
				rs.Name, rs.HostLaunches, rs.GraphReplays, rs.GraphNodes)
		}
		if rs.HostLaunchGapMeanNanos != wantGaps[i] || rs.HostLaunchGapP95Nanos != wantGaps[i] {
			t.Errorf("w2 rank %s: mean=%d p95=%d, want %d/%d",
				rs.Name, rs.HostLaunchGapMeanNanos, rs.HostLaunchGapP95Nanos, wantGaps[i], wantGaps[i])
		}
	}
	var w2Cadence *Item
	for i := range w2.Items {
		if w2.Items[i].Rule == "rank-launch-cadence" {
			w2Cadence = &w2.Items[i]
			break
		}
	}
	if w2Cadence == nil {
		t.Fatalf("w2 missing rank-launch-cadence item in %+v", w2.Items)
	}
	if !strings.Contains(w2Cadence.Finding, "r1 submitted 9 launches") {
		t.Errorf("w2 cadence finding = %q, want 'r1 submitted 9 launches'", w2Cadence.Finding)
	}

	// Quiet window: only a non-launch API call, so 0 launches, 0 graph replays, 0 graph nodes.
	quiet, err := AnalyzeRanks(withKeep(inRange(3_000_000, 3_500_000)), AlignClock)
	if err != nil {
		t.Fatalf("quiet window: %v", err)
	}
	for _, rs := range quiet.Ranks.Ranks {
		if rs.HostLaunches != 0 || rs.GraphReplays != 0 || rs.GraphNodes != 0 {
			t.Errorf("quiet rank %s: launches=%d replays=%d nodes=%d, want 0/0/0",
				rs.Name, rs.HostLaunches, rs.GraphReplays, rs.GraphNodes)
		}
	}
}
