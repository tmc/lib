package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

type outlierSpikeSpec struct {
	step      int
	straggler int
	lagNs     uint64
	cause     HostStragglerCauseKind
}

type outlierStepPlan struct {
	graphID   uint32
	computeNs uint64
	idleNs    uint64
	commNs    uint64
}

// buildOutlierRanks builds a 4-rank (TP0..TP3) CUDA Graph multi-rank capture
// following stepPlans, injecting optional p99 host spikes on specific steps.
func buildOutlierRanks(stepPlans []outlierStepPlan, spikes []outlierSpikeSpec) []Rank {
	const (
		us         = uint64(1_000)
		baseTime   = 10_000 * us
		stepStride = 10_000 * us
		collName   = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"
	)

	spikeByStep := make(map[int]outlierSpikeSpec, len(spikes))
	for _, sp := range spikes {
		spikeByStep[sp.step] = sp
	}

	ranks := make([]Rank, 4)
	for r := 0; r < 4; r++ {
		b := obsjournaltest.NewProcess(uint64(100+r), 1)
		corr := uint32(1)
		for stepIdx, plan := range stepPlans {
			t0 := baseTime + uint64(stepIdx)*stepStride
			gemmEnd := t0 + plan.computeNs
			peerArrival := gemmEnd + plan.idleNs

			sp, hasSpike := spikeByStep[stepIdx]
			stepLag := uint64(0)
			if hasSpike {
				stepLag = sp.lagNs
			}

			collStart := peerArrival
			if hasSpike && sp.straggler == r {
				collStart = peerArrival + sp.lagNs
				switch sp.cause {
				case HostStragglerPythonGC:
					addNVTXRange(b, "python:gc.collect.gen2", uint32(500+stepIdx), peerArrival+10*us, collStart-10*us)
				case HostStragglerEagerLaunch:
					// 10 clustered eager launch calls spanning the stall window.
					const nLaunches = 10
					stride := (sp.lagNs - 40*us) / nLaunches
					for k := 0; k < nLaunches; k++ {
						ls := peerArrival + 10*us + uint64(k)*stride
						le := ls + 5*us
						lc := uint32(2000 + stepIdx*100 + k)
						b.Call("runtime", testCBIDCudaLaunchKernel, 7, ls, le, lc)
						b.Call("driver", uint32(cupti.DriverCBIDCuLaunchKernel), 7, ls+500, le-500, lc)
					}
				}
			}
			collEnd := peerArrival + stepLag + plan.commNs

			b.GraphTrace(0, t0, collEnd, plan.graphID, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "gemm_bf16_tn", "start": t0, "end": gemmEnd,
				"device": r, "context": 1, "stream": 7, "graph_id": plan.graphID, "correlation": corr,
			})
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": collName, "start": collStart, "end": collEnd,
				"device": r, "context": 1, "stream": 7, "graph_id": plan.graphID, "correlation": corr,
			})
			corr++
		}
		cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		ranks[r] = Rank{Name: fmt.Sprintf("TP%d", r), Capture: cap}
	}
	return ranks
}

func TestAnalyzeOutliersP99SpikesAndHostCauseAttribution(t *testing.T) {
	const us = uint64(1_000)

	// 20 normal steps + 2 p99 spikes on GraphID 1:
	//   - Normal step: 500us compute + 50us idle + 150us allreduce = 700us.
	//   - Step 20: 1200us python-gc spike on TP2 -> 1900us total (+1.200ms, 2.71x).
	//   - Step 21: 800us eager-launch spike on TP1 -> 1500us total (+0.800ms, 2.14x).
	plans := make([]outlierStepPlan, 22)
	for i := range plans {
		plans[i] = outlierStepPlan{graphID: 1, computeNs: 500 * us, idleNs: 50 * us, commNs: 150 * us}
	}
	spikes := []outlierSpikeSpec{
		{step: 20, straggler: 2, lagNs: 1_200 * us, cause: HostStragglerPythonGC},
		{step: 21, straggler: 1, lagNs: 800 * us, cause: HostStragglerEagerLaunch},
	}
	ranks := buildOutlierRanks(plans, spikes)

	rep, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{Top: 10})
	if err != nil {
		t.Fatalf("AnalyzeOutliers: %v", err)
	}

	if rep.TotalSteps != 22 || rep.RankCount != 4 {
		t.Fatalf("TotalSteps=%d RankCount=%d, want 22, 4", rep.TotalSteps, rep.RankCount)
	}
	if len(rep.Groups) != 1 {
		t.Fatalf("len(Groups) = %d, want 1", len(rep.Groups))
	}
	g := rep.Groups[0]
	if g.GroupKey != "graph:1" || g.GraphID != 1 || g.StepCount != 22 || g.OutlierCount != 2 {
		t.Fatalf("group = %+v", g)
	}
	if g.MedianNanos != int64(700*us) {
		t.Errorf("MedianNanos = %d, want %d", g.MedianNanos, 700*us)
	}
	if g.P95Nanos != int64(1_500*us) || g.P99Nanos != int64(1_900*us) {
		t.Errorf("P95=%d P99=%d, want 1500000, 1900000", g.P95Nanos, g.P99Nanos)
	}

	// Only the 2 outlier steps have excess > 0.
	if len(rep.Outliers) != 2 {
		t.Fatalf("len(Outliers) = %d, want 2", len(rep.Outliers))
	}

	// Outlier #1: step 20, TP2 python-gc (+1.200 ms).
	o0 := rep.Outliers[0]
	if o0.Rank != 1 || o0.StepIndex != 20 || o0.GraphID != 1 || o0.GroupKey != "graph:1" {
		t.Fatalf("outlier[0] header = %+v", o0)
	}
	if o0.ExcessNanos != int64(1_200*us) || math.Abs(o0.Ratio-1900.0/700.0) > 1e-6 {
		t.Errorf("outlier[0] excess=%d ratio=%f, want 1200000, %.6f", o0.ExcessNanos, o0.Ratio, 1900.0/700.0)
	}
	if !o0.AboveP95 || !o0.AboveP99 {
		t.Errorf("outlier[0] AboveP95=%v AboveP99=%v, want true, true", o0.AboveP95, o0.AboveP99)
	}
	if o0.Straggler != "TP2" || o0.DominantCause != HostStragglerPythonGC {
		t.Errorf("outlier[0] straggler=%q cause=%q, want TP2, python-gc", o0.Straggler, o0.DominantCause)
	}
	for i, rd := range o0.Ranks {
		if rd.ComputeDeltaNanos != 0 {
			t.Errorf("outlier[0] %s ComputeDeltaNanos = %d, want 0", rd.Name, rd.ComputeDeltaNanos)
		}
		if i == 2 {
			if !rd.ArrivedLast || rd.IdleDeltaNanos != int64(1_200*us) || rd.CollectiveWaitDeltaNanos != 0 {
				t.Errorf("outlier[0] TP2 diff = %+v", rd)
			}
			if rd.DominantCause != HostStragglerPythonGC {
				t.Errorf("outlier[0] TP2 cause = %q, want python-gc", rd.DominantCause)
			}
		} else {
			if rd.ArrivedLast || rd.IdleDeltaNanos != 0 || rd.CollectiveWaitDeltaNanos != int64(1_200*us) {
				t.Errorf("outlier[0] %s diff = %+v", rd.Name, rd)
			}
		}
	}

	// Outlier #2: step 21, TP1 eager-launch (+0.800 ms).
	o1 := rep.Outliers[1]
	if o1.Rank != 2 || o1.StepIndex != 21 || o1.ExcessNanos != int64(800*us) {
		t.Fatalf("outlier[1] = %+v", o1)
	}
	if !o1.AboveP95 || o1.AboveP99 {
		t.Errorf("outlier[1] AboveP95=%v AboveP99=%v, want true, false", o1.AboveP95, o1.AboveP99)
	}
	if o1.Straggler != "TP1" || o1.DominantCause != HostStragglerEagerLaunch {
		t.Errorf("outlier[1] straggler=%q cause=%q, want TP1, eager-launch", o1.Straggler, o1.DominantCause)
	}
	if o1.Ranks[1].DominantCause != HostStragglerEagerLaunch || o1.Ranks[1].IdleDeltaNanos != int64(800*us) {
		t.Errorf("outlier[1] TP1 diff = %+v", o1.Ranks[1])
	}
	if o1.Ranks[0].CollectiveWaitDeltaNanos != int64(800*us) {
		t.Errorf("outlier[1] TP0 CollectiveWaitDeltaNanos = %d, want 800000", o1.Ranks[0].CollectiveWaitDeltaNanos)
	}

	// Verify Table() and JSON round-trip.
	table := rep.Table()
	for _, want := range []string{
		"Step outlier autopsy",
		"graph:1",
		"TP2",
		"python-gc",
		"TP1",
		"eager-launch",
		"python:gc.collect.gen2",
		"cudaLaunchKernel",
	} {
		if !strings.Contains(table, want) {
			t.Errorf("Table() missing %q:\n%s", want, table)
		}
	}

	raw, err := json.Marshal(rep)
	if err != nil {
		t.Fatalf("json.Marshal: %v", err)
	}
	var roundTrip OutlierReport
	if err := json.Unmarshal(raw, &roundTrip); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if len(roundTrip.Outliers) != 2 || roundTrip.Outliers[0].DominantCause != HostStragglerPythonGC {
		t.Errorf("round-trip mismatch: %+v", roundTrip.Outliers)
	}
}

func TestAnalyzeOutliersSameGraphIDGrouping(t *testing.T) {
	const us = uint64(1_000)

	// Mix two GraphIDs with very different baseline durations:
	// - GraphID 1 (bs=1): 6 normal steps at 500us + 1 spike at 1100us (+600us, 2.2x).
	// - GraphID 2 (bs=8): 6 normal steps at 2000us (no spikes; must NOT be flagged
	//   as outliers despite being slower than GraphID 1!).
	var plans []outlierStepPlan
	for i := 0; i < 7; i++ {
		plans = append(plans, outlierStepPlan{graphID: 1, computeNs: 350 * us, idleNs: 50 * us, commNs: 100 * us})
	}
	for i := 0; i < 6; i++ {
		plans = append(plans, outlierStepPlan{graphID: 2, computeNs: 1_800 * us, idleNs: 50 * us, commNs: 150 * us})
	}
	spikes := []outlierSpikeSpec{
		{step: 6, straggler: 3, lagNs: 600 * us, cause: HostStragglerPythonGC},
	}
	ranks := buildOutlierRanks(plans, spikes)

	rep, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{Top: 5})
	if err != nil {
		t.Fatalf("AnalyzeOutliers: %v", err)
	}
	if len(rep.Groups) != 2 {
		t.Fatalf("len(Groups) = %d, want 2", len(rep.Groups))
	}
	if rep.Groups[0].GroupKey != "graph:1" || rep.Groups[0].MedianNanos != int64(500*us) || rep.Groups[0].OutlierCount != 1 {
		t.Errorf("group 0 = %+v", rep.Groups[0])
	}
	if rep.Groups[1].GroupKey != "graph:2" || rep.Groups[1].MedianNanos != int64(2_000*us) || rep.Groups[1].OutlierCount != 0 {
		t.Errorf("group 1 = %+v", rep.Groups[1])
	}
	if len(rep.Outliers) != 1 {
		t.Fatalf("len(Outliers) = %d, want 1 (only GraphID 1 spike)", len(rep.Outliers))
	}
	if rep.Outliers[0].StepIndex != 6 || rep.Outliers[0].GraphID != 1 || rep.Outliers[0].ExcessNanos != int64(600*us) {
		t.Errorf("outlier[0] = %+v", rep.Outliers[0])
	}
}

func TestAnalyzeOutliersUngraphedNVTXAndMinPercentile(t *testing.T) {
	const us = uint64(1_000)

	// Build 2 ranks using NVTX step ranges (GraphID == 0) with 5 normal steps
	// and 1 spike on step 4.
	ranks := make([]Rank, 2)
	for r := 0; r < 2; r++ {
		b := obsjournaltest.NewProcess(uint64(300+r), 1)
		corr := uint32(1)
		for step := 0; step < 6; step++ {
			t0 := 10_000*us + uint64(step)*5_000*us
			lag := uint64(0)
			if step == 4 {
				lag = 500 * us
			}
			gemmEnd := t0 + 300*us
			peerArrival := gemmEnd + 20*us
			collStart := peerArrival
			if r == 1 && lag > 0 {
				collStart += lag
				addNVTXRange(b, "python:gc.collect.gen1", uint32(900+step), peerArrival+10*us, collStart-10*us)
			}
			collEnd := peerArrival + lag + 100*us

			addNVTXRange(b, fmt.Sprintf("step_%d", step), uint32(10+step), t0, collEnd)
			b.Call("driver", uint32(cupti.DriverCBIDCuLaunchKernel), 1, t0+1*us, t0+2*us, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "gemm_bf16_tn", "start": t0, "end": gemmEnd,
				"device": r, "context": 1, "stream": 7, "correlation": corr,
			})
			corr++
			b.Call("driver", uint32(cupti.DriverCBIDCuLaunchKernel), 1, collStart-1*us, collStart, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": collStart, "end": collEnd,
				"device": r, "context": 1, "stream": 7, "correlation": corr,
			})
			corr++
		}
		cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		ranks[r] = Rank{Name: fmt.Sprintf("r%d", r), Capture: cap}
	}

	rep, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{
		StepOptions:   StepOptions{PreferNVTX: true},
		Top:           5,
		MinPercentile: 0.95,
	})
	if err != nil {
		t.Fatalf("AnalyzeOutliers ungraphed: %v", err)
	}
	if rep.Boundary != StepBoundaryNVTX {
		t.Errorf("Boundary = %q, want %q", rep.Boundary, StepBoundaryNVTX)
	}
	if len(rep.Groups) != 1 || rep.Groups[0].GroupKey != "ungraphed" || rep.Groups[0].GraphID != 0 {
		t.Fatalf("Groups = %+v, want single ungraphed group", rep.Groups)
	}
	if len(rep.Outliers) != 1 || rep.Outliers[0].StepIndex != 4 || rep.Outliers[0].DominantCause != HostStragglerPythonGC {
		t.Errorf("Outliers = %+v", rep.Outliers)
	}
	if _, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{MinPercentile: 1.5}); err == nil {
		t.Error("expected error for invalid MinPercentile > 1")
	}
	// Verify Keep window filtering drops steps outside the window.
	for i := range ranks {
		ranks[i].Keep = func(start, end uint64) bool {
			return start < 10_000*us+4*5_000*us
		}
	}
	repWin, err := AnalyzeOutliers(ranks, AlignClock, OutlierOptions{StepOptions: StepOptions{PreferNVTX: true}})
	if err != nil {
		t.Fatalf("AnalyzeOutliers with Keep: %v", err)
	}
	if repWin.TotalSteps != 4 || len(repWin.Outliers) != 0 {
		t.Errorf("with Keep excluding step 4: TotalSteps=%d Outliers=%d, want 4, 0", repWin.TotalSteps, len(repWin.Outliers))
	}
	_ = timeline.MarkerStart
}
