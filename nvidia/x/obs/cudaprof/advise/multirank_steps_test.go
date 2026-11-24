package advise

import (
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// graphStepCapture builds a synthetic CDW1 journal capture with CUDA Graph
// replays. Each step i has a graph_trace envelope containing a compute GEMM,
// an idle gap of idleNs, and an NCCL all-reduce that ends at the same aligned
// timestamp on every rank. extraCompute[i] adds delay to this rank's GEMM on
// step i, shifting its collective start later by extraCompute[i].
func graphStepCapture(
	pid uint64,
	clockOffset uint64,
	warmupSetup bool,
	extraCompute []uint64,
	idleNs uint64,
) *obsprofcore.Capture {
	const us = uint64(1_000)
	b := obsjournaltest.NewProcess(pid, 1)
	corr := uint32(1)

	base := clockOffset + 100_000*us
	if warmupSetup {
		b.Call("driver", uint32(cupti.DriverCBIDCuModuleLoadData), 1, clockOffset+10_000*us, clockOffset+20_000*us, corr)
		corr++
		b.Call("driver", uint32(cupti.DriverCBIDCuGraphInstantiate), 1, clockOffset+25_000*us, clockOffset+35_000*us, corr)
		corr++
		// Cold warm-up replay (8000 us duration vs 2000 us steady).
		wStart := clockOffset + 40_000*us
		wEnd := wStart + 8_000*us
		b.GraphTrace(0, wStart, wEnd, 1, corr)
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": wStart, "end": wStart + 7_000*us,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": wStart + 7_000*us, "end": wEnd,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		corr++
	}

	for step, extra := range extraCompute {
		t := base + uint64(step)*5_000*us
		gemmEnd := t + 500*us + extra
		commStart := gemmEnd + idleNs
		stepEnd := t + 2_000*us

		b.GraphTrace(0, t, stepEnd, 1, corr)
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": t, "end": gemmEnd,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		b.Append(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": commStart, "end": stepEnd,
			"device": 0, "context": 1, "stream": 7, "graph_id": 1, "correlation": corr,
		})
		corr++
	}

	journal := b.Finalize()
	return obsjournaltest.Capture(map[string][]byte{"capture.journal": journal}, obsjournaltest.CompleteStatus())
}

func TestAnalyzeRankStepsSkewPercentilesAndStragglerFrequency(t *testing.T) {
	const us = uint64(1_000)
	const nSteps = 20

	// 20 decode steps across 4 ranks:
	// - Steps 0..17: small 20 us skew rotating across r0, r1, r2 (6 steps each).
	// - Step 18: 400 us tail spike on r2.
	// - Step 19: 1000 us tail spike on r2.
	// Whole-run mean skew is only (18*20 + 400 + 1000)/20 = 88 us, hiding the
	// 400 us p95 and 1000 us p99 tail!
	extras := make([][]uint64, 4)
	for r := range extras {
		extras[r] = make([]uint64, nSteps)
	}
	for s := 0; s < 18; s++ {
		extras[s%3][s] = 20 * us
	}
	extras[2][18] = 400 * us
	extras[2][19] = 1000 * us

	const idleNs = 50 * us
	ranks := make([]Rank, 4)
	for r := 0; r < 4; r++ {
		ranks[r] = Rank{
			Name:    "r" + strconv.Itoa(r),
			Capture: graphStepCapture(uint64(100+r), 0, false, extras[r], idleNs),
		}
	}

	rep, err := AnalyzeRankSteps(ranks, AlignClock, StepOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Boundary != StepBoundaryGraphReplay {
		t.Errorf("Boundary = %q, want %q", rep.Boundary, StepBoundaryGraphReplay)
	}
	if len(rep.Steps) != nSteps {
		t.Fatalf("len(Steps) = %d, want %d", len(rep.Steps), nSteps)
	}

	// Verify percentiles: 18 steps of 20us, 1 of 400us, 1 of 1000us.
	// Nearest-rank for N=20: p50 -> idx 9 (20us), p95 -> idx 18 (400us), p99 -> idx 19 (1000us).
	if rep.SkewP50Nanos != int64(20*us) {
		t.Errorf("SkewP50Nanos = %d, want %d", rep.SkewP50Nanos, 20*us)
	}
	if rep.SkewP95Nanos != int64(400*us) {
		t.Errorf("SkewP95Nanos = %d, want %d", rep.SkewP95Nanos, 400*us)
	}
	if rep.SkewP99Nanos != int64(1000*us) {
		t.Errorf("SkewP99Nanos = %d, want %d", rep.SkewP99Nanos, 1000*us)
	}
	if rep.SkewMaxNanos != int64(1000*us) {
		t.Errorf("SkewMaxNanos = %d, want %d", rep.SkewMaxNanos, 1000*us)
	}
	if rep.SkewMeanNanos != int64(88*us) {
		t.Errorf("SkewMeanNanos = %d, want %d", rep.SkewMeanNanos, 88*us)
	}

	// Straggler frequency: r0=6/20, r1=6/20, r2=8/20, r3=0/20 -> no strict majority (>10).
	if rep.Straggler != "" {
		t.Errorf("Straggler = %q, want empty (no majority straggler)", rep.Straggler)
	}
	wantLast := []int{6, 6, 8, 0}
	for i, rk := range rep.Ranks {
		if rk.ArrivedLastCount != wantLast[i] {
			t.Errorf("%s ArrivedLastCount = %d, want %d", rk.Name, rk.ArrivedLastCount, wantLast[i])
		}
		wantRate := float64(wantLast[i]) / float64(nSteps)
		if math.Abs(rk.ArrivedLastRate-wantRate) > 1e-9 {
			t.Errorf("%s ArrivedLastRate = %f, want %f", rk.Name, rk.ArrivedLastRate, wantRate)
		}
	}

	// Verify per-step span, busy, idle, collective_wait, arrived_last on step 19.
	s19 := rep.Steps[19]
	if s19.Straggler != "r2" || s19.SkewNanos != int64(1000*us) || s19.SkewBasis != "collective_arrival" {
		t.Fatalf("step 19 = %+v", s19)
	}
	for i, rm := range s19.Ranks {
		if rm.SpanNanos != int64(2_000*us) {
			t.Errorf("step 19 %s SpanNanos = %d, want %d", rm.Name, rm.SpanNanos, 2_000*us)
		}
		if rm.IdleNanos != int64(idleNs) {
			t.Errorf("step 19 %s IdleNanos = %d, want %d", rm.Name, rm.IdleNanos, idleNs)
		}
		if rm.BusyNanos != int64(2_000*us-idleNs) {
			t.Errorf("step 19 %s BusyNanos = %d, want %d", rm.Name, rm.BusyNanos, 2_000*us-idleNs)
		}
		wantWait := int64(1000 * us)
		wantArrivedLast := false
		if i == 2 {
			wantWait = 0
			wantArrivedLast = true
		}
		if rm.CollectiveWaitNanos != wantWait || rm.ArrivedLast != wantArrivedLast {
			t.Errorf("step 19 %s wait=%d last=%v, want %d, %v", rm.Name, rm.CollectiveWaitNanos, rm.ArrivedLast, wantWait, wantArrivedLast)
		}
	}

	md := rep.Markdown()
	if !strings.Contains(md, "skew p50 20.0 us, p95 400.0 us, p99 1000.0 us") {
		t.Errorf("Markdown missing skew percentiles:\n%s", md)
	}
}

func TestAnalyzeRankStepsCollectiveAlignmentAndAutoWarmup(t *testing.T) {
	const us = uint64(1_000)
	// Two ranks with different host clock offsets and full startup + graph
	// capture + 1 slow warm-up replay + 5 steady steps where r1 is always late
	// by 120 us.
	extra0 := []uint64{0, 0, 0, 0, 0}
	extra1 := []uint64{120 * us, 120 * us, 120 * us, 120 * us, 120 * us}
	ranks := []Rank{
		{Name: "r0", Capture: graphStepCapture(201, 0, true, extra0, 20*us)},
		{Name: "r1", Capture: graphStepCapture(202, 5_000_000*us, true, extra1, 20*us)},
	}

	rep, err := AnalyzeRankSteps(ranks, AlignCollective, StepOptions{AutoWarmup: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Warmup == nil || !rep.Warmup.Ready {
		t.Fatalf("Warmup = %+v, want Ready=true", rep.Warmup)
	}
	// Warm-up replay must be excluded, leaving exactly the 5 steady steps.
	if len(rep.Steps) != 5 {
		t.Fatalf("len(Steps) = %d, want 5 steady steps", len(rep.Steps))
	}
	if rep.Straggler != "r1" {
		t.Errorf("Straggler = %q, want r1", rep.Straggler)
	}
	if rep.SkewP50Nanos != int64(120*us) || rep.SkewP99Nanos != int64(120*us) {
		t.Errorf("p50=%d p99=%d, want 120000", rep.SkewP50Nanos, rep.SkewP99Nanos)
	}
	if rep.Ranks[1].ArrivedLastCount != 5 || rep.Ranks[1].ArrivedLastRate != 1.0 {
		t.Errorf("r1 summary = %+v, want 5/5 arrived last", rep.Ranks[1])
	}
}

func TestAnalyzeRankStepsOpaqueGraphs(t *testing.T) {
	const us = uint64(1_000)
	makeOpaque := func(pid uint64, extra []uint64) *obsprofcore.Capture {
		b := obsjournaltest.NewProcess(pid, 1)
		for i, ex := range extra {
			st := uint64(10_000+i*2_000) * us
			b.GraphTrace(0, st, st+500*us+ex, 1, uint32(i+1))
		}
		// Include one non-graph kernel before replays so Decode has Activities.
		b.Kernel(100*us, 200*us, 999)
		return obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	}

	ranks := []Rank{
		{Name: "r0", Capture: makeOpaque(301, []uint64{0, 0, 0, 0})},
		{Name: "r1", Capture: makeOpaque(302, []uint64{30 * us, 60 * us, 90 * us, 120 * us})},
	}

	rep, err := AnalyzeRankSteps(ranks, AlignClock, StepOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !rep.OpaqueGraphs {
		t.Errorf("OpaqueGraphs = false, want true")
	}
	if rep.Steps[0].SkewBasis != "step_completion" {
		t.Errorf("SkewBasis = %q, want step_completion", rep.Steps[0].SkewBasis)
	}
	if rep.Straggler != "r1" {
		t.Errorf("Straggler = %q, want r1", rep.Straggler)
	}
	if rep.SkewP50Nanos != int64(60*us) || rep.SkewMaxNanos != int64(120*us) {
		t.Errorf("skew p50=%d max=%d, want 60000, 120000", rep.SkewP50Nanos, rep.SkewMaxNanos)
	}
	for _, rm := range rep.Steps[0].Ranks {
		if rm.BusyNanos != rm.SpanNanos || rm.IdleNanos != 0 {
			t.Errorf("opaque step %s busy=%d idle=%d span=%d", rm.Name, rm.BusyNanos, rm.IdleNanos, rm.SpanNanos)
		}
	}
}

func TestAnalyzeRankStepsNVTXStepIDs(t *testing.T) {
	const us = uint64(1_000)
	makeNVTX := func(pid uint64, stepIDs []string, extra uint64) *obsprofcore.Capture {
		b := obsjournaltest.NewProcess(pid, 1)
		corr := uint32(1)
		for i, id := range stepIDs {
			hostStart := uint64(1_000+i*3_000) * us
			devStart := hostStart + 100*us
			gemmEnd := devStart + 400*us + extra
			commEnd := devStart + 1_000*us

			b.Marker(id, uint32(i+1), timeline.MarkerStart, hostStart)
			b.API(hostStart+10*us, hostStart+20*us, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "gemm", "start": devStart, "end": gemmEnd,
				"device": 0, "stream": 7, "correlation": corr,
			})
			corr++
			b.API(hostStart+30*us, hostStart+40*us, corr)
			b.Append(wire.KindActivity, map[string]any{
				"kind": "activity", "subtype": "kernel", "valid": true,
				"name": "ncclDevKernel_AllReduce", "start": gemmEnd, "end": commEnd,
				"device": 0, "stream": 7, "correlation": corr,
			})
			corr++
			b.Marker("", uint32(i+1), timeline.MarkerEnd, hostStart+50*us)
		}
		return obsjournaltest.Capture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
	}

	// r0 has an extra step_3 that r1 does not; matching by StepID matches
	// step_0..step_2 and reports UnmatchedSteps = 1.
	ranks := []Rank{
		{Name: "r0", Capture: makeNVTX(401, []string{"step_0", "step_1", "step_2", "step_3"}, 0)},
		{Name: "r1", Capture: makeNVTX(402, []string{"step_0", "step_1", "step_2"}, 75*us)},
	}

	rep, err := AnalyzeRankSteps(ranks, AlignClock, StepOptions{PreferNVTX: true})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Boundary != StepBoundaryNVTX {
		t.Errorf("Boundary = %q, want %q", rep.Boundary, StepBoundaryNVTX)
	}
	if len(rep.Steps) != 3 || rep.UnmatchedSteps != 1 {
		t.Fatalf("steps=%d unmatched=%d, want 3, 1", len(rep.Steps), rep.UnmatchedSteps)
	}
	if rep.Steps[0].StepID != "step_0" || rep.Steps[2].StepID != "step_2" {
		t.Errorf("step IDs = %q .. %q", rep.Steps[0].StepID, rep.Steps[2].StepID)
	}
	if rep.Straggler != "r1" || rep.SkewP50Nanos != int64(75*us) {
		t.Errorf("straggler=%q p50=%d, want r1, 75000", rep.Straggler, rep.SkewP50Nanos)
	}
}

func TestAnalyzeRankStepsErrors(t *testing.T) {
	cap0 := graphStepCapture(501, 0, false, []uint64{0, 0}, 0)
	if _, err := AnalyzeRankSteps([]Rank{{Name: "r0", Capture: cap0}}, AlignClock, StepOptions{}); err == nil {
		t.Error("one rank: expected error")
	}
	if _, err := AnalyzeRankSteps([]Rank{{Name: "r0", Capture: cap0}, {Name: "r1", Capture: cap0}}, "bogus", StepOptions{}); err == nil {
		t.Error("unknown alignment: expected error")
	}
	if _, err := AnalyzeRankSteps([]Rank{{Name: "r0", Capture: cap0}, {Name: "r1", Capture: nil}}, AlignClock, StepOptions{}); err == nil {
		t.Error("nil capture: expected error")
	}
	// AutoWarmup with only 2 replays (below default MinSteadyReplays=3) must fail loudly.
	if _, err := AnalyzeRankSteps([]Rank{{Name: "r0", Capture: cap0}, {Name: "r1", Capture: cap0}}, AlignClock, StepOptions{AutoWarmup: true}); err == nil {
		t.Error("auto warmup with too few replays: expected error")
	}
}
