package advise

import (
	"math"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildCommLatencyCapture(collectives []struct {
	name       string
	start, end uint64
}) *obsprofcore.Capture {
	var samples []*profile.Sample
	for i, c := range collectives {
		samples = append(samples, microKernelSample(c.name, 7, c.start, c.end, i+1))
	}
	return &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		},
	}
}

func TestAnalyzeRanksCommLatencyWithoutIKET(t *testing.T) {
	// 3 ranks, 2 matched collectives:
	// 1. cross_device_reduce_2shot_pull:
	//    r0 dur=100us, r1 dur=80us, r2 dur=60us (min=60us -> transfer=60us each, wait: r0=40us, r1=20us, r2=0)
	// 2. custom_all_reduce_bf16_stage1:
	//    r0 dur=200us, r1 dur=150us, r2 dur=100us (min=100us -> transfer=100us each, wait: r0=100us, r1=50us, r2=0)
	type collSpec = struct {
		name       string
		start, end uint64
	}
	r0 := Rank{Name: "r0", Capture: buildCommLatencyCapture([]collSpec{
		{name: "cross_device_reduce_2shot_pull", start: 1_000_000, end: 1_100_000},
		{name: "custom_all_reduce_bf16_stage1", start: 2_000_000, end: 2_200_000},
	})}
	r1 := Rank{Name: "r1", Capture: buildCommLatencyCapture([]collSpec{
		{name: "cross_device_reduce_2shot_pull", start: 1_020_000, end: 1_100_000},
		{name: "custom_all_reduce_bf16_stage1", start: 2_050_000, end: 2_200_000},
	})}
	r2 := Rank{Name: "r2", Capture: buildCommLatencyCapture([]collSpec{
		{name: "cross_device_reduce_2shot_pull", start: 1_040_000, end: 1_100_000},
		{name: "custom_all_reduce_bf16_stage1", start: 2_100_000, end: 2_200_000},
	})}

	rep, err := AnalyzeRanks([]Rank{r0, r1, r2}, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	cl := rep.Ranks.CommLatency
	if cl == nil {
		t.Fatalf("CommLatency = nil, want populated summary")
	}
	if cl.MatchedCollectives != 2 {
		t.Fatalf("MatchedCollectives = %d, want 2", cl.MatchedCollectives)
	}
	// Total across all ranks: (100+80+60) + (200+150+100) = 240 + 450 = 690 us.
	// Estimated transfer: 3*60 + 3*100 = 480 us.
	// Estimated wait: (40+20+0) + (100+50+0) = 210 us.
	if cl.TotalNanos != 690_000 || cl.EstimatedTransferNs != 480_000 || cl.EstimatedWaitNs != 210_000 {
		t.Fatalf("totals = (total=%d, xfer=%d, wait=%d), want (690000, 480000, 210000)",
			cl.TotalNanos, cl.EstimatedTransferNs, cl.EstimatedWaitNs)
	}
	if cl.IKETCrossCheck != nil {
		t.Fatalf("IKETCrossCheck = %+v, want nil without IKET", cl.IKETCrossCheck)
	}

	// Check per-rank decomposition.
	wantRankWait := map[string]int64{"r0": 140_000, "r1": 70_000, "r2": 0}
	wantRankXfer := map[string]int64{"r0": 160_000, "r1": 160_000, "r2": 160_000}
	for _, rk := range cl.Ranks {
		if rk.EstimatedWaitNs != wantRankWait[rk.Rank] || rk.EstimatedTransferNs != wantRankXfer[rk.Rank] {
			t.Errorf("rank %s: xfer=%d wait=%d, want xfer=%d wait=%d",
				rk.Rank, rk.EstimatedTransferNs, rk.EstimatedWaitNs, wantRankXfer[rk.Rank], wantRankWait[rk.Rank])
		}
		if rk.IKETTransferMS != nil || rk.IKETSpinMS != nil {
			t.Errorf("rank %s: unexpected IKET fields without IKET", rk.Rank)
		}
	}

	// Check per-kernel aggregation (sorted by TotalNanos descending).
	if len(cl.Kernels) != 2 {
		t.Fatalf("len(Kernels) = %d, want 2", len(cl.Kernels))
	}
	if cl.Kernels[0].Kernel != "custom_all_reduce_bf16_stage1" || cl.Kernels[0].EstimatedTransferNs != 300_000 || cl.Kernels[0].EstimatedWaitNs != 150_000 {
		t.Errorf("Kernels[0] = %+v", cl.Kernels[0])
	}
	if cl.Kernels[1].Kernel != "cross_device_reduce_2shot_pull" || cl.Kernels[1].EstimatedTransferNs != 180_000 || cl.Kernels[1].EstimatedWaitNs != 60_000 {
		t.Errorf("Kernels[1] = %+v", cl.Kernels[1])
	}

	md := rep.Markdown()
	for _, want := range []string{
		"### Collective latency transfer vs wait (min-duration estimate)",
		"estimated_transfer_ms",
		"estimated_wait_ms",
		"cross_device_reduce_2shot_pull",
		"custom_all_reduce_bf16_stage1",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
}

func TestAnalyzeRanksCommLatencyWithIKETCrossCheck(t *testing.T) {
	const kernel = "custom_all_reduce_bf16_stage1"
	const steps = 3
	gridIDs := []int{2001, 2002, 2003}

	// 4 ranks: r2 is straggler (extraCompute=50us, so its collective dur is 140us = min).
	// r0 dur=190us (est wait=50us/step=150us, est xfer=140us/step=420us)
	// r1 dur=180us (est wait=40us/step=120us)
	// r2 dur=140us (est wait=0)
	// r3 dur=170us (est wait=30us/step=90us)
	// Total est wait = 360us = 0.360 ms; IKET spin = (50+40+0+30)*3 = 360us = 0.360 ms!
	// IKET transfer = 20us * 3 * 4 = 240us = 0.240 ms.
	specs := []struct {
		name    string
		extraNs uint64
		spinNs  uint64
		xferNs  uint64
	}{
		{name: "r0", extraNs: 0, spinNs: 50_000, xferNs: 20_000},
		{name: "r1", extraNs: 10_000, spinNs: 40_000, xferNs: 20_000},
		{name: "r2", extraNs: 50_000, spinNs: 0, xferNs: 20_000},
		{name: "r3", extraNs: 20_000, spinNs: 30_000, xferNs: 20_000},
	}
	ranks := make([]Rank, len(specs))
	for i, sp := range specs {
		ranks[i] = Rank{
			Name: sp.name,
			Capture: buildCustomAllReduceRankCapture(
				t, kernel, steps, sp.extraNs, gridIDs, sp.spinNs, sp.xferNs, false, false,
			),
		}
	}

	rep, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	cl := rep.Ranks.CommLatency
	if cl == nil || cl.IKETCrossCheck == nil {
		t.Fatalf("expected CommLatency with IKETCrossCheck, got %+v", cl)
	}
	xc := cl.IKETCrossCheck
	if math.Abs(xc.EstimatedWaitMS-0.360) > 1e-6 || math.Abs(xc.IKETSpinMS-0.360) > 1e-6 {
		t.Errorf("wait cross-check = (est=%.6f, iket=%.6f), want (0.360, 0.360)", xc.EstimatedWaitMS, xc.IKETSpinMS)
	}
	if math.Abs(xc.WaitDeltaMS) > 1e-6 {
		t.Errorf("WaitDeltaMS = %.6f, want 0", xc.WaitDeltaMS)
	}
	if math.Abs(xc.IKETTransferMS-0.240) > 1e-6 {
		t.Errorf("IKETTransferMS = %.6f, want 0.240", xc.IKETTransferMS)
	}
	for _, rk := range cl.Ranks {
		if rk.IKETTransferMS == nil || rk.IKETSpinMS == nil {
			t.Errorf("rank %s missing per-rank IKET cross-check values", rk.Rank)
		}
	}

	md := rep.Markdown()
	for _, want := range []string{
		"IKET cross-check:",
		"estimated_transfer_ms=",
		"iket_transfer_ms=",
		"estimated_wait_ms=",
		"iket_spin_ms=",
	} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
}
