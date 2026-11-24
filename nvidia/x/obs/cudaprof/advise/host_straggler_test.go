package advise

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func addNVTXRange(b *obsjournaltest.Builder, name string, id uint32, start, end uint64) {
	b.Marker(name, id, timeline.MarkerStart, start)
	b.Marker("", id, timeline.MarkerEnd, end)
}

func findRuleItem(report *Report, rule string) *Item {
	for i := range report.Items {
		if report.Items[i].Rule == rule {
			return &report.Items[i]
		}
	}
	return nil
}

func TestAnalyzeHostStragglers(t *testing.T) {
	const (
		stepPeriod = uint64(2_000_000) // 2 ms per step
		baseTime   = uint64(1_000_000)
		collName   = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"
	)

	// buildRanks builds 4 ranks over numSteps steps. On each step, compute runs
	// [stepStart, stepStart+200us]. Fast peers enter the collective at
	// stepStart+220us and end at stepStart+900us. When inject(rank, step) returns
	// lag > 0, that rank enters the collective at stepStart+220us+lag (ending at
	// the same stepStart+900us) and inject populates its host/device activity in
	// the pre-collective window.
	buildRanks := func(
		numSteps int,
		clockOffsets []uint64,
		inject func(b *obsjournaltest.Builder, rank, step int, peerArrival, collStart uint64) (lag uint64),
	) []Rank {
		ranks := make([]Rank, 4)
		for r := 0; r < 4; r++ {
			b := obsjournaltest.New()
			clk := uint64(0)
			if r < len(clockOffsets) {
				clk = clockOffsets[r]
			}
			var corr uint32 = 1
			for step := 0; step < numSteps; step++ {
				t0 := clk + baseTime + uint64(step)*stepPeriod
				b.Named("kernel", "gemm_bf16_tn", t0, t0+200_000, corr)
				corr++

				peerArrival := t0 + 220_000
				lag := uint64(0)
				if inject != nil {
					// First probe lag with a dummy call? No: let inject compute lag
					// from a known collStart by returning lag when given peerArrival.
					lag = inject(b, r, step, peerArrival, 0)
				}
				collStart := peerArrival + lag
				collEnd := t0 + 900_000
				if collEnd <= collStart+50_000 {
					collEnd = collStart + 100_000
				}
				b.Named("kernel", collName, collStart, collEnd, corr)
				corr++
			}
			cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
			ranks[r] = Rank{Name: fmt.Sprintf("r%d", r), Capture: cap}
		}
		return ranks
	}

	tests := []struct {
		name            string
		align           Alignment
		wantEvidence    EvidenceLevel
		numSteps        int
		clockOffsets    []uint64
		inject          func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64
		wantLate        int
		wantTopCause    HostStragglerCauseKind
		wantTopNames    []string
		wantPerRankLate []int
		wantMinSharePct float64
		wantNoStraggler bool // verify tl.Straggler == "" (rotating straggler)
	}{
		{
			name:         "eager-launch burst causes late arrivals",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     3,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 2 {
					return 0
				}
				lag := uint64(400_000)
				// 12 eager cuLaunchKernel calls across [peerArrival, peerArrival+380us],
				// with runtime+driver pair on rank 2 to exercise dedup.
				for k := 0; k < 12; k++ {
					s := peerArrival + uint64(k)*30_000
					e := s + 5_000
					c := uint32(1000 + step*100 + k)
					b.Call("runtime", testCBIDCudaLaunchKernel, 7, s, e, c)
					b.Call("driver", uint32(cupti.DriverCBIDCuLaunchKernel), 7, s+500, e-500, c)
					b.Named("kernel", "tiny_elemwise", e+1_000, e+4_000, c)
				}
				return lag
			},
			wantLate:        3,
			wantTopCause:    HostStragglerEagerLaunch,
			wantTopNames:    []string{"cudaLaunchKernel"},
			wantPerRankLate: []int{0, 0, 3, 0},
			wantMinSharePct: 80.0,
		},
		{
			name:         "sync-API blocking calls cause late arrivals",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     4,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 1 {
					return 0
				}
				lag := uint64(500_000)
				cbids := []uint32{
					uint32(cupti.DriverCBIDCuStreamSynchronize),
					uint32(cupti.DriverCBIDCuCtxSynchronize),
					uint32(cupti.DriverCBIDCuMemcpyHtoDV2),
					uint32(cupti.DriverCBIDCuMemAllocV2),
				}
				durs := []uint64{490_000, 470_000, 450_000, 430_000}
				b.Call("driver", cbids[step%len(cbids)], 7, peerArrival+5_000, peerArrival+5_000+durs[step%len(durs)], uint32(2000+step))
				return lag
			},
			wantLate:        4,
			wantTopCause:    HostStragglerSyncAPI,
			wantTopNames:    []string{"cuStreamSynchronize", "cuCtxSynchronize"},
			wantPerRankLate: []int{0, 4, 0, 0},
			wantMinSharePct: 90.0,
		},
		{
			name:         "NVTX scheduler ranges classify as python-scheduler",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     3,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 3 {
					return 0
				}
				lag := uint64(450_000)
				// Enclosing outer range plus narrower inner range: inner name should dominate.
				addNVTXRange(b, "decode_step", uint32(10+step*2), peerArrival-50_000, peerArrival+lag+50_000)
				addNVTXRange(b, "scheduler/prepare_batch", uint32(11+step*2), peerArrival+10_000, peerArrival+430_000)
				return lag
			},
			wantLate:        3,
			wantTopCause:    HostStragglerPythonScheduler,
			wantTopNames:    []string{"scheduler/prepare_batch"},
			wantPerRankLate: []int{0, 0, 0, 3},
			wantMinSharePct: 90.0,
		},
		{
			name:         "NVTX python:gc range classifies as python-gc inside outer scheduler range",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     3,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 1 {
					return 0
				}
				lag := uint64(450_000)
				addNVTXRange(b, "sglang:scheduler.run_batch mode=decode bs=8 num_tokens=8 cuda_graph=true", uint32(20+step*2), peerArrival-20_000, peerArrival+lag+20_000)
				addNVTXRange(b, "python:gc.collect.gen2", uint32(21+step*2), peerArrival+10_000, peerArrival+410_000)
				return lag
			},
			wantLate:        3,
			wantTopCause:    HostStragglerPythonGC,
			wantTopNames:    []string{"python:gc.collect.gen2"},
			wantPerRankLate: []int{0, 3, 0, 0},
			wantMinSharePct: 85.0,
		},
		{
			name:         "NVTX zmq/ipc/recv/poll ranges classify as ipc-wait",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     4,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 2 {
					return 0
				}
				lag := uint64(420_000)
				names := []string{"nvtx:ipc dir=recv", "zmq.recv_pyobj", "nvtx:ipc dir=poll", "rank_recv_batch"}
				addNVTXRange(b, names[step%len(names)], uint32(30+step), peerArrival+5_000, peerArrival+415_000)
				return lag
			},
			wantLate:        4,
			wantTopCause:    HostStragglerIPCWait,
			wantTopNames:    []string{"nvtx:ipc dir=recv"},
			wantPerRankLate: []int{0, 0, 4, 0},
			wantMinSharePct: 95.0,
		},
		{
			name:         "generic NVTX range stays nvtx-range",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     3,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 0 {
					return 0
				}
				lag := uint64(400_000)
				addNVTXRange(b, "custom_host_preproc", uint32(40+step), peerArrival+10_000, peerArrival+390_000)
				return lag
			},
			wantLate:        3,
			wantTopCause:    HostStragglerNVTX,
			wantTopNames:    []string{"custom_host_preproc"},
			wantPerRankLate: []int{3, 0, 0, 0},
			wantMinSharePct: 90.0,
		},
		{
			name:         "python:cuda.synchronize NVTX range classifies as sync-api",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     2,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 1 {
					return 0
				}
				lag := uint64(400_000)
				addNVTXRange(b, "python:cuda.synchronize", uint32(50+step), peerArrival+10_000, peerArrival+390_000)
				return lag
			},
			wantLate:        2,
			wantTopCause:    HostStragglerSyncAPI,
			wantTopNames:    []string{"python:cuda.synchronize"},
			wantPerRankLate: []int{0, 2, 0, 0},
			wantMinSharePct: 90.0,
		},
		{
			name:         "unattributed host gap causes late arrivals",
			align:        AlignClock,
			wantEvidence: EvidenceObserved,
			numSteps:     3,
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				if rank != 0 {
					return 0
				}
				// No CUDA API call, no NVTX range, no GPU compute in the gap:
				// pure unattributed host/CPU stall (Python/GIL/OS preemption).
				return 350_000
			},
			wantLate:        3,
			wantTopCause:    HostStragglerUnattributed,
			wantPerRankLate: []int{3, 0, 0, 0},
			wantMinSharePct: 99.0,
		},
		{
			name:         "random rotating straggler across all 4 ranks aggregates cross-rank",
			align:        AlignCollective,
			wantEvidence: EvidenceSuspected,
			numSteps:     8,
			clockOffsets: []uint64{0, 5_000_000, 12_000_000, 3_000_000},
			inject: func(b *obsjournaltest.Builder, rank, step int, peerArrival, _ uint64) uint64 {
				// Each step picks a different rank as the straggler (2 late arrivals each).
				if rank != step%4 {
					return 0
				}
				lag := uint64(400_000)
				b.Call("driver", uint32(cupti.DriverCBIDCuEventSynchronize), 7, peerArrival+5_000, peerArrival+385_000, uint32(3000+step))
				return lag
			},
			wantLate:        8,
			wantTopCause:    HostStragglerSyncAPI,
			wantTopNames:    []string{"cuEventSynchronize"},
			wantPerRankLate: []int{2, 2, 2, 2},
			wantMinSharePct: 90.0,
			wantNoStraggler: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ranks := buildRanks(tt.numSteps, tt.clockOffsets, tt.inject)
			report, err := AnalyzeRanks(ranks, tt.align)
			if err != nil {
				t.Fatalf("AnalyzeRanks: %v", err)
			}
			if tt.wantNoStraggler && report.Ranks.Straggler != "" {
				t.Errorf("expected no single dominant straggler, got %q", report.Ranks.Straggler)
			}
			hs := report.Ranks.HostStraggler
			if hs == nil {
				t.Fatalf("missing HostStraggler summary; items=%+v", report.Items)
			}
			if hs.LateArrivals != tt.wantLate {
				t.Errorf("LateArrivals = %d, want %d", hs.LateArrivals, tt.wantLate)
			}
			if len(hs.Causes) == 0 {
				t.Fatalf("expected non-empty Causes")
			}
			top := hs.Causes[0]
			if top.Kind != tt.wantTopCause {
				t.Errorf("top cause = %q (share %.1f%%), want %q; all=%+v", top.Kind, top.SharePct, tt.wantTopCause, hs.Causes)
			}
			if top.SharePct < tt.wantMinSharePct {
				t.Errorf("top cause share = %.1f%%, want >= %.1f%%", top.SharePct, tt.wantMinSharePct)
			}
			for _, wantName := range tt.wantTopNames {
				found := false
				for _, gotName := range top.TopNames {
					if gotName == wantName {
						found = true
						break
					}
				}
				if !found {
					t.Errorf("top cause TopNames = %v, missing %q", top.TopNames, wantName)
				}
			}
			for i, wantCount := range tt.wantPerRankLate {
				if hs.ByRank[i].LateArrivals != wantCount {
					t.Errorf("ByRank[%d] (%s) LateArrivals = %d, want %d", i, hs.ByRank[i].Name, hs.ByRank[i].LateArrivals, wantCount)
				}
			}

			item := findRuleItem(report, "host-straggler-cause")
			if item == nil {
				t.Fatalf("missing host-straggler-cause finding")
			}
			if item.EvidenceLevel != tt.wantEvidence {
				t.Errorf("EvidenceLevel = %q, want %q", item.EvidenceLevel, tt.wantEvidence)
			}
			if item.Severity != SeverityCost || item.Category != CategoryDispatch {
				t.Errorf("unexpected severity/category: %q / %q", item.Severity, item.Category)
			}
			if item.HostTimeNanos != hs.TotalLagNanos {
				t.Errorf("HostTimeNanos = %d, want %d", item.HostTimeNanos, hs.TotalLagNanos)
			}
			if !strings.Contains(item.Finding, string(tt.wantTopCause)) {
				t.Errorf("finding does not name top cause %q: %q", tt.wantTopCause, item.Finding)
			}
			md := report.Markdown()
			if !strings.Contains(md, "### Host straggler causes") {
				t.Errorf("markdown missing Host straggler causes table:\n%s", md)
			}
		})
	}
}

func TestAnalyzeHostStragglersWindowFiltering(t *testing.T) {
	const (
		stepPeriod = uint64(2_000_000)
		baseTime   = uint64(1_000_000)
		collName   = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"
	)

	// Steps 0..1 (warmup): r0 is late due to cuStreamSynchronize.
	// Steps 2..3 (steady): r1 is late due to NVTX "python_gc".
	// With Rank.Keep selecting only steps 2..3, only r1's NVTX late arrivals
	// should appear; r0's warmup sync-API arrivals must be excluded.
	ranks := make([]Rank, 2)
	for r := 0; r < 2; r++ {
		b := obsjournaltest.New()
		var corr uint32 = 1
		for step := 0; step < 4; step++ {
			t0 := baseTime + uint64(step)*stepPeriod
			b.Named("kernel", "gemm_bf16_tn", t0, t0+200_000, corr)
			corr++

			peerArrival := t0 + 220_000
			lag := uint64(0)
			if step < 2 && r == 0 {
				lag = 400_000
				b.Call("driver", uint32(cupti.DriverCBIDCuStreamSynchronize), 7, peerArrival+5_000, peerArrival+395_000, uint32(500+step))
			}
			if step >= 2 && r == 1 {
				lag = 400_000
				addNVTXRange(b, "python_gc", uint32(50+step), peerArrival+5_000, peerArrival+395_000)
			}
			b.Named("kernel", collName, peerArrival+lag, t0+900_000, corr)
			corr++
		}
		cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		ranks[r] = Rank{
			Name:    fmt.Sprintf("r%d", r),
			Capture: cap,
			Keep: func(start, end uint64) bool {
				winStart := baseTime + 2*stepPeriod
				return end > winStart
			},
		}
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	hs := report.Ranks.HostStraggler
	if hs == nil {
		t.Fatalf("expected HostStraggler summary inside kept window")
	}
	if hs.LateArrivals != 2 {
		t.Errorf("LateArrivals = %d, want 2 (only steady window)", hs.LateArrivals)
	}
	if hs.ByRank[0].LateArrivals != 0 || hs.ByRank[1].LateArrivals != 2 {
		t.Errorf("ByRank = %+v, want r0=0 r1=2", hs.ByRank)
	}
	if len(hs.Causes) == 0 || hs.Causes[0].Kind != HostStragglerPythonGC {
		t.Errorf("Causes = %+v, want top cause python-gc", hs.Causes)
	}
	for _, c := range hs.Causes {
		if c.Kind == HostStragglerSyncAPI {
			t.Errorf("out-of-window sync-api leaked into kept window: %+v", hs.Causes)
		}
	}
}

func TestAnalyzeHostStragglersIgnoresPureGPUComputeImbalance(t *testing.T) {
	// Rank 1 arrives 400 us late because its GPU GEMM ran 400 us longer (no host
	// API stall, no NVTX stall, no GPU idle gap). Must not attribute to host.
	ranks := make([]Rank, 2)
	for r := 0; r < 2; r++ {
		b := obsjournaltest.New()
		t0 := uint64(1_000_000)
		extra := uint64(0)
		if r == 1 {
			extra = 400_000
		}
		b.Named("kernel", "gemm_bf16_tn", t0, t0+200_000+extra, 1)
		b.Named("kernel", "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", t0+200_000+extra, t0+900_000, 2)
		cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		ranks[r] = Rank{Name: fmt.Sprintf("r%d", r), Capture: cap}
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	if report.Ranks.HostStraggler != nil {
		t.Errorf("expected nil HostStraggler for pure GPU compute imbalance, got %+v", report.Ranks.HostStraggler)
	}
	if item := findRuleItem(report, "host-straggler-cause"); item != nil {
		t.Errorf("unexpected host-straggler-cause finding for pure GPU compute imbalance: %+v", item)
	}
}

func TestAnalyzeHostStragglersOSSchedWait(t *testing.T) {
	const (
		stepPeriod = uint64(2_000_000)
		baseTime   = uint64(1_000_000)
		collName   = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"
	)

	// Rank 1 has 3 unattributed late arrivals of 300 us each (900 us total)
	// and schedstat runqueue_wait_ns = 700 us in capture-status.json.
	// Expect 700 us attributed to os-sched-wait and 200 us remaining in
	// unattributed-host-stall.
	ranks := make([]Rank, 2)
	for r := 0; r < 2; r++ {
		b := obsjournaltest.New()
		var corr uint32 = 1
		for step := 0; step < 3; step++ {
			t0 := baseTime + uint64(step)*stepPeriod
			b.Named("kernel", "gemm_bf16_tn", t0, t0+200_000, corr)
			corr++
			peerArrival := t0 + 220_000
			lag := uint64(0)
			if r == 1 {
				lag = 300_000
			}
			b.Named("kernel", collName, peerArrival+lag, t0+900_000, corr)
			corr++
		}
		status := obsjournaltest.CompleteStatus()
		if r == 1 {
			status["process_completeness"] = map[string]any{
				"schema": 1,
				"generations": []map[string]any{
					{
						"process":    1001,
						"generation": 1,
						"schedstat": map[string]any{
							"cpu_ns":           5_000_000,
							"runqueue_wait_ns": 700_000,
							"timeslices":       12,
						},
					},
				},
			}
		}
		cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, status)
		ranks[r] = Rank{Name: fmt.Sprintf("r%d", r), Capture: cap}
	}

	report, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	hs := report.Ranks.HostStraggler
	if hs == nil {
		t.Fatalf("missing HostStraggler summary")
	}
	if hs.ByRank[1].RunqueueWaitNanos != 700_000 {
		t.Errorf("ByRank[1].RunqueueWaitNanos = %d, want 700000", hs.ByRank[1].RunqueueWaitNanos)
	}
	if len(hs.Causes) < 2 {
		t.Fatalf("Causes = %+v, want os-sched-wait and unattributed-host-stall", hs.Causes)
	}
	if hs.Causes[0].Kind != HostStragglerOSSchedWait || hs.Causes[0].AttributedLagNanos != 700_000 {
		t.Errorf("top cause = %+v, want os-sched-wait 700000ns", hs.Causes[0])
	}
	if hs.Causes[1].Kind != HostStragglerUnattributed || hs.Causes[1].AttributedLagNanos != 200_000 {
		t.Errorf("second cause = %+v, want unattributed-host-stall 200000ns", hs.Causes[1])
	}
	item := findRuleItem(report, "host-straggler-cause")
	if item == nil {
		t.Fatalf("missing host-straggler-cause item")
	}
	if !strings.Contains(item.Finding, string(HostStragglerOSSchedWait)) {
		t.Errorf("finding missing os-sched-wait: %q", item.Finding)
	}
	if !strings.Contains(item.ActionableRecommendation, "CPU cores") {
		t.Errorf("recommendation should advise CPU pinning: %q", item.ActionableRecommendation)
	}
}
