package advise

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
)

func TestSimulateWhatIfIdentity(t *testing.T) {
	ranks := buildWhatIfTestRanks(4, 3, 2_000_000, func(b *obsjournaltest.Builder, rank, step int, peerArrival uint64) uint64 {
		if rank != 2 {
			return 0
		}
		lag := uint64(400_000)
		addNVTXRange(b, "python:gc.collect.gen2", uint32(100+step), peerArrival+5_000, peerArrival+395_000)
		return lag
	})

	rep, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{})
	if err != nil {
		t.Fatalf("SimulateWhatIf identity: %v", err)
	}
	if rep.PredictedSpanNanos.Min != rep.BaselineSpanNanos || rep.PredictedSpanNanos.Max != rep.BaselineSpanNanos {
		t.Fatalf("identity replay span = [%d, %d], want [%d, %d]",
			rep.PredictedSpanNanos.Min, rep.PredictedSpanNanos.Max, rep.BaselineSpanNanos, rep.BaselineSpanNanos)
	}
	if rep.Speedup.Min != 1.0 || rep.Speedup.Max != 1.0 {
		t.Fatalf("identity speedup = [%v, %v], want [1, 1]", rep.Speedup.Min, rep.Speedup.Max)
	}
	if rep.ThroughputGainPct.Min != 0 || rep.ThroughputGainPct.Max != 0 {
		t.Fatalf("identity gain = [%v, %v], want [0, 0]", rep.ThroughputGainPct.Min, rep.ThroughputGainPct.Max)
	}
	if rep.BoundsMethodology == "" {
		t.Error("expected non-empty BoundsMethodology")
	}
}

func TestSimulateWhatIfScenarios(t *testing.T) {
	t.Run("RemoveCause targets specific cause and respects CauseRank", func(t *testing.T) {
		ranks := buildWhatIfTestRanks(4, 4, 2_000_000, func(b *obsjournaltest.Builder, rank, step int, peerArrival uint64) uint64 {
			if rank != 1 {
				return 0
			}
			lag := uint64(500_000)
			addNVTXRange(b, "python:gc.collect.gen2", uint32(20+step), peerArrival+5_000, peerArrival+495_000)
			return lag
		})

		// Wrong cause: no compression.
		repOther, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "ipc-wait"})
		if err != nil {
			t.Fatalf("RemoveCause ipc-wait: %v", err)
		}
		if repOther.CriticalPathSavedNanos.Max != 0 {
			t.Errorf("wrong cause saved %d ns, want 0", repOther.CriticalPathSavedNanos.Max)
		}

		// Right cause on non-straggler rank: no compression.
		repWrongRank, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "python-gc", CauseRank: "r0"})
		if err != nil {
			t.Fatalf("RemoveCause wrong rank: %v", err)
		}
		if repWrongRank.CriticalPathSavedNanos.Max != 0 {
			t.Errorf("wrong rank saved %d ns, want 0", repWrongRank.CriticalPathSavedNanos.Max)
		}

		// Right cause on straggler rank: compresses all 4 steps' GC lag.
		repGC, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "python-gc", CauseRank: "r1"})
		if err != nil {
			t.Fatalf("RemoveCause python-gc: %v", err)
		}
		if repGC.PredictedSpanNanos.Min >= repGC.PredictedSpanNanos.Max {
			t.Errorf("expected honest interval Min < Max, got [%d, %d]", repGC.PredictedSpanNanos.Min, repGC.PredictedSpanNanos.Max)
		}
		if repGC.PredictedSpanNanos.Max >= repGC.BaselineSpanNanos {
			t.Errorf("expected conservative span < baseline, got %d >= %d", repGC.PredictedSpanNanos.Max, repGC.BaselineSpanNanos)
		}
		if repGC.Speedup.Min <= 1.0 || repGC.Speedup.Max <= repGC.Speedup.Min {
			t.Errorf("expected 1 < Speedup.Min < Speedup.Max, got [%.3f, %.3f]", repGC.Speedup.Min, repGC.Speedup.Max)
		}
		if repGC.Ranks[1].AttributedRemovedNanos < 1_900_000 {
			t.Errorf("r1 attributed removed = %d ns, want >= 1.9ms", repGC.Ranks[1].AttributedRemovedNanos)
		}
	})

	t.Run("RemoveLaunchGaps removes gaps above threshold", func(t *testing.T) {
		ranks := buildWhatIfTestRanks(2, 3, 1_500_000, nil)
		// Each step has a 20us gap before collective and ~600us gap between steps.
		rep, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveLaunchGapsNanos: 100_000})
		if err != nil {
			t.Fatalf("RemoveLaunchGaps: %v", err)
		}
		if rep.CriticalPathSavedNanos.Max <= 0 {
			t.Errorf("expected positive savings from RemoveLaunchGaps, got %+v", rep.CriticalPathSavedNanos)
		}
		if rep.Ranks[0].LaunchGapsRemovedNanos <= 0 {
			t.Errorf("expected LaunchGapsRemovedNanos > 0, got %d", rep.Ranks[0].LaunchGapsRemovedNanos)
		}
	})

	t.Run("SpeedupKernel speeds up matching kernels", func(t *testing.T) {
		ranks := buildWhatIfTestRanks(2, 4, 1_000_000, nil)
		rep, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{
			SpeedupKernels: []KernelSpeedup{{Pattern: "gemm_bf16", Percent: 50}},
		})
		if err != nil {
			t.Fatalf("SpeedupKernel: %v", err)
		}
		// 4 steps * 200us gemm * 50% = 400us optimistic savings.
		if rep.CriticalPathSavedNanos.Max != 400_000 {
			t.Errorf("opt saved = %d ns, want 400000 ns", rep.CriticalPathSavedNanos.Max)
		}
		// Kernel-only conservative factor is 0.75 -> 300us.
		if rep.CriticalPathSavedNanos.Min != 300_000 {
			t.Errorf("cons saved = %d ns, want 300000 ns", rep.CriticalPathSavedNanos.Min)
		}
	})

	t.Run("ZeroStragglerSkew eliminates collective arrival skew", func(t *testing.T) {
		ranks := buildWhatIfTestRanks(4, 3, 2_000_000, func(b *obsjournaltest.Builder, rank, step int, peerArrival uint64) uint64 {
			if rank == 3 {
				return 500_000
			}
			return 0
		})
		rep, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{ZeroStragglerSkew: true})
		if err != nil {
			t.Fatalf("ZeroStragglerSkew: %v", err)
		}
		if rep.BaselineMeanSkewNanos != 500_000 {
			t.Errorf("baseline mean skew = %d ns, want 500000", rep.BaselineMeanSkewNanos)
		}
		if rep.PredictedMeanSkewNanos.Min != 0 {
			t.Errorf("optimistic predicted skew = %d ns, want 0", rep.PredictedMeanSkewNanos.Min)
		}
		if rep.Speedup.Min <= 1.0 || rep.Speedup.Max <= rep.Speedup.Min {
			t.Errorf("expected 1 < Speedup.Min < Speedup.Max, got [%.3f, %.3f]", rep.Speedup.Min, rep.Speedup.Max)
		}
	})

	t.Run("validation errors", func(t *testing.T) {
		ranks := buildWhatIfTestRanks(2, 1, 1_000_000, nil)
		if _, err := SimulateWhatIf(ranks[:1], AlignClock, WhatIfScenario{}); err == nil {
			t.Error("expected error for <2 ranks")
		}
		if _, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "bogus"}); err == nil {
			t.Error("expected error for unknown cause")
		}
		if _, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "python-gc", CauseRank: "missing"}); err == nil {
			t.Error("expected error for unknown cause rank")
		}
		if _, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{
			SpeedupKernels: []KernelSpeedup{{Pattern: "gemm", Percent: 100}},
		}); err == nil {
			t.Error("expected error for 100% kernel speedup")
		}
	})
}

// TestSimulateWhatIfSR3Calibration models the SR3 prefill-disabled profile:
//   - Baseline rank span: 3,084 ms
//   - Late-arrival lag: 2,744 ms across matched collectives, with 91.5%
//     attributed to eager-launch (prefill eager kernel launches + host gaps)
//     and 8.5% to python-scheduler.
//
// Verifies that `-remove-cause eager-launch` predicts honest [min, max] bounds
// bracketing the measured breakable-prefill speedup (+93% throughput gain /
// 3,084 ms -> 1,155 ms span) within 10-20%.
func TestSimulateWhatIfSR3Calibration(t *testing.T) {
	const (
		numRanks      = 4
		numSteps      = 10
		baseTime      = uint64(10_000_000)
		stepPeriod    = uint64(308_400_000) // 308.4 ms * 10 = 3,084 ms baseline span
		decodeCompute = uint64(20_000_000)  // 20.0 ms decode compute per step
		lagPerStep    = uint64(274_400_000) // 274.4 ms * 10 = 2,744 ms total late-arrival lag
		eagerSpan     = uint64(251_076_000) // 91.5% of 274.4 ms = 251.076 ms per step
		transferDur   = uint64(14_000_000)  // 14.0 ms active collective transfer per step
		eagerLaunches = 1300                // 1300 launches spaced ~193us apart (<200us cluster threshold)
		eagerKernelNs = uint64(38_500)      // 38.5 us GPU compute per eager launch (~50.05 ms/step)
		collName      = "all_reduce_1shot_push_kernel"
	)

	ranks := make([]Rank, numRanks)
	for r := 0; r < numRanks; r++ {
		b := obsjournaltest.New()
		var corr uint32 = 1
		for step := 0; step < numSteps; step++ {
			t0 := baseTime + uint64(step)*stepPeriod
			b.Named("kernel", "fa4_attention_decode", t0, t0+decodeCompute, corr)
			corr++

			peerArrival := t0 + decodeCompute
			collEnd := t0 + stepPeriod // peerArrival + 274.4ms + 14.0ms = t0 + 308.4ms

			if r == 3 {
				// Straggler TP3: 91.5% eager-launch burst (1300 eager launches
				// with 38.5us GPU work + ~154.6us host launch gap each) + 8.5%
				// python-scheduler NVTX stall.
				burstStart := peerArrival
				burstEnd := peerArrival + eagerSpan
				spacing := eagerSpan / eagerLaunches
				for k := uint64(0); k < eagerLaunches; k++ {
					ls := burstStart + k*spacing
					le := ls + 5_000
					if k == eagerLaunches-1 {
						le = burstEnd
					}
					c := uint32(100_000 + step*2000 + int(k))
					b.Call("runtime", testCBIDCudaLaunchKernel, 7, ls, le, c)
					ks := le + 1_000
					ke := ks + eagerKernelNs
					if ke > burstEnd {
						ke = burstEnd
					}
					if ke > ks {
						b.Named("kernel", "prefill_eager_op", ks, ke, c)
					}
				}
				// Remaining 8.5% (23.324 ms) attributed to python-scheduler.
				addNVTXRange(b, "sglang:scheduler.prepare_batch", uint32(500+step), burstEnd, peerArrival+lagPerStep)

				collStart := peerArrival + lagPerStep
				b.Named("kernel", collName, collStart, collEnd, corr)
				corr++
			} else {
				// Fast peers TP0..TP2 arrive at peerArrival and wait inside collective.
				b.Named("kernel", collName, peerArrival, collEnd, corr)
				corr++
			}
		}
		cap := testCapture(map[string][]byte{"capture.journal": b.Finalize()}, obsjournaltest.CompleteStatus())
		ranks[r] = Rank{Name: fmt.Sprintf("TP%d", r), Capture: cap}
	}

	rep, err := SimulateWhatIf(ranks, AlignClock, WhatIfScenario{RemoveCause: "eager-launch"})
	if err != nil {
		t.Fatalf("SR3 calibration SimulateWhatIf: %v", err)
	}

	// Verify baseline calibration inputs match SR3 prefill-disabled profile.
	baseSpanMs := float64(rep.BaselineSpanNanos) / 1e6
	if math.Abs(baseSpanMs-3084.0) > 1.0 {
		t.Fatalf("baseline span = %.2f ms, want 3084.0 ms", baseSpanMs)
	}
	var eagerCause *WhatIfCauseImpact
	var totalObsLag int64
	for i := range rep.Causes {
		totalObsLag += rep.Causes[i].ObservedLagNanos
		if rep.Causes[i].Cause == HostStragglerEagerLaunch {
			eagerCause = &rep.Causes[i]
		}
	}
	if eagerCause == nil {
		t.Fatalf("missing eager-launch cause in %+v", rep.Causes)
	}
	totalLagMs := float64(totalObsLag) / 1e6
	if math.Abs(totalLagMs-2744.0) > 5.0 {
		t.Fatalf("total attributed lag = %.2f ms, want ~2744.0 ms", totalLagMs)
	}
	if math.Abs(eagerCause.ShareOfTotalLagPct-91.5) > 0.5 {
		t.Fatalf("eager-launch share = %.2f%%, want 91.5%%", eagerCause.ShareOfTotalLagPct)
	}

	// Verify predicted [min, max] bounds bracket measured breakable-prefill:
	//   - measured span: 1,155 ms (within [min, max], and optimistic bound within 10-20%)
	//   - measured throughput gain: +93% (within [min, max], and conservative bound within ~20%)
	const (
		measuredSpanMs = 1155.0
		measuredGain   = 93.0
	)
	predMinMs := float64(rep.PredictedSpanNanos.Min) / 1e6
	predMaxMs := float64(rep.PredictedSpanNanos.Max) / 1e6
	if !(predMinMs <= measuredSpanMs && measuredSpanMs <= predMaxMs) {
		t.Errorf("predicted span [%.1f, %.1f] ms does not bracket measured %.1f ms", predMinMs, predMaxMs, measuredSpanMs)
	}
	optSpanErrPct := math.Abs(predMinMs-measuredSpanMs) / measuredSpanMs * 100
	if optSpanErrPct > 15.0 {
		t.Errorf("optimistic span %.1f ms differs from measured %.1f ms by %.1f%% (want <= 15%%)", predMinMs, measuredSpanMs, optSpanErrPct)
	}
	if !(rep.ThroughputGainPct.Min <= measuredGain && measuredGain <= rep.ThroughputGainPct.Max) {
		t.Errorf("predicted throughput gain [%+.1f%%, %+.1f%%] does not bracket measured %+.1f%%",
			rep.ThroughputGainPct.Min, rep.ThroughputGainPct.Max, measuredGain)
	}
	if !strings.Contains(rep.Table(), "eager-launch") {
		t.Errorf("Table() missing eager-launch:\n%s", rep.Table())
	}
}

func buildWhatIfTestRanks(
	numRanks, numSteps int,
	stepPeriod uint64,
	inject func(b *obsjournaltest.Builder, rank, step int, peerArrival uint64) uint64,
) []Rank {
	const (
		baseTime = uint64(1_000_000)
		collName = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"
	)
	ranks := make([]Rank, numRanks)
	for r := 0; r < numRanks; r++ {
		b := obsjournaltest.New()
		var corr uint32 = 1
		for step := 0; step < numSteps; step++ {
			t0 := baseTime + uint64(step)*stepPeriod
			b.Named("kernel", "gemm_bf16_tn", t0, t0+200_000, corr)
			corr++

			peerArrival := t0 + 220_000
			var lag uint64
			if inject != nil {
				lag = inject(b, r, step, peerArrival)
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

// Reference cupti so imports stay aligned with host_straggler_test.go.
var _ = cupti.DriverCBIDCuLaunchKernel
