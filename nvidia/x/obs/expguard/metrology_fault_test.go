package expguard

import (
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

const (
	metrologyPinnedSHA   = "812770d84e9a1f2c3b4d5e6f7a8b9c0d1e2f3a4b"
	metrologyMismatchSHA = "f9d70f7b11111111111111111111111111111111"
)

func metrologyBaselineGateCInput() GateCInput {
	arms := [4]string{"A", "B", "B", "A"}
	trials := make([]GateCTrial, 0, 8)
	for q := 1; q <= 2; q++ {
		for pos := 1; pos <= 4; pos++ {
			arm := arms[pos-1]
			dur := 100.0
			if arm == "B" {
				dur = 92.0
			}
			trials = append(trials, GateCTrial{
				Quartet:                  q,
				PositionInQuartet:        pos,
				GlobalTrial:              (q-1)*4 + pos,
				Arm:                      arm,
				DurationMS:               dur,
				WorkWindowSMClockMHz:     []float64{2411, 2430, 2445},
				ClockSampleScope:         ClockScopeWorkWindow,
				SWPowerCap:               "Not Active",
				SwPowerCapStatus:         diff.StatusMeasured,
				InWindowIsolationChecked: true,
				IsolationStatus:          "clean",
				DroppedRecords:           0,
				NativeDropped:            0,
				GapCount:                 10000,
				CompletionMarkers:        1,
				ParticipatingContexts:    1,
				SyncedContexts:           1,
			})
		}
	}
	return GateCInput{
		GateAPassed:       true,
		UpstreamSHA:       metrologyPinnedSHA,
		PinnedUpstreamSHA: metrologyPinnedSHA,
		MaxClockDriftFrac: 0.03,
		Trials:            trials,
	}
}

func metrologyBaselineABBAInput() ABBAInput {
	in := makeValidABBAInput()
	in.Config.RequireGateC = true
	in.Config.PinnedUpstreamSHA = metrologyPinnedSHA
	in.GateAPassed = true
	in.UpstreamSHA = metrologyPinnedSHA
	fill := func(r *RunSummary) {
		r.WorkWindowSMClockMHz = []float64{2100, 2115, 2120}
		r.ClockSampleScope = ClockScopeWorkWindow
		r.InWindowIsolationChecked = true
		r.DroppedRecords = 0
		r.NativeDropped = 0
		r.GapCount = 10000
		r.CompletionMarkers = 1
		r.ParticipatingContexts = 1
		r.SyncedContexts = 1
	}
	for i := range in.Warmups {
		fill(&in.Warmups[i])
	}
	for qi := range in.Quartets {
		for s := range 4 {
			fill(&in.Quartets[qi].Runs[s])
		}
	}
	return in
}

func TestMetrologyBaselinePasses(t *testing.T) {
	t.Run("gate_c_clean_baseline_with_10000_benign_gaps", func(t *testing.T) {
		rep := EvaluateGateC(metrologyBaselineGateCInput())
		if !rep.Passed || !rep.SpeedClaimAllowed || rep.Verdict != "PASS" || rep.ExitCode != ExitOK {
			t.Fatalf("clean baseline failed: verdict=%s passed=%v claim=%v exit=%d holds=%v details=%v",
				rep.Verdict, rep.Passed, rep.SpeedClaimAllowed, rep.ExitCode, rep.HoldReasons, rep.HoldDetails)
		}
		if len(rep.HoldReasons) != 0 {
			t.Fatalf("expected 0 hold reasons, got %v", rep.HoldReasons)
		}
		if rep.DiagnosticIdleGaps != 80000 {
			t.Fatalf("diagnostic_idle_gaps=%d, want 80000", rep.DiagnosticIdleGaps)
		}
		if rep.MaxSMClockDrift >= 0.03 {
			t.Fatalf("max_sm_clock_drift=%f, want < 0.03", rep.MaxSMClockDrift)
		}
	})

	t.Run("abba_gate_c_clean_baseline_with_10000_benign_gaps", func(t *testing.T) {
		rep := EvaluateABBA(metrologyBaselineABBAInput())
		if !rep.SpeedClaimAllowed || rep.Verdict != "PASS" || rep.ExitCode != ExitOK {
			t.Fatalf("clean ABBA Gate C baseline failed: verdict=%s claim=%v exit=%d holds=%v details=%v",
				rep.Verdict, rep.SpeedClaimAllowed, rep.ExitCode, rep.HoldReasons, rep.HoldDetails)
		}
		if rep.DiagnosticIdleGaps == 0 {
			t.Fatal("expected DiagnosticIdleGaps > 0 for benign idle gaps")
		}
	})
}

func TestMetrologyPlantedFaultsFailClosed(t *testing.T) {
	cases := []struct {
		name     string
		mutate   func(*GateCInput)
		wantHold HoldReason
	}{
		// Fault (a): 4% SM clock dip strictly inside active work window, NaN/Inf, missing window samples.
		{
			name: "fault_a_4pct_dip_strictly_in_window",
			mutate: func(in *GateCInput) {
				// Start and end of window are identical (2420 MHz); dip occurs strictly mid-window.
				in.Trials[1].WorkWindowSMClockMHz = []float64{2420, 2323, 2420}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_4pct_dip_in_clock_samples_work_window",
			mutate: func(in *GateCInput) {
				in.Trials[2].WorkWindowSMClockMHz = nil
				in.Trials[2].ClockSamples = []ClockSample{
					{SMClockMHz: 2420, Scope: ClockScopeBoundary},
					{SMClockMHz: 2420, Scope: ClockScopeWorkWindow},
					{SMClockMHz: 2323, Scope: ClockScopeWorkWindow},
					{SMClockMHz: 2420, Scope: ClockScopeWorkWindow},
					{SMClockMHz: 2420, Scope: ClockScopeBoundary},
				}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_nan_in_work_window_clock",
			mutate: func(in *GateCInput) {
				in.Trials[0].WorkWindowSMClockMHz = []float64{2420, math.NaN(), 2420}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_pos_inf_in_work_window_clock",
			mutate: func(in *GateCInput) {
				in.Trials[0].WorkWindowSMClockMHz = []float64{2420, math.Inf(1), 2420}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_neg_inf_in_work_window_clock",
			mutate: func(in *GateCInput) {
				in.Trials[0].WorkWindowSMClockMHz = []float64{2420, math.Inf(-1), 2420}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_missing_work_window_samples",
			mutate: func(in *GateCInput) {
				in.Trials[3].WorkWindowSMClockMHz = nil
				in.Trials[3].ClockSamples = nil
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "fault_a_boundary_and_idle_samples_only",
			mutate: func(in *GateCInput) {
				in.Trials[3].WorkWindowSMClockMHz = nil
				in.Trials[3].ClockSamples = []ClockSample{
					{SMClockMHz: 2420, Scope: ClockScopeBoundary},
					{SMClockMHz: 2420, Scope: ClockScopeIdle},
				}
			},
			wantHold: HoldClockDrift,
		},

		// Fault (b): 1 foreign compute PID appearing mid-window with empty pre/post boundaries.
		{
			name: "fault_b_mid_window_foreign_pid_empty_boundaries",
			mutate: func(in *GateCInput) {
				in.Trials[4].PreForeignPIDs = nil
				in.Trials[4].PostForeignPIDs = nil
				in.Trials[4].InWindowIsolationChecked = true
				in.Trials[4].IsolationStatus = "clean"
				in.Trials[4].InWindowForeignPIDs = []int{73310}
			},
			wantHold: HoldForeignApp,
		},
		{
			name: "fault_b_in_window_isolation_unchecked",
			mutate: func(in *GateCInput) {
				in.Trials[4].InWindowIsolationChecked = false
			},
			wantHold: HoldForeignApp,
		},

		// Fault (c): 1 dropped CUPTI record (DroppedRecords or NativeDropped) fails closed.
		{
			name: "fault_c_dropped_records_eq_1",
			mutate: func(in *GateCInput) {
				in.Trials[5].DroppedRecords = 1
				in.Trials[5].NativeDropped = 0
				in.Trials[5].GapCount = 0
			},
			wantHold: HoldTelemetryGap,
		},
		{
			name: "fault_c_native_dropped_eq_1",
			mutate: func(in *GateCInput) {
				in.Trials[5].DroppedRecords = 0
				in.Trials[5].NativeDropped = 1
				in.Trials[5].GapCount = 0
			},
			wantHold: HoldTelemetryGap,
		},

		// Fault (d): missing graph-aware terminal sync witness (CompletionMarkers == 0).
		{
			name: "fault_d_zero_completion_markers",
			mutate: func(in *GateCInput) {
				in.Trials[6].CompletionMarkers = 0
			},
			wantHold: HoldSyncWitness,
		},
		{
			name: "fault_d_incomplete_context_sync",
			mutate: func(in *GateCInput) {
				in.Trials[6].CompletionMarkers = 1
				in.Trials[6].ParticipatingContexts = 2
				in.Trials[6].SyncedContexts = 1
			},
			wantHold: HoldSyncWitness,
		},

		// Fault (e): UpstreamSHA != PinnedUpstreamSHA or GateAPassed == false.
		{
			name: "fault_e_upstream_sha_mismatch",
			mutate: func(in *GateCInput) {
				in.UpstreamSHA = metrologyMismatchSHA
			},
			wantHold: HoldRevisionPin,
		},
		{
			name: "fault_e_gate_a_false",
			mutate: func(in *GateCInput) {
				in.GateAPassed = false
			},
			wantHold: HoldPrerequisite,
		},

		// Fault (f): NaN/corrupted metric or missing/invalid trial index/arm in ABBA quartet.
		{
			name: "fault_f_nan_duration_ms",
			mutate: func(in *GateCInput) {
				in.Trials[1].DurationMS = math.NaN()
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_inf_duration_ms",
			mutate: func(in *GateCInput) {
				in.Trials[1].DurationMS = math.Inf(1)
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_invalid_quartet_index",
			mutate: func(in *GateCInput) {
				in.Trials[4].Quartet = 1
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_invalid_position_in_quartet",
			mutate: func(in *GateCInput) {
				in.Trials[2].PositionInQuartet = 2
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_invalid_global_trial_index",
			mutate: func(in *GateCInput) {
				in.Trials[3].GlobalTrial = 99
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_abba_order_swap",
			mutate: func(in *GateCInput) {
				in.Trials[2].Arm = "A"
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_invalid_arm_label",
			mutate: func(in *GateCInput) {
				in.Trials[1].Arm = "Z"
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "fault_f_truncated_quartet",
			mutate: func(in *GateCInput) {
				in.Trials = in.Trials[:7]
			},
			wantHold: HoldIncomplete,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := metrologyBaselineGateCInput()
			tc.mutate(&in)
			rep := EvaluateGateC(in)
			if rep.Passed || rep.SpeedClaimAllowed || rep.Verdict != "HOLD" || rep.ExitCode != ExitBlocked {
				t.Fatalf("planted fault %s bypassed Gate C: verdict=%s passed=%v claim=%v exit=%d holds=%v",
					tc.name, rep.Verdict, rep.Passed, rep.SpeedClaimAllowed, rep.ExitCode, rep.HoldReasons)
			}
			if !slices.Contains(rep.HoldReasons, tc.wantHold) {
				t.Fatalf("planted fault %s hold_reasons=%v, want %s (details=%v)",
					tc.name, rep.HoldReasons, tc.wantHold, rep.HoldDetails)
			}
		})
	}
}

func TestMetrologyABBAPlantedFaultsFailClosed(t *testing.T) {
	cases := []struct {
		name     string
		mutate   func(*ABBAInput)
		wantHold HoldReason
	}{
		{
			name: "abba_fault_a_4pct_dip_in_window",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[1].WorkWindowSMClockMHz = []float64{2120, 2035, 2120}
			},
			wantHold: HoldClockDrift,
		},
		{
			name: "abba_fault_b_mid_window_foreign_pid",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[2].InWindowForeignPIDs = []int{88442}
			},
			wantHold: HoldForeignApp,
		},
		{
			name: "abba_fault_c_dropped_records",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[0].DroppedRecords = 1
			},
			wantHold: HoldTelemetryGap,
		},
		{
			name: "abba_fault_c_native_dropped",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[0].NativeDropped = 1
			},
			wantHold: HoldTelemetryGap,
		},
		{
			name: "abba_fault_d_zero_completion_markers",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[3].CompletionMarkers = 0
			},
			wantHold: HoldSyncWitness,
		},
		{
			name: "abba_fault_e_upstream_sha_mismatch",
			mutate: func(in *ABBAInput) {
				in.UpstreamSHA = metrologyMismatchSHA
			},
			wantHold: HoldRevisionPin,
		},
		{
			name: "abba_fault_e_gate_a_false",
			mutate: func(in *ABBAInput) {
				in.GateAPassed = false
			},
			wantHold: HoldPrerequisite,
		},
		{
			name: "abba_fault_f_nan_metric",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[1].Metrics["steady_tps"] = math.NaN()
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "abba_fault_f_missing_metric",
			mutate: func(in *ABBAInput) {
				delete(in.Quartets[0].Runs[1].Metrics, "steady_tps")
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "abba_fault_f_invalid_arm_in_quartet",
			mutate: func(in *ABBAInput) {
				in.Quartets[0].Runs[2].Arm = "C"
			},
			wantHold: HoldIncomplete,
		},
		{
			name: "abba_fault_f_non_monotonic_quartet_index",
			mutate: func(in *ABBAInput) {
				in.Quartets[1].Index = in.Quartets[0].Index
			},
			wantHold: HoldIncomplete,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := metrologyBaselineABBAInput()
			tc.mutate(&in)
			rep := EvaluateABBA(in)
			if rep.SpeedClaimAllowed || rep.Verdict != "HOLD" || rep.ExitCode != ExitBlocked {
				t.Fatalf("planted ABBA fault %s bypassed Gate C: verdict=%s claim=%v exit=%d holds=%v",
					tc.name, rep.Verdict, rep.SpeedClaimAllowed, rep.ExitCode, rep.HoldReasons)
			}
			if !slices.Contains(rep.HoldReasons, tc.wantHold) {
				t.Fatalf("planted ABBA fault %s hold_reasons=%v, want %s (details=%v)",
					tc.name, rep.HoldReasons, tc.wantHold, rep.HoldDetails)
			}
		})
	}
}

func TestMetrologyKnownFailingGateCReplay(t *testing.T) {
	// Replay the known-failing gate-c.json conditions:
	//   gate_a_passed: false
	//   upstream_sha "f9d70f7b2b962523c4d93624d1ff1651153031df" != pinned "812770d85a35bcaa402cfd99bc2f35589131f011"
	//   1059.13% SM clock drift across trials (2411, 234, 208, 208 MHz -> (2411-208)/208 = 10.5913)
	//   completion_markers: 0
	in := metrologyBaselineGateCInput()
	in.GateAPassed = false
	in.PinnedUpstreamSHA = "812770d85a35bcaa402cfd99bc2f35589131f011"
	in.UpstreamSHA = "f9d70f7b2b962523c4d93624d1ff1651153031df"
	clocks := []float64{2411, 234, 208, 208, 208, 208, 208, 208}
	gaps := []int64{190934, 239322, 238566, 191214, 191032, 237628, 237334, 190813}
	for i := range in.Trials {
		in.Trials[i].WorkWindowSMClockMHz = []float64{clocks[i], clocks[i]}
		in.Trials[i].GapCount = gaps[i]
		in.Trials[i].CompletionMarkers = 0
	}

	rep := EvaluateGateC(in)
	if rep.Passed || rep.SpeedClaimAllowed || rep.Verdict != "HOLD" || rep.ExitCode != ExitBlocked {
		t.Fatalf("known-failing gate-c.json replay did not fail closed: verdict=%s passed=%v claim=%v exit=%d",
			rep.Verdict, rep.Passed, rep.SpeedClaimAllowed, rep.ExitCode)
	}
	if rep.MaxSMClockDrift < 10.59 {
		t.Fatalf("expected ~1059.13%% SM clock drift (>= 10.59), got %.4f", rep.MaxSMClockDrift)
	}
	for _, want := range []HoldReason{
		HoldPrerequisite,
		HoldRevisionPin,
		HoldClockDrift,
		HoldSyncWitness,
	} {
		if !slices.Contains(rep.HoldReasons, want) {
			t.Fatalf("replay hold_reasons=%v missing %s (details=%v)", rep.HoldReasons, want, rep.HoldDetails)
		}
	}
}
