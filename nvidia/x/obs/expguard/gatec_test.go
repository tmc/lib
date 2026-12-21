package expguard

import (
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

func makeValidGateCInput() GateCInput {
	const pinned = "812770d84e9a1f2c3b4d5e6f7a8b9c0d1e2f3a4b"
	arms := [4]string{"A", "B", "B", "A"}
	trials := make([]GateCTrial, 0, 8)
	for q := 1; q <= 2; q++ {
		for pos := 1; pos <= 4; pos++ {
			arm := arms[pos-1]
			dur := 100.0
			if arm == "B" {
				dur = 90.0
			}
			trials = append(trials, GateCTrial{
				Quartet:                  q,
				PositionInQuartet:        pos,
				GlobalTrial:              (q-1)*4 + pos,
				Arm:                      arm,
				DurationMS:               dur,
				WorkWindowSMClockMHz:     []float64{2411, 2430, 2450},
				ClockSampleScope:         ClockScopeWorkWindow,
				SWPowerCap:               "Not Active",
				SwPowerCapStatus:         diff.StatusMeasured,
				InWindowIsolationChecked: true,
				IsolationStatus:          "clean",
				DroppedRecords:           0,
				NativeDropped:            0,
				GapCount:                 0,
				CompletionMarkers:        1,
				ParticipatingContexts:    1,
				SyncedContexts:           1,
			})
		}
	}
	return GateCInput{
		GateAPassed:       true,
		UpstreamSHA:       pinned,
		PinnedUpstreamSHA: pinned,
		MaxClockDriftFrac: 0.03,
		Trials:            trials,
	}
}

func TestEvaluateGateCSoundness(t *testing.T) {
	t.Run("valid_passes", func(t *testing.T) {
		rep := EvaluateGateC(makeValidGateCInput())
		if !rep.Passed || !rep.SpeedClaimAllowed || rep.Verdict != "PASS" || rep.ExitCode != ExitOK {
			t.Fatalf("clean Gate C failed: verdict=%s passed=%v claim=%v holds=%v details=%v",
				rep.Verdict, rep.Passed, rep.SpeedClaimAllowed, rep.HoldReasons, rep.HoldDetails)
		}
	})

	t.Run("benign_idle_gaps_allowed_as_diagnostic", func(t *testing.T) {
		in := makeValidGateCInput()
		for i := range in.Trials {
			in.Trials[i].GapCount = 590054
		}
		rep := EvaluateGateC(in)
		if !rep.Passed || !rep.SpeedClaimAllowed || rep.Verdict != "PASS" {
			t.Fatalf("benign idle gaps should not fail closed: holds=%v details=%v", rep.HoldReasons, rep.HoldDetails)
		}
		wantGaps := int64(8 * 590054)
		if rep.DiagnosticIdleGaps != wantGaps {
			t.Fatalf("diagnostic_idle_gaps=%d, want %d", rep.DiagnosticIdleGaps, wantGaps)
		}
	})

	cases := []struct {
		name     string
		mutate   func(*GateCInput)
		wantHold HoldReason
	}{
		{
			name:     "gate_a_failed",
			mutate:   func(in *GateCInput) { in.GateAPassed = false },
			wantHold: HoldPrerequisite,
		},
		{
			name:     "upstream_sha_mismatch",
			mutate:   func(in *GateCInput) { in.UpstreamSHA = "f9d70f7b00000000000000000000000000000000" },
			wantHold: HoldRevisionPin,
		},
		{
			name:     "empty_pinned_sha",
			mutate:   func(in *GateCInput) { in.PinnedUpstreamSHA = ""; in.UpstreamSHA = "" },
			wantHold: HoldRevisionPin,
		},
		{
			name:     "missing_window_clock_samples",
			mutate:   func(in *GateCInput) { in.Trials[0].WorkWindowSMClockMHz = nil },
			wantHold: HoldClockDrift,
		},
		{
			name:     "boundary_only_clock_scope",
			mutate:   func(in *GateCInput) { in.Trials[0].ClockSampleScope = ClockScopeBoundary },
			wantHold: HoldClockDrift,
		},
		{
			name:     "idle_only_clock_scope",
			mutate:   func(in *GateCInput) { in.Trials[0].ClockSampleScope = ClockScopeIdle },
			wantHold: HoldClockDrift,
		},
		{
			name: "boundary_only_clock_samples_slice",
			mutate: func(in *GateCInput) {
				in.Trials[0].WorkWindowSMClockMHz = nil
				in.Trials[0].ClockSamples = []ClockSample{
					{SMClockMHz: 208, Scope: ClockScopeBoundary},
					{SMClockMHz: 234, Scope: ClockScopeIdle},
				}
			},
			wantHold: HoldClockDrift,
		},
		{
			name:     "in_window_clock_drift_over_3pct",
			mutate:   func(in *GateCInput) { in.Trials[1].WorkWindowSMClockMHz = []float64{2400, 2480} }, // 3.33%
			wantHold: HoldClockDrift,
		},
		{
			name:     "cross_trial_clock_drift_over_3pct",
			mutate:   func(in *GateCInput) { in.Trials[1].WorkWindowSMClockMHz = []float64{2200, 2210} },
			wantHold: HoldClockDrift,
		},
		{
			name:     "nan_work_window_clock",
			mutate:   func(in *GateCInput) { in.Trials[2].WorkWindowSMClockMHz = []float64{2411, math.NaN()} },
			wantHold: HoldClockDrift,
		},
		{
			name:     "inf_work_window_clock",
			mutate:   func(in *GateCInput) { in.Trials[2].WorkWindowSMClockMHz = []float64{2411, math.Inf(1)} },
			wantHold: HoldClockDrift,
		},
		{
			name:     "in_window_isolation_unchecked",
			mutate:   func(in *GateCInput) { in.Trials[0].InWindowIsolationChecked = false },
			wantHold: HoldForeignApp,
		},
		{
			name:     "in_window_isolation_status_unchecked",
			mutate:   func(in *GateCInput) { in.Trials[0].IsolationStatus = "unchecked" },
			wantHold: HoldForeignApp,
		},
		{
			name:     "in_window_foreign_pid_only",
			mutate:   func(in *GateCInput) { in.Trials[3].InWindowForeignPIDs = []int{42424} },
			wantHold: HoldForeignApp,
		},
		{
			name:     "cupti_dropped_records",
			mutate:   func(in *GateCInput) { in.Trials[0].DroppedRecords = 1 },
			wantHold: HoldTelemetryGap,
		},
		{
			name:     "cupti_native_dropped",
			mutate:   func(in *GateCInput) { in.Trials[0].NativeDropped = 3 },
			wantHold: HoldTelemetryGap,
		},
		{
			name:     "negative_gap_count",
			mutate:   func(in *GateCInput) { in.Trials[0].GapCount = -1 },
			wantHold: HoldTelemetryGap,
		},
		{
			name:     "zero_completion_markers",
			mutate:   func(in *GateCInput) { in.Trials[1].CompletionMarkers = 0 },
			wantHold: HoldSyncWitness,
		},
		{
			name: "partial_context_sync",
			mutate: func(in *GateCInput) {
				in.Trials[1].ParticipatingContexts = 2
				in.Trials[1].SyncedContexts = 1
			},
			wantHold: HoldSyncWitness,
		},
		{
			name:     "sentinel_power_cap",
			mutate:   func(in *GateCInput) { in.Trials[0].SWPowerCap = "[N/A]" },
			wantHold: HoldPowerCap,
		},
		{
			name:     "invalid_arm_name",
			mutate:   func(in *GateCInput) { in.Trials[0].Arm = "C" },
			wantHold: HoldIncomplete,
		},
		{
			name:     "zero_duration",
			mutate:   func(in *GateCInput) { in.Trials[0].DurationMS = 0 },
			wantHold: HoldIncomplete,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := makeValidGateCInput()
			tc.mutate(&in)
			rep := EvaluateGateC(in)
			if rep.Passed || rep.SpeedClaimAllowed || rep.Verdict != "HOLD" || rep.ExitCode != ExitBlocked {
				t.Fatalf("expected fail-closed HOLD, got verdict=%s passed=%v claim=%v exit=%d",
					rep.Verdict, rep.Passed, rep.SpeedClaimAllowed, rep.ExitCode)
			}
			if !slices.Contains(rep.HoldReasons, tc.wantHold) {
				t.Fatalf("hold_reasons=%v, want %s (details=%v)", rep.HoldReasons, tc.wantHold, rep.HoldDetails)
			}
		})
	}
}

func TestSealGateCReportFailsClosedOnNaN(t *testing.T) {
	rep := EvaluateGateC(makeValidGateCInput())
	rep.MaxSMClockDrift = math.NaN()
	if _, err := SealGateCReport(rep); err == nil {
		t.Fatal("expected marshal error on NaN")
	}
	if rep.Passed || rep.SpeedClaimAllowed || rep.Verdict != "HOLD" || rep.ExitCode != ExitBlocked {
		t.Fatalf("seal failure must reset verdict to HOLD, got %+v", rep)
	}
}

func TestEvaluateABBAGateCIntegration(t *testing.T) {
	in := makeValidABBAInput()
	const pinned = "812770d84e9a1f2c3b4d5e6f7a8b9c0d1e2f3a4b"
	in.Config.RequireGateC = true
	in.Config.PinnedUpstreamSHA = pinned
	in.GateAPassed = true
	in.UpstreamSHA = pinned
	fillRun := func(r *RunSummary) {
		r.WorkWindowSMClockMHz = []float64{2100, 2110}
		r.InWindowIsolationChecked = true
		r.CompletionMarkers = 1
		r.GapCount = 12345 // benign idle gaps
	}
	for i := range in.Warmups {
		fillRun(&in.Warmups[i])
	}
	for qi := range in.Quartets {
		for s := range 4 {
			fillRun(&in.Quartets[qi].Runs[s])
		}
	}

	rep := EvaluateABBA(in)
	if rep.ExitCode != ExitOK || !rep.SpeedClaimAllowed {
		t.Fatalf("valid Gate-C ABBA failed: holds=%v details=%v", rep.HoldReasons, rep.HoldDetails)
	}
	if rep.DiagnosticIdleGaps == 0 {
		t.Fatal("expected DiagnosticIdleGaps > 0")
	}

	// Inject in-window foreign PID -> must withhold SpeedClaimAllowed.
	bad := cloneABBAInput(in)
	bad.Quartets[0].Runs[1].InWindowForeignPIDs = []int{99999}
	brep := EvaluateABBA(bad)
	if brep.SpeedClaimAllowed || brep.ExitCode != ExitBlocked || !slices.Contains(brep.HoldReasons, HoldForeignApp) {
		t.Fatalf("expected HoldForeignApp on in-window foreign PID, got %+v", brep)
	}

	// Inject CUPTI native_dropped -> must withhold SpeedClaimAllowed.
	badDrop := cloneABBAInput(in)
	badDrop.Quartets[0].Runs[0].NativeDropped = 2
	drep := EvaluateABBA(badDrop)
	if drep.SpeedClaimAllowed || drep.ExitCode != ExitBlocked || !slices.Contains(drep.HoldReasons, HoldTelemetryGap) {
		t.Fatalf("expected HoldTelemetryGap on native_dropped, got %+v", drep)
	}
}
