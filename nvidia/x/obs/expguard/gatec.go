package expguard

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

// ClockSampleScope identifies when an SM clock sample was captured.
type ClockSampleScope string

const (
	ClockScopeWorkWindow ClockSampleScope = "work_window"
	ClockScopeBoundary   ClockSampleScope = "boundary"
	ClockScopeIdle       ClockSampleScope = "idle"
)

// ClockSample records one SM clock reading together with its sampling scope.
type ClockSample struct {
	SMClockMHz float64          `json:"sm_clock_mhz"`
	Scope      ClockSampleScope `json:"scope"`
}

// GateCTrial holds the metrology, isolation, CUPTI accounting, and terminal
// sync witness evidence for one trial in a Gate C ABBA qualification series.
type GateCTrial struct {
	Quartet                  int                `json:"quartet"`
	PositionInQuartet        int                `json:"position_in_quartet"`
	GlobalTrial              int                `json:"global_trial"`
	Arm                      string             `json:"arm"`
	DurationMS               float64            `json:"duration_ms"`
	SMClockMHz               float64            `json:"sm_clock_mhz,omitempty"`
	WorkWindowSMClockMHz     []float64          `json:"work_window_sm_clock_mhz,omitempty"`
	ClockSampleScope         ClockSampleScope   `json:"clock_sample_scope,omitempty"`
	ClockSamples             []ClockSample      `json:"clock_samples,omitempty"`
	SWPowerCap               string             `json:"sw_power_cap,omitempty"`
	SwPowerCapStatus         diff.Status        `json:"sw_power_cap_status,omitempty"`
	InWindowIsolationChecked bool               `json:"in_window_isolation_checked"`
	IsolationStatus          string             `json:"isolation_status,omitempty"`
	PreForeignPIDs           []int              `json:"pre_foreign_pids,omitempty"`
	InWindowForeignPIDs      []int              `json:"in_window_foreign_pids,omitempty"`
	PostForeignPIDs          []int              `json:"post_foreign_pids,omitempty"`
	ForeignApps              []GPUProcessSample `json:"foreign_apps,omitempty"`
	ForeignAppCount          int                `json:"foreign_app_count,omitempty"`
	ForeignGPUAborted        bool               `json:"foreign_gpu_aborted,omitempty"`
	DroppedRecords           int64              `json:"dropped_records"`
	NativeDropped            int64              `json:"native_dropped"`
	GapCount                 int64              `json:"gap_count"`
	CompletionMarkers        int                `json:"completion_markers"`
	ParticipatingContexts    int                `json:"participating_contexts,omitempty"`
	SyncedContexts           int                `json:"synced_contexts,omitempty"`
}

// GateCInput is the fail-closed input to [EvaluateGateC].
type GateCInput struct {
	GateAPassed       bool         `json:"gate_a_passed"`
	UpstreamSHA       string       `json:"upstream_sha"`
	PinnedUpstreamSHA string       `json:"pinned_upstream_sha"`
	MaxClockDriftFrac float64      `json:"max_clock_drift_frac,omitempty"`
	Trials            []GateCTrial `json:"trials"`
}

// GateCReport is the fail-closed qualification verdict of [EvaluateGateC].
type GateCReport struct {
	Verdict            string       `json:"verdict"`
	Passed             bool         `json:"passed"`
	SpeedClaimAllowed  bool         `json:"speed_claim_allowed"`
	ExitCode           int          `json:"exit_code"`
	GateAPassed        bool         `json:"gate_a_passed"`
	UpstreamSHA        string       `json:"upstream_sha"`
	PinnedUpstreamSHA  string       `json:"pinned_upstream_sha"`
	TrialCount         int          `json:"trial_count"`
	MaxSMClockDrift    float64      `json:"max_sm_clock_drift_frac"`
	DiagnosticIdleGaps int64        `json:"diagnostic_idle_gaps"`
	HoldReasons        []HoldReason `json:"hold_reasons,omitempty"`
	HoldDetails        []string     `json:"hold_details,omitempty"`
}

// EvaluateGateC validates an ABBA qualification series against all five
// fail-closed Gate C soundness invariants:
//   - Gate A prerequisite and exact upstream revision pin match,
//   - active-work-window SM clock sampling and <= max drift (default 3%),
//   - continuous in-window GPU co-tenant isolation,
//   - CUPTI lost-activity (DroppedRecords/NativeDropped) gated separately from
//     benign idle intervals (GapCount recorded as diagnostic telemetry), and
//   - graph-aware terminal sync witness (CompletionMarkers > 0 and full
//     participating-context coverage).
//
// SpeedClaimAllowed is set to true only after every check succeeds.
func EvaluateGateC(in GateCInput) *GateCReport {
	rep := &GateCReport{
		Verdict:           "HOLD",
		ExitCode:          ExitBlocked,
		GateAPassed:       in.GateAPassed,
		UpstreamSHA:       in.UpstreamSHA,
		PinnedUpstreamSHA: in.PinnedUpstreamSHA,
		TrialCount:        len(in.Trials),
	}
	fail := func(r HoldReason, detail string) {
		addHold(&rep.HoldReasons, r)
		rep.HoldDetails = append(rep.HoldDetails, fmt.Sprintf("%s: %s", r, detail))
	}

	validateRevisionAndPrerequisites(in.GateAPassed, in.UpstreamSHA, in.PinnedUpstreamSHA, fail)

	maxDrift := DefaultMaxClockDriftFrac
	if in.MaxClockDriftFrac != 0 {
		if !isPositiveFinite(in.MaxClockDriftFrac) {
			fail(HoldClockDrift, fmt.Sprintf("invalid max_clock_drift_frac=%v", in.MaxClockDriftFrac))
		} else {
			maxDrift = in.MaxClockDriftFrac
		}
	}

	if len(in.Trials) == 0 || len(in.Trials)%4 != 0 {
		fail(HoldIncomplete, fmt.Sprintf("invalid ABBA trial count=%d (must be positive multiple of 4)", len(in.Trials)))
	}

	wantOrder := [4]string{"A", "B", "B", "A"}
	trialMedians := make([]float64, len(in.Trials))
	trialMedianOK := make([]bool, len(in.Trials))

	for i, tr := range in.Trials {
		label := fmt.Sprintf("trial[%d]", i)
		wantQuartet := i/4 + 1
		wantPos := i%4 + 1
		wantGlobal := i + 1
		if tr.Quartet != wantQuartet || tr.PositionInQuartet != wantPos || tr.GlobalTrial != wantGlobal {
			fail(HoldIncomplete, fmt.Sprintf("%s bad ABBA indices (got q=%d pos=%d global=%d, want q=%d pos=%d global=%d)",
				label, tr.Quartet, tr.PositionInQuartet, tr.GlobalTrial, wantQuartet, wantPos, wantGlobal))
		}
		if tr.Arm != "A" && tr.Arm != "B" {
			fail(HoldIncomplete, fmt.Sprintf("%s invalid arm %q (want \"A\" or \"B\")", label, tr.Arm))
		} else if tr.Arm != wantOrder[i%4] {
			fail(HoldIncomplete, fmt.Sprintf("%s arm %q violates ABBA order (want %q)", label, tr.Arm, wantOrder[i%4]))
		}
		if !isPositiveFinite(tr.DurationMS) {
			fail(HoldIncomplete, fmt.Sprintf("%s non-positive or non-finite duration_ms=%v", label, tr.DurationMS))
		}

		// Power cap sentinel validation.
		if tr.SwPowerCapStatus == diff.StatusUnmeasured {
			fail(HoldPowerCap, fmt.Sprintf("%s sw_power_cap unmeasured", label))
		}
		if tr.SWPowerCap != "" && isInvalidPowerCapString(tr.SWPowerCap) {
			fail(HoldPowerCap, fmt.Sprintf("%s sentinel sw_power_cap=%q", label, tr.SWPowerCap))
		}

		// Active-work-window SM clock validation.
		if tr.SMClockMHz != 0 && !isPositiveFinite(tr.SMClockMHz) {
			fail(HoldClockDrift, fmt.Sprintf("%s invalid sm_clock_mhz=%v", label, tr.SMClockMHz))
		}
		med, drift, ok := validateWorkWindowClocks(label, tr.ClockSampleScope, tr.WorkWindowSMClockMHz, tr.ClockSamples, maxDrift, fail)
		if ok {
			trialMedians[i], trialMedianOK[i] = med, true
			if drift > rep.MaxSMClockDrift {
				rep.MaxSMClockDrift = drift
			}
		}

		// Continuous in-window GPU co-tenant isolation.
		if !tr.InWindowIsolationChecked || strings.EqualFold(strings.TrimSpace(tr.IsolationStatus), "unchecked") {
			fail(HoldForeignApp, fmt.Sprintf("%s continuous in-window GPU isolation unchecked (checked=%v status=%q)",
				label, tr.InWindowIsolationChecked, tr.IsolationStatus))
		}
		if tr.ForeignGPUAborted || tr.ForeignAppCount != 0 ||
			len(tr.PreForeignPIDs) > 0 || len(tr.InWindowForeignPIDs) > 0 ||
			len(tr.PostForeignPIDs) > 0 || len(tr.ForeignApps) > 0 {
			fail(HoldForeignApp, fmt.Sprintf("%s foreign compute apps detected (aborted=%v count=%d pre=%v in_window=%v post=%v samples=%d)",
				label, tr.ForeignGPUAborted, tr.ForeignAppCount, tr.PreForeignPIDs, tr.InWindowForeignPIDs, tr.PostForeignPIDs, len(tr.ForeignApps)))
		}

		// CUPTI lost-activity vs benign idle-interval separation.
		if tr.DroppedRecords != 0 || tr.NativeDropped != 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s CUPTI lost activity (dropped_records=%d native_dropped=%d)",
				label, tr.DroppedRecords, tr.NativeDropped))
		}
		if tr.GapCount < 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s negative idle gap_count=%d", label, tr.GapCount))
		} else {
			rep.DiagnosticIdleGaps += tr.GapCount
		}

		// Graph-aware terminal sync witness.
		if tr.CompletionMarkers <= 0 {
			fail(HoldSyncWitness, fmt.Sprintf("%s missing terminal sync witness (completion_markers=%d)", label, tr.CompletionMarkers))
		}
		if tr.ParticipatingContexts < 0 || tr.SyncedContexts < 0 ||
			(tr.ParticipatingContexts > 0 && tr.SyncedContexts < tr.ParticipatingContexts) {
			fail(HoldSyncWitness, fmt.Sprintf("%s incomplete context sync (%d/%d)", label, tr.SyncedContexts, tr.ParticipatingContexts))
		}
	}

	// Cross-trial and adjacent-pair active-window SM clock drift.
	var minMed, maxMed float64
	haveMed := false
	for i := range in.Trials {
		if !trialMedianOK[i] {
			continue
		}
		m := trialMedians[i]
		if !haveMed || m < minMed {
			minMed = m
		}
		if !haveMed || m > maxMed {
			maxMed = m
		}
		haveMed = true
	}
	if haveMed && minMed > 0 {
		seriesDrift := (maxMed - minMed) / minMed
		if seriesDrift > rep.MaxSMClockDrift {
			rep.MaxSMClockDrift = seriesDrift
		}
		if seriesDrift > maxDrift {
			fail(HoldClockDrift, fmt.Sprintf("series active-window sm_clock drift=%.4f > %.4f (min=%.1f max=%.1f MHz)",
				seriesDrift, maxDrift, minMed, maxMed))
		}
	}
	for q := 0; q+3 < len(in.Trials); q += 4 {
		pairs := [2][2]int{{q, q + 1}, {q + 3, q + 2}}
		for _, p := range pairs {
			bi, ci := p[0], p[1]
			if !trialMedianOK[bi] || !trialMedianOK[ci] {
				continue
			}
			pairDrift := math.Abs(trialMedians[ci]/trialMedians[bi] - 1.0)
			if pairDrift > rep.MaxSMClockDrift {
				rep.MaxSMClockDrift = pairDrift
			}
			if pairDrift > maxDrift {
				fail(HoldClockDrift, fmt.Sprintf("pair(%d,%d) active-window sm_clock drift=%.4f > %.4f (base=%.1f cand=%.1f MHz)",
					bi+1, ci+1, pairDrift, maxDrift, trialMedians[bi], trialMedians[ci]))
			}
		}
	}

	if len(rep.HoldReasons) == 0 {
		rep.Verdict = "PASS"
		rep.Passed = true
		rep.SpeedClaimAllowed = true
		rep.ExitCode = ExitOK
	}
	return rep
}

// SealGateCReport marshals rep to JSON, resetting Passed and SpeedClaimAllowed
// to false and Verdict to "HOLD" if serialization fails (for example on a
// non-finite floating-point value).
func SealGateCReport(rep *GateCReport) ([]byte, error) {
	b, err := json.Marshal(rep)
	if err != nil {
		rep.Passed = false
		rep.SpeedClaimAllowed = false
		rep.Verdict = "HOLD"
		rep.ExitCode = ExitBlocked
		addHold(&rep.HoldReasons, HoldIncomplete)
		rep.HoldDetails = append(rep.HoldDetails, fmt.Sprintf("%s: marshal gate-c report: %v", HoldIncomplete, err))
		return nil, fmt.Errorf("seal gate-c report: %w", err)
	}
	return b, nil
}

func validateRevisionAndPrerequisites(gateAPassed bool, upstreamSHA, pinnedUpstreamSHA string, fail func(HoldReason, string)) {
	if !gateAPassed {
		fail(HoldPrerequisite, "gate_a_passed is false")
	}
	if pinnedUpstreamSHA == "" || strings.TrimSpace(pinnedUpstreamSHA) != pinnedUpstreamSHA {
		fail(HoldRevisionPin, fmt.Sprintf("invalid pinned_upstream_sha %q", pinnedUpstreamSHA))
		return
	}
	if upstreamSHA == "" || upstreamSHA != pinnedUpstreamSHA {
		fail(HoldRevisionPin, fmt.Sprintf("upstream_sha %q != pinned_upstream_sha %q", upstreamSHA, pinnedUpstreamSHA))
	}
}

func validateWorkWindowClocks(label string, scope ClockSampleScope, windowClocks []float64, samples []ClockSample, maxDrift float64, fail func(HoldReason, string)) (median, drift float64, ok bool) {
	if scope != "" && scope != ClockScopeWorkWindow {
		fail(HoldClockDrift, fmt.Sprintf("%s non-work-window clock_sample_scope=%q", label, scope))
		return 0, 0, false
	}

	var inWindow []float64
	for idx, v := range windowClocks {
		if !isPositiveFinite(v) {
			fail(HoldClockDrift, fmt.Sprintf("%s invalid work_window_sm_clock_mhz[%d]=%v", label, idx, v))
			return 0, 0, false
		}
		inWindow = append(inWindow, v)
	}
	if len(samples) > 0 {
		workSamples := 0
		for idx, s := range samples {
			if !isPositiveFinite(s.SMClockMHz) {
				fail(HoldClockDrift, fmt.Sprintf("%s invalid clock_samples[%d].sm_clock_mhz=%v", label, idx, s.SMClockMHz))
				return 0, 0, false
			}
			if s.Scope == ClockScopeWorkWindow {
				workSamples++
				inWindow = append(inWindow, s.SMClockMHz)
			}
		}
		if workSamples == 0 {
			fail(HoldClockDrift, fmt.Sprintf("%s clock_samples contains only boundary/idle samples (0 work_window samples)", label))
			return 0, 0, false
		}
	}

	if len(inWindow) == 0 {
		fail(HoldClockDrift, fmt.Sprintf("%s missing active work-window SM clock samples", label))
		return 0, 0, false
	}

	sorted := slices.Clone(inWindow)
	slices.Sort(sorted)
	minV, maxV := sorted[0], sorted[len(sorted)-1]
	drift = (maxV - minV) / minV
	if drift > maxDrift {
		fail(HoldClockDrift, fmt.Sprintf("%s in-window sm_clock drift=%.4f > %.4f (min=%.1f max=%.1f MHz)",
			label, drift, maxDrift, minV, maxV))
		return 0, drift, false
	}
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		median = sorted[mid]
	} else {
		median = (sorted[mid-1] + sorted[mid]) / 2
	}
	return median, drift, true
}

func isInvalidPowerCapString(raw string) bool {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "", "[n/a]", "n/a", "unknown", "[not supported]":
		return true
	default:
		return false
	}
}
