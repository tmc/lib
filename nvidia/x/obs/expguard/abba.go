package expguard

import (
	"context"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/parity"
)

// MetricSpec defines one benchmark metric and its polarity.
type MetricSpec struct {
	Name           string `json:"name"`
	HigherIsBetter bool   `json:"higher_is_better"`
}

// ABBAQuartet holds the four chronologically ordered runs of one ABBA block:
// slot 0 = 1A (base), slot 1 = 2B (cand), slot 2 = 3B (cand), slot 3 = 4A (base).
type ABBAQuartet struct {
	Index int           `json:"index"`
	Runs  [4]RunSummary `json:"runs"`
}

// ABBAConfig configures the fail-closed ABBA qualification gates and metrics.
type ABBAConfig struct {
	BaseArm                string       `json:"base_arm,omitempty"`
	CandArm                string       `json:"cand_arm,omitempty"`
	ExpectedWarmups        int          `json:"expected_warmups,omitempty"`
	ExpectedQuartets       int          `json:"expected_quartets,omitempty"`
	FloorGiB               float64      `json:"floor_gib,omitempty"`
	DisableMemFloor        bool         `json:"disable_mem_floor,omitempty"`
	MaxClockDriftFrac      float64      `json:"max_clock_drift_frac,omitempty"`
	MaxCV                  float64      `json:"max_cv,omitempty"`
	StalenessWindowMS      int64        `json:"staleness_window_ms,omitempty"`
	ExpectedNVRTCSubstring string       `json:"expected_nvrtc_substring,omitempty"`
	RequireTokenTotal      int          `json:"require_token_total,omitempty"`
	RequireGateC           bool         `json:"require_gate_c,omitempty"`
	PinnedUpstreamSHA      string       `json:"pinned_upstream_sha,omitempty"`
	Metrics                []MetricSpec `json:"metrics,omitempty"`
}

// ABBAInput is the complete input to [EvaluateABBA].
type ABBAInput struct {
	Config        ABBAConfig    `json:"config"`
	Warmups       []RunSummary  `json:"warmups,omitempty"`
	Quartets      []ABBAQuartet `json:"quartets"`
	GitSHA        string        `json:"git_sha,omitempty"`
	GitDirty      bool          `json:"git_dirty,omitempty"`
	OverrideFlags []string      `json:"override_flags,omitempty"`
	GateAPassed   bool          `json:"gate_a_passed,omitempty"`
	UpstreamSHA   string        `json:"upstream_sha,omitempty"`
}

// ArmStats holds per-arm descriptive statistics across the 2K ABBA runs.
type ArmStats struct {
	N      int     `json:"n"`
	Median float64 `json:"median"`
	Q1     float64 `json:"q1"`
	Q3     float64 `json:"q3"`
	IQR    float64 `json:"iqr"`
	Mean   float64 `json:"mean"`
	Stdev  float64 `json:"stdev"`
	CV     float64 `json:"cv"`
	Min    float64 `json:"min"`
	Max    float64 `json:"max"`
}

// RatioStats summarizes paired Cand/Base ratios across the 2K adjacent pairs.
type RatioStats struct {
	Values []float64 `json:"values"`
	Median float64   `json:"median"`
	Q1     float64   `json:"q1"`
	Q3     float64   `json:"q3"`
	IQR    float64   `json:"iqr"`
	Min    float64   `json:"min"`
	Max    float64   `json:"max"`
}

// PairedRow records one adjacent (1A,2B) or (4A,3B) pair inside a quartet.
type PairedRow struct {
	Quartet          int                `json:"quartet"`
	PairIndex        int                `json:"pair_index"`
	Pairing          string             `json:"pairing"`
	BaseSlot         int                `json:"base_slot"`
	CandSlot         int                `json:"cand_slot"`
	BaseSMClockMHz   float64            `json:"base_sm_clock_mhz"`
	CandSMClockMHz   float64            `json:"cand_sm_clock_mhz"`
	SMClockDriftFrac float64            `json:"sm_clock_drift_frac"`
	BaseMetrics      map[string]float64 `json:"base_metrics"`
	CandMetrics      map[string]float64 `json:"cand_metrics"`
	Ratios           map[string]float64 `json:"ratios"`
}

// MetricSummary holds the paired ABBA statistical evaluation for one metric.
type MetricSummary struct {
	Name            string     `json:"name"`
	HigherIsBetter  bool       `json:"higher_is_better"`
	NPairs          int        `json:"n_pairs"`
	Base            ArmStats   `json:"base"`
	Cand            ArmStats   `json:"cand"`
	PairedRatios    RatioStats `json:"paired_ratios"`
	CandGtBase      int        `json:"cand_gt_base"`
	CandLtBase      int        `json:"cand_lt_base"`
	Ties            int        `json:"ties"`
	NonZero         int        `json:"nonzero"`
	CandFasterCount int        `json:"cand_faster_count"`
	BaseFasterCount int        `json:"base_faster_count"`
	Direction       string     `json:"direction"`
	FasterArm       string     `json:"faster_arm,omitempty"`
	SignTestP       float64    `json:"sign_test_p"`
}

// ABBAReport is the fail-closed output of [EvaluateABBA].
type ABBAReport struct {
	Verdict            string                   `json:"verdict"`
	ExitCode           int                      `json:"exit_code"`
	SpeedClaimAllowed  bool                     `json:"speed_claim_allowed"`
	BaseArm            string                   `json:"base_arm"`
	CandArm            string                   `json:"cand_arm"`
	GPUUUID            string                   `json:"gpu_uuid,omitempty"`
	NPairs             int                      `json:"n_pairs"`
	DiagnosticIdleGaps int64                    `json:"diagnostic_idle_gaps,omitempty"`
	HoldReasons        []HoldReason             `json:"hold_reasons,omitempty"`
	HoldDetails        []string                 `json:"hold_details,omitempty"`
	Pairs              []PairedRow              `json:"pairs,omitempty"`
	MetricOrder        []string                 `json:"metric_order,omitempty"`
	Metrics            map[string]MetricSummary `json:"metrics,omitempty"`
	ClaimSummary       string                   `json:"claim_summary"`
}

// EvaluateABBA validates every warmup and ABBA quartet against all fail-closed
// hardware, telemetry, memory, parity, and variance gates, and aggregates
// adjacent (1A,2B) and (4A,3B) paired statistics. Any HOLD trigger sets
// ExitCode to [ExitBlocked] (4) and withholds speedup claims.
func EvaluateABBA(in ABBAInput) *ABBAReport {
	baseArm, candArm := resolveABBAArms(in)
	rep := &ABBAReport{BaseArm: baseArm, CandArm: candArm, Metrics: make(map[string]MetricSummary)}
	fail := func(r HoldReason, detail string) {
		addHold(&rep.HoldReasons, r)
		rep.HoldDetails = append(rep.HoldDetails, fmt.Sprintf("%s: %s", r, detail))
	}

	if baseArm == "" || candArm == "" || baseArm == candArm {
		fail(HoldIncomplete, fmt.Sprintf("distinct base and candidate arm labels required (got base=%q cand=%q)", baseArm, candArm))
	}
	if in.GitDirty {
		fail(HoldParityFail, "git working tree is dirty")
	}
	if len(in.OverrideFlags) > 0 {
		fail(HoldParityFail, "override flags present: "+strings.Join(in.OverrideFlags, ","))
	}
	if len(in.Quartets) == 0 {
		fail(HoldIncomplete, "zero ABBA quartets supplied")
	}
	if in.Config.ExpectedQuartets > 0 && len(in.Quartets) != in.Config.ExpectedQuartets {
		fail(HoldIncomplete, fmt.Sprintf("got %d quartets, want %d", len(in.Quartets), in.Config.ExpectedQuartets))
	}
	if in.Config.ExpectedWarmups > 0 && len(in.Warmups) < in.Config.ExpectedWarmups {
		fail(HoldIncomplete, fmt.Sprintf("got %d warmups, want >= %d", len(in.Warmups), in.Config.ExpectedWarmups))
	}

	enforceGateC := in.Config.RequireGateC || in.Config.PinnedUpstreamSHA != ""
	if enforceGateC {
		validateRevisionAndPrerequisites(in.GateAPassed, in.UpstreamSHA, in.Config.PinnedUpstreamSHA, fail)
	}

	floorKiB := resolveFloorKiB(in.Config.FloorGiB, in.Config.DisableMemFloor, DefaultABBAFloorGiB)
	maxDrift := defaultFloat(in.Config.MaxClockDriftFrac, DefaultMaxClockDriftFrac)
	maxCV := defaultFloat(in.Config.MaxCV, DefaultMaxCV)
	stalenessMS := max(in.Config.StalenessWindowMS, DefaultStalenessWindow.Milliseconds())

	var seriesUUID string
	checkRun := func(label string, r *RunSummary, isQuartetCand bool) {
		for _, hr := range r.HoldReasons {
			fail(hr, fmt.Sprintf("%s recorded %s", label, hr))
		}
		if r.TimedOut || r.ChildExitCode != 0 || r.GuardExitCode != ExitOK || r.Status != "ok" {
			fail(HoldIncomplete, fmt.Sprintf("%s incomplete (status=%q guard_rc=%d child_rc=%d timed_out=%v)", label, r.Status, r.GuardExitCode, r.ChildExitCode, r.TimedOut))
		}
		if r.KilledByFloor {
			fail(HoldMemFloor, fmt.Sprintf("%s killed by memory floor", label))
		}
		if floorKiB > 0 {
			if minKiB, ok := effectiveRunMinMemKiB(r); !ok {
				fail(HoldMemFloor, fmt.Sprintf("%s MemAvailable unmeasured", label))
			} else if minKiB < floorKiB {
				fail(HoldMemFloor, fmt.Sprintf("%s min_mem_avail_kib=%d < floor_kib=%d", label, minKiB, floorKiB))
			}
		}
		if !r.Tick0Primed || r.TickCount <= 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s missing synchronous tick-0 prime (primed=%v ticks=%d)", label, r.Tick0Primed, r.TickCount))
		}
		if r.InteriorGaps > 0 || r.ErrorCount > 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s telemetry gaps=%d errors=%d", label, r.InteriorGaps, r.ErrorCount))
		}
		for ti, tk := range r.Ticks {
			u := strings.TrimSpace(tk.GPUUUID)
			if u == "" || u == "MISSING" || u == "ERROR" || tk.SampleAgeMS < 0 || tk.SampleAgeMS > stalenessMS {
				fail(HoldTelemetryGap, fmt.Sprintf("%s tick %d invalid (uuid=%q sample_age_ms=%d)", label, ti, tk.GPUUUID, tk.SampleAgeMS))
				break
			}
		}
		uuid := strings.TrimSpace(r.GPUUUID)
		if uuid == "" {
			fail(HoldGPUUUID, fmt.Sprintf("%s empty gpu_uuid", label))
		} else {
			if seriesUUID == "" {
				seriesUUID, rep.GPUUUID = uuid, uuid
			} else if uuid != seriesUUID {
				fail(HoldGPUUUID, fmt.Sprintf("%s gpu_uuid=%q != series %q", label, uuid, seriesUUID))
			}
			for ti, tk := range r.Ticks {
				if tu := strings.TrimSpace(tk.GPUUUID); tu != "" && tu != "MISSING" && tu != "ERROR" && tu != uuid {
					fail(HoldGPUUUID, fmt.Sprintf("%s tick %d gpu_uuid=%q != %q", label, ti, tu, uuid))
					break
				}
			}
		}
		if r.hasForeignGPU() {
			fail(HoldForeignApp, fmt.Sprintf("%s foreign compute apps (aborted=%t count=%d pids=%v in_window=%v samples=%d)", label, r.ForeignGPUAborted, r.ForeignAppCount, r.ForeignPIDs, r.InWindowForeignPIDs, len(r.ForeignApps)))
		}
		if enforceGateC && !r.InWindowIsolationChecked {
			fail(HoldForeignApp, fmt.Sprintf("%s continuous in-window GPU isolation unchecked", label))
		}
		if r.DroppedRecords != 0 || r.NativeDropped != 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s CUPTI lost activity (dropped_records=%d native_dropped=%d)", label, r.DroppedRecords, r.NativeDropped))
		}
		if r.GapCount < 0 {
			fail(HoldTelemetryGap, fmt.Sprintf("%s negative idle gap_count=%d", label, r.GapCount))
		} else {
			rep.DiagnosticIdleGaps += r.GapCount
		}
		if r.CompletionMarkers < 0 {
			fail(HoldSyncWitness, fmt.Sprintf("%s negative completion_markers=%d", label, r.CompletionMarkers))
		}
		if r.ParticipatingContexts < 0 || r.SyncedContexts < 0 || (r.ParticipatingContexts > 0 && r.SyncedContexts < r.ParticipatingContexts) {
			fail(HoldSyncWitness, fmt.Sprintf("%s incomplete context sync (%d/%d)", label, r.SyncedContexts, r.ParticipatingContexts))
		}
		if enforceGateC && r.CompletionMarkers <= 0 {
			fail(HoldSyncWitness, fmt.Sprintf("%s missing terminal sync witness (completion_markers=%d)", label, r.CompletionMarkers))
		}
		if len(r.WorkWindowSMClockMHz) > 0 || len(r.ClockSamples) > 0 || r.ClockSampleScope != "" || enforceGateC {
			validateWorkWindowClocks(label, r.ClockSampleScope, r.WorkWindowSMClockMHz, r.ClockSamples, maxDrift, fail)
		}
		if r.SwPowerCapStatus == diff.StatusUnmeasured {
			fail(HoldPowerCap, fmt.Sprintf("%s sw_power_cap unmeasured", label))
		}
		if r.SwPowerCapDeltaNS != 0 || r.SwPowerCapEndNS != r.SwPowerCapStartNS {
			fail(HoldPowerCap, fmt.Sprintf("%s sw_power_cap delta=%d ns (start=%d end=%d)", label, r.SwPowerCapDeltaNS, r.SwPowerCapStartNS, r.SwPowerCapEndNS))
		}
		if len(r.Ticks) > 1 {
			p0 := r.Ticks[0].SwPowerCapNS
			for ti, tk := range r.Ticks[1:] {
				if tk.SwPowerCapNS != p0 {
					fail(HoldPowerCap, fmt.Sprintf("%s tick %d sw_power_cap_ns=%d != tick0 %d", label, ti+1, tk.SwPowerCapNS, p0))
					break
				}
			}
		}
		if isQuartetCand {
			if want := strings.TrimSpace(in.Config.ExpectedNVRTCSubstring); want != "" && !strings.Contains(r.LoadedNVRTCPath, want) {
				fail(HoldToolchain, fmt.Sprintf("%s loaded_nvrtc_path=%q does not contain %q", label, r.LoadedNVRTCPath, want))
			}
			validateCandidateParity(label, r, in.Config.RequireTokenTotal, fail)
		}
	}

	for i := range in.Warmups {
		checkRun(fmt.Sprintf("warmup[%d]", i), &in.Warmups[i], false)
	}

	wantOrder := [4]string{baseArm, candArm, candArm, baseArm}
	lastQuartet := 0
	for qi := range in.Quartets {
		q := &in.Quartets[qi]
		qNum := q.Index
		if qNum == 0 {
			qNum = qi + 1
		}
		if qNum <= lastQuartet {
			fail(HoldIncomplete, fmt.Sprintf("quartet index %d does not follow %d", qNum, lastQuartet))
		}
		lastQuartet = qNum
		for slot := range 4 {
			r := &q.Runs[slot]
			if r.Arm != wantOrder[slot] {
				fail(HoldIncomplete, fmt.Sprintf("q%d slot %d has arm=%q, want ABBA arm %q", qNum, slot+1, r.Arm, wantOrder[slot]))
			}
			checkRun(fmt.Sprintf("q%d.slot%d(%s)", qNum, slot+1, r.Arm), r, slot == 1 || slot == 2)
		}
	}

	metricSpecs := resolveMetricSpecs(in)
	seenMetrics := make(map[string]bool)
	for _, ms := range metricSpecs {
		if strings.TrimSpace(ms.Name) == "" || seenMetrics[ms.Name] {
			fail(HoldIncomplete, fmt.Sprintf("empty or duplicate metric %q", ms.Name))
		}
		seenMetrics[ms.Name] = true
		rep.MetricOrder = append(rep.MetricOrder, ms.Name)
	}
	if len(metricSpecs) == 0 && len(in.Quartets) > 0 {
		fail(HoldIncomplete, "no benchmark metrics recorded on quartet runs")
	}

	// Build adjacent (1A,2B) and (4A,3B) pairs across all K quartets.
	type rawPair struct {
		qNum, baseSlot, candSlot int
		pairing                  string
		base, cand               *RunSummary
	}
	var rawPairs []rawPair
	for qi := range in.Quartets {
		q := &in.Quartets[qi]
		qNum := q.Index
		if qNum == 0 {
			qNum = qi + 1
		}
		rawPairs = append(rawPairs,
			rawPair{qNum, 1, 2, fmt.Sprintf("1%s-2%s", baseArm, candArm), &q.Runs[0], &q.Runs[1]},
			rawPair{qNum, 4, 3, fmt.Sprintf("4%s-3%s", baseArm, candArm), &q.Runs[3], &q.Runs[2]},
		)
	}
	rep.NPairs = len(rawPairs)

	for pi, rp := range rawPairs {
		pairLabel := fmt.Sprintf("q%d(%s)", rp.qNum, rp.pairing)
		if rp.base.SwPowerCapStartNS != rp.cand.SwPowerCapStartNS || rp.base.SwPowerCapEndNS != rp.cand.SwPowerCapEndNS {
			fail(HoldPowerCap, fmt.Sprintf("%s sw_power_cap changed across pair (base=%d..%d cand=%d..%d)",
				pairLabel, rp.base.SwPowerCapStartNS, rp.base.SwPowerCapEndNS, rp.cand.SwPowerCapStartNS, rp.cand.SwPowerCapEndNS))
		}
		var driftFrac float64
		if !isPositiveFinite(rp.base.SMClockMedianMHz) || !isPositiveFinite(rp.cand.SMClockMedianMHz) {
			fail(HoldClockDrift, fmt.Sprintf("%s missing SM clock median (base=%.1f cand=%.1f)", pairLabel, rp.base.SMClockMedianMHz, rp.cand.SMClockMedianMHz))
		} else if driftFrac = math.Abs(rp.cand.SMClockMedianMHz/rp.base.SMClockMedianMHz - 1.0); driftFrac > maxDrift {
			fail(HoldClockDrift, fmt.Sprintf("%s sm_clock drift=%.4f > %.4f (base=%.1f cand=%.1f MHz)",
				pairLabel, driftFrac, maxDrift, rp.base.SMClockMedianMHz, rp.cand.SMClockMedianMHz))
		}
		checkPhaseClockDrift(pairLabel, rp.base.PhaseSMClockMHz, rp.cand.PhaseSMClockMHz, maxDrift, fail)

		row := PairedRow{
			Quartet: rp.qNum, PairIndex: pi + 1, Pairing: rp.pairing, BaseSlot: rp.baseSlot, CandSlot: rp.candSlot,
			BaseSMClockMHz: rp.base.SMClockMedianMHz, CandSMClockMHz: rp.cand.SMClockMedianMHz, SMClockDriftFrac: driftFrac,
			BaseMetrics: make(map[string]float64, len(metricSpecs)), CandMetrics: make(map[string]float64, len(metricSpecs)), Ratios: make(map[string]float64, len(metricSpecs)),
		}
		for _, ms := range metricSpecs {
			bv, bok := rp.base.Metrics[ms.Name]
			cv, cok := rp.cand.Metrics[ms.Name]
			if !bok || !cok || !isPositiveFinite(bv) || !isPositiveFinite(cv) || !isPositiveFinite(cv/bv) {
				fail(HoldIncomplete, fmt.Sprintf("%s metric %q invalid or missing (base=%v/%v cand=%v/%v)", pairLabel, ms.Name, bv, bok, cv, cok))
				continue
			}
			row.BaseMetrics[ms.Name], row.CandMetrics[ms.Name], row.Ratios[ms.Name] = bv, cv, cv/bv
		}
		rep.Pairs = append(rep.Pairs, row)
	}

	for _, ms := range metricSpecs {
		var baseVals, candVals, ratios []float64
		var gt, lt, ties int
		for _, row := range rep.Pairs {
			bv, bok := row.BaseMetrics[ms.Name]
			cv, cok := row.CandMetrics[ms.Name]
			if !bok || !cok {
				continue
			}
			baseVals, candVals, ratios = append(baseVals, bv), append(candVals, cv), append(ratios, cv/bv)
			if cv > bv {
				gt++
			} else if cv < bv {
				lt++
			} else {
				ties++
			}
		}
		if len(ratios) == 0 {
			continue
		}
		baseStats, candStats := computeArmStats(baseVals), computeArmStats(candVals)
		if baseStats.Mean <= 0 || baseStats.CV > maxCV {
			fail(HoldCV, fmt.Sprintf("metric %s base arm (%s) CV=%.4f > %.4f", ms.Name, baseArm, baseStats.CV, maxCV))
		}
		if candStats.Mean <= 0 || candStats.CV > maxCV {
			fail(HoldCV, fmt.Sprintf("metric %s cand arm (%s) CV=%.4f > %.4f", ms.Name, candArm, candStats.CV, maxCV))
		}
		candFaster, baseFaster := lt, gt
		if ms.HigherIsBetter {
			candFaster, baseFaster = gt, lt
		}
		direction, fasterArm := "tie", ""
		if candFaster > baseFaster {
			direction, fasterArm = "cand_faster", candArm
		} else if baseFaster > candFaster {
			direction, fasterArm = "base_faster", baseArm
		}
		rep.Metrics[ms.Name] = MetricSummary{
			Name: ms.Name, HigherIsBetter: ms.HigherIsBetter, NPairs: len(ratios),
			Base: baseStats, Cand: candStats, PairedRatios: computeRatioStats(ratios),
			CandGtBase: gt, CandLtBase: lt, Ties: ties, NonZero: gt + lt,
			CandFasterCount: candFaster, BaseFasterCount: baseFaster,
			Direction: direction, FasterArm: fasterArm, SignTestP: BinomialSignTestTwoSided(gt, lt),
		}
	}

	if len(rep.HoldReasons) > 0 {
		rep.Verdict, rep.ExitCode, rep.SpeedClaimAllowed = "HOLD", ExitBlocked, false
		strs := make([]string, len(rep.HoldReasons))
		for i, hr := range rep.HoldReasons {
			strs[i] = string(hr)
		}
		rep.ClaimSummary = "WITHHELD (" + strings.Join(strs, ", ") + ")"
		return rep
	}

	rep.Verdict, rep.ExitCode, rep.SpeedClaimAllowed = "PASS", ExitOK, true
	var parts []string
	for _, name := range rep.MetricOrder {
		if m, ok := rep.Metrics[name]; ok {
			parts = append(parts, fmt.Sprintf("%s %s/%s=%.4f (%s p=%.4g)", name, candArm, baseArm, m.PairedRatios.Median, m.Direction, m.SignTestP))
		}
	}
	rep.ClaimSummary = "PASS: " + strings.Join(parts, "; ")
	return rep
}

// BinomialSignTestTwoSided computes the exact two-sided binomial sign-test
// p-value p = min(1, 2 * sum_{i=0..min(gt,lt)} C(n, i) * 2^-n) for n = gt + lt,
// returning 1.0 when n == 0.
func BinomialSignTestTwoSided(gt, lt int) float64 {
	n := gt + lt
	if gt < 0 || lt < 0 || n == 0 || 2*min(gt, lt) >= n {
		return 1.0
	}
	lnDenom := float64(n) * math.Ln2
	var tail float64
	for i := 0; i <= min(gt, lt); i++ {
		tail += math.Exp(lnChoose(n, i) - lnDenom)
	}
	return min(1.0, 2.0*tail)
}

// VerifyFloat64Parity compares ref and cand in float64 against tolerance
// 0.001 + 0.001*|ref[i]| and constructs a strict hash-bound [parity.Receipt].
func VerifyFloat64Parity(ref, cand []float64, tokenAgree, tokenTotal int, binarySHA, promptSHA, captureSHA string) *parity.Receipt {
	allFinite, firstDiff := true, -1
	var maxAbs, dot, normA, normB float64
	var outside int
	n := min(len(ref), len(cand))
	for i := range n {
		r, c := ref[i], cand[i]
		if math.IsNaN(r) || math.IsInf(r, 0) || math.IsNaN(c) || math.IsInf(c, 0) {
			allFinite = false
			outside++
			if firstDiff < 0 {
				firstDiff = i
			}
			continue
		}
		d := math.Abs(c - r)
		maxAbs = max(maxAbs, d)
		if d > 0.001+0.001*math.Abs(r) {
			outside++
			if firstDiff < 0 {
				firstDiff = i
			}
		}
		dot += r * c
		normA += r * r
		normB += c * c
	}
	totalElems := max(len(ref), len(cand))
	if len(ref) != len(cand) {
		outside += totalElems - n
		if firstDiff < 0 {
			firstDiff = n
		}
	}
	var outsideFrac float64
	if totalElems > 0 {
		outsideFrac = float64(outside) / float64(totalElems)
	}
	cosSim := 1.0
	if normA > 0 && normB > 0 {
		cosSim = dot / (math.Sqrt(normA) * math.Sqrt(normB))
	} else if totalElems > 0 && normA != normB {
		cosSim = 0
	}
	tokensOK := tokenTotal >= 0 && tokenAgree == tokenTotal
	if !tokensOK && firstDiff < 0 {
		firstDiff = min(max(tokenAgree, 0), max(tokenTotal-1, 0))
	}
	passed := allFinite && outside == 0 && len(ref) == len(cand) && tokensOK && binarySHA != "" && promptSHA != "" && captureSHA != ""
	return &parity.Receipt{
		ParityInput: diff.ParityInput{
			Status: diff.StatusMeasured, Passed: passed,
			BinarySHA256: binarySHA, PromptSHA256: promptSHA, CaptureSHA256: captureSHA,
			TokenAgree: tokenAgree, TokenTotal: tokenTotal, FirstDiffPos: firstDiff,
			MaxAbsDiff: &maxAbs, CosineSim: &cosSim, OutsideFrac: &outsideFrac, AllFinite: &allFinite,
			Detail: fmt.Sprintf("tokens=%d/%d outside=%d/%d max_abs_diff=%.6g", tokenAgree, tokenTotal, outside, totalElems, maxAbs),
		},
	}
}

// BuildABBASnapshots synthesizes representative base and candidate
// [diff.Snapshot] values plus a hash-bound [parity.Receipt] from an evaluated
// ABBA series, suitable for direct consumption by [diff.Compare] and
// `cudaprof agent-diff --format=agent`.
func BuildABBASnapshots(in ABBAInput, rep *ABBAReport) (base, cand *diff.Snapshot, receipt *parity.Receipt) {
	if rep == nil {
		rep = EvaluateABBA(in)
	}
	floorGiB := in.Config.FloorGiB
	if floorGiB <= 0 && !in.Config.DisableMemFloor {
		floorGiB = DefaultABBAFloorGiB
	}
	var baseRuns, candRuns []*RunSummary
	for qi := range in.Quartets {
		for slot := range 4 {
			r := &in.Quartets[qi].Runs[slot]
			if r.Arm == rep.BaseArm {
				baseRuns = append(baseRuns, r)
			} else if r.Arm == rep.CandArm {
				candRuns = append(candRuns, r)
			}
		}
	}
	base = aggregateArmSnapshot(rep.BaseArm, baseRuns, floorGiB, in.GitSHA, in.GitDirty, in.OverrideFlags)
	cand = aggregateArmSnapshot(rep.CandArm, candRuns, floorGiB, in.GitSHA, in.GitDirty, in.OverrideFlags)

	for _, r := range candRuns {
		if r.ParityReceipt == nil {
			receipt = nil
			cand.Parity = parity.ValidateReceipt(nil, cand.BinarySHA256, cand.PromptSHA256, cand.CaptureSHA256, true)
			break
		}
		v := parity.ValidateReceipt(r.ParityReceipt, r.BinarySHA256, r.PromptSHA256, r.CaptureSHA256, true)
		cp := *r.ParityReceipt
		cp.ParityInput = *v
		receipt = &cp
		cand.BinarySHA256, cand.PromptSHA256, cand.CaptureSHA256, cand.Parity = r.BinarySHA256, r.PromptSHA256, r.CaptureSHA256, v
		if !v.Passed {
			break
		}
	}
	if len(candRuns) == 0 {
		cand.Parity = parity.ValidateReceipt(nil, "", "", "", true)
	}
	return base, cand, receipt
}

// WriteABBAArtifacts writes summary.json and rows.csv into dir (preserving full
// HOLD diagnostics) and, when emitAgentDir is non-empty, writes
// base-snapshot.json, cand-snapshot.json, and parity-receipt.json.
func WriteABBAArtifacts(dir string, in ABBAInput, rep *ABBAReport, emitAgentDir string) error {
	if rep == nil {
		rep = EvaluateABBA(in)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("mkdir %s: %w", dir, err)
	}
	if err := writeJSONFile(filepath.Join(dir, "summary.json"), rep); err != nil {
		return fmt.Errorf("write summary.json: %w", err)
	}
	if err := writeABBARowsCSV(filepath.Join(dir, "rows.csv"), rep); err != nil {
		return err
	}
	if strings.TrimSpace(emitAgentDir) != "" {
		if err := os.MkdirAll(emitAgentDir, 0o755); err != nil {
			return fmt.Errorf("mkdir %s: %w", emitAgentDir, err)
		}
		baseSnap, candSnap, receipt := BuildABBASnapshots(in, rep)
		if err := writeJSONFile(filepath.Join(emitAgentDir, "base-snapshot.json"), baseSnap); err != nil {
			return err
		}
		if err := writeJSONFile(filepath.Join(emitAgentDir, "cand-snapshot.json"), candSnap); err != nil {
			return err
		}
		if receipt != nil {
			return writeJSONFile(filepath.Join(emitAgentDir, "parity-receipt.json"), receipt)
		}
	}
	return nil
}

func writeABBARowsCSV(path string, rep *ABBAReport) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create rows.csv: %w", err)
	}
	w := csv.NewWriter(f)
	header := []string{"quartet", "pair_index", "pairing", "base_slot", "cand_slot", "base_sm_clock_mhz", "cand_sm_clock_mhz", "sm_clock_drift_frac"}
	for _, m := range rep.MetricOrder {
		header = append(header, "base_"+m, "cand_"+m, "ratio_"+m)
	}
	if err := w.Write(header); err != nil {
		_ = f.Close()
		return err
	}
	for _, row := range rep.Pairs {
		rec := []string{
			strconv.Itoa(row.Quartet), strconv.Itoa(row.PairIndex), row.Pairing,
			strconv.Itoa(row.BaseSlot), strconv.Itoa(row.CandSlot),
			strconv.FormatFloat(row.BaseSMClockMHz, 'f', 2, 64),
			strconv.FormatFloat(row.CandSMClockMHz, 'f', 2, 64),
			strconv.FormatFloat(row.SMClockDriftFrac, 'f', 6, 64),
		}
		for _, m := range rep.MetricOrder {
			rec = append(rec,
				strconv.FormatFloat(row.BaseMetrics[m], 'g', -1, 64),
				strconv.FormatFloat(row.CandMetrics[m], 'g', -1, 64),
				strconv.FormatFloat(row.Ratios[m], 'g', -1, 64),
			)
		}
		if err := w.Write(rec); err != nil {
			_ = f.Close()
			return err
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		_ = f.Close()
		return fmt.Errorf("flush rows.csv: %w", err)
	}
	return f.Close()
}

// ABBASeriesArmSpec describes one arm's command and environment in an ABBA series.
type ABBASeriesArmSpec struct {
	Arm          string   `json:"arm"`
	Command      []string `json:"command"`
	Env          []string `json:"env,omitempty"`
	BinaryPath   string   `json:"binary_path,omitempty"`
	BinarySHA256 string   `json:"binary_sha256,omitempty"`
	MetricsFile  string   `json:"metrics_file,omitempty"` // relative to per-run outDir
	ReceiptFile  string   `json:"receipt_file,omitempty"` // relative to per-run outDir
}

// ABBASeriesSpec configures a full warmup + K-quartet ABBA execution under a
// shared session budget.
type ABBASeriesSpec struct {
	Config        ABBAConfig        `json:"config"`
	WarmupArms    []string          `json:"warmup_arms,omitempty"`
	Quartets      int               `json:"quartets"`
	Base          ABBASeriesArmSpec `json:"base"`
	Cand          ABBASeriesArmSpec `json:"cand"`
	PromptSHA256  string            `json:"prompt_sha256,omitempty"`
	OutDir        string            `json:"out_dir"`
	EmitAgentDir  string            `json:"emit_agent_dir,omitempty"`
	SessionBudget time.Duration     `json:"session_budget,omitempty"`
	MaxRunDur     time.Duration     `json:"max_run_dur,omitempty"`
	GitSHA        string            `json:"git_sha,omitempty"`
	GitDirty      bool              `json:"git_dirty,omitempty"`
	Admission     *AdmissionConfig  `json:"-"`
	Host          HostProvider      `json:"-"`
	GPU           GPUProvider       `json:"-"`
	Now           func() time.Time  `json:"-"`
}

// RunABBASeries executes warmups and K ABBA quartets under [RunGuarded],
// propagating a single session deadline across every run, writes series
// artifacts, and returns the fail-closed [ABBAReport].
func RunABBASeries(ctx context.Context, spec ABBASeriesSpec) (*ABBAInput, *ABBAReport, error) {
	nowFn := spec.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	if err := checkOptionalAdmission(ctx, spec.Admission, spec.OutDir, spec.Host, spec.GPU, 0, nil); err != nil {
		return nil, nil, err
	}

	baseArm := firstNonEmpty(spec.Base.Arm, spec.Config.BaseArm, "C")
	defaultCand := "B"
	if baseArm == "C" {
		defaultCand = "G"
	}
	candArm := firstNonEmpty(spec.Cand.Arm, spec.Config.CandArm, defaultCand)
	spec.Base.Arm, spec.Cand.Arm = baseArm, candArm
	spec.Config.BaseArm, spec.Config.CandArm = baseArm, candArm
	if spec.Quartets <= 0 {
		spec.Quartets = max(spec.Config.ExpectedQuartets, 1)
	}
	spec.Config.ExpectedQuartets, spec.Config.ExpectedWarmups = spec.Quartets, len(spec.WarmupArms)

	var deadline time.Time
	if spec.SessionBudget > 0 {
		deadline = nowFn().Add(spec.SessionBudget)
	}
	armByLabel := map[string]ABBASeriesArmSpec{baseArm: spec.Base, candArm: spec.Cand}

	runOne := func(subDir, armLabel string) (RunSummary, error) {
		armSpec, ok := armByLabel[armLabel]
		if !ok {
			return RunSummary{}, fmt.Errorf("unknown arm %q", armLabel)
		}
		var runOutDir string
		if spec.OutDir != "" {
			runOutDir = filepath.Join(spec.OutDir, subDir)
		}
		sum, err := RunGuarded(ctx, GuardConfig{
			Arm: armLabel, Command: armSpec.Command, Env: armSpec.Env, OutDir: runOutDir,
			FloorGiB: spec.Config.FloorGiB, DisableMemFloor: spec.Config.DisableMemFloor,
			MaxDuration: spec.MaxRunDur, SessionDeadline: deadline, Host: spec.Host, GPU: spec.GPU, Now: nowFn,
		})
		if err != nil {
			return RunSummary{}, err
		}
		sum.BinarySHA256 = armSpec.BinarySHA256
		if sum.BinarySHA256 == "" && armSpec.BinaryPath != "" {
			if h, hErr := parity.SHA256File(armSpec.BinaryPath); hErr == nil {
				sum.BinarySHA256 = h
			}
		}
		sum.PromptSHA256 = spec.PromptSHA256
		if runOutDir != "" {
			loadRunOutputs(runOutDir, armSpec, sum)
		}
		if sum.Metrics == nil {
			sum.Metrics = map[string]float64{"wall_ms": max(sum.ProcessWallMS, 1e-6)}
		}
		return *sum, nil
	}

	in := &ABBAInput{Config: spec.Config, GitSHA: spec.GitSHA, GitDirty: spec.GitDirty}
	for wi, armLabel := range spec.WarmupArms {
		rs, err := runOne(fmt.Sprintf("w-%02d-%s", wi+1, armLabel), armLabel)
		if err != nil {
			return nil, nil, err
		}
		in.Warmups = append(in.Warmups, rs)
	}
	schedule := [4]string{baseArm, candArm, candArm, baseArm}
	for q := 1; q <= spec.Quartets; q++ {
		qt := ABBAQuartet{Index: q}
		for slot, armLabel := range schedule {
			rs, err := runOne(fmt.Sprintf("q%02d-%d%s", q, slot+1, armLabel), armLabel)
			if err != nil {
				return nil, nil, err
			}
			qt.Runs[slot] = rs
		}
		in.Quartets = append(in.Quartets, qt)
	}

	rep := EvaluateABBA(*in)
	if spec.OutDir != "" {
		if err := writeJSONFile(filepath.Join(spec.OutDir, "series-input.json"), in); err != nil {
			return in, rep, err
		}
		if err := WriteABBAArtifacts(spec.OutDir, *in, rep, spec.EmitAgentDir); err != nil {
			return in, rep, err
		}
	}
	return in, rep, nil
}

func loadRunOutputs(runOutDir string, armSpec ABBASeriesArmSpec, sum *RunSummary) {
	if b, err := os.ReadFile(filepath.Join(runOutDir, firstNonEmpty(armSpec.MetricsFile, "metrics.json"))); err == nil {
		var m map[string]float64
		if json.Unmarshal(b, &m) == nil && len(m) > 0 {
			sum.Metrics = m
		}
	}
	if b, err := os.ReadFile(filepath.Join(runOutDir, firstNonEmpty(armSpec.ReceiptFile, "parity-receipt.json"))); err == nil {
		var r parity.Receipt
		if json.Unmarshal(b, &r) == nil {
			sum.ParityReceipt = &r
			sum.CaptureSHA256 = firstNonEmpty(sum.CaptureSHA256, r.CaptureSHA256)
			sum.BinarySHA256 = firstNonEmpty(sum.BinarySHA256, r.BinarySHA256)
			sum.PromptSHA256 = firstNonEmpty(sum.PromptSHA256, r.PromptSHA256)
		}
	}
}

func checkOptionalAdmission(ctx context.Context, cfg *AdmissionConfig, outDir string, host HostProvider, gpu GPUProvider, selfPID int, allowed []int) error {
	if cfg == nil {
		return nil
	}
	adm := *cfg
	if adm.OutDir == "" {
		adm.OutDir = outDir
	}
	if adm.Host == nil {
		adm.Host = host
	}
	if adm.GPU == nil {
		adm.GPU = gpu
	}
	if adm.SelfPID <= 0 && selfPID > 0 {
		adm.SelfPID = selfPID
	}
	if len(adm.AllowedPIDs) == 0 && len(allowed) > 0 {
		adm.AllowedPIDs = allowed
	}
	_, err := CheckAdmission(ctx, adm)
	return err
}

func firstNonEmpty(xs ...string) string {
	for _, s := range xs {
		if s != "" {
			return s
		}
	}
	return ""
}

func defaultFloat(v, def float64) float64 {
	if v <= 0 {
		return def
	}
	return v
}

func resolveFloorKiB(floorGiB float64, disable bool, defGiB float64) uint64 {
	if disable {
		return 0
	}
	return uint64(math.Round(defaultFloat(floorGiB, defGiB) * kibPerGiB))
}

func writeJSONFile(path string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(b, '\n'), 0o644)
}

func resolveABBAArms(in ABBAInput) (string, string) {
	b, c := strings.TrimSpace(in.Config.BaseArm), strings.TrimSpace(in.Config.CandArm)
	if b != "" && c != "" {
		return b, c
	}
	if len(in.Quartets) > 0 {
		if b == "" {
			b = strings.TrimSpace(in.Quartets[0].Runs[0].Arm)
		}
		if a1 := strings.TrimSpace(in.Quartets[0].Runs[1].Arm); c == "" && a1 != "" && a1 != b {
			c = a1
		}
	}
	if b == "" {
		b = "A"
	}
	if c == "" {
		if b == "C" {
			c = "G"
		} else {
			c = "B"
		}
	}
	return b, c
}

func resolveMetricSpecs(in ABBAInput) []MetricSpec {
	if len(in.Config.Metrics) > 0 {
		return slices.Clone(in.Config.Metrics)
	}
	seen := make(map[string]bool)
	for qi := range in.Quartets {
		for slot := range 4 {
			for k := range in.Quartets[qi].Runs[slot].Metrics {
				seen[k] = true
			}
		}
	}
	names := make([]string, 0, len(seen))
	for k := range seen {
		names = append(names, k)
	}
	slices.Sort(names)
	specs := make([]MetricSpec, len(names))
	for i, name := range names {
		specs[i] = MetricSpec{Name: name, HigherIsBetter: inferHigherIsBetter(name)}
	}
	return specs
}

func inferHigherIsBetter(metric string) bool {
	lower := strings.ToLower(metric)
	for _, tok := range []string{"tps", "tok_per_s", "tokens_per_s", "throughput", "qps", "gbps", "tflops"} {
		if strings.Contains(lower, tok) {
			return true
		}
	}
	return false
}

func effectiveRunMinMemKiB(r *RunSummary) (uint64, bool) {
	if r.MinMemAvailKiB > 0 {
		return r.MinMemAvailKiB, true
	}
	if r.Memory.MinMemAvailStatus == diff.StatusMeasured {
		return uint64(math.Round(r.Memory.MinMemAvailGiB * kibPerGiB)), true
	}
	return 0, false
}

func validateCandidateParity(label string, r *RunSummary, requireTokenTotal int, fail func(HoldReason, string)) {
	if r.ParityReceipt == nil {
		fail(HoldParityFail, fmt.Sprintf("%s missing mandatory parity.Receipt", label))
		return
	}
	v := parity.ValidateReceipt(r.ParityReceipt, r.BinarySHA256, r.PromptSHA256, r.CaptureSHA256, true)
	switch {
	case !v.Passed:
		fail(HoldParityFail, fmt.Sprintf("%s parity receipt rejected: %s", label, v.Detail))
	case v.AllFinite != nil && !*v.AllFinite:
		fail(HoldParityFail, fmt.Sprintf("%s non-finite values in candidate output", label))
	case v.OutsideFrac != nil && (*v.OutsideFrac > 0 || math.IsNaN(*v.OutsideFrac)):
		fail(HoldParityFail, fmt.Sprintf("%s outside_frac=%v > 0", label, *v.OutsideFrac))
	case requireTokenTotal > 0 && (v.TokenTotal != requireTokenTotal || v.TokenAgree != requireTokenTotal):
		fail(HoldParityFail, fmt.Sprintf("%s token_agree=%d/%d, required %d/%d", label, v.TokenAgree, v.TokenTotal, requireTokenTotal, requireTokenTotal))
	case v.TokenTotal > 0 && v.TokenAgree < v.TokenTotal:
		fail(HoldParityFail, fmt.Sprintf("%s token_agree=%d/%d first_diff=%d", label, v.TokenAgree, v.TokenTotal, v.FirstDiffPos))
	}
}

func checkPhaseClockDrift(pairLabel string, basePhases, candPhases map[string]float64, maxDrift float64, fail func(HoldReason, string)) {
	if len(basePhases) == 0 && len(candPhases) == 0 {
		return
	}
	seen := make(map[string]bool, len(basePhases)+len(candPhases))
	for k := range basePhases {
		seen[k] = true
	}
	for k := range candPhases {
		seen[k] = true
	}
	phases := make([]string, 0, len(seen))
	for k := range seen {
		phases = append(phases, k)
	}
	slices.Sort(phases)
	for _, ph := range phases {
		bc, bok := basePhases[ph]
		cc, cok := candPhases[ph]
		if !bok || !cok || !isPositiveFinite(bc) || !isPositiveFinite(cc) {
			fail(HoldClockDrift, fmt.Sprintf("%s phase %q missing SM clock median (base=%v cand=%v)", pairLabel, ph, bc, cc))
		} else if d := math.Abs(cc/bc - 1.0); d > maxDrift {
			fail(HoldClockDrift, fmt.Sprintf("%s phase %q sm_clock drift=%.4f > %.4f (base=%.1f cand=%.1f MHz)", pairLabel, ph, d, maxDrift, bc, cc))
		}
	}
}

func aggregateArmSnapshot(label string, runs []*RunSummary, floorGiB float64, gitSHA string, gitDirty bool, overrides []string) *diff.Snapshot {
	snap := &diff.Snapshot{
		Label: label, GitSHA: gitSHA, GitDirty: gitDirty,
		OverrideFlags: slices.Clone(overrides), UnifiedMemory: floorGiB > 0,
		Memory: diff.MemoryInput{
			MinMemAvailStatus: diff.StatusUnmeasured, RssFileStatus: diff.StatusUnmeasured,
			MajFltStatus: diff.StatusUnmeasured, TopAllocsStatus: diff.StatusUnmeasured,
		},
	}
	if floorGiB > 0 {
		snap.MemFloorGiB = &floorGiB
	}
	if len(runs) == 0 {
		snap.Telemetry = diff.TelemetryInput{Status: diff.StatusUnmeasured}
		return snap
	}

	var clocks, walls []float64
	var totalGaps int
	var maxPowerDelta, totalMajFlt int64
	var cotenant, hasRSS, hasFlt bool
	var minMemGiB, maxRSSDelta float64
	hasMinMem := true

	for _, r := range runs {
		if r.ProcessWallMS > 0 {
			walls = append(walls, r.ProcessWallMS)
		}
		if r.SMClockMedianMHz > 0 {
			clocks = append(clocks, r.SMClockMedianMHz)
		}
		totalGaps += r.InteriorGaps
		if !r.Tick0Primed || r.ErrorCount > 0 {
			totalGaps += max(r.ErrorCount, 1)
		}
		absPower := r.SwPowerCapDeltaNS
		if absPower < 0 {
			absPower = -absPower
		}
		maxPowerDelta = max(maxPowerDelta, absPower)
		if r.hasForeignGPU() {
			cotenant = true
		}
		if minKiB, ok := effectiveRunMinMemKiB(r); ok {
			g := float64(minKiB) / kibPerGiB
			if minMemGiB == 0 || g < minMemGiB {
				minMemGiB = g
			}
		} else {
			hasMinMem = false
		}
		if r.Memory.RssFileStatus == diff.StatusMeasured && (!hasRSS || math.Abs(r.Memory.RssFileDeltaGiB) > math.Abs(maxRSSDelta)) {
			maxRSSDelta, hasRSS = r.Memory.RssFileDeltaGiB, true
		}
		if r.Memory.MajFltStatus == diff.StatusMeasured {
			totalMajFlt += r.Memory.MajFlt
			hasFlt = true
		}
	}

	if len(walls) > 0 {
		slices.Sort(walls)
		w := medianSorted(walls)
		snap.ProcessWallMS = &w
	}
	var smPtr *float64
	if len(clocks) > 0 {
		slices.Sort(clocks)
		c := medianSorted(clocks)
		smPtr = &c
	}
	snap.Telemetry = diff.TelemetryInput{
		Status: diff.StatusMeasured, InteriorGaps: totalGaps, SwPowerCapDeltaNS: maxPowerDelta,
		SMClockMHz: smPtr, ClockTolerancePct: DefaultMaxClockDriftFrac * 100.0, CotenantDetected: cotenant,
	}
	if hasMinMem {
		snap.Memory.MinMemAvailStatus, snap.Memory.MinMemAvailGiB = diff.StatusMeasured, minMemGiB
	}
	if hasRSS {
		snap.Memory.RssFileStatus, snap.Memory.RssFileDeltaGiB = diff.StatusMeasured, maxRSSDelta
	}
	if hasFlt {
		snap.Memory.MajFltStatus, snap.Memory.MajFlt = diff.StatusMeasured, totalMajFlt
	}
	last := runs[len(runs)-1]
	snap.Phases, snap.Ops = slices.Clone(last.Phases), slices.Clone(last.Ops)
	snap.BinarySHA256, snap.PromptSHA256, snap.CaptureSHA256 = last.BinarySHA256, last.PromptSHA256, last.CaptureSHA256
	return snap
}

func isPositiveFinite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0 }

func computeArmStats(vals []float64) ArmStats {
	n := len(vals)
	if n == 0 {
		return ArmStats{}
	}
	sorted := slices.Clone(vals)
	slices.Sort(sorted)
	var sum, sq float64
	for _, v := range sorted {
		sum += v
	}
	mean := sum / float64(n)
	var stdev, cv float64
	if n >= 2 {
		for _, v := range sorted {
			d := v - mean
			sq += d * d
		}
		stdev = math.Sqrt(sq / float64(n-1))
	}
	if mean > 0 {
		cv = stdev / mean
	}
	q1, q3 := quantileSorted(sorted, 0.25), quantileSorted(sorted, 0.75)
	return ArmStats{N: n, Median: medianSorted(sorted), Q1: q1, Q3: q3, IQR: q3 - q1, Mean: mean, Stdev: stdev, CV: cv, Min: sorted[0], Max: sorted[n-1]}
}

func computeRatioStats(ratios []float64) RatioStats {
	if len(ratios) == 0 {
		return RatioStats{}
	}
	sorted := slices.Clone(ratios)
	slices.Sort(sorted)
	q1, q3 := quantileSorted(sorted, 0.25), quantileSorted(sorted, 0.75)
	return RatioStats{Values: slices.Clone(ratios), Median: medianSorted(sorted), Q1: q1, Q3: q3, IQR: q3 - q1, Min: sorted[0], Max: sorted[len(sorted)-1]}
}

func medianSorted(sorted []float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return sorted[n/2]
	}
	return 0.5 * (sorted[n/2-1] + sorted[n/2])
}

func quantileSorted(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 || p <= 0 {
		return sorted[0]
	}
	if p >= 1 {
		return sorted[n-1]
	}
	pos := p * float64(n-1)
	lo, hi := int(math.Floor(pos)), int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func lnChoose(n, k int) float64 {
	if k < 0 || k > n {
		return math.Inf(-1)
	}
	if k == 0 || k == n {
		return 0
	}
	gN, _ := math.Lgamma(float64(n + 1))
	gK, _ := math.Lgamma(float64(k + 1))
	gNK, _ := math.Lgamma(float64(n - k + 1))
	return gN - gK - gNK
}

func (r RunSummary) hasForeignGPU() bool {
	return r.ForeignGPUAborted || r.ForeignAppCount > 0 || len(r.ForeignPIDs) > 0 || len(r.InWindowForeignPIDs) > 0 || len(r.ForeignApps) > 0
}
