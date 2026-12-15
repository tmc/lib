package diff

import (
	"cmp"
	"fmt"
	"math"
)

func evalGates(base, cand *Snapshot, maxPhaseDeltaPct float64) ([]Gate, string) {
	gates := []Gate{evalParityGate(cand), evalMemFloorGate(cand), evalTelemetryGate(base, cand, maxPhaseDeltaPct)}
	for _, g := range gates {
		if g.Status == GateFail {
			return gates, g.Name
		}
	}
	return gates, ""
}

func failGate(g Gate, reason, detail string) Gate {
	g.Status, g.Reason, g.Detail = GateFail, reason, detail
	return g
}

func resolveGateStatus(g Gate, st Status, detail, hint, unsupReason string) (Gate, bool) {
	if hint != "" {
		g.HowToMeasure = hint
	}
	switch st {
	case StatusMeasured:
		g.ValueStatus, g.HowToMeasure = StatusMeasured, ""
		return g, true
	case StatusUnsupported:
		g.Status, g.ValueStatus, g.Reason, g.Detail = GateUnsupported, StatusUnsupported, unsupReason, detail
	default:
		g.Detail = detail
	}
	return g, false
}

func evalParityGate(cand *Snapshot) Gate {
	g := Gate{Name: "parity", Status: GateUnmeasured, ValueStatus: StatusUnmeasured, Reason: "parity_unmeasured",
		HowToMeasure: "run inline parity check and attach hash-bound ParityReceipt (capture/binary/prompt SHA256)"}
	if cand == nil || cand.Parity == nil {
		return g
	}
	p := cand.Parity
	var ok bool
	if g, ok = resolveGateStatus(g, p.Status, p.Detail, p.HowToMeasure, "parity_unsupported"); !ok {
		return g
	}
	switch {
	case p.MTimeOnly:
		return failGate(g, "parity_mtime_only_rejected", "mtime-only parity receipt matching is rejected; bind capture_sha256, binary_sha256, and prompt_sha256")
	case cand.CaptureSHA256 != "" && p.CaptureSHA256 != cand.CaptureSHA256:
		return failGate(g, "parity_capture_hash_mismatch", fmt.Sprintf("receipt capture_sha256=%q != snapshot %q", p.CaptureSHA256, cand.CaptureSHA256))
	case cand.BinarySHA256 != "" && p.BinarySHA256 != cand.BinarySHA256:
		return failGate(g, "parity_binary_hash_mismatch", fmt.Sprintf("receipt binary_sha256=%q != snapshot %q", p.BinarySHA256, cand.BinarySHA256))
	case cand.PromptSHA256 != "" && p.PromptSHA256 != cand.PromptSHA256:
		return failGate(g, "parity_prompt_hash_mismatch", fmt.Sprintf("receipt prompt_sha256=%q != snapshot %q", p.PromptSHA256, cand.PromptSHA256))
	case p.AllFinite != nil && !*p.AllFinite:
		return failGate(g, "parity_non_finite", "non-finite values (NaN/Inf) detected in candidate output")
	case p.OutsideFrac != nil && *p.OutsideFrac > 0:
		return failGate(g, "parity_outside_tolerance", fmt.Sprintf("outside_frac=%.4f > 0", *p.OutsideFrac))
	case p.TokenTotal > 0 && p.TokenAgree < p.TokenTotal:
		return failGate(g, "parity_token_mismatch", fmt.Sprintf("token_agree=%d/%d first_diff=%d", p.TokenAgree, p.TokenTotal, p.FirstDiffPos))
	case !p.Passed:
		return failGate(g, "parity_failed", p.Detail)
	}
	g.Status, g.Reason, g.Detail = GatePass, "", p.Detail
	return g
}

func effectiveMemFloorGiB(cand *Snapshot) float64 {
	if cand == nil {
		return 0
	}
	if cand.MemFloorGiB != nil {
		return max(0, *cand.MemFloorGiB)
	}
	if cand.UnifiedMemory {
		return DefaultMemFloorGiB
	}
	return 0
}

func evalMemFloorGate(cand *Snapshot) Gate {
	g := Gate{Name: "mem_floor", Status: GateUnmeasured, ValueStatus: StatusUnmeasured, Reason: "mem_avail_unmeasured",
		HowToMeasure: "sample /proc/meminfo MemAvailable (--preset=cleanroom)"}
	if cand == nil {
		return g
	}
	var ok bool
	if g, ok = resolveGateStatus(g, cand.Memory.MinMemAvailStatus, "", cand.Memory.HowToMeasure, "mem_avail_unsupported"); !ok {
		return g
	}
	floor := effectiveMemFloorGiB(cand)
	if floor <= 0 {
		g.Status, g.Reason, g.Detail = GatePass, "", fmt.Sprintf("min_mem_avail=%.2f GiB (floor disabled)", cand.Memory.MinMemAvailGiB)
		return g
	}
	if cand.Memory.MinMemAvailGiB < floor {
		return failGate(g, "mem_floor_breach", fmt.Sprintf("min_mem_avail=%.2f GiB < floor=%.2f GiB", cand.Memory.MinMemAvailGiB, floor))
	}
	g.Status, g.Reason, g.Detail = GatePass, "", fmt.Sprintf("min_mem_avail=%.2f GiB >= floor=%.2f GiB", cand.Memory.MinMemAvailGiB, floor)
	return g
}

func evalTelemetryGate(base, cand *Snapshot, maxPhaseDeltaPct float64) Gate {
	g := Gate{Name: "telemetry", Status: GateUnmeasured, ValueStatus: StatusUnmeasured, Reason: "telemetry_unmeasured",
		HowToMeasure: "capture with --preset=cleanroom and verify collector Finalize()"}
	if cand == nil {
		return g
	}
	t := cand.Telemetry
	var ok bool
	if g, ok = resolveGateStatus(g, t.Status, "", t.HowToMeasure, "telemetry_unsupported"); !ok {
		return g
	}
	switch {
	case t.CollectorFinalized != nil && !*t.CollectorFinalized:
		return failGate(g, "collector_unfinalized", "CUPTI collector did not finalize; call cudaprofagent.Finalize() before exit")
	case t.ObserverDistorted:
		return failGate(g, "observer_distorted", cmp.Or(t.ObserverDetail, "observer hook or serialization env distorted execution"))
	case t.InteriorGaps > 0:
		return failGate(g, "telemetry_interior_gaps", fmt.Sprintf("interior_gaps=%d > 0", t.InteriorGaps))
	case t.SwPowerCapDeltaNS > 0:
		return failGate(g, "power_throttle", fmt.Sprintf("sw_power_cap_delta_ns=%d > 0", t.SwPowerCapDeltaNS))
	case t.CotenantDetected:
		return failGate(g, "cotenant_present", "non-participant GPU process detected during capture")
	}
	if base != nil && base.Telemetry.SMClockMHz != nil && t.SMClockMHz != nil && *base.Telemetry.SMClockMHz > 0 {
		driftPct := math.Abs(*t.SMClockMHz-*base.Telemetry.SMClockMHz) / *base.Telemetry.SMClockMHz * 100
		tol := cmp.Or(t.ClockTolerancePct, DefaultClockTolerancePct)
		if driftPct > 5.0 || (driftPct > tol && maxPhaseDeltaPct < 3.0*driftPct) {
			return failGate(g, "clock_drift", fmt.Sprintf("sm_clock drift=%.2f%% (base=%.0f MHz, cand=%.0f MHz)", driftPct, *base.Telemetry.SMClockMHz, *t.SMClockMHz))
		}
	}
	g.Status, g.Reason = GatePass, ""
	return g
}
