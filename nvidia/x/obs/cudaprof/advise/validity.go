package advise

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

const (
	throttleReasonSwPowerCap        uint64 = 0x0000000000000004
	throttleReasonSwThermalSlowdown uint64 = 0x0000000000000020
	throttleReasonHwThermalSlowdown uint64 = 0x0000000000000040
)

// ValidityLivenessControls summarizes passed and failed liveness and
// collection integrity controls for a capture or comparison.
type ValidityLivenessControls struct {
	Passed      int      `json:"passed"`
	Failed      int      `json:"failed"`
	PassedNames []string `json:"passed_names,omitempty"`
	FailedNames []string `json:"failed_names,omitempty"`
	Status      string   `json:"status"`
}

// ValidityOverhead reports profiling overhead as either a measured ABBA
// percentage or "external-posthoc".
type ValidityOverhead struct {
	Mode            string   `json:"mode"`
	MeasuredABBAPct *float64 `json:"measured_abba_pct,omitempty"`
	Summary         string   `json:"summary"`
}

// ValidityContention reports GPU process isolation (foreign PIDs and
// intervals) and unified-memory (GB10/GH200) host CPU contention status.
type ValidityContention struct {
	Status           string   `json:"status"`
	ForeignPIDs      []uint32 `json:"foreign_pids,omitempty"`
	ForeignIntervals int      `json:"foreign_intervals,omitempty"`
	HostCPUContended bool     `json:"host_cpu_contended,omitempty"`
	HostTopCPUProcs  []string `json:"host_top_cpu_procs,omitempty"`
	Summary          string   `json:"summary"`
}

// ValidityClockThrottle reports start/end SM clocks and NVML power/thermal
// throttle status from SystemInfo, or when that has no start or end clock
// from the NVML telemetry sampled across the capture. When neither has one they
// are the SM clocks read at the capture-range edges, or failing those the
// start and end clocks of a capture that predates edges. A clock of zero
// was not recorded.
//
// Of several captures, the first with a start or end clock supplies both.
// A SystemInfo or sampled telemetry with only a maximum clock or throttle
// reasons does not end the search; the largest maximum and all the reasons
// are kept.
//
// EdgeDevice is set when the clocks are edge readings, and names the
// device they are of, such as "0 (NVIDIA GB10)". An edge reading is the
// value NVML held when the controller asked, shortly after the edge. NVML
// refreshes on its own schedule, so the value can predate the range: a
// short range on a GPU that was idle before it can read the idle clock at
// both edges. Such a clock is not evidence of throttling.
type ValidityClockThrottle struct {
	StartSMClockMHz        uint32 `json:"start_sm_clock_mhz"`
	EndSMClockMHz          uint32 `json:"end_sm_clock_mhz"`
	EdgeDevice             string `json:"edge_device,omitempty"`
	MaxSMClockMHz          uint32 `json:"max_sm_clock_mhz,omitempty"`
	ThrottleReasonsBitmask uint64 `json:"throttle_reasons_bitmask"`
	SwPowerCap             bool   `json:"sw_power_cap"`
	HwThermalSlowdown      bool   `json:"hw_thermal_slowdown"`
	Status                 string `json:"status"`
}

// Validity is the canonical validity-as-a-feature block included in every
// cudaprof text and JSON report (summary, kernel, compare, advise, iket).
type Validity struct {
	LivenessControls     ValidityLivenessControls `json:"liveness_controls"`
	Overhead             ValidityOverhead         `json:"overhead"`
	Contention           ValidityContention       `json:"contention"`
	ClockThrottle        ValidityClockThrottle    `json:"clock_throttle"`
	UnfinalizedChildPIDs []uint64                 `json:"unfinalized_child_pids,omitempty"`
	CaptureError         string                   `json:"capture_error,omitempty"`
}

// BuildValidity derives a canonical [Validity] block from one or more captures.
func BuildValidity(caps ...*obsprofcore.Capture) Validity {
	v := Validity{
		Overhead: ValidityOverhead{
			Mode:    "external-posthoc",
			Summary: "external-posthoc",
		},
		Contention: ValidityContention{
			Status:  "uncontended",
			Summary: "uncontended (host_cpu=clean)",
		},
	}

	var passedNames, failedNames []string
	seenPassed := make(map[string]bool)
	seenFailed := make(map[string]bool)
	addControl := func(name string, ok bool) {
		if name == "" {
			return
		}
		if ok {
			if !seenPassed[name] && !seenFailed[name] {
				seenPassed[name] = true
				passedNames = append(passedNames, name)
			}
			return
		}
		if seenPassed[name] {
			delete(seenPassed, name)
			passedNames = slices.DeleteFunc(passedNames, func(s string) bool { return s == name })
		}
		if !seenFailed[name] {
			seenFailed[name] = true
			failedNames = append(failedNames, name)
		}
	}

	seenForeign := make(map[uint32]bool)
	var foreignPIDs []uint32
	var foreignIntervals int
	var hostCPUContended bool
	var hostTopProcs []string
	seenTopProc := make(map[string]bool)

	seenUnfinalized := make(map[uint64]bool)
	var unfinalizedPIDs []uint64
	var captureErrors []string

	var haveClock bool
	var startClock, endClock, maxClock uint32
	var edgeDevice string
	var throttleMask uint64

	var haveABBA bool
	var abbaPct float64

	validCaps := 0
	for _, cap := range caps {
		if cap == nil {
			continue
		}
		validCaps++
		status := capturefiles.Status(cap)
		if status != nil {
			extractLivenessFromStatus(status, addControl)
			if pct, ok := extractABBAOverhead(status); ok && !haveABBA {
				haveABBA = true
				abbaPct = pct
			}
			pids, intervals := extractIsolationFromStatus(status, cap)
			for _, pid := range pids {
				if !seenForeign[pid] {
					seenForeign[pid] = true
					foreignPIDs = append(foreignPIDs, pid)
				}
			}
			foreignIntervals += intervals

			for _, pid := range extractUnfinalizedChildPIDs(status) {
				if !seenUnfinalized[pid] {
					seenUnfinalized[pid] = true
					unfinalizedPIDs = append(unfinalizedPIDs, pid)
				}
			}
			if cerr, _ := status["capture_error"].(string); cerr != "" {
				if !slices.Contains(captureErrors, cerr) {
					captureErrors = append(captureErrors, cerr)
				}
			}
		} else {
			hasSamples := cap.Profile != nil && len(cap.Profile.Sample) > 0
			addControl("profile_samples_present", hasSamples)
		}

		sysInfo := extractSystemInfo(status, cap)
		if sysInfo != nil {
			if sysInfo.HostCPUContended && (diag.IsUnifiedMemoryGPU(sysInfo.GPUName, sysInfo.SMArch) || (sysInfo.GPUName == "" && sysInfo.SMArch == "")) {
				hostCPUContended = true
			}
			for _, p := range sysInfo.HostTopCPUProcs {
				if p != "" && !seenTopProc[p] {
					seenTopProc[p] = true
					hostTopProcs = append(hostTopProcs, p)
				}
			}
			if !haveClock && (sysInfo.StartSMClockMHz > 0 || sysInfo.EndSMClockMHz > 0 || sysInfo.MaxSMClockMHz > 0 || sysInfo.ThrottleReasonsBitmask != 0) {
				// As for sampled telemetry below, a maximum clock or
				// throttle reasons alone do not end the search.
				haveClock = sysInfo.StartSMClockMHz != 0 || sysInfo.EndSMClockMHz != 0
				startClock = sysInfo.StartSMClockMHz
				endClock = sysInfo.EndSMClockMHz
				maxClock = max(maxClock, sysInfo.MaxSMClockMHz)
			}
			throttleMask |= sysInfo.ThrottleReasonsBitmask
		}
		if !haveClock && status != nil {
			// A maximum clock or throttle reasons alone do not end
			// the search: the edges or a later capture may hold the
			// clocks.
			if sClock, eClock, mClock, tMask, ok := extractGPUTelemetryClocks(status); ok {
				haveClock = sClock != 0 || eClock != 0
				startClock = sClock
				endClock = eClock
				maxClock = max(maxClock, mClock)
				throttleMask |= tMask
			}
			// Sampled telemetry can hold a maximum clock or throttle
			// reasons and no start or end clock. The edges supply
			// those then.
			if startClock == 0 && endClock == 0 {
				if sClock, eClock, device, ok := extractPhaseReceiptClocks(status); ok {
					haveClock = true
					startClock = sClock
					endClock = eClock
					edgeDevice = device
				}
			}
		}
	}

	if validCaps == 0 {
		addControl("capture_loaded", false)
	}

	v.LivenessControls = ValidityLivenessControls{
		Passed:      len(passedNames),
		Failed:      len(failedNames),
		PassedNames: passedNames,
		FailedNames: failedNames,
		Status:      fmt.Sprintf("%d passed, %d failed", len(passedNames), len(failedNames)),
	}
	if len(failedNames) > 0 {
		v.LivenessControls.Status = fmt.Sprintf("%d passed, %d failed (failed: %s)", len(passedNames), len(failedNames), strings.Join(failedNames, ", "))
	} else if len(passedNames) > 0 {
		v.LivenessControls.Status = fmt.Sprintf("%d passed, 0 failed (%s)", len(passedNames), strings.Join(passedNames, ", "))
	}

	if haveABBA {
		pct := abbaPct
		v.Overhead = ValidityOverhead{
			Mode:            "measured-abba",
			MeasuredABBAPct: &pct,
			Summary:         fmt.Sprintf("%.2f%% (measured ABBA)", pct),
		}
	}

	slices.Sort(foreignPIDs)
	v.Contention.ForeignPIDs = foreignPIDs
	v.Contention.ForeignIntervals = foreignIntervals
	v.Contention.HostCPUContended = hostCPUContended
	v.Contention.HostTopCPUProcs = hostTopProcs
	hostLabel := "host_cpu=clean"
	if hostCPUContended {
		hostLabel = "host_cpu=contended"
		if len(hostTopProcs) > 0 {
			hostLabel += "(" + strings.Join(hostTopProcs, ",") + ")"
		}
	}
	if len(foreignPIDs) > 0 || foreignIntervals > 0 || hostCPUContended {
		v.Contention.Status = "contended"
		var parts []string
		if len(foreignPIDs) > 0 || foreignIntervals > 0 {
			pidStrs := make([]string, len(foreignPIDs))
			for i, p := range foreignPIDs {
				pidStrs[i] = fmt.Sprintf("%d", p)
			}
			if len(pidStrs) > 0 {
				parts = append(parts, fmt.Sprintf("foreign_pids=[%s] intervals=%d", strings.Join(pidStrs, ","), foreignIntervals))
			} else {
				parts = append(parts, fmt.Sprintf("foreign_intervals=%d", foreignIntervals))
			}
		}
		parts = append(parts, hostLabel)
		v.Contention.Summary = "contended (" + strings.Join(parts, ", ") + ")"
	} else {
		v.Contention.Status = "uncontended"
		v.Contention.Summary = "uncontended (" + hostLabel + ")"
	}

	swPowerCap := (throttleMask & throttleReasonSwPowerCap) != 0
	hwThermal := (throttleMask & (throttleReasonHwThermalSlowdown | throttleReasonSwThermalSlowdown)) != 0
	v.ClockThrottle = ValidityClockThrottle{
		StartSMClockMHz:        startClock,
		EndSMClockMHz:          endClock,
		EdgeDevice:             edgeDevice,
		MaxSMClockMHz:          maxClock,
		ThrottleReasonsBitmask: throttleMask,
		SwPowerCap:             swPowerCap,
		HwThermalSlowdown:      hwThermal,
	}

	slices.Sort(unfinalizedPIDs)
	v.UnfinalizedChildPIDs = unfinalizedPIDs
	if len(unfinalizedPIDs) > 0 {
		pidStrs := make([]string, len(unfinalizedPIDs))
		for i, pid := range unfinalizedPIDs {
			pidStrs[i] = fmt.Sprintf("%d", pid)
		}
		childMsg := "unfinalized CUDA child process(es): pid " + strings.Join(pidStrs, ", ")
		hasChildMsg := false
		for _, ce := range captureErrors {
			if strings.Contains(ce, childMsg) {
				hasChildMsg = true
				break
			}
		}
		if !hasChildMsg {
			captureErrors = append(captureErrors, childMsg)
		}
	}
	if len(captureErrors) > 0 {
		v.CaptureError = strings.Join(captureErrors, "; ")
	}
	return v.Normalized()
}

// Ensure normalized defaults on a Validity value so zero-valued structs still
// render complete four-line validity summaries in text and JSON.
func (v Validity) Normalized() Validity {
	out := v
	if out.LivenessControls.Status == "" {
		out.LivenessControls.Passed = len(out.LivenessControls.PassedNames)
		out.LivenessControls.Failed = len(out.LivenessControls.FailedNames)
		out.LivenessControls.Status = fmt.Sprintf("%d passed, %d failed", out.LivenessControls.Passed, out.LivenessControls.Failed)
	}
	if out.Overhead.Mode == "" {
		out.Overhead.Mode = "external-posthoc"
	}
	if out.Overhead.Summary == "" {
		if out.Overhead.MeasuredABBAPct != nil {
			out.Overhead.Summary = fmt.Sprintf("%.2f%% (measured ABBA)", *out.Overhead.MeasuredABBAPct)
		} else {
			out.Overhead.Summary = out.Overhead.Mode
		}
	}
	if out.Contention.Status == "" {
		if len(out.Contention.ForeignPIDs) > 0 || out.Contention.ForeignIntervals > 0 || out.Contention.HostCPUContended {
			out.Contention.Status = "contended"
		} else {
			out.Contention.Status = "uncontended"
		}
	}
	if out.Contention.Summary == "" {
		if out.Contention.Status == "uncontended" {
			out.Contention.Summary = "uncontended (host_cpu=clean)"
		} else {
			out.Contention.Summary = out.Contention.Status
		}
	}
	if out.ClockThrottle.Status == "" {
		throttleState := "no throttle reasons recorded"
		if out.ClockThrottle.StartSMClockMHz == 0 && out.ClockThrottle.EndSMClockMHz == 0 && out.ClockThrottle.MaxSMClockMHz == 0 {
			throttleState = "telemetry unavailable"
		}
		if out.ClockThrottle.SwPowerCap || out.ClockThrottle.HwThermalSlowdown || out.ClockThrottle.ThrottleReasonsBitmask != 0 {
			throttleState = fmt.Sprintf("throttled mask=0x%x", out.ClockThrottle.ThrottleReasonsBitmask)
		}
		// A clock read at one edge only leaves the other unrecorded, not 0 MHz.
		clock := func(mhz, other uint32) string {
			if mhz == 0 && other != 0 {
				return "unrecorded"
			}
			return fmt.Sprintf("%dMHz", mhz)
		}
		out.ClockThrottle.Status = fmt.Sprintf(
			"start=%s end=%s SwPowerCap=%v HwThermalSlowdown=%v (%s)",
			clock(out.ClockThrottle.StartSMClockMHz, out.ClockThrottle.EndSMClockMHz),
			clock(out.ClockThrottle.EndSMClockMHz, out.ClockThrottle.StartSMClockMHz),
			out.ClockThrottle.SwPowerCap,
			out.ClockThrottle.HwThermalSlowdown,
			throttleState,
		)
		if out.ClockThrottle.EdgeDevice != "" {
			out.ClockThrottle.Status += fmt.Sprintf("; clocks are NVML readings of device %s at the capture-range edges and may predate the range", out.ClockThrottle.EdgeDevice)
		}
	}
	return out
}

// FormatLines writes the 4 canonical Validity lines (plus any unfinalized
// child PIDs / capture errors) prefixed with indent.
func (v Validity) FormatLines(indent string) string {
	n := v.Normalized()
	var b strings.Builder
	fmt.Fprintf(&b, "%sLivenessControls: %s\n", indent, n.LivenessControls.Status)
	fmt.Fprintf(&b, "%sOverhead:         %s\n", indent, n.Overhead.Summary)
	fmt.Fprintf(&b, "%sContention:       %s\n", indent, n.Contention.Summary)
	fmt.Fprintf(&b, "%sClockThrottle:    %s\n", indent, n.ClockThrottle.Status)
	if len(n.UnfinalizedChildPIDs) > 0 {
		pids := make([]string, len(n.UnfinalizedChildPIDs))
		for i, pid := range n.UnfinalizedChildPIDs {
			pids[i] = fmt.Sprintf("%d", pid)
		}
		fmt.Fprintf(&b, "%sUnfinalizedPIDs:  %s\n", indent, strings.Join(pids, ", "))
	}
	if n.CaptureError != "" {
		fmt.Fprintf(&b, "%sCaptureError:     %s\n", indent, n.CaptureError)
	}
	return b.String()
}

// FormatMarkdown renders the Validity section in Markdown format.
func (v Validity) FormatMarkdown() string {
	n := v.Normalized()
	var b strings.Builder
	b.WriteString("## Validity\n\n")
	fmt.Fprintf(&b, "- **LivenessControls**: %s\n", n.LivenessControls.Status)
	fmt.Fprintf(&b, "- **Overhead**: %s\n", n.Overhead.Summary)
	fmt.Fprintf(&b, "- **Contention**: %s\n", n.Contention.Summary)
	fmt.Fprintf(&b, "- **ClockThrottle**: %s\n", n.ClockThrottle.Status)
	if len(n.UnfinalizedChildPIDs) > 0 {
		pids := make([]string, len(n.UnfinalizedChildPIDs))
		for i, pid := range n.UnfinalizedChildPIDs {
			pids[i] = fmt.Sprintf("%d", pid)
		}
		fmt.Fprintf(&b, "- **UnfinalizedChildPIDs**: %s\n", strings.Join(pids, ", "))
	}
	if n.CaptureError != "" {
		fmt.Fprintf(&b, "- **CaptureError**: %s\n", n.CaptureError)
	}
	b.WriteString("\n")
	return b.String()
}

func extractLivenessFromStatus(status map[string]any, addControl func(name string, ok bool)) {
	if raw, ok := status["liveness_controls"].(map[string]any); ok {
		if passed, ok := raw["passed_names"].([]any); ok {
			for _, p := range passed {
				if s, ok := p.(string); ok {
					addControl(s, true)
				}
			}
		}
		if failed, ok := raw["failed_names"].([]any); ok {
			for _, f := range failed {
				if s, ok := f.(string); ok {
					addControl(s, false)
				}
			}
		}
		if len(raw) > 0 {
			return
		}
	}
	if rawList, ok := status["liveness_controls"].([]any); ok && len(rawList) > 0 {
		for _, item := range rawList {
			m, ok := item.(map[string]any)
			if !ok {
				continue
			}
			name, _ := m["name"].(string)
			passed, _ := m["passed"].(bool)
			addControl(name, passed)
		}
		return
	}

	bootstrapSeen, hasBootstrap := status["bootstrap_seen"].(bool)
	if hasBootstrap {
		addControl("bootstrap_seen", bootstrapSeen)
	}
	collectorFinalized, hasFinalized := status["collector_finalized"].(bool)
	if hasFinalized {
		addControl("collector_finalized", collectorFinalized)
	}
	if act, ok := status["activity_records"].(float64); ok {
		addControl("activity_retained", act > 0)
	}
	if dropped, ok := status["dropped_records"].(float64); ok {
		addControl("zero_record_drops", dropped == 0)
	}
	unfinalized := extractUnfinalizedChildPIDs(status)
	unqualified, _ := status["unqualified_generations"].(float64)
	if hasFinalized || len(unfinalized) > 0 || unqualified > 0 {
		addControl("worker_generations_finalized", len(unfinalized) == 0 && unqualified == 0)
	}
}

func extractABBAOverhead(status map[string]any) (float64, bool) {
	for _, key := range []string{"abba_overhead_pct", "measured_abba_pct", "overhead_pct"} {
		if v, ok := status[key].(float64); ok {
			return v, true
		}
	}
	if ov, ok := status["overhead"].(map[string]any); ok {
		if v, ok := ov["measured_abba_pct"].(float64); ok {
			return v, true
		}
		if v, ok := ov["abba_pct"].(float64); ok {
			return v, true
		}
	}
	return 0, false
}

func extractIsolationFromStatus(status map[string]any, cap *obsprofcore.Capture) ([]uint32, int) {
	var pids []uint32
	var intervals int
	parseIsoMap := func(iso map[string]any) {
		if fp, ok := iso["foreign_processes"].([]any); ok {
			for _, entry := range fp {
				switch v := entry.(type) {
				case float64:
					pids = append(pids, uint32(v))
				case map[string]any:
					if pid, ok := v["pid"].(float64); ok && pid > 0 {
						pids = append(pids, uint32(pid))
					}
				}
			}
		}
		if fp, ok := iso["foreign_pids"].([]any); ok {
			for _, entry := range fp {
				if pid, ok := entry.(float64); ok && pid > 0 {
					pids = append(pids, uint32(pid))
				}
			}
		}
		if ci, ok := iso["contended_intervals"].(float64); ok {
			intervals += int(ci)
		} else if ciList, ok := iso["contended_intervals"].([]any); ok {
			intervals += len(ciList)
		} else if iv, ok := iso["foreign_intervals"].(float64); ok {
			intervals += int(iv)
		}
		if samples, ok := iso["samples"].([]any); ok {
			for _, s := range samples {
				sm, ok := s.(map[string]any)
				if !ok {
					continue
				}
				procs, _ := sm["processes"].([]any)
				foreignInSample := false
				for _, p := range procs {
					pm, ok := p.(map[string]any)
					if !ok {
						continue
					}
					if foreign, _ := pm["foreign"].(bool); foreign {
						foreignInSample = true
						if pid, ok := pm["pid"].(float64); ok && pid > 0 {
							pids = append(pids, uint32(pid))
						}
					}
				}
				if foreignInSample {
					intervals++
				}
			}
		}
	}
	if iso, ok := status["gpu_isolation"].(map[string]any); ok {
		parseIsoMap(iso)
	}
	if len(pids) == 0 && intervals == 0 && cap != nil {
		if raw, ok := cap.Files["cudaprof-isolation.json"]; ok && len(raw) > 0 {
			var iso map[string]any
			if json.Unmarshal(raw, &iso) == nil {
				parseIsoMap(iso)
			}
		}
	}
	return pids, intervals
}

func extractUnfinalizedChildPIDs(status map[string]any) []uint64 {
	seen := make(map[uint64]bool)
	var out []uint64
	add := func(pid uint64) {
		if pid > 0 && !seen[pid] {
			seen[pid] = true
			out = append(out, pid)
		}
	}
	if raw, ok := status["unfinalized_child_pids"].([]any); ok {
		for _, v := range raw {
			if f, ok := v.(float64); ok {
				add(uint64(f))
			}
		}
	}
	var targetPID uint64
	if f, ok := status["target_pid"].(float64); ok {
		targetPID = uint64(f)
	}
	if workers, ok := status["worker_generations"].([]any); ok {
		for _, w := range workers {
			wm, ok := w.(map[string]any)
			if !ok {
				continue
			}
			procF, _ := wm["process"].(float64)
			proc := uint64(procF)
			if proc == 0 || (targetPID != 0 && proc == targetPID) {
				continue
			}
			disp, _ := wm["disposition"].(string)
			finalized, _ := wm["finalized"].(bool)
			if !finalized && disp != "finalized" && disp != "no-cuda" && disp != "injection-failed" {
				add(proc)
			}
		}
	}
	slices.Sort(out)
	return out
}

func extractSystemInfo(status map[string]any, cap *obsprofcore.Capture) *cudaprof.SystemInfo {
	if status != nil {
		if raw, ok := status["system_info"]; ok && raw != nil {
			b, err := json.Marshal(raw)
			if err == nil {
				var info cudaprof.SystemInfo
				if json.Unmarshal(b, &info) == nil && (info.GPUName != "" || info.StartSMClockMHz > 0 || info.EndSMClockMHz > 0 || info.ThrottleReasonsBitmask != 0 || info.HostCPUContended || len(info.HostTopCPUProcs) > 0) {
					return &info
				}
			}
		}
	}
	if cap != nil {
		for _, name := range []string{"system-info.json", "system_info.json"} {
			if data, ok := cap.Files[name]; ok && len(data) > 0 {
				var info cudaprof.SystemInfo
				if json.Unmarshal(data, &info) == nil {
					return &info
				}
			}
		}
	}
	return nil
}

// extractPhaseReceiptClocks returns the SM clocks a capture read at its
// capture-range edges, both from one device: that device's reading at the
// first start edge that has one and at the last stop edge that has one.
// The device is the lowest-numbered one read at both a start and a stop
// edge, or failing that the lowest-numbered one read at either. Two
// devices never supply one edge each: a start from one and a stop from
// another would show a change that happened on neither. A clock is zero
// when its edge has no reading, and a reading of 0 MHz is none. Device is
// the chosen device's index and, when the capture records it, its name;
// ok reports whether either clock was read.
//
// A capture whose edges supply no clock may predate them and record the
// clocks as start_clocks.sm_mhz and end_clocks.sm_mhz instead. Those are
// returned then, either or both, with an empty device. The two forms are
// never mixed: any edge reading takes both clocks from the edges.
func extractPhaseReceiptClocks(status map[string]any) (start, end uint32, device string, ok bool) {
	raw, err := json.Marshal(status["phase_receipt"])
	if err != nil {
		return legacyPhaseReceiptClocks(status)
	}
	var receipt struct {
		Edges []struct {
			Edge string `json:"edge"`
			GPU  *struct {
				Devices []struct {
					Index      *uint32 `json:"index"`
					Name       string  `json:"name"`
					SMClockMHz *uint32 `json:"sm_clock_mhz"`
				} `json:"devices"`
			} `json:"gpu"`
		} `json:"edges"`
	}
	if json.Unmarshal(raw, &receipt) != nil {
		return legacyPhaseReceiptClocks(status)
	}
	type clocks struct {
		start, end uint32
		name       string
	}
	devices := make(map[uint32]*clocks)
	for _, e := range receipt.Edges {
		if e.GPU == nil || e.Edge != "start" && e.Edge != "stop" {
			continue
		}
		for i, d := range e.GPU.Devices {
			if d.SMClockMHz == nil || *d.SMClockMHz == 0 {
				continue
			}
			index := uint32(i)
			if d.Index != nil {
				index = *d.Index
			}
			c := devices[index]
			if c == nil {
				c = new(clocks)
				devices[index] = c
			}
			if c.name == "" {
				c.name = d.Name
			}
			switch e.Edge {
			case "start":
				if c.start == 0 {
					c.start = *d.SMClockMHz
				}
			case "stop":
				c.end = *d.SMClockMHz
			}
		}
	}
	var chosen *clocks
	for _, index := range slices.Sorted(maps.Keys(devices)) {
		c := devices[index]
		if chosen != nil && (c.start == 0 || c.end == 0) {
			continue
		}
		chosen = c
		device = fmt.Sprint(index)
		if c.name != "" {
			device += " (" + c.name + ")"
		}
		if c.start != 0 && c.end != 0 {
			break
		}
	}
	if chosen == nil {
		return legacyPhaseReceiptClocks(status)
	}
	return chosen.start, chosen.end, device, true
}

// legacyPhaseReceiptClocks returns the SM clocks of a phase receipt that
// records them as start_clocks.sm_mhz and end_clocks.sm_mhz, the form
// captures had before they recorded edges. The device is always empty:
// the form does not say which device was read. A clock is zero when its
// field is absent, and ok reports whether either clock was recorded.
func legacyPhaseReceiptClocks(status map[string]any) (start, end uint32, device string, ok bool) {
	pr, ok := status["phase_receipt"].(map[string]any)
	if !ok {
		return 0, 0, "", false
	}
	if sc, ok := pr["start_clocks"].(map[string]any); ok {
		if v, ok := sc["sm_mhz"].(float64); ok {
			start = uint32(v)
		}
	}
	if ec, ok := pr["end_clocks"].(map[string]any); ok {
		if v, ok := ec["sm_mhz"].(float64); ok {
			end = uint32(v)
		}
	}
	if start == 0 && end == 0 {
		return 0, 0, "", false
	}
	return start, end, "", true
}
func extractGPUTelemetryClocks(status map[string]any) (startMHz, endMHz, maxMHz uint32, throttleMask uint64, ok bool) {
	extractFrom := func(raw any) bool {
		gt, ok := raw.(map[string]any)
		if !ok {
			return false
		}
		devs, _ := gt["devices"].([]any)
		found := false
		for _, item := range devs {
			dm, ok := item.(map[string]any)
			if !ok {
				continue
			}
			if v, ok := dm["start_sm_clock_mhz"].(float64); ok && v > 0 && startMHz == 0 {
				startMHz = uint32(v)
				found = true
			}
			if v, ok := dm["end_sm_clock_mhz"].(float64); ok && v > 0 && endMHz == 0 {
				endMHz = uint32(v)
				found = true
			}
			if v, ok := dm["max_sm_clock_mhz"].(float64); ok && uint32(v) > maxMHz {
				maxMHz = uint32(v)
				found = true
			}
			if v, ok := dm["throttle_reasons_bitmask"].(float64); ok && v > 0 {
				throttleMask |= uint64(v)
				found = true
			}
		}
		return found
	}
	if pr, ok := status["phase_receipt"].(map[string]any); ok {
		if extractFrom(pr["gpu_telemetry"]) {
			return startMHz, endMHz, maxMHz, throttleMask, true
		}
	}
	if extractFrom(status["gpu_telemetry"]) {
		return startMHz, endMHz, maxMHz, throttleMask, true
	}
	return 0, 0, 0, 0, false
}
