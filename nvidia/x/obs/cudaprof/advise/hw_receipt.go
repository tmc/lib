package advise

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"
)

// HWReceiptFlag records one straggler detection flag from a gpustraggler v1 receipt.
type HWReceiptFlag struct {
	Workload  string  `json:"workload"`
	Reason    string  `json:"reason"`
	P90Pct    float64 `json:"p90_pct,omitempty"`
	ModifiedZ float64 `json:"modified_z,omitempty"`
	Detail    string  `json:"detail,omitempty"`
}

// HWGPUReceipt summarizes one GPU's hardware baseline measurements and verdicts
// parsed from a gpustraggler -json (version 1) receipt.
type HWGPUReceipt struct {
	Source         string          `json:"source,omitempty"`
	Node           string          `json:"node"`
	GPU            int             `json:"gpu"`
	Name           string          `json:"name,omitempty"`
	UUID           string          `json:"uuid,omitempty"`
	PCIBusID       string          `json:"pci_bus_id,omitempty"`
	StepTFLOPS     float64         `json:"step_tflops,omitempty"`
	MatmulTFLOPS   float64         `json:"matmul_tflops,omitempty"`
	CopyGBs        float64         `json:"copy_gbs,omitempty"`
	StreamGBs      float64         `json:"stream_gbs,omitempty"`
	PowerCappedPct float64         `json:"power_capped_pct,omitempty"`
	OtherLimits    []string        `json:"other_limits,omitempty"`
	Slow           bool            `json:"slow,omitempty"`
	Unsteady       bool            `json:"unsteady,omitempty"`
	PowerCapped    bool            `json:"power_capped,omitempty"`
	Throttled      bool            `json:"throttled,omitempty"`
	Verdict        string          `json:"verdict"`
	Flags          []HWReceiptFlag `json:"flags,omitempty"`
}

// Key returns the canonical node:gpu identifier for this GPU.
func (g HWGPUReceipt) Key() string {
	return fmt.Sprintf("%s:%d", g.Node, g.GPU)
}

// HWStragglerCorrelation joins observed trace straggler ranks against the
// gpustraggler hardware baseline receipts.
type HWStragglerCorrelation struct {
	Status         string   `json:"status"`
	Detail         string   `json:"detail"`
	MatchedRanks   []string `json:"matched_ranks,omitempty"`
	UnmatchedRanks []string `json:"unmatched_ranks,omitempty"`
}

// HWBaselineSummary aggregates one or more gpustraggler v1 receipts for fleet
// and gate reporting.
type HWBaselineSummary struct {
	Sources          []string                `json:"sources,omitempty"`
	GPUCount         int                     `json:"gpu_count"`
	SlowCount        int                     `json:"slow_count"`
	PowerCappedCount int                     `json:"power_capped_count"`
	ThrottledCount   int                     `json:"throttled_count"`
	UnsteadyCount    int                     `json:"unsteady_count"`
	Healthy          bool                    `json:"healthy"`
	Verdict          string                  `json:"verdict"`
	GPUs             []HWGPUReceipt          `json:"gpus"`
	Correlation      *HWStragglerCorrelation `json:"correlation,omitempty"`
}

// HasHardwareStraggler reports whether any GPU in the baseline receipt was
// flagged as slow, power-capped, or otherwise hardware-throttled.
func (h *HWBaselineSummary) HasHardwareStraggler() bool {
	if h == nil {
		return false
	}
	return h.SlowCount > 0 || h.PowerCappedCount > 0 || h.ThrottledCount > 0
}

// ShortMetrics returns a compact single-line summary of GPU throughput for gate tables.
func (h *HWBaselineSummary) ShortMetrics() string {
	if h == nil || len(h.GPUs) == 0 {
		return "-"
	}
	var matmuls, copies, streams []float64
	for _, g := range h.GPUs {
		if g.MatmulTFLOPS > 0 {
			matmuls = append(matmuls, g.MatmulTFLOPS)
		}
		if g.CopyGBs > 0 {
			copies = append(copies, g.CopyGBs)
		}
		if g.StreamGBs > 0 {
			streams = append(streams, g.StreamGBs)
		}
	}
	var parts []string
	parts = append(parts, fmt.Sprintf("%d GPU", h.GPUCount))
	if len(matmuls) > 0 {
		parts = append(parts, fmt.Sprintf("matmul %.1f TF", medianFloat64(matmuls)))
	}
	if len(copies) > 0 {
		parts = append(parts, fmt.Sprintf("copy %.1f GB/s", medianFloat64(copies)))
	} else if len(streams) > 0 {
		parts = append(parts, fmt.Sprintf("stream %.1f GB/s", medianFloat64(streams)))
	}
	return strings.Join(parts, " · ")
}

// GateDetail returns a human-readable detail string for cudaprof gate.
func (h *HWBaselineSummary) GateDetail() string {
	if h == nil {
		return "no gpustraggler -hw-receipt provided"
	}
	if h.HasHardwareStraggler() {
		var bad []string
		for _, g := range h.GPUs {
			if g.Slow || g.PowerCapped || g.Throttled {
				var reasons []string
				if g.Slow {
					reasons = append(reasons, "slow")
				}
				if g.PowerCapped {
					reasons = append(reasons, fmt.Sprintf("power_capped=%.1f%%", g.PowerCappedPct))
				}
				if len(g.OtherLimits) > 0 {
					reasons = append(reasons, "limits="+strings.Join(g.OtherLimits, ","))
				}
				bad = append(bad, fmt.Sprintf("%s (%s)", g.Key(), strings.Join(reasons, ", ")))
			}
		}
		return fmt.Sprintf("hardware straggler/throttling in receipt: %s", strings.Join(bad, "; "))
	}
	if h.UnsteadyCount > 0 {
		var notes []string
		for _, g := range h.GPUs {
			for _, f := range g.Flags {
				if f.Reason == "unsteady" {
					notes = append(notes, fmt.Sprintf("%s %s unsteady (+%.2f%%)", g.Key(), f.Workload, f.P90Pct))
				}
			}
		}
		if len(notes) > 0 {
			return fmt.Sprintf("no slow/power-capped GPUs (%d unsteady: %s)", h.UnsteadyCount, strings.Join(notes, "; "))
		}
		return fmt.Sprintf("no slow/power-capped GPUs (%d unsteady)", h.UnsteadyCount)
	}
	return fmt.Sprintf("all %d GPU(s) healthy (no slow or power-capped GPUs)", h.GPUCount)
}

// Table renders the hardware baseline summary as an aligned plain-text section.
func (h *HWBaselineSummary) Table() string {
	if h == nil {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "Hardware Baseline (gpustraggler): %s (%d GPU(s)", h.Verdict, h.GPUCount)
	if h.SlowCount > 0 {
		fmt.Fprintf(&sb, ", %d slow", h.SlowCount)
	}
	if h.PowerCappedCount > 0 {
		fmt.Fprintf(&sb, ", %d power-capped", h.PowerCappedCount)
	}
	if h.UnsteadyCount > 0 {
		fmt.Fprintf(&sb, ", %d unsteady", h.UnsteadyCount)
	}
	sb.WriteString(")\n")
	if h.Correlation != nil {
		fmt.Fprintf(&sb, "Straggler correlation: %s -- %s\n", h.Correlation.Status, h.Correlation.Detail)
	}
	tw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "DEVICE\tMODEL\tMATMUL (TF)\tCOPY (GB/s)\tSTREAM (GB/s)\tPOWER-CAP%\tVERDICT\tFLAGS")
	for _, g := range h.GPUs {
		model := g.Name
		if model == "" {
			model = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%.1f%%\t%s\t%s\n",
			g.Key(),
			model,
			fmtHWRate(g.MatmulTFLOPS),
			fmtHWRate(g.CopyGBs),
			fmtHWRate(g.StreamGBs),
			g.PowerCappedPct,
			g.Verdict,
			formatHWFlags(g.Flags, g.OtherLimits),
		)
	}
	tw.Flush()
	return sb.String()
}

func fmtHWRate(v float64) string {
	if v <= 0 {
		return "-"
	}
	return fmt.Sprintf("%.1f", v)
}

func formatHWFlags(flags []HWReceiptFlag, limits []string) string {
	var parts []string
	for _, f := range flags {
		if f.P90Pct > 0 {
			parts = append(parts, fmt.Sprintf("%s:%s(+%.1f%%)", f.Workload, f.Reason, f.P90Pct))
		} else {
			parts = append(parts, fmt.Sprintf("%s:%s", f.Workload, f.Reason))
		}
	}
	for _, lim := range limits {
		parts = append(parts, "limit:"+lim)
	}
	if len(parts) == 0 {
		return "-"
	}
	return strings.Join(parts, ", ")
}

// CorrelateStragglers returns a copy of h annotated with correlation between
// observed fleet straggler ranks and slow/throttled GPUs in the receipt.
func (h *HWBaselineSummary) CorrelateStragglers(stragglers []StragglerCount) *HWBaselineSummary {
	if h == nil {
		return nil
	}
	cp := *h
	cp.GPUs = append([]HWGPUReceipt(nil), h.GPUs...)

	var observed []string
	seenObs := make(map[string]bool)
	for _, s := range stragglers {
		r := strings.TrimSpace(s.Rank)
		if r == "" || r == "(none)" || seenObs[r] {
			continue
		}
		seenObs[r] = true
		observed = append(observed, r)
	}

	var badGPUs []HWGPUReceipt
	for _, g := range cp.GPUs {
		if g.Slow || g.PowerCapped || g.Throttled {
			badGPUs = append(badGPUs, g)
		}
	}

	if len(observed) == 0 {
		if len(badGPUs) > 0 {
			keys := make([]string, len(badGPUs))
			for i, g := range badGPUs {
				keys[i] = fmt.Sprintf("%s (%s)", g.Key(), g.Verdict)
			}
			cp.Correlation = &HWStragglerCorrelation{
				Status: "hardware-degraded",
				Detail: fmt.Sprintf("no trace straggler rank observed, but receipt flags slow/throttled GPU(s): %s", strings.Join(keys, ", ")),
			}
		} else {
			detail := fmt.Sprintf("no trace straggler rank observed and all %d GPU(s) healthy in receipt", cp.GPUCount)
			if cp.UnsteadyCount > 0 {
				detail = fmt.Sprintf("no trace straggler rank observed; no slow/power-capped GPUs (%d unsteady)", cp.UnsteadyCount)
			}
			cp.Correlation = &HWStragglerCorrelation{
				Status: "healthy",
				Detail: detail,
			}
		}
		return &cp
	}

	if len(badGPUs) == 0 {
		cp.Correlation = &HWStragglerCorrelation{
			Status:         "software/host-straggler (hardware healthy)",
			Detail:         fmt.Sprintf("trace straggler rank(s) %s occurred on healthy hardware baseline (%d GPU(s), 0 slow/throttled)", strings.Join(observed, ", "), cp.GPUCount),
			UnmatchedRanks: observed,
		}
		return &cp
	}

	var matched, unmatched, matchDesc []string
	for _, rank := range observed {
		if g, ok := matchRankToHWGPU(rank, badGPUs); ok {
			matched = append(matched, rank)
			matchDesc = append(matchDesc, fmt.Sprintf("%s -> %s (%s)", rank, g.Key(), g.Verdict))
		} else {
			unmatched = append(unmatched, rank)
		}
	}

	if len(matched) > 0 {
		detail := fmt.Sprintf("trace straggler correlates with slow/throttled GPU: %s", strings.Join(matchDesc, "; "))
		if len(unmatched) > 0 {
			detail += fmt.Sprintf(" (unmatched rank(s): %s)", strings.Join(unmatched, ", "))
		}
		cp.Correlation = &HWStragglerCorrelation{
			Status:         "hardware-correlated",
			Detail:         detail,
			MatchedRanks:   matched,
			UnmatchedRanks: unmatched,
		}
		return &cp
	}

	badKeys := make([]string, len(badGPUs))
	for i, g := range badGPUs {
		badKeys[i] = fmt.Sprintf("%s (%s)", g.Key(), g.Verdict)
	}
	cp.Correlation = &HWStragglerCorrelation{
		Status:         "hardware-degraded",
		Detail:         fmt.Sprintf("trace straggler rank(s) %s did not match flagged GPU index; receipt flags %s", strings.Join(observed, ", "), strings.Join(badKeys, ", ")),
		UnmatchedRanks: unmatched,
	}
	return &cp
}

var hwTrailingIndexRE = regexp.MustCompile(`(\d+)$`)

func matchRankToHWGPU(rank string, gpus []HWGPUReceipt) (HWGPUReceipt, bool) {
	// 1. Exact node:gpu match.
	for _, g := range gpus {
		if strings.EqualFold(rank, g.Key()) {
			return g, true
		}
	}
	// 2. Trailing numeric rank/GPU index (e.g., TP2, rank-2, gpu2, 2).
	m := hwTrailingIndexRE.FindStringSubmatch(rank)
	if m == nil {
		return HWGPUReceipt{}, false
	}
	idx, err := strconv.Atoi(m[1])
	if err != nil {
		return HWGPUReceipt{}, false
	}
	// If rank includes a "node:idx" prefix, require node to match.
	if colon := strings.LastIndex(rank, ":"); colon > 0 {
		nodePrefix := rank[:colon]
		for _, g := range gpus {
			if g.GPU == idx && strings.EqualFold(g.Node, nodePrefix) {
				return g, true
			}
		}
		return HWGPUReceipt{}, false
	}
	for _, g := range gpus {
		if g.GPU == idx {
			return g, true
		}
	}
	return HWGPUReceipt{}, false
}

// LoadHWBaseline reads and parses one or more gpustraggler -json receipt files.
func LoadHWBaseline(paths []string) (*HWBaselineSummary, error) {
	if len(paths) == 0 {
		return nil, nil
	}
	var allGPUs []HWGPUReceipt
	sources := make([]string, 0, len(paths))
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			return nil, fmt.Errorf("hw receipt %s: %w", p, err)
		}
		gpus, err := ParseHWReceipt(data, filepath.Base(p))
		if err != nil {
			return nil, fmt.Errorf("hw receipt %s: %w", p, err)
		}
		sources = append(sources, p)
		allGPUs = append(allGPUs, gpus...)
	}
	return SummarizeHWReceipts(sources, allGPUs), nil
}

// SummarizeHWReceipts aggregates parsed per-GPU receipts into an [HWBaselineSummary].
func SummarizeHWReceipts(sources []string, gpus []HWGPUReceipt) *HWBaselineSummary {
	sorted := append([]HWGPUReceipt(nil), gpus...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Node != sorted[j].Node {
			return sorted[i].Node < sorted[j].Node
		}
		if sorted[i].GPU != sorted[j].GPU {
			return sorted[i].GPU < sorted[j].GPU
		}
		return sorted[i].Source < sorted[j].Source
	})

	sum := &HWBaselineSummary{
		Sources:  append([]string(nil), sources...),
		GPUCount: len(sorted),
		GPUs:     sorted,
	}
	for _, g := range sorted {
		if g.Slow {
			sum.SlowCount++
		}
		if g.PowerCapped {
			sum.PowerCappedCount++
		}
		if g.Throttled {
			sum.ThrottledCount++
		}
		if g.Unsteady {
			sum.UnsteadyCount++
		}
	}
	sum.Healthy = sum.SlowCount == 0 && sum.ThrottledCount == 0
	sum.Verdict = hwBaselineVerdict(sum)
	return sum
}

func hwBaselineVerdict(sum *HWBaselineSummary) string {
	var bad []string
	if sum.SlowCount > 0 {
		bad = append(bad, "slow")
	}
	if sum.PowerCappedCount > 0 {
		bad = append(bad, "power_capped")
	} else if sum.ThrottledCount > 0 {
		bad = append(bad, "throttled")
	}
	if len(bad) > 0 {
		return strings.Join(bad, "+")
	}
	if sum.UnsteadyCount > 0 {
		return "healthy (unsteady)"
	}
	return "healthy"
}

// hwSnapshotV1 mirrors gpustraggler's JSONSnapshot (version 1) without
// importing nvidia/x/obs/straggler.
type hwSnapshotV1 struct {
	Version int           `json:"version"`
	Runs    []hwGPURunV1  `json:"runs"`
	Report  *hwReportV1   `json:"report,omitempty"`
}

type hwDeviceV1 struct {
	Node     string `json:"node"`
	GPU      int    `json:"gpu"`
	Name     string `json:"name,omitempty"`
	UUID     string `json:"uuid,omitempty"`
	PCIBusID string `json:"pci_bus_id,omitempty"`
}

type hwWindowV1 struct {
	DurationMS   float64 `json:"duration_ms"`
	Rate         float64 `json:"rate"`
	PowerCapped  bool    `json:"power_capped,omitempty"`
	ThrottleMask uint64  `json:"throttle_mask,omitempty"`
}

type hwGPURunV1 struct {
	Device   hwDeviceV1   `json:"device"`
	Workload string       `json:"workload"`
	Windows  []hwWindowV1 `json:"windows"`
}

type hwWorkloadStatsV1 struct {
	Workload       string   `json:"workload"`
	WindowCount    int      `json:"window_count"`
	MedianRate     float64  `json:"median_rate"`
	SlowPct        float64  `json:"slow_pct"`
	UnsteadyPct    float64  `json:"unsteady_pct"`
	PowerCappedPct float64  `json:"power_capped_pct,omitempty"`
	ThrottleMask   uint64   `json:"throttle_mask,omitempty"`
	OtherLimits    []string `json:"other_limits,omitempty"`
}

type hwFlaggedGPUV1 struct {
	Device    hwDeviceV1 `json:"device"`
	Workload  string     `json:"workload"`
	Reason    string     `json:"reason"`
	P90Pct    float64    `json:"p90_pct"`
	ModifiedZ float64    `json:"modified_z"`
	Detail    string     `json:"detail,omitempty"`
}

type hwFlaggedNodeV1 struct {
	Node      string  `json:"node"`
	Workload  string  `json:"workload"`
	P90Pct    float64 `json:"p90_pct"`
	ModifiedZ float64 `json:"modified_z"`
	Detail    string  `json:"detail,omitempty"`
}

type hwGPUSummaryV1 struct {
	Device    hwDeviceV1                   `json:"device"`
	Workloads map[string]hwWorkloadStatsV1 `json:"workloads"`
	Flags     []hwFlaggedGPUV1             `json:"flags,omitempty"`
}

type hwReportV1 struct {
	GPUs         []hwGPUSummaryV1  `json:"gpus"`
	FlaggedGPUs  []hwFlaggedGPUV1  `json:"flagged_gpus,omitempty"`
	FlaggedNodes []hwFlaggedNodeV1 `json:"flagged_nodes,omitempty"`
}

// ParseHWReceipt decodes one gpustraggler -json (version 1) payload into
// per-GPU receipt summaries.
func ParseHWReceipt(data []byte, source string) ([]HWGPUReceipt, error) {
	if len(strings.TrimSpace(string(data))) == 0 {
		return nil, fmt.Errorf("empty receipt")
	}
	var snap hwSnapshotV1
	if err := json.Unmarshal(data, &snap); err != nil {
		return nil, fmt.Errorf("invalid JSON: %w", err)
	}
	if snap.Version != 1 {
		return nil, fmt.Errorf("unsupported version %d (want 1)", snap.Version)
	}
	if len(snap.Runs) == 0 && (snap.Report == nil || len(snap.Report.GPUs) == 0) {
		return nil, fmt.Errorf("receipt contains no runs or report GPUs")
	}

	type gpuAccum struct {
		rec        HWGPUReceipt
		limitSet   map[string]bool
		flagSeen   map[string]bool
		runRates   map[string][]float64
		runCapped  map[string]int
		runWindows map[string]int
	}
	byKey := make(map[string]*gpuAccum)
	getOrInit := func(dev hwDeviceV1) *gpuAccum {
		key := fmt.Sprintf("%s:%d", dev.Node, dev.GPU)
		a, ok := byKey[key]
		if !ok {
			a = &gpuAccum{
				rec: HWGPUReceipt{
					Source:   source,
					Node:     dev.Node,
					GPU:      dev.GPU,
					Name:     dev.Name,
					UUID:     dev.UUID,
					PCIBusID: dev.PCIBusID,
				},
				limitSet:   make(map[string]bool),
				flagSeen:   make(map[string]bool),
				runRates:   make(map[string][]float64),
				runCapped:  make(map[string]int),
				runWindows: make(map[string]int),
			}
			byKey[key] = a
		} else {
			if a.rec.Name == "" {
				a.rec.Name = dev.Name
			}
			if a.rec.UUID == "" {
				a.rec.UUID = dev.UUID
			}
			if a.rec.PCIBusID == "" {
				a.rec.PCIBusID = dev.PCIBusID
			}
		}
		return a
	}

	addFlag := func(a *gpuAccum, f HWReceiptFlag) {
		fk := f.Workload + "|" + f.Reason
		if a.flagSeen[fk] {
			return
		}
		a.flagSeen[fk] = true
		a.rec.Flags = append(a.rec.Flags, f)
		switch f.Reason {
		case "slow", "slow_node":
			a.rec.Slow = true
		case "unsteady":
			a.rec.Unsteady = true
		}
	}

	// 1. Collect raw run windows (fallback if report is absent, and supplements missing rates/power-cap).
	for _, run := range snap.Runs {
		a := getOrInit(run.Device)
		wl := strings.ToLower(strings.TrimSpace(run.Workload))
		for _, w := range run.Windows {
			if w.Rate > 0 {
				a.runRates[wl] = append(a.runRates[wl], w.Rate)
			}
			a.runWindows[wl]++
			if w.PowerCapped {
				a.runCapped[wl]++
			}
			for _, lim := range decodeHWThrottleLimits(w.ThrottleMask) {
				a.limitSet[lim] = true
			}
		}
	}

	// 2. Apply analyzed report section if present.
	if snap.Report != nil {
		for _, g := range snap.Report.GPUs {
			a := getOrInit(g.Device)
			for wlKey, st := range g.Workloads {
				wl := strings.ToLower(strings.TrimSpace(st.Workload))
				if wl == "" {
					wl = strings.ToLower(strings.TrimSpace(wlKey))
				}
				setHWWorkloadRate(&a.rec, wl, st.MedianRate)
				if st.PowerCappedPct > a.rec.PowerCappedPct {
					a.rec.PowerCappedPct = st.PowerCappedPct
				}
				for _, lim := range st.OtherLimits {
					if lim != "" {
						a.limitSet[lim] = true
					}
				}
				for _, lim := range decodeHWThrottleLimits(st.ThrottleMask) {
					a.limitSet[lim] = true
				}
			}
			for _, f := range g.Flags {
				addFlag(a, HWReceiptFlag{
					Workload:  f.Workload,
					Reason:    f.Reason,
					P90Pct:    f.P90Pct,
					ModifiedZ: f.ModifiedZ,
					Detail:    f.Detail,
				})
			}
		}
		for _, f := range snap.Report.FlaggedGPUs {
			a := getOrInit(f.Device)
			addFlag(a, HWReceiptFlag{
				Workload:  f.Workload,
				Reason:    f.Reason,
				P90Pct:    f.P90Pct,
				ModifiedZ: f.ModifiedZ,
				Detail:    f.Detail,
			})
		}
		for _, fn := range snap.Report.FlaggedNodes {
			for _, a := range byKey {
				if a.rec.Node == fn.Node {
					addFlag(a, HWReceiptFlag{
						Workload:  fn.Workload,
						Reason:    "slow_node",
						P90Pct:    fn.P90Pct,
						ModifiedZ: fn.ModifiedZ,
						Detail:    fn.Detail,
					})
				}
			}
		}
	}

	// 3. Fill any missing workload rates or power-cap percentages from raw runs and finalize verdicts.
	out := make([]HWGPUReceipt, 0, len(byKey))
	for _, a := range byKey {
		for wl, rates := range a.runRates {
			if len(rates) > 0 && getHWWorkloadRate(a.rec, wl) == 0 {
				setHWWorkloadRate(&a.rec, wl, medianFloat64(rates))
			}
		}
		if snap.Report == nil {
			for wl, nWin := range a.runWindows {
				if nWin > 0 && a.runCapped[wl] > 0 {
					pct := float64(a.runCapped[wl]) / float64(nWin) * 100
					if pct > a.rec.PowerCappedPct {
						a.rec.PowerCappedPct = pct
					}
				}
			}
		}
		if len(a.limitSet) > 0 {
			limits := make([]string, 0, len(a.limitSet))
			for lim := range a.limitSet {
				limits = append(limits, lim)
			}
			sort.Strings(limits)
			a.rec.OtherLimits = limits
		}
		a.rec.PowerCapped = a.rec.PowerCappedPct > 0
		a.rec.Throttled = a.rec.PowerCapped || len(a.rec.OtherLimits) > 0
		a.rec.Verdict = hwGPUVerdict(a.rec)
		sort.Slice(a.rec.Flags, func(i, j int) bool {
			if a.rec.Flags[i].Workload != a.rec.Flags[j].Workload {
				return a.rec.Flags[i].Workload < a.rec.Flags[j].Workload
			}
			return a.rec.Flags[i].Reason < a.rec.Flags[j].Reason
		})
		out = append(out, a.rec)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Node != out[j].Node {
			return out[i].Node < out[j].Node
		}
		return out[i].GPU < out[j].GPU
	})
	return out, nil
}

func setHWWorkloadRate(rec *HWGPUReceipt, wl string, rate float64) {
	if rate <= 0 {
		return
	}
	switch wl {
	case "step":
		rec.StepTFLOPS = rate
	case "matmul":
		rec.MatmulTFLOPS = rate
	case "copy":
		rec.CopyGBs = rate
	case "stream":
		rec.StreamGBs = rate
	}
}

func getHWWorkloadRate(rec HWGPUReceipt, wl string) float64 {
	switch wl {
	case "step":
		return rec.StepTFLOPS
	case "matmul":
		return rec.MatmulTFLOPS
	case "copy":
		return rec.CopyGBs
	case "stream":
		return rec.StreamGBs
	default:
		return 0
	}
}

func hwGPUVerdict(g HWGPUReceipt) string {
	var parts []string
	if g.Slow {
		parts = append(parts, "slow")
	}
	if g.PowerCapped {
		parts = append(parts, "power_capped")
	} else if g.Throttled {
		parts = append(parts, "throttled")
	}
	if len(parts) > 0 {
		return strings.Join(parts, "+")
	}
	if g.Unsteady {
		return "unsteady"
	}
	return "healthy"
}

// decodeHWThrottleLimits decodes non-benign, non-sw-power-cap NVML throttle bits.
func decodeHWThrottleLimits(mask uint64) []string {
	if mask == 0 {
		return nil
	}
	bits := []struct {
		bit  uint64
		name string
	}{
		{0x08, "hw_slowdown"},
		{0x10, "sync_boost"},
		{0x20, "sw_thermal"},
		{0x40, "hw_thermal"},
		{0x80, "hw_power_brake"},
	}
	var out []string
	for _, b := range bits {
		if mask&b.bit != 0 {
			out = append(out, b.name)
		}
	}
	return out
}
