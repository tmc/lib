package parity

import (
	"cmp"
	"encoding/json"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	// nvmlSwPowerCapBit mirrors NVML_CLOCKS_THROTTLE_REASON_SW_POWER_CAP (0x04).
	nvmlSwPowerCapBit = 1 << 2
	maxTopAllocs      = 8
)

// SnapshotOptions configures SnapshotFromCapture.
type SnapshotOptions struct {
	Label             string
	CaptureSHA256     string
	BinarySHA256      string
	PromptSHA256      string
	GitSHA            string
	GitDirty          bool
	OverrideFlags     []string
	UnifiedMemory     *bool    // nil => auto-detect from SystemInfo / UM records
	MemFloorGiB       *float64 // nil => default (8.0 on UM, 0 on discrete)
	ProcessWallMS     *float64
	ParityReceipt     *Receipt
	AllowMTimeOnly    bool
	ClockTolerancePct float64
	Memory            *diff.MemoryInput // optional external /proc sample (e.g. MemSampler)
}

// captureStatusDoc mirrors the subset of capture-status.json read by SnapshotFromCapture.
type captureStatusDoc struct {
	Status struct {
		CollectorFinalized     bool             `json:"collector_finalized"`
		RunCompleteness        string           `json:"run_completeness"`
		DroppedRecords         uint64           `json:"dropped_records"`
		UnqualifiedGenerations uint64           `json:"unqualified_generations"`
		Diagnostic             bool             `json:"diagnostic"`
		DiagnosticKnobs        []string         `json:"diagnostic_knobs"`
		Isolation              *cudaprof.Result `json:"gpu_isolation"`
		GPUTelemetry           *struct {
			SampleCount         int      `json:"sample_count"`
			SampleIntervalNanos uint64   `json:"sample_interval_nanos"`
			Throttled           bool     `json:"throttled"`
			ThrottleReasons     []string `json:"throttle_reasons"`
			Devices             []struct {
				StartSMClockMHz        *uint32  `json:"start_sm_clock_mhz"`
				EndSMClockMHz          *uint32  `json:"end_sm_clock_mhz"`
				MinSMClockMHz          *uint32  `json:"min_sm_clock_mhz"`
				MaxSMClockMHz          *uint32  `json:"max_sm_clock_mhz"`
				ThrottleReasonsBitmask uint64   `json:"throttle_reasons_bitmask"`
				ThrottleReasons        []string `json:"throttle_reasons"`
				Throttled              bool     `json:"throttled"`
				ThrottleSamples        int      `json:"throttle_samples"`
			} `json:"devices"`
		} `json:"gpu_telemetry"`
	} `json:"status"`
}

// SnapshotFromCapture maps a real cudaprof.Capture and optional receipt/overrides
// into a pure diff.Snapshot. Missing signals remain explicitly StatusUnmeasured;
// no zero values are invented for uncollected streams.
func SnapshotFromCapture(cap *cudaprof.Capture, opts SnapshotOptions) *diff.Snapshot {
	snap := &diff.Snapshot{
		Label:         opts.Label,
		CaptureSHA256: opts.CaptureSHA256,
		BinarySHA256:  opts.BinarySHA256,
		PromptSHA256:  opts.PromptSHA256,
		GitSHA:        opts.GitSHA,
		GitDirty:      opts.GitDirty,
		OverrideFlags: slices.Clone(opts.OverrideFlags),
		Telemetry: diff.TelemetryInput{
			Status:            diff.StatusUnmeasured,
			ClockTolerancePct: opts.ClockTolerancePct,
			HowToMeasure:      "capture with --preset=parity and verify collector Finalize()",
		},
		Memory: diff.MemoryInput{
			MinMemAvailStatus: diff.StatusUnmeasured,
			RssFileStatus:     diff.StatusUnmeasured,
			MajFltStatus:      diff.StatusUnmeasured,
			TopAllocsStatus:   diff.StatusUnmeasured,
			HowToMeasure:      "capture with --preset=parity and sample /proc/meminfo MemAvailable",
		},
	}
	if opts.MemFloorGiB != nil {
		v := *opts.MemFloorGiB
		snap.MemFloorGiB = &v
	}
	if opts.ProcessWallMS != nil {
		v := *opts.ProcessWallMS
		snap.ProcessWallMS = &v
	}
	if opts.ParityReceipt != nil {
		snap.GitSHA = orDefault(snap.GitSHA, opts.ParityReceipt.GitSHA)
		snap.GitDirty = snap.GitDirty || opts.ParityReceipt.GitDirty
		for _, f := range opts.ParityReceipt.OverrideFlags {
			if f != "" && !slices.Contains(snap.OverrideFlags, f) {
				snap.OverrideFlags = append(snap.OverrideFlags, f)
			}
		}
		if snap.ProcessWallMS == nil && opts.ParityReceipt.ProcessWallMS > 0 {
			v := opts.ParityReceipt.ProcessWallMS
			snap.ProcessWallMS = &v
		}
	}
	if opts.Memory != nil {
		mergeMemory(&snap.Memory, *opts.Memory)
	}
	if cap == nil {
		if opts.UnifiedMemory != nil {
			snap.UnifiedMemory = *opts.UnifiedMemory
		}
		snap.Parity = buildParityInput(opts, snap)
		return snap
	}

	if cap.Identity != nil {
		snap.Label = orDefault(snap.Label, cap.Identity.WorkloadName)
		snap.PromptSHA256 = orDefault(snap.PromptSHA256, cap.Identity.TokensHash)
		snap.GitSHA = orDefault(snap.GitSHA, cap.Identity.Revision)
	}
	if cap.SystemInfo != nil {
		snap.GitSHA = orDefault(snap.GitSHA, cap.SystemInfo.GitCommit)
		snap.GitDirty = snap.GitDirty || cap.SystemInfo.GitDirty
	}

	var st captureStatusDoc
	hasStatus := readCaptureStatus(cap, &st)

	var recs timeline.Records
	hasJournal := false
	if journals, err := timeline.PartialJournals(cap); err == nil && len(journals) > 0 {
		if decoded, err := timeline.Decode(journals, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes); err == nil {
			recs = decoded
			hasJournal = true
		}
	}

	if opts.UnifiedMemory != nil {
		snap.UnifiedMemory = *opts.UnifiedMemory
	} else {
		snap.UnifiedMemory = isUnifiedMemorySystem(cap.SystemInfo) || len(recs.UnifiedMemory) > 0
	}

	populateTelemetry(&snap.Telemetry, cap.SystemInfo, &st, hasStatus, &recs, hasJournal)
	populateMemory(&snap.Memory, cap, &recs, hasJournal)

	sassMap := extractSASSProfiles(cap)
	srcMap := extractProfileSources(cap.Profile)

	if hasJournal && len(recs.Activities) > 0 {
		defaultPhase := "capture"
		if cap.Identity != nil && cap.Identity.Phase != "" {
			defaultPhase = cap.Identity.Phase
		}
		snap.WholeWallMS = wholeActivityWallMS(recs.Activities)
		snap.Phases, snap.Ops = buildPhasesAndOps(&recs, defaultPhase, sassMap, srcMap)
	} else if cap.Profile != nil {
		defaultPhase := "capture"
		if cap.Identity != nil && cap.Identity.Phase != "" {
			defaultPhase = cap.Identity.Phase
		}
		snap.Phases, snap.Ops = buildFromProfile(cap.Profile, defaultPhase, sassMap, srcMap)
	}

	snap.Parity = buildParityInput(opts, snap)
	return snap
}

func buildParityInput(opts SnapshotOptions, snap *diff.Snapshot) *diff.ParityInput {
	if opts.ParityReceipt != nil {
		return ValidateReceipt(opts.ParityReceipt, snap.BinarySHA256, snap.PromptSHA256, snap.CaptureSHA256, !opts.AllowMTimeOnly)
	}
	return &diff.ParityInput{
		Status:       diff.StatusUnmeasured,
		FirstDiffPos: -1,
		Detail:       "no parity receipt attached",
		HowToMeasure: "attach hash-bound parity.Receipt via --parity-receipt",
	}
}

func readCaptureStatus(cap *cudaprof.Capture, dst *captureStatusDoc) bool {
	if cap == nil || len(cap.Files) == 0 {
		return false
	}
	raw, ok := cap.Files["capture-status.json"]
	if !ok || len(raw) == 0 {
		return false
	}
	return json.Unmarshal(raw, dst) == nil
}

func isUnifiedMemorySystem(si *cudaprof.SystemInfo) bool {
	if si == nil {
		return false
	}
	s := strings.ToLower(si.GPUName + " " + si.SMArch)
	for _, tok := range []string{"gb10", "gh200", "grace", "tegra", "orin", "thor", "sm_121"} {
		if strings.Contains(s, tok) {
			return true
		}
	}
	return false
}

func populateTelemetry(t *diff.TelemetryInput, si *cudaprof.SystemInfo, st *captureStatusDoc, hasStatus bool, recs *timeline.Records, hasJournal bool) {
	if !hasStatus && si == nil && !hasJournal {
		return
	}
	t.Status = diff.StatusMeasured
	t.HowToMeasure = ""

	if hasStatus {
		fin := st.Status.CollectorFinalized && st.Status.RunCompleteness != "failed"
		t.CollectorFinalized = &fin
		if st.Status.DroppedRecords > 0 {
			t.InteriorGaps += int(min(st.Status.DroppedRecords, uint64(math.MaxInt32)))
		}
		if st.Status.UnqualifiedGenerations > 0 {
			t.InteriorGaps += int(min(st.Status.UnqualifiedGenerations, uint64(math.MaxInt32)))
		}
		if st.Status.Diagnostic {
			t.ObserverDistorted = true
			if len(st.Status.DiagnosticKnobs) > 0 {
				t.ObserverDetail = "diagnostic knobs active: " + strings.Join(st.Status.DiagnosticKnobs, ",")
			} else {
				t.ObserverDetail = "diagnostic capture mode active"
			}
		}
		if st.Status.Isolation != nil && st.Status.Isolation.Cotenants.State == cudaprof.CotenantsPresent {
			t.CotenantDetected = true
		}
		if gt := st.Status.GPUTelemetry; gt != nil {
			if hasSwPowerCap(gt.ThrottleReasons, 0) {
				t.SwPowerCapDeltaNS = max(t.SwPowerCapDeltaNS, 1)
			}
			for _, dev := range gt.Devices {
				if t.SMClockMHz == nil {
					if mhz, ok := meanClockMHz(dev.StartSMClockMHz, dev.EndSMClockMHz, dev.MinSMClockMHz, dev.MaxSMClockMHz); ok {
						t.SMClockMHz = &mhz
					}
				}
				if hasSwPowerCap(dev.ThrottleReasons, dev.ThrottleReasonsBitmask) {
					delta := int64(1)
					if dev.ThrottleSamples > 0 && gt.SampleIntervalNanos > 0 {
						delta = int64(dev.ThrottleSamples) * int64(gt.SampleIntervalNanos)
					}
					t.SwPowerCapDeltaNS = max(t.SwPowerCapDeltaNS, delta)
				}
			}
		}
	}

	if hasJournal && recs.UntimedKernels > 0 {
		t.InteriorGaps += recs.UntimedKernels
	}

	if si != nil {
		if t.SMClockMHz == nil {
			if mhz, ok := meanUint32Clock(si.StartSMClockMHz, si.EndSMClockMHz); ok {
				t.SMClockMHz = &mhz
			}
		}
		if si.ThrottleReasonsBitmask&nvmlSwPowerCapBit != 0 && t.SwPowerCapDeltaNS == 0 {
			t.SwPowerCapDeltaNS = 1
		}
	}
}

func hasSwPowerCap(reasons []string, bitmask uint64) bool {
	if bitmask&nvmlSwPowerCapBit != 0 {
		return true
	}
	for _, r := range reasons {
		if strings.Contains(strings.ToLower(r), "power_cap") || strings.Contains(strings.ToLower(r), "powercap") {
			return true
		}
	}
	return false
}

func meanClockMHz(start, end, minC, maxC *uint32) (float64, bool) {
	if start != nil && end != nil && (*start > 0 || *end > 0) {
		return float64(*start+*end) / 2.0, true
	}
	if start != nil && *start > 0 {
		return float64(*start), true
	}
	if end != nil && *end > 0 {
		return float64(*end), true
	}
	if minC != nil && maxC != nil && (*minC > 0 || *maxC > 0) {
		return float64(*minC+*maxC) / 2.0, true
	}
	return 0, false
}

func meanUint32Clock(a, b uint32) (float64, bool) {
	switch {
	case a > 0 && b > 0:
		return float64(a+b) / 2.0, true
	case a > 0:
		return float64(a), true
	case b > 0:
		return float64(b), true
	default:
		return 0, false
	}
}

func mergeMemory(dst *diff.MemoryInput, src diff.MemoryInput) {
	if src.MinMemAvailStatus == diff.StatusMeasured || src.MinMemAvailStatus == diff.StatusUnsupported {
		dst.MinMemAvailStatus, dst.MinMemAvailGiB = src.MinMemAvailStatus, src.MinMemAvailGiB
	}
	if src.RssFileStatus == diff.StatusMeasured || src.RssFileStatus == diff.StatusUnsupported {
		dst.RssFileStatus, dst.RssFileDeltaGiB = src.RssFileStatus, src.RssFileDeltaGiB
	}
	if src.MajFltStatus == diff.StatusMeasured || src.MajFltStatus == diff.StatusUnsupported {
		dst.MajFltStatus, dst.MajFlt = src.MajFltStatus, src.MajFlt
	}
	if src.TopAllocsStatus == diff.StatusMeasured || src.TopAllocsStatus == diff.StatusUnsupported {
		dst.TopAllocsStatus, dst.TopAllocs = src.TopAllocsStatus, slices.Clone(src.TopAllocs)
	}
	if src.HowToMeasure != "" {
		dst.HowToMeasure = src.HowToMeasure
	}
}

func populateMemory(m *diff.MemoryInput, cap *cudaprof.Capture, recs *timeline.Records, hasJournal bool) {
	// Check structured capture observations first (if any).
	for _, obs := range cap.Observations {
		switch strings.ToLower(obs.Availability) {
		case "collected", "measured", "available":
		default:
			continue
		}
		id := strings.ToLower(obs.DescriptorID)
		switch {
		case m.MinMemAvailStatus == diff.StatusUnmeasured && (id == "min_mem_avail_gib" || strings.HasSuffix(id, ".min_mem_avail_gib")):
			var v float64
			if json.Unmarshal(obs.Value, &v) == nil {
				m.MinMemAvailStatus, m.MinMemAvailGiB = diff.StatusMeasured, v
			}
		case m.RssFileStatus == diff.StatusUnmeasured && (id == "rss_file_delta_gib" || strings.HasSuffix(id, ".rss_file_delta_gib")):
			var v float64
			if json.Unmarshal(obs.Value, &v) == nil {
				m.RssFileStatus, m.RssFileDeltaGiB = diff.StatusMeasured, v
			}
		case m.MajFltStatus == diff.StatusUnmeasured && (id == "maj_flt" || strings.HasSuffix(id, ".maj_flt")):
			var v int64
			if json.Unmarshal(obs.Value, &v) == nil {
				m.MajFltStatus, m.MajFlt = diff.StatusMeasured, v
			}
		}
	}

	if !hasJournal {
		return
	}

	// Derive major page fault delta from host samples when available.
	if m.MajFltStatus == diff.StatusUnmeasured && len(recs.HostSamples) >= 2 {
		if delta, ok := hostSampleMajFltDelta(recs.HostSamples); ok {
			m.MajFltStatus, m.MajFlt = diff.StatusMeasured, delta
		}
	}

	// Derive top allocations from memory timeline events when available.
	if m.TopAllocsStatus == diff.StatusUnmeasured && len(recs.MemoryTimeline) > 0 {
		var allocs []diff.AllocSummary
		for _, ev := range recs.MemoryTimeline {
			if ev.Bytes == 0 || !isAllocEvent(ev) {
				continue
			}
			allocs = append(allocs, diff.AllocSummary{
				Label: cmp.Or(ev.NVTXRange, ev.AllocKind, ev.API, ev.Op),
				Bytes: int64(ev.Bytes),
			})
		}
		if len(allocs) > 0 {
			slices.SortFunc(allocs, func(a, b diff.AllocSummary) int {
				return cmp.Or(cmp.Compare(b.Bytes, a.Bytes), cmp.Compare(a.Label, b.Label))
			})
			m.TopAllocs = allocs[:min(len(allocs), maxTopAllocs)]
			m.TopAllocsStatus = diff.StatusMeasured
		}
	}
}

func hostSampleMajFltDelta(samples []timeline.HostSample) (int64, bool) {
	first := make(map[uint64]uint64)
	last := make(map[uint64]uint64)
	sorted := slices.Clone(samples)
	slices.SortFunc(sorted, func(a, b timeline.HostSample) int {
		return cmp.Or(cmp.Compare(a.Wall, b.Wall), cmp.Compare(a.Sample, b.Sample))
	})
	for _, s := range sorted {
		for _, th := range s.Threads {
			if _, seen := first[th.TID]; !seen {
				first[th.TID] = th.MajFlt
			}
			last[th.TID] = th.MajFlt
		}
	}
	if len(first) == 0 {
		return 0, false
	}
	var delta int64
	for tid, end := range last {
		if start := first[tid]; end >= start {
			delta += int64(end - start)
		}
	}
	return delta, true
}

func isAllocEvent(ev timeline.MemoryEvent) bool {
	op := strings.ToLower(ev.Op + " " + ev.API)
	if strings.Contains(op, "free") || strings.Contains(op, "unmap") || strings.Contains(op, "release") {
		return false
	}
	return strings.Contains(op, "alloc") || strings.Contains(op, "create") || strings.Contains(op, "map")
}

func extractSASSProfiles(cap *cudaprof.Capture) map[string]diff.SASSProfile {
	out := make(map[string]diff.SASSProfile)
	if cap == nil || len(cap.Files) == 0 {
		return out
	}
	seen := make(map[string]bool)
	parseFile := func(name string) {
		if name == "" || seen[name] {
			return
		}
		seen[name] = true
		data, ok := cap.Files[name]
		if !ok || len(data) == 0 {
			return
		}
		for _, st := range sasslint.ParseSASS(string(data)) {
			p := diff.ProfileSASS(st)
			if p.Status != diff.StatusMeasured {
				continue
			}
			if st.Kernel != "" {
				out[st.Kernel] = p
				if base := shortKernelName(st.Kernel); base != "" && base != st.Kernel {
					if _, exists := out[base]; !exists {
						out[base] = p
					}
				}
			}
		}
	}
	parseFile(cap.Code.SASS)
	for _, mod := range cap.Modules {
		parseFile(mod.Code.SASS)
	}
	for name := range cap.Files {
		if strings.HasSuffix(strings.ToLower(name), ".sass") {
			parseFile(name)
		}
	}
	return out
}

func lookupSASS(sassMap map[string]diff.SASSProfile, kernel string) diff.SASSProfile {
	if p, ok := sassMap[kernel]; ok {
		return p
	}
	if base := shortKernelName(kernel); base != "" {
		if p, ok := sassMap[base]; ok {
			return p
		}
	}
	return diff.SASSProfile{Status: diff.StatusUnmeasured}
}

func shortKernelName(name string) string {
	if idx := strings.IndexAny(name, "(< "); idx > 0 {
		return name[:idx]
	}
	return name
}

func extractProfileSources(prof *profile.Profile) map[string]string {
	out := make(map[string]string)
	if prof == nil {
		return out
	}
	for _, loc := range prof.Location {
		for _, line := range loc.Line {
			if line.Function == nil || line.Function.Name == "" || line.Function.Filename == "" {
				continue
			}
			src := line.Function.Filename
			if line.Line > 0 {
				src = src + ":" + itoa64(line.Line)
			}
			if _, exists := out[line.Function.Name]; !exists {
				out[line.Function.Name] = src
			}
		}
	}
	return out
}

func itoa64(v int64) string {
	if v == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	neg := v < 0
	if neg {
		v = -v
	}
	for v > 0 {
		i--
		buf[i] = byte('0' + v%10)
		v /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

func wholeActivityWallMS(acts []timeline.Activity) *float64 {
	var minS, maxE int64
	found := false
	for _, a := range acts {
		if a.End <= a.Start {
			continue
		}
		if !found {
			minS, maxE, found = a.Start, a.End, true
			continue
		}
		minS = min(minS, a.Start)
		maxE = max(maxE, a.End)
	}
	if !found || maxE <= minS {
		return nil
	}
	v := float64(maxE-minS) / 1e6
	return &v
}

type phaseBucket struct {
	name          string
	activities    []timeline.Activity
	graphReplays  map[uint32]bool
	graphedKernel int
	totalKernel   int
}

func buildPhasesAndOps(recs *timeline.Records, defaultPhase string, sassMap map[string]diff.SASSProfile, srcMap map[string]string) ([]diff.PhaseInput, []diff.OpInput) {
	phaseRanges, opRanges := classifyNVTXRanges(recs.Ranges)
	gemmByCorr := indexGEMMs(recs.GEMMs)

	var phaseOrder []string
	buckets := make(map[string]*phaseBucket)
	getBucket := func(name string) *phaseBucket {
		if b, ok := buckets[name]; ok {
			return b
		}
		b := &phaseBucket{name: name, graphReplays: make(map[uint32]bool)}
		buckets[name] = b
		phaseOrder = append(phaseOrder, name)
		return b
	}

	type opKey struct {
		phase, nvtxOp, kernel string
	}
	opMap := make(map[opKey]*diff.OpInput)

	for _, a := range recs.Activities {
		if a.End <= a.Start {
			continue
		}
		phase := matchPhase(a, recs.APIs, phaseRanges, defaultPhase)
		b := getBucket(phase)
		b.activities = append(b.activities, a)

		if a.Subtype == "kernel" {
			b.totalKernel++
			if a.GraphID != 0 || a.GraphNodeID != 0 {
				b.graphedKernel++
				if a.Correlation != 0 {
					b.graphReplays[a.Correlation] = true
				}
			}
			nvtxOp := matchNVTXOp(a, recs.APIs, opRanges)
			k := opKey{phase: phase, nvtxOp: nvtxOp, kernel: a.Name}
			op := opMap[k]
			if op == nil {
				op = &diff.OpInput{
					Phase:  phase,
					NVTXOp: nvtxOp,
					Kernel: a.Name,
					Source: srcMap[a.Name],
					GEMM:   gemmByCorr[a.Correlation],
					SASS:   lookupSASS(sassMap, a.Name),
				}
				opMap[k] = op
			} else if op.GEMM == nil {
				op.GEMM = gemmByCorr[a.Correlation]
			}
			op.WallMS += float64(a.End-a.Start) / 1e6
			op.Launches++
		}
	}

	// Build strictly disjoint PhaseInputs: WallMS == BusyMS + IdleMS + MemcpyMS + LaunchTaxMS.
	phases := make([]diff.PhaseInput, 0, len(phaseOrder))
	for _, name := range phaseOrder {
		b := buckets[name]
		p := computeDisjointPhase(b, recs.APIs, recs.Syncs)
		phases = append(phases, p)
	}

	ops := make([]diff.OpInput, 0, len(opMap))
	for _, op := range opMap {
		ops = append(ops, *op)
	}
	slices.SortFunc(ops, func(a, b diff.OpInput) int {
		return cmp.Or(cmp.Compare(b.WallMS, a.WallMS), cmp.Compare(a.Phase, b.Phase), cmp.Compare(a.Kernel, b.Kernel))
	})
	return phases, ops
}

type namedRange struct {
	name   string
	thread uint32
	start  int64
	end    int64
}

func classifyNVTXRanges(ranges []timeline.Range) (phaseRanges, opRanges []namedRange) {
	for _, r := range ranges {
		if r.End <= r.Start {
			continue
		}
		leaf := r.Name
		if idx := strings.LastIndexByte(leaf, '/'); idx >= 0 {
			leaf = leaf[idx+1:]
		}
		if v, ok := strings.CutPrefix(leaf, "op="); ok && v != "" {
			opRanges = append(opRanges, namedRange{name: v, thread: r.Thread, start: r.Start, end: r.End})
			continue
		}
		if v, ok := strings.CutPrefix(leaf, "phase="); ok && v != "" {
			phaseRanges = append(phaseRanges, namedRange{name: v, thread: r.Thread, start: r.Start, end: r.End})
			continue
		}
		low := strings.ToLower(leaf)
		switch low {
		case "prefill", "decode", "draft", "verify", "rollback":
			phaseRanges = append(phaseRanges, namedRange{name: low, thread: r.Thread, start: r.Start, end: r.End})
		}
	}
	return phaseRanges, opRanges
}

func matchRange(a timeline.Activity, apis map[uint32]timeline.Span, ranges []namedRange) string {
	if len(ranges) == 0 {
		return ""
	}
	// Prefer host launch API timestamp + thread match, then fallback to device time overlap.
	if api, ok := apis[a.Correlation]; ok && a.Correlation != 0 {
		best := ""
		var bestDur int64 = math.MaxInt64
		for _, r := range ranges {
			if (r.thread == 0 || api.Thread == 0 || r.thread == api.Thread) && api.Start >= r.start && api.Start <= r.end {
				if dur := r.end - r.start; dur < bestDur {
					best, bestDur = r.name, dur
				}
			}
		}
		if best != "" {
			return best
		}
	}
	best := ""
	var bestDur int64 = math.MaxInt64
	for _, r := range ranges {
		if a.Start >= r.start && a.Start <= r.end {
			if dur := r.end - r.start; dur < bestDur {
				best, bestDur = r.name, dur
			}
		}
	}
	return best
}

func matchPhase(a timeline.Activity, apis map[uint32]timeline.Span, phaseRanges []namedRange, defaultPhase string) string {
	if p := matchRange(a, apis, phaseRanges); p != "" {
		return p
	}
	return defaultPhase
}

func matchNVTXOp(a timeline.Activity, apis map[uint32]timeline.Span, opRanges []namedRange) string {
	return matchRange(a, apis, opRanges)
}

func indexGEMMs(gemms []timeline.GEMM) map[uint32]*diff.GEMMShape {
	out := make(map[uint32]*diff.GEMMShape)
	for _, g := range gemms {
		if g.Log == "" {
			continue
		}
		mm, err := cudaprof.ParseCuBLASLog(g.Log)
		if err != nil || mm.N <= 0 || mm.K <= 0 {
			continue
		}
		shape := &diff.GEMMShape{
			M:     int(mm.M),
			N:     int(mm.N),
			K:     int(mm.K),
			DType: mm.Types(),
		}
		for _, k := range g.Kernels {
			if k.Correlation != 0 {
				out[k.Correlation] = shape
			}
		}
	}
	return out
}

func computeDisjointPhase(b *phaseBucket, apis map[uint32]timeline.Span, syncs []timeline.Span) diff.PhaseInput {
	var kernelIVs, memcpyIVs, allActiveIVs []timeline.Interval
	var launchAPIs []timeline.Interval
	var minS, maxE int64
	found := false

	for _, a := range b.activities {
		if a.End <= a.Start {
			continue
		}
		if !found {
			minS, maxE, found = a.Start, a.End, true
		} else {
			minS = min(minS, a.Start)
			maxE = max(maxE, a.End)
		}
		iv := timeline.Interval{Start: uint64(a.Start), End: uint64(a.End)}
		sub := strings.ToLower(a.Subtype)
		switch {
		case sub == "kernel":
			kernelIVs = append(kernelIVs, iv)
			allActiveIVs = append(allActiveIVs, iv)
			if api, ok := apis[a.Correlation]; ok && a.Correlation != 0 && api.End > api.Start {
				launchAPIs = append(launchAPIs, timeline.Interval{Start: uint64(api.Start), End: uint64(api.End)})
			}
		case strings.Contains(sub, "memcpy") || sub == "memset":
			memcpyIVs = append(memcpyIVs, iv)
			allActiveIVs = append(allActiveIVs, iv)
		}
	}

	p := diff.PhaseInput{
		Name:         b.name,
		Launches:     b.totalKernel,
		GraphReplays: len(b.graphReplays),
	}
	if b.totalKernel > 0 {
		p.GraphCoverage = float64(b.graphedKernel) / float64(b.totalKernel)
	}
	if !found || maxE <= minS {
		return p
	}

	wallNS := uint64(maxE - minS)
	busyNS := timeline.Union(kernelIVs)
	activeNS := timeline.Union(allActiveIVs)
	memcpyNS := uint64(0)
	if activeNS > busyNS {
		memcpyNS = activeNS - busyNS
	}

	// Partition interior gaps between merged active intervals into launch_tax vs idle.
	// Sync spans always classify as idle, never launch_tax.
	mergedActive := mergeIntervals(allActiveIVs)
	var syncIVs []timeline.Interval
	for _, s := range syncs {
		if s.End > s.Start && s.End > minS && s.Start < maxE {
			syncIVs = append(syncIVs, timeline.Interval{
				Start: uint64(max(s.Start, minS)),
				End:   uint64(min(s.End, maxE)),
			})
		}
	}

	var launchTaxNS uint64
	if len(launchAPIs) > 0 && len(mergedActive) > 1 {
		mergedLaunch := mergeIntervals(launchAPIs)
		mergedSync := mergeIntervals(syncIVs)
		for i := 0; i+1 < len(mergedActive); i++ {
			gap := timeline.Interval{Start: mergedActive[i].End, End: mergedActive[i+1].Start}
			if gap.End <= gap.Start {
				continue
			}
			// Portions of the gap covered by launch APIs, excluding any sync overlap.
			launchParts := intersectIntervals(gap, mergedLaunch)
			if len(launchParts) == 0 {
				continue
			}
			launchDur := timeline.Union(launchParts)
			if len(mergedSync) > 0 {
				var syncInLaunch []timeline.Interval
				for _, lp := range launchParts {
					syncInLaunch = append(syncInLaunch, intersectIntervals(lp, mergedSync)...)
				}
				syncDur := timeline.Union(syncInLaunch)
				if launchDur > syncDur {
					launchDur -= syncDur
				} else {
					launchDur = 0
				}
			}
			launchTaxNS += launchDur
		}
	}

	nonActiveNS := uint64(0)
	if wallNS > activeNS {
		nonActiveNS = wallNS - activeNS
	}
	if launchTaxNS > nonActiveNS {
		launchTaxNS = nonActiveNS
	}
	idleNS := nonActiveNS - launchTaxNS

	p.WallMS = float64(wallNS) / 1e6
	p.BusyMS = float64(busyNS) / 1e6
	p.MemcpyMS = float64(memcpyNS) / 1e6
	p.LaunchTaxMS = float64(launchTaxNS) / 1e6
	p.IdleMS = float64(idleNS) / 1e6
	return p
}

func mergeIntervals(in []timeline.Interval) []timeline.Interval {
	if len(in) == 0 {
		return nil
	}
	sorted := slices.Clone(in)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].Start != sorted[j].Start {
			return sorted[i].Start < sorted[j].Start
		}
		return sorted[i].End < sorted[j].End
	})
	out := []timeline.Interval{sorted[0]}
	for _, iv := range sorted[1:] {
		last := &out[len(out)-1]
		if iv.Start <= last.End {
			if iv.End > last.End {
				last.End = iv.End
			}
		} else {
			out = append(out, iv)
		}
	}
	return out
}

func intersectIntervals(win timeline.Interval, sorted []timeline.Interval) []timeline.Interval {
	var out []timeline.Interval
	for _, iv := range sorted {
		if iv.End <= win.Start {
			continue
		}
		if iv.Start >= win.End {
			break
		}
		s := max(iv.Start, win.Start)
		e := min(iv.End, win.End)
		if e > s {
			out = append(out, timeline.Interval{Start: s, End: e})
		}
	}
	return out
}

func buildFromProfile(prof *profile.Profile, defaultPhase string, sassMap map[string]diff.SASSProfile, srcMap map[string]string) ([]diff.PhaseInput, []diff.OpInput) {
	durIdx, cntIdx := -1, -1
	for i, st := range prof.SampleType {
		switch strings.ToLower(st.Type) {
		case "duration", "gpu_time", "kernel_time", "time", "nanoseconds":
			if durIdx < 0 {
				durIdx = i
			}
		case "launches", "count", "samples":
			if cntIdx < 0 {
				cntIdx = i
			}
		}
	}
	if durIdx < 0 && len(prof.SampleType) > 0 {
		durIdx = len(prof.SampleType) - 1
	}

	opMap := make(map[string]*diff.OpInput)
	var totalMS float64
	var totalLaunches int

	for _, s := range prof.Sample {
		if durIdx < 0 || durIdx >= len(s.Value) {
			continue
		}
		kernel := ""
		if len(s.Location) > 0 && len(s.Location[0].Line) > 0 && s.Location[0].Line[0].Function != nil {
			kernel = s.Location[0].Line[0].Function.Name
		}
		if kernel == "" {
			continue
		}
		ms := float64(s.Value[durIdx]) / 1e6
		launches := 1
		if cntIdx >= 0 && cntIdx < len(s.Value) && s.Value[cntIdx] > 0 {
			launches = int(s.Value[cntIdx])
		}
		op := opMap[kernel]
		if op == nil {
			op = &diff.OpInput{
				Phase:  defaultPhase,
				Kernel: kernel,
				Source: srcMap[kernel],
				SASS:   lookupSASS(sassMap, kernel),
			}
			opMap[kernel] = op
		}
		op.WallMS += ms
		op.Launches += launches
		totalMS += ms
		totalLaunches += launches
	}
	if len(opMap) == 0 {
		return nil, nil
	}
	ops := make([]diff.OpInput, 0, len(opMap))
	for _, op := range opMap {
		ops = append(ops, *op)
	}
	slices.SortFunc(ops, func(a, b diff.OpInput) int {
		return cmp.Or(cmp.Compare(b.WallMS, a.WallMS), cmp.Compare(a.Kernel, b.Kernel))
	})
	phases := []diff.PhaseInput{{
		Name:     defaultPhase,
		WallMS:   totalMS,
		BusyMS:   totalMS,
		Launches: totalLaunches,
	}}
	return phases, ops
}
