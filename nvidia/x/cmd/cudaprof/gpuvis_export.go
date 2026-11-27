package main

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// gpuvisServingBridge converts a cudaprof capture (graph_trace replay
// envelopes, kernel/step timings, NVML telemetry, and CUPTI PM samples) and an
// optional inference-observe NDJSON event stream into the inference-observe
// NDJSON schema ingested by gpuvis (docs/events.md / collector.jsonl).

const (
	// gpuvisClockDomainGapNs is the threshold above which cudaprof timestamps
	// (e.g. CLOCK_MONOTONIC) and serving-event timestamps (e.g. Unix
	// CLOCK_REALTIME) are treated as distinct clock domains and aligned by
	// rebasing cudaprof's earliest timestamp onto the serving stream's origin.
	gpuvisClockDomainGapNs int64 = 3600 * 1e9

	// gpuvisKernelBurstGapNs coalesces adjacent kernel launches separated by at
	// most 1 ms into a single step when neither graph_trace envelopes nor NVTX
	// ranges are present.
	gpuvisKernelBurstGapNs int64 = 1_000_000

	// gpuvisStepMatchToleranceNs is the slack used when matching a cudaprof
	// GPU step against an inference-observe engine.step window.
	gpuvisStepMatchToleranceNs int64 = 5_000_000
)

type gpuvisHelloCoverage struct {
	Requests bool `json:"requests"`
	Steps    bool `json:"steps"`
	KV       bool `json:"kv"`
	Spec     bool `json:"spec"`
	GPU      bool `json:"gpu"`
	MoE      bool `json:"moe"`
}

type gpuvisHelloEvent struct {
	V             int                 `json:"v"`
	Type          string              `json:"type"`
	TNs           int64               `json:"t_ns"`
	Src           string              `json:"src,omitempty"`
	Engine        string              `json:"engine,omitempty"`
	EngineVersion string              `json:"engine_version,omitempty"`
	Model         string              `json:"model,omitempty"`
	GPUs          int                 `json:"gpus,omitempty"`
	GPUIDs        []int               `json:"gpu_ids,omitempty"`
	Coverage      gpuvisHelloCoverage `json:"coverage"`
	Config        map[string]any      `json:"config,omitempty"`
}

type gpuvisDiagnostics struct {
	CaptureSHA256 string                 `json:"capture_sha256,omitempty"`
	RunID         string                 `json:"run_id,omitempty"`
	GenerationID  string                 `json:"generation_id,omitempty"`
	Stallmap      *gpuvisStallmapSummary `json:"stallmap,omitempty"`
	Limiter       *limiter.Verdict       `json:"limiter,omitempty"`
}

type gpuvisStallmapSummary struct {
	Schema           string            `json:"schema"`
	Kernel           string            `json:"kernel"`
	Device           string            `json:"device,omitempty"`
	Arch             string            `json:"arch,omitempty"`
	CubinSHA256      string            `json:"cubin_sha256,omitempty"`
	CubinMatch       string            `json:"cubin_match"`
	TotalSamples     uint64            `json:"total_samples"`
	UnlocatedSamples uint64            `json:"unlocated_samples"`
	UnknownSamples   uint64            `json:"unknown_samples"`
	Reasons          []stallmap.Reason `json:"reasons"`
	HotPCs           []stallmap.PC     `json:"hot_pcs"`
}

func summarizeGPUVisStallmap(m *stallmap.Map) *gpuvisStallmapSummary {
	// Keep only the hottest 16 sampled instructions in the hello event.
	// Equal counts follow offset order; unresolved samples still contribute
	// to coverage and reason totals and retain their empty opcode.
	const hotPCCount = 16
	hot := make([]stallmap.PC, 0, hotPCCount+1)
	counts := make(map[string]uint64)
	for _, pc := range m.PCs {
		if pc.Samples == 0 {
			continue
		}
		for reason, count := range pc.Stalls {
			counts[reason] += count
		}
		i, _ := slices.BinarySearchFunc(hot, pc, func(a, b stallmap.PC) int {
			if c := cmp.Compare(b.Samples, a.Samples); c != 0 {
				return c
			}
			return cmp.Compare(a.Offset, b.Offset)
		})
		if i < hotPCCount {
			hot = slices.Insert(hot, i, pc)
			hot = hot[:min(len(hot), hotPCCount)]
		}
	}
	reasons := make([]stallmap.Reason, 0, len(counts))
	for reason, samples := range counts {
		if samples != 0 {
			reasons = append(reasons, stallmap.Reason{Reason: reason, Samples: samples})
		}
	}
	slices.SortFunc(reasons, func(a, b stallmap.Reason) int {
		if c := cmp.Compare(b.Samples, a.Samples); c != 0 {
			return c
		}
		return cmp.Compare(a.Reason, b.Reason)
	})
	return &gpuvisStallmapSummary{
		Schema: m.Schema, Kernel: m.Kernel, Device: m.Device, Arch: m.Arch,
		CubinSHA256: m.CubinSHA256, TotalSamples: m.TotalSamples,
		UnlocatedSamples: m.UnlocatedSamples, UnknownSamples: m.UnknownSamples,
		Reasons: reasons, HotPCs: hot,
	}
}

type gpuvisStepIter struct {
	CtxReqs   *int    `json:"ctx_reqs,omitempty"`
	CtxTokens *int    `json:"ctx_tokens,omitempty"`
	GenReqs   *int    `json:"gen_reqs,omitempty"`
	GenTokens *int    `json:"gen_tokens,omitempty"`
	ElapsedMs float64 `json:"elapsed_ms"`
	CUDAGraph *bool   `json:"cuda_graph,omitempty"`
}

type gpuvisStepPrefix struct {
	Queries int `json:"queries"`
	Hits    int `json:"hits"`
}

type gpuvisStepEvent struct {
	Type    string            `json:"type"`
	TNs     int64             `json:"t_ns"`
	Src     string            `json:"src,omitempty"`
	Engine  string            `json:"engine,omitempty"`
	Running *int              `json:"running,omitempty"`
	Waiting *int              `json:"waiting,omitempty"`
	KVUsage *float64          `json:"kv_usage,omitempty"`
	Iter    *gpuvisStepIter   `json:"iter,omitempty"`
	Prefix  *gpuvisStepPrefix `json:"prefix,omitempty"`
}

type gpuvisGPUTickEntry struct {
	I          int      `json:"i"`
	Util       *float64 `json:"util,omitempty"`
	MemUtil    *float64 `json:"mem_util,omitempty"`
	MemUsedGB  *float64 `json:"mem_used_gb,omitempty"`
	MemTotalGB *float64 `json:"mem_total_gb,omitempty"`
	PowerW     *float64 `json:"power_w,omitempty"`
	SMClockMHz *float64 `json:"sm_clock_mhz,omitempty"`
	TempC      *float64 `json:"temp_c,omitempty"`
}

type gpuvisGPUTickEvent struct {
	Type string               `json:"type"`
	TNs  int64                `json:"t_ns"`
	Src  string               `json:"src,omitempty"`
	GPUs []gpuvisGPUTickEntry `json:"gpus"`
}

type gpuvisAdvisorNoteEvent struct {
	Type   string `json:"type"`
	TNs    int64  `json:"t_ns"`
	ID     string `json:"id,omitempty"`
	Agent  string `json:"agent,omitempty"`
	Status string `json:"status,omitempty"`
	Region string `json:"region,omitempty"`
	Title  string `json:"title,omitempty"`
	Body   string `json:"body"`
}

type gpuvisExportStats struct {
	Steps         int
	GraphSteps    int
	AlignedSteps  int
	GPUTicks      int
	PMSamples     int
	ServingEvents int
	ClockAligned  bool
}

type gpuvisGPUStep struct {
	startNs int64
	endNs   int64
	device  uint32
	source  string // "graph_trace", "nvtx", "kernel_burst"
	graphID uint32
}

type gpuvisLine struct {
	tNs   int64
	order int
	raw   []byte
}

func runGPUVisExport(ctx context.Context, opts exportOptions) error {
	_ = ctx
	restore := exportMemoryBudget(opts.memoryBytes)
	defer restore()

	path, err := filepath.Abs(opts.capturePath)
	if err != nil {
		return fmt.Errorf("resolve capture path %s: %w", opts.capturePath, err)
	}
	cap, captureSHA256, err := readAlignmentCapture(path, opts.limits)
	if err != nil {
		return fmt.Errorf("read capture %s: %w", opts.capturePath, err)
	}
	cap.Profile = nil
	journals, err := requireJournals(cap)
	if err != nil {
		return err
	}
	maxRecords, journalBytes := decodeLimits(cap, opts.maxRecords, opts.journalBytes)
	decoded, err := timeline.Decode(journals, maxRecords, journalBytes)
	if err != nil {
		return decodeRemedy(cap, err, maxRecords, journalBytes)
	}

	if opts.hasTimeRange {
		origin := timelineRecordsOrigin(decoded)
		if origin > 0 {
			winStart := origin + opts.timeRangeStart
			winEnd := int64(math.MaxInt64)
			if opts.timeRangeEnd > 0 {
				winEnd = origin + opts.timeRangeEnd
			}
			decoded = filterTimelineRecordsForGPUVis(decoded, winStart, winEnd)
		}
	}

	var servingData []byte
	inputs := []string{path}
	if opts.servingEventsPath != "" {
		servingAbs, err := filepath.Abs(opts.servingEventsPath)
		if err != nil {
			return fmt.Errorf("resolve serving events path %s: %w", opts.servingEventsPath, err)
		}
		servingData, err = os.ReadFile(servingAbs)
		if err != nil {
			return fmt.Errorf("read serving events %s: %w", opts.servingEventsPath, err)
		}
		inputs = append(inputs, servingAbs)
	}

	m, verdict, err := readViewProfile(viewProfilePaths{stallmap: opts.stallmapPath, limiter: opts.limiterPath})
	if err != nil {
		return fmt.Errorf("read GPUVis diagnostics: %w", err)
	}
	diagnostics := gpuvisDiagnostics{CaptureSHA256: captureSHA256, Limiter: verdict}
	if id := extractCaptureRunIdentity(cap); id != nil {
		diagnostics.RunID, diagnostics.GenerationID = id.RunID, id.GenerationID
	}
	if m != nil {
		matched, err := verifyStallmapCubin(cap, m)
		if err != nil {
			return fmt.Errorf("stallmap %q: %w", opts.stallmapPath, err)
		}
		diagnostics.Stallmap = summarizeGPUVisStallmap(m)
		diagnostics.Stallmap.CubinMatch = "unverified"
		if matched {
			diagnostics.Stallmap.CubinMatch = "matched_capture"
		}
		inputs = append(inputs, opts.stallmapPath)
	}
	if verdict != nil {
		inputs = append(inputs, opts.limiterPath)
	}

	var stats gpuvisExportStats
	err = atomicExport(opts.outPath, inputs, opts.outputBytes, func(w io.Writer) error {
		var sr io.Reader
		if len(servingData) > 0 {
			sr = bytes.NewReader(servingData)
		}
		var exportErr error
		stats, exportErr = exportGPUVisNDJSON(w, cap, decoded, sr, diagnostics)
		return exportErr
	})
	if err != nil {
		return err
	}
	fmt.Printf("wrote %s: %d step(s), %d gpu tick(s), %d serving event(s)\n",
		opts.outPath, stats.Steps, stats.GPUTicks, stats.ServingEvents)
	return nil
}

// exportGPUVisNDJSON converts a cudaprof capture and decoded timeline records
// (plus an optional inference-observe NDJSON stream) into inference-observe
// NDJSON written to w.
func exportGPUVisNDJSON(w io.Writer, cap *cudaprof.Capture, decoded timeline.Records, servingEvents io.Reader, diagnostics ...gpuvisDiagnostics) (gpuvisExportStats, error) {
	if w == nil {
		return gpuvisExportStats{}, errors.New("gpuvis export: nil writer")
	}

	gpuSteps, graphStepCount := extractGPUVisSteps(decoded)
	gpuTicks, pmTickCount, fallbackGPUName := extractGPUVisTelemetry(cap, decoded)

	var serving parsedServingStream
	if servingEvents != nil {
		var err error
		serving, err = parseServingEventsStream(servingEvents)
		if err != nil {
			return gpuvisExportStats{}, fmt.Errorf("gpuvis export: %w", err)
		}
	}

	if len(gpuSteps) == 0 && len(gpuTicks) == 0 && len(serving.events) == 0 && len(serving.helloRaw) == 0 {
		return gpuvisExportStats{}, errors.New("gpuvis export: no GPU steps, telemetry ticks, or serving events available")
	}

	// Determine origins and align clocks when cudaprof and serving events use
	// distinct clock domains (e.g. CLOCK_MONOTONIC vs Unix CLOCK_REALTIME).
	cudaprofOrigin := minPositiveTime(gpuSteps, gpuTicks)
	var shift int64
	var clockAligned bool
	if serving.originNs > 0 && cudaprofOrigin > 0 {
		diff := serving.originNs - cudaprofOrigin
		if diff < -gpuvisClockDomainGapNs || diff > gpuvisClockDomainGapNs {
			shift = diff
			clockAligned = true
		}
	}

	for i := range gpuSteps {
		gpuSteps[i].startNs += shift
		gpuSteps[i].endNs += shift
	}
	for i := range gpuTicks {
		gpuTicks[i].TNs += shift
	}

	originNs := serving.originNs
	if shiftedOrigin := cudaprofOrigin + shift; cudaprofOrigin > 0 && (originNs == 0 || shiftedOrigin < originNs) {
		originNs = shiftedOrigin
	}

	dev := captureDeviceOf(cap)
	if dev.Name == "" {
		dev.Name = fallbackGPUName
	}
	buildVersion := currentBuild().Revision
	if buildVersion == "unknown" {
		buildVersion = ""
	}
	gpuIDs := collectGPUIDs(gpuSteps, gpuTicks, dev.Name != "")

	helloBytes, engineName, err := buildMergedHello(originNs, dev, buildVersion, gpuIDs, len(gpuSteps) > 0, len(gpuTicks) > 0, serving, diagnostics...)
	if err != nil {
		return gpuvisExportStats{}, fmt.Errorf("marshal hello: %w", err)
	}

	stats := gpuvisExportStats{
		GraphSteps:    graphStepCount,
		PMSamples:     pmTickCount,
		ServingEvents: len(serving.events),
		ClockAligned:  clockAligned,
	}

	var lines []gpuvisLine
	nextOrder := 0
	appendLine := func(tNs int64, raw []byte) {
		lines = append(lines, gpuvisLine{tNs: tNs, order: nextOrder, raw: raw})
		nextOrder++
	}

	// Align cudaprof GPU steps against serving engine.step events when present.
	// Pass through all serving events (kv.map, req.*, moe.tick, engine.tick,
	// gpu.tick, engine.step, advisor.note) intact.
	matchedGPU := make([]bool, len(gpuSteps))
	for _, ev := range serving.events {
		raw := ev.raw
		if ev.typ == "engine.step" {
			stats.Steps++
			if idx := matchGPUStepToServingStep(ev.tNs, ev.elapsedMs, gpuSteps, matchedGPU); idx >= 0 {
				matchedGPU[idx] = true
				stats.AlignedSteps++
				if ev.elapsedMs == 0 && gpuSteps[idx].endNs > gpuSteps[idx].startNs {
					durMs := float64(gpuSteps[idx].endNs-gpuSteps[idx].startNs) / 1e6
					if updated, ok := setJSONElapsedMs(raw, durMs); ok {
						raw = updated
					}
				}
			}
		} else if ev.typ == "gpu.tick" {
			stats.GPUTicks++
		}
		appendLine(ev.tNs, raw)
	}

	for i, step := range gpuSteps {
		if matchedGPU[i] {
			continue
		}
		durMs := float64(step.endNs-step.startNs) / 1e6
		isGraph := step.source == "graph_trace"
		ev := gpuvisStepEvent{
			Type:   "engine.step",
			TNs:    step.startNs,
			Src:    "cudaprof",
			Engine: engineName,
			Iter: &gpuvisStepIter{
				ElapsedMs: durMs,
				CUDAGraph: &isGraph,
			},
		}
		raw, err := json.Marshal(ev)
		if err != nil {
			return gpuvisExportStats{}, fmt.Errorf("marshal engine.step: %w", err)
		}
		stats.Steps++
		appendLine(ev.TNs, raw)
	}

	for _, tick := range gpuTicks {
		raw, err := json.Marshal(tick)
		if err != nil {
			return gpuvisExportStats{}, fmt.Errorf("marshal gpu.tick: %w", err)
		}
		stats.GPUTicks++
		appendLine(tick.TNs, raw)
	}

	// Emit provenance advisor note summarizing the cudaprof bridge.
	var parts []string
	if graphStepCount > 0 {
		parts = append(parts, fmt.Sprintf("%d graph_trace replay step(s)", graphStepCount))
	} else if len(gpuSteps) > 0 {
		parts = append(parts, fmt.Sprintf("%d GPU step(s)", len(gpuSteps)))
	}
	if len(gpuTicks) > 0 {
		parts = append(parts, fmt.Sprintf("%d GPU telemetry tick(s)", len(gpuTicks)))
	}
	if pmTickCount > 0 {
		parts = append(parts, fmt.Sprintf("%d PM sample(s)", pmTickCount))
	}
	if stats.AlignedSteps > 0 {
		parts = append(parts, fmt.Sprintf("%d step(s) aligned with serving timeline", stats.AlignedSteps))
	}
	if len(parts) > 0 {
		note := gpuvisAdvisorNoteEvent{
			Type:   "advisor.note",
			TNs:    originNs,
			ID:     "cudaprof-bridge",
			Agent:  "cudaprof",
			Status: "info",
			Region: "compute",
			Title:  "cudaprof GPU Timeline Bridge",
			Body:   "Bridged " + strings.Join(parts, ", ") + ".",
		}
		if raw, err := json.Marshal(note); err == nil {
			appendLine(note.TNs, raw)
		}
	}
	if clockAligned {
		note := gpuvisAdvisorNoteEvent{
			Type:   "advisor.note",
			TNs:    originNs,
			ID:     "cudaprof-clock-alignment",
			Agent:  "cudaprof",
			Status: "info",
			Region: "compute",
			Title:  "Clock Domain Rebased",
			Body:   "Aligned cudaprof timestamps onto the serving-events timeline origin.",
		}
		if raw, err := json.Marshal(note); err == nil {
			appendLine(note.TNs, raw)
		}
	}

	sort.SliceStable(lines, func(i, j int) bool {
		if lines[i].tNs != lines[j].tNs {
			return lines[i].tNs < lines[j].tNs
		}
		return lines[i].order < lines[j].order
	})

	bw := bufio.NewWriter(w)
	if _, err := bw.Write(helloBytes); err != nil {
		return gpuvisExportStats{}, fmt.Errorf("write hello: %w", err)
	}
	if err := bw.WriteByte('\n'); err != nil {
		return gpuvisExportStats{}, fmt.Errorf("write hello newline: %w", err)
	}
	for _, ln := range lines {
		if _, err := bw.Write(ln.raw); err != nil {
			return gpuvisExportStats{}, fmt.Errorf("write event: %w", err)
		}
		if err := bw.WriteByte('\n'); err != nil {
			return gpuvisExportStats{}, fmt.Errorf("write newline: %w", err)
		}
	}
	if err := bw.Flush(); err != nil {
		return gpuvisExportStats{}, fmt.Errorf("flush gpuvis ndjson: %w", err)
	}
	return stats, nil
}

// buildMergedHello constructs a real inference-observe hello event. When a
// serving hello is present, all its fields (engine_version, config, instances,
// label, replay, gpus, gpu_ids, coverage) are preserved and augmented with
// cudaprof coverage and device metadata.
func buildMergedHello(originNs int64, dev captureDevice, buildVersion string, gpuIDs []int, hasSteps, hasGPU bool, serving parsedServingStream, diagnostics ...gpuvisDiagnostics) ([]byte, string, error) {
	var diagnostic *gpuvisDiagnostics
	if len(diagnostics) > 0 && (diagnostics[0].Stallmap != nil || diagnostics[0].Limiter != nil) {
		diagnostic = &diagnostics[0]
	}
	if len(serving.helloRaw) == 0 {
		var cfg map[string]any
		if dev.Name != "" || dev.Arch != "" {
			cfg = map[string]any{}
			if dev.Name != "" {
				cfg["gpu"] = dev.Name
			}
			if dev.Arch != "" {
				cfg["arch"] = dev.Arch
			}
		}
		if diagnostic != nil {
			if cfg == nil {
				cfg = make(map[string]any)
			}
			cfg["cudaprof"] = diagnostic
		}
		hello := gpuvisHelloEvent{
			V:             0,
			Type:          "hello",
			TNs:           originNs,
			Src:           "cudaprof",
			Engine:        "cudaprof",
			EngineVersion: buildVersion,
			GPUs:          len(gpuIDs),
			GPUIDs:        gpuIDs,
			Coverage: gpuvisHelloCoverage{
				Steps: hasSteps,
				GPU:   hasGPU,
			},
			Config: cfg,
		}
		raw, err := json.Marshal(hello)
		return raw, hello.Engine, err
	}

	var obj map[string]any
	if err := json.Unmarshal(serving.helloRaw, &obj); err != nil {
		return nil, "", fmt.Errorf("unmarshal serving hello: %w", err)
	}
	obj["type"] = "hello"
	obj["t_ns"] = originNs

	engineName, _ := obj["engine"].(string)
	if engineName == "" {
		engineName = "cudaprof"
		obj["engine"] = engineName
	}
	if ev, _ := obj["engine_version"].(string); ev == "" {
		if legacyVer, _ := obj["version"].(string); legacyVer != "" {
			obj["engine_version"] = legacyVer
		} else if buildVersion != "" && engineName == "cudaprof" {
			obj["engine_version"] = buildVersion
		}
	}

	// Merge coverage: preserve serving coverage flags and OR in cudaprof signals.
	cov := serving.observedCoverage
	if rawCov, ok := obj["coverage"]; ok && rawCov != nil {
		if covBytes, err := json.Marshal(rawCov); err == nil {
			var parsed gpuvisHelloCoverage
			if json.Unmarshal(covBytes, &parsed) == nil {
				cov = parsed
			}
		}
	}
	cov.Steps = cov.Steps || hasSteps
	cov.GPU = cov.GPU || hasGPU
	obj["coverage"] = cov

	// Preserve existing config and enrich with cudaprof GPU/arch if absent.
	if dev.Name != "" || dev.Arch != "" || diagnostic != nil {
		cfg, ok := obj["config"].(map[string]any)
		if !ok || cfg == nil {
			cfg = map[string]any{}
		}
		if dev.Name != "" {
			if _, exists := cfg["gpu"]; !exists {
				cfg["gpu"] = dev.Name
			}
		}
		if dev.Arch != "" {
			if _, exists := cfg["arch"]; !exists {
				cfg["arch"] = dev.Arch
			}
		}
		if diagnostic != nil {
			profile, ok := cfg["cudaprof"].(map[string]any)
			if !ok {
				if cfg["cudaprof"] != nil {
					return nil, "", errors.New("serving hello config.cudaprof is not an object")
				}
				profile = make(map[string]any)
			}
			if diagnostic.CaptureSHA256 != "" {
				profile["capture_sha256"] = diagnostic.CaptureSHA256
			}
			if diagnostic.RunID != "" {
				profile["run_id"] = diagnostic.RunID
			}
			if diagnostic.GenerationID != "" {
				profile["generation_id"] = diagnostic.GenerationID
			}
			if diagnostic.Stallmap != nil {
				profile["stallmap"] = diagnostic.Stallmap
			}
			if diagnostic.Limiter != nil {
				profile["limiter"] = diagnostic.Limiter
			}
			cfg["cudaprof"] = profile
		}
		obj["config"] = cfg
	}

	// Fill gpus / gpu_ids only if not already provided by serving hello.
	if len(gpuIDs) > 0 {
		if _, hasGPUIDs := obj["gpu_ids"]; !hasGPUIDs {
			obj["gpu_ids"] = gpuIDs
		}
		if gpusVal, ok := obj["gpus"].(float64); !ok || gpusVal == 0 {
			obj["gpus"] = len(gpuIDs)
		}
	}

	raw, err := json.Marshal(obj)
	return raw, engineName, err
}

func collectGPUIDs(steps []gpuvisGPUStep, ticks []gpuvisGPUTickEvent, hasDeviceName bool) []int {
	seen := map[int]struct{}{}
	for _, s := range steps {
		seen[int(s.device)] = struct{}{}
	}
	for _, t := range ticks {
		for _, g := range t.GPUs {
			seen[g.I] = struct{}{}
		}
	}
	if len(seen) == 0 && hasDeviceName {
		return []int{0}
	}
	if len(seen) == 0 {
		return nil
	}
	ids := make([]int, 0, len(seen))
	for id := range seen {
		ids = append(ids, id)
	}
	sort.Ints(ids)
	return ids
}

// extractGPUVisSteps extracts step intervals from decoded timeline records.
// Preference order:
//  1. graph_trace replay envelopes (CUDA Graph serving decode steps).
//  2. Paired NVTX ranges.
//  3. Coalesced kernel execution bursts from device activities.
func extractGPUVisSteps(decoded timeline.Records) ([]gpuvisGPUStep, int) {
	var steps []gpuvisGPUStep
	for _, g := range decoded.Graphs {
		if g.Start <= 0 || g.End < g.Start {
			continue
		}
		steps = append(steps, gpuvisGPUStep{
			startNs: g.Start,
			endNs:   g.End,
			device:  g.Device,
			source:  "graph_trace",
			graphID: g.GraphID,
		})
	}
	if len(steps) > 0 {
		sort.SliceStable(steps, func(i, j int) bool {
			return steps[i].startNs < steps[j].startNs
		})
		return steps, len(steps)
	}

	for _, r := range decoded.Ranges {
		if r.Start <= 0 || r.End <= r.Start {
			continue
		}
		steps = append(steps, gpuvisGPUStep{
			startNs: r.Start,
			endNs:   r.End,
			source:  "nvtx",
		})
	}
	if len(steps) > 0 {
		sort.SliceStable(steps, func(i, j int) bool {
			return steps[i].startNs < steps[j].startNs
		})
		return steps, 0
	}

	var kernels []timeline.Activity
	for _, a := range decoded.Activities {
		if a.Start <= 0 || a.End < a.Start {
			continue
		}
		if a.Subtype == "" || a.Subtype == "kernel" {
			kernels = append(kernels, a)
		}
	}
	if len(kernels) == 0 {
		return nil, 0
	}
	sort.SliceStable(kernels, func(i, j int) bool {
		if kernels[i].Start != kernels[j].Start {
			return kernels[i].Start < kernels[j].Start
		}
		return kernels[i].End < kernels[j].End
	})
	cur := gpuvisGPUStep{
		startNs: kernels[0].Start,
		endNs:   kernels[0].End,
		device:  kernels[0].Device,
		source:  "kernel_burst",
	}
	for _, k := range kernels[1:] {
		if k.Start <= cur.endNs+gpuvisKernelBurstGapNs {
			if k.End > cur.endNs {
				cur.endNs = k.End
			}
			continue
		}
		steps = append(steps, cur)
		cur = gpuvisGPUStep{
			startNs: k.Start,
			endNs:   k.End,
			device:  k.Device,
			source:  "kernel_burst",
		}
	}
	steps = append(steps, cur)
	return steps, 0
}

// extractGPUVisTelemetry reads optional NVML edge/summary telemetry from
// capture-status.json and optional CUPTI PM samples from decoded journals.
// Missing or unavailable telemetry is ignored cleanly without failing export.
func extractGPUVisTelemetry(cap *cudaprof.Capture, decoded timeline.Records) ([]gpuvisGPUTickEvent, int, string) {
	var ticks []gpuvisGPUTickEvent
	var fallbackGPUName string

	// 1. CUPTI PM sampling records from decoded journals.
	pmCount := 0
	for _, s := range decoded.PMSamples {
		if s.Start <= 0 {
			continue
		}
		var utilPtr, memUtilPtr *float64
		for k, v := range s.Metrics {
			lk := strings.ToLower(k)
			if utilPtr == nil && strings.Contains(lk, "sm__cycles_active") && strings.Contains(lk, "pct_of_peak") {
				val := v
				utilPtr = &val
			} else if memUtilPtr == nil && (strings.Contains(lk, "dram__throughput") || strings.Contains(lk, "lts__t_sectors")) && strings.Contains(lk, "pct_of_peak") {
				val := v
				memUtilPtr = &val
			}
		}
		if utilPtr == nil && memUtilPtr == nil {
			continue
		}
		ticks = append(ticks, gpuvisGPUTickEvent{
			Type: "gpu.tick",
			TNs:  s.Start,
			Src:  "cudaprof",
			GPUs: []gpuvisGPUTickEntry{{
				I:       int(s.Device),
				Util:    utilPtr,
				MemUtil: memUtilPtr,
			}},
		})
		pmCount++
	}

	// 2. NVML phase-edge readings (or summary fallback) from capture-status.json.
	if cap != nil && len(cap.Files["capture-status.json"]) > 0 {
		var envelope struct {
			Status captureStatus `json:"status"`
		}
		if json.Unmarshal(cap.Files["capture-status.json"], &envelope) == nil {
			nvmlEdgeTicks := 0
			if receipt := envelope.Status.PhaseReceipt; receipt != nil {
				edges := receipt.Edges
				if len(edges) == 0 {
					for _, phase := range receipt.Phases {
						edges = append(edges, phase.Edges...)
					}
				}
				for _, edge := range edges {
					q := edge.GPU
					if q == nil || q.Unavailable != "" || q.SampledAt == 0 {
						continue
					}
					var entries []gpuvisGPUTickEntry
					for _, d := range q.Devices {
						if fallbackGPUName == "" && d.Name != "" {
							fallbackGPUName = d.Name
						}
						if entry, ok := gpuReadingToEntry(d); ok {
							entries = append(entries, entry)
						}
					}
					if len(entries) > 0 {
						ticks = append(ticks, gpuvisGPUTickEvent{
							Type: "gpu.tick",
							TNs:  int64(q.SampledAt),
							Src:  "cudaprof",
							GPUs: entries,
						})
						nvmlEdgeTicks++
					}
				}
			}
			// Fallback to aggregate gpu_telemetry summary if no per-edge NVML readings.
			if nvmlEdgeTicks == 0 {
				summary := envelope.Status.GPUTelemetry
				if summary == nil && envelope.Status.PhaseReceipt != nil {
					summary = envelope.Status.PhaseReceipt.GPUTelemetry
				}
				if summary != nil {
					ts := timelineRecordsOrigin(decoded)
					var entries []gpuvisGPUTickEntry
					for _, d := range summary.Devices {
						if fallbackGPUName == "" && d.Name != "" {
							fallbackGPUName = d.Name
						}
						entry := gpuvisGPUTickEntry{I: int(d.Index)}
						hasField := false
						if d.StartSMClockMHz != nil {
							v := float64(*d.StartSMClockMHz)
							entry.SMClockMHz = &v
							hasField = true
						} else if d.MaxSMClockMHz != nil {
							v := float64(*d.MaxSMClockMHz)
							entry.SMClockMHz = &v
							hasField = true
						}
						if d.PeakPowerMilliwatts != nil {
							v := float64(*d.PeakPowerMilliwatts) / 1000.0
							entry.PowerW = &v
							hasField = true
						}
						if d.PeakTemperatureC != nil {
							v := float64(*d.PeakTemperatureC)
							entry.TempC = &v
							hasField = true
						}
						if hasField {
							entries = append(entries, entry)
						}
					}
					if len(entries) > 0 {
						ticks = append(ticks, gpuvisGPUTickEvent{
							Type: "gpu.tick",
							TNs:  ts,
							Src:  "cudaprof",
							GPUs: entries,
						})
					}
				}
			}
		}
	}

	sort.SliceStable(ticks, func(i, j int) bool {
		return ticks[i].TNs < ticks[j].TNs
	})
	return ticks, pmCount, fallbackGPUName
}

func gpuReadingToEntry(d gpuReading) (gpuvisGPUTickEntry, bool) {
	entry := gpuvisGPUTickEntry{I: int(d.Index)}
	hasField := false
	if d.SMClockMHz != nil {
		v := float64(*d.SMClockMHz)
		entry.SMClockMHz = &v
		hasField = true
	}
	if d.PowerMilliwatts != nil {
		v := float64(*d.PowerMilliwatts) / 1000.0
		entry.PowerW = &v
		hasField = true
	}
	if d.TemperatureC != nil {
		v := float64(*d.TemperatureC)
		entry.TempC = &v
		hasField = true
	}
	return entry, hasField
}

type parsedServingEvent struct {
	typ       string
	tNs       int64
	elapsedMs float64
	raw       []byte
}

type parsedServingStream struct {
	helloRaw         []byte
	observedCoverage gpuvisHelloCoverage
	originNs         int64
	events           []parsedServingEvent
}

func parseServingEventsStream(r io.Reader) (parsedServingStream, error) {
	var out parsedServingStream
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4<<20)
	lineNum := 0
	for sc.Scan() {
		lineNum++
		raw := bytes.TrimSpace(sc.Bytes())
		if len(raw) == 0 {
			continue
		}
		var probe struct {
			Type        string  `json:"type"`
			TNs         int64   `json:"t_ns"`
			TsNs        int64   `json:"ts_ns"`
			TimestampNs int64   `json:"timestamp_ns"`
			ElapsedMs   float64 `json:"elapsed_ms"`
			Iter        *struct {
				ElapsedMs float64 `json:"elapsed_ms"`
			} `json:"iter"`
		}
		if err := json.Unmarshal(raw, &probe); err != nil {
			return parsedServingStream{}, fmt.Errorf("parse serving events line %d: %w", lineNum, err)
		}
		tNs := probe.TNs
		if tNs <= 0 {
			tNs = probe.TsNs
		}
		if tNs <= 0 {
			tNs = probe.TimestampNs
		}
		if tNs > 0 && (out.originNs == 0 || tNs < out.originNs) {
			out.originNs = tNs
		}
		cp := append([]byte(nil), raw...)
		if probe.Type == "hello" {
			out.helloRaw = cp
			continue
		}
		switch {
		case strings.HasPrefix(probe.Type, "req."):
			out.observedCoverage.Requests = true
		case probe.Type == "engine.step":
			out.observedCoverage.Steps = true
		case probe.Type == "kv.map":
			out.observedCoverage.KV = true
		case probe.Type == "gpu.tick":
			out.observedCoverage.GPU = true
		case probe.Type == "moe.tick":
			out.observedCoverage.MoE = true
		}
		elapsedMs := probe.ElapsedMs
		if probe.Iter != nil && probe.Iter.ElapsedMs > 0 {
			elapsedMs = probe.Iter.ElapsedMs
		}
		out.events = append(out.events, parsedServingEvent{
			typ:       probe.Type,
			tNs:       tNs,
			elapsedMs: elapsedMs,
			raw:       cp,
		})
	}
	if err := sc.Err(); err != nil {
		return parsedServingStream{}, fmt.Errorf("scan serving events: %w", err)
	}
	return out, nil
}

func matchGPUStepToServingStep(stepTNs int64, elapsedMs float64, gpuSteps []gpuvisGPUStep, matched []bool) int {
	if stepTNs <= 0 || len(gpuSteps) == 0 {
		return -1
	}
	spanNs := int64(elapsedMs * 1e6)
	if spanNs < gpuvisStepMatchToleranceNs {
		spanNs = gpuvisStepMatchToleranceNs
	}
	winLo := stepTNs - spanNs
	winHi := stepTNs + gpuvisStepMatchToleranceNs
	best := -1
	bestDist := int64(math.MaxInt64)
	for i, g := range gpuSteps {
		if matched[i] {
			continue
		}
		if g.endNs < winLo || g.startNs > winHi {
			continue
		}
		dist := g.startNs - stepTNs
		if dist < 0 {
			dist = -dist
		}
		if dist < bestDist {
			bestDist = dist
			best = i
		}
	}
	return best
}

func setJSONElapsedMs(raw []byte, elapsedMs float64) ([]byte, bool) {
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		return nil, false
	}
	if iterObj, ok := obj["iter"].(map[string]any); ok {
		iterObj["elapsed_ms"] = elapsedMs
	} else {
		obj["iter"] = map[string]any{"elapsed_ms": elapsedMs}
		delete(obj, "elapsed_ms")
	}
	updated, err := json.Marshal(obj)
	if err != nil {
		return nil, false
	}
	return updated, true
}

func minPositiveTime(steps []gpuvisGPUStep, ticks []gpuvisGPUTickEvent) int64 {
	var minT int64
	for _, s := range steps {
		if s.startNs > 0 && (minT == 0 || s.startNs < minT) {
			minT = s.startNs
		}
	}
	for _, t := range ticks {
		if t.TNs > 0 && (minT == 0 || t.TNs < minT) {
			minT = t.TNs
		}
	}
	return minT
}

func timelineRecordsOrigin(decoded timeline.Records) int64 {
	var origin int64
	consider := func(ts int64) {
		if ts > 0 && (origin == 0 || ts < origin) {
			origin = ts
		}
	}
	for _, g := range decoded.Graphs {
		consider(g.Start)
	}
	for _, a := range decoded.Activities {
		consider(a.Start)
	}
	for _, s := range decoded.PMSamples {
		consider(s.Start)
	}
	for _, r := range decoded.Ranges {
		consider(r.Start)
	}
	return origin
}

func filterTimelineRecordsForGPUVis(decoded timeline.Records, winStart, winEnd int64) timeline.Records {
	out := decoded
	out.Activities = nil
	for _, a := range decoded.Activities {
		if a.End >= winStart && a.Start <= winEnd {
			out.Activities = append(out.Activities, a)
		}
	}
	out.Graphs = nil
	for _, g := range decoded.Graphs {
		if g.End >= winStart && g.Start <= winEnd {
			out.Graphs = append(out.Graphs, g)
		}
	}
	out.PMSamples = nil
	for _, s := range decoded.PMSamples {
		if s.End >= winStart && s.Start <= winEnd {
			out.PMSamples = append(out.PMSamples, s)
		}
	}
	out.Ranges = nil
	for _, r := range decoded.Ranges {
		if r.End >= winStart && r.Start <= winEnd {
			out.Ranges = append(out.Ranges, r)
		}
	}
	return out
}
