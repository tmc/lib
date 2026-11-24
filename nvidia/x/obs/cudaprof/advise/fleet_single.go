package advise

import (
	"encoding/json"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// FleetGPUTelemetry summarizes unprivileged NVML clock, thermal, power, and
// throttle telemetry extracted from capture-status.json (when collected).
type FleetGPUTelemetry struct {
	SampleCount     int      `json:"sample_count,omitempty"`
	SMClockMinMHz   float64  `json:"sm_clock_min_mhz,omitempty"`
	SMClockMaxMHz   float64  `json:"sm_clock_max_mhz,omitempty"`
	MemClockMaxMHz  float64  `json:"mem_clock_max_mhz,omitempty"`
	PeakTempC       uint32   `json:"peak_temperature_c,omitempty"`
	PeakPowerMW     uint32   `json:"peak_power_mw,omitempty"`
	Throttled       bool     `json:"throttled"`
	ThrottleReasons []string `json:"throttle_reasons,omitempty"`
}

func summarizeSingleRankFleetCapture(name string, r Rank) (FleetSample, error) {
	if r.Capture == nil {
		return FleetSample{}, errNilRankCapture(r.Name)
	}
	streams, _ := timeline.Events(r.Capture)
	if r.Keep != nil {
		for s, evs := range streams {
			kept := evs[:0:0]
			for _, ev := range evs {
				if r.Keep(ev.Start, ev.End) {
					kept = append(kept, ev)
				}
			}
			streams[s] = kept
		}
	}
	cadence := analyzeRankHostCadence(r.Capture, streams, r.Keep)

	sample := FleetSample{
		Name:  name,
		Ranks: 1,
	}
	ranks := []Rank{r}
	applyFleetStatusMeta(&sample, ranks)
	sample.SGLangMetrics = extractFleetSGLangMetrics(ranks)

	var (
		hasBounds      bool
		minStart       int64
		maxEnd         int64
		computeIvs     []interval
		activeIvs      []interval
		eagerKernels   int
		graphedKernels int
		rankClassMS    = make(map[string]float64)
		devCounts      = make(map[uint32]int)
	)
	for _, evs := range streams {
		for _, ev := range evs {
			if ev.End <= ev.Start {
				continue
			}
			s := int64(ev.Start)
			e := int64(ev.End)
			if !hasBounds {
				minStart, maxEnd, hasBounds = s, e, true
			} else {
				minStart = min(minStart, s)
				maxEnd = max(maxEnd, e)
			}
			activeIvs = append(activeIvs, interval{ev.Start, ev.End})
			if strings.EqualFold(ev.Subtype, "kernel") {
				if ev.GraphID != 0 {
					graphedKernels++
				} else {
					eagerKernels++
				}
				cls := fleetKernelClass(ev)
				rankClassMS[cls] += float64(ev.End-ev.Start) / 1e6
				devCounts[ev.Device]++
				if commKind(ev) == "" {
					computeIvs = append(computeIvs, interval{ev.Start, ev.End})
				}
			} else if strings.EqualFold(ev.Subtype, "memcpy") && ClassifyKVEvent(ev) == KVClassIO {
				rankClassMS[string(KVClassIO)] += float64(ev.End-ev.Start) / 1e6
				devCounts[ev.Device]++
			}
		}
	}

	if hasBounds && maxEnd > minStart {
		sample.WindowNanos = maxEnd - minStart
	}
	computeNS := int64(total(union(computeIvs)))
	sample.MeanRankComputeNanos = computeNS
	sample.MaxRankComputeNanos = computeNS
	if sample.WindowNanos > 0 {
		activeNS := int64(total(union(activeIvs)))
		sample.HasGPUActive = true
		sample.GPUActivePct = float64(activeNS) / float64(sample.WindowNanos) * 100
		if sample.GPUActivePct > 100 {
			sample.GPUActivePct = 100
		}
	}

	rankName := r.Name
	if rankName == "" {
		rankName = "rank0"
	}
	if len(rankClassMS) > 0 {
		sample.ComputeByClass = make(map[string]float64, len(rankClassMS))
		for cls, ms := range rankClassMS {
			sample.ComputeByClass[cls] = ms
		}
		sample.RankComputeByClass = map[string]map[string]float64{rankName: rankClassMS}
	}

	var primaryDev [1]uint32
	var hasDev [1]bool
	if len(devCounts) > 0 {
		var bestDev uint32
		bestCount := -1
		for dev, cnt := range devCounts {
			if cnt > bestCount || (cnt == bestCount && dev < bestDev) {
				bestDev = dev
				bestCount = cnt
			}
		}
		primaryDev[0] = bestDev
		hasDev[0] = true
	}

	rs := []RankSummary{{Name: rankName, SpanNanos: sample.WindowNanos, ComputeNanos: computeNS, HostLaunchRatePerSec: cadence.ratePerSec}}
	sample.SMClockMHz, sample.MemClockMHz, sample.RankSMClockMHz, sample.RankMemClockMHz =
		extractFleetClocks(ranks, rs, primaryDev[:], hasDev[:])
	sample.PrefixCache = extractFleetPrefixCache(ranks)
	sample.TotalLaunchRatePerSec = cadence.ratePerSec
	sample.EagerKernels = eagerKernels
	sample.GraphedKernels = graphedKernels
	if totalKernels := eagerKernels + graphedKernels; totalKernels > 0 {
		sample.EagerKernelRatio = float64(eagerKernels) / float64(totalKernels)
	}

	applyFleetExtendedTelemetry(&sample, ranks)
	return sample, nil
}

func errNilRankCapture(name string) error {
	return &nilRankCaptureError{name: name}
}

type nilRankCaptureError struct{ name string }

func (e *nilRankCaptureError) Error() string {
	return "summarize fleet capture: rank " + e.name + ": nil capture"
}

// applyFleetExtendedTelemetry populates NVML gpu_telemetry, prefill/decode
// phase split, and batch-M histogram on sample for both single- and multi-rank
// captures.
func applyFleetExtendedTelemetry(sample *FleetSample, ranks []Rank) {
	if gt := extractFleetGPUTelemetry(ranks); gt != nil {
		sample.GPUTelemetry = gt
		if sample.SMClockMHz == 0 && gt.SMClockMaxMHz > 0 {
			sample.SMClockMHz = gt.SMClockMaxMHz
		}
		if sample.MemClockMHz == 0 && gt.MemClockMaxMHz > 0 {
			sample.MemClockMHz = gt.MemClockMaxMHz
		}
	}
	if prefillNS, decodeNS, ok := extractFleetPhaseSplit(ranks); ok {
		sample.HasPhaseSplit = true
		sample.PrefillNanos = prefillNS
		sample.DecodeNanos = decodeNS
		if tot := prefillNS + decodeNS; tot > 0 {
			sample.PrefillPct = float64(prefillNS) / float64(tot) * 100
			sample.DecodePct = float64(decodeNS) / float64(tot) * 100
		}
	}
	if hist := extractFleetBatchM(ranks); hist != nil {
		sample.BatchM = hist
		if sample.Steps == 0 && hist.TotalSteps > 0 {
			sample.Steps = hist.TotalSteps
		}
	}
}

// extractFleetGPUTelemetry parses status.phase_receipt.gpu_telemetry or
// status.gpu_telemetry from capture-status.json.
func extractFleetGPUTelemetry(ranks []Rank) *FleetGPUTelemetry {
	type devTelemetry struct {
		MinSMClockMHz   uint32   `json:"min_sm_clock_mhz"`
		MaxSMClockMHz   uint32   `json:"max_sm_clock_mhz"`
		StartSMClockMHz uint32   `json:"start_sm_clock_mhz"`
		EndSMClockMHz   uint32   `json:"end_sm_clock_mhz"`
		MaxMemClockMHz  uint32   `json:"max_mem_clock_mhz"`
		PeakTempC       uint32   `json:"peak_temperature_c"`
		PeakPowerMW     uint32   `json:"peak_power_mw"`
		Throttled       bool     `json:"throttled"`
		ThrottleReasons []string `json:"throttle_reasons"`
	}
	type telemetryBlock struct {
		SampleCount     int            `json:"sample_count"`
		Throttled       bool           `json:"throttled"`
		ThrottleReasons []string       `json:"throttle_reasons"`
		Devices         []devTelemetry `json:"devices"`
	}
	for _, r := range ranks {
		if r.Capture == nil || len(r.Capture.Files) == 0 {
			continue
		}
		raw, ok := r.Capture.Files["capture-status.json"]
		if !ok || len(raw) == 0 {
			continue
		}
		var env struct {
			Status struct {
				GPUTelemetry *telemetryBlock `json:"gpu_telemetry"`
				PhaseReceipt *struct {
					GPUTelemetry *telemetryBlock `json:"gpu_telemetry"`
				} `json:"phase_receipt"`
			} `json:"status"`
		}
		if json.Unmarshal(raw, &env) != nil {
			continue
		}
		src := env.Status.GPUTelemetry
		if env.Status.PhaseReceipt != nil && env.Status.PhaseReceipt.GPUTelemetry != nil {
			if src == nil || len(src.Devices) == 0 {
				src = env.Status.PhaseReceipt.GPUTelemetry
			}
		}
		if src == nil {
			continue
		}
		out := &FleetGPUTelemetry{
			SampleCount: src.SampleCount,
			Throttled:   src.Throttled,
		}
		seenReason := make(map[string]bool)
		addReason := func(reason string) {
			reason = strings.TrimSpace(reason)
			if reason == "" || seenReason[reason] {
				return
			}
			seenReason[reason] = true
			out.ThrottleReasons = append(out.ThrottleReasons, reason)
		}
		for _, reason := range src.ThrottleReasons {
			addReason(reason)
		}
		for _, d := range src.Devices {
			if d.Throttled {
				out.Throttled = true
			}
			for _, reason := range d.ThrottleReasons {
				addReason(reason)
			}
			minSM := d.MinSMClockMHz
			if minSM == 0 {
				minSM = d.StartSMClockMHz
			}
			if minSM > 0 && (out.SMClockMinMHz == 0 || float64(minSM) < out.SMClockMinMHz) {
				out.SMClockMinMHz = float64(minSM)
			}
			maxSM := d.MaxSMClockMHz
			if maxSM == 0 {
				maxSM = max(d.StartSMClockMHz, d.EndSMClockMHz)
			}
			if float64(maxSM) > out.SMClockMaxMHz {
				out.SMClockMaxMHz = float64(maxSM)
			}
			if float64(d.MaxMemClockMHz) > out.MemClockMaxMHz {
				out.MemClockMaxMHz = float64(d.MaxMemClockMHz)
			}
			if d.PeakTempC > out.PeakTempC {
				out.PeakTempC = d.PeakTempC
			}
			if d.PeakPowerMW > out.PeakPowerMW {
				out.PeakPowerMW = d.PeakPowerMW
			}
		}
		if out.SampleCount > 0 || out.SMClockMaxMHz > 0 || out.PeakTempC > 0 || out.PeakPowerMW > 0 || out.Throttled || len(out.ThrottleReasons) > 0 {
			return out
		}
	}
	return nil
}

// extractFleetPhaseSplit computes prefill vs decode union durations from NVTX
// ranges on the first rank carrying prefill/decode phase markers.
func extractFleetPhaseSplit(ranks []Rank) (prefillNS, decodeNS int64, ok bool) {
	for _, r := range ranks {
		if r.Capture == nil {
			continue
		}
		journals, err := timeline.Journals(r.Capture)
		if err != nil {
			continue
		}
		recs, err := timeline.Decode(journals, timeline.MaxRecords, maxFleetDecodeBytes)
		if err != nil {
			continue
		}
		var prefillIvs, decodeIvs []interval
		for _, rg := range recs.Ranges {
			if rg.Start <= 0 || rg.End <= rg.Start {
				continue
			}
			if r.Keep != nil && !r.Keep(uint64(rg.Start), uint64(rg.End)) {
				continue
			}
			low := strings.ToLower(rg.Name)
			switch {
			case strings.Contains(low, "prefill"):
				prefillIvs = append(prefillIvs, interval{uint64(rg.Start), uint64(rg.End)})
			case strings.Contains(low, "decode"):
				decodeIvs = append(decodeIvs, interval{uint64(rg.Start), uint64(rg.End)})
			}
		}
		if len(prefillIvs) > 0 || len(decodeIvs) > 0 {
			return int64(total(union(prefillIvs))), int64(total(union(decodeIvs))), true
		}
	}
	return 0, 0, false
}

// extractFleetBatchM builds a BatchMHistogram from the first rank's capture
// when step records are present.
func extractFleetBatchM(ranks []Rank) *BatchMHistogram {
	for _, r := range ranks {
		if r.Capture == nil {
			continue
		}
		journals, err := timeline.Journals(r.Capture)
		if err != nil {
			continue
		}
		recs, err := timeline.Decode(journals, timeline.MaxRecords, maxFleetDecodeBytes)
		if err != nil {
			continue
		}
		var keep func(start, end int64) bool
		if r.Keep != nil {
			rk := r.Keep
			keep = func(start, end int64) bool {
				if start < 0 || end < start {
					return false
				}
				return rk(uint64(start), uint64(end))
			}
		}
		hist := BuildBatchMHistogram(recs, BatchMOptions{Keep: keep})
		if hist != nil && hist.TotalSteps > 0 {
			return hist
		}
	}
	return nil
}

const maxFleetDecodeBytes = 64 << 20

func isSingleProcessSamples(samples []FleetSample) bool {
	if len(samples) == 0 {
		return false
	}
	for _, s := range samples {
		if s.Ranks >= 2 {
			return false
		}
	}
	return true
}

func isCrossRankOnlyMetric(key string) bool {
	switch key {
	case "mean_coll_wait_ms", "max_coll_wait_ms", "exposed_comm_pct",
		"skew_p50_us", "skew_p95_us", "skew_p99_us",
		"iket_spin_ms", "iket_transfer_ms", "iket_spin_pct":
		return true
	default:
		return false
	}
}
