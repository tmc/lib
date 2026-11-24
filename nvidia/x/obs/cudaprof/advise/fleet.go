package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// DefaultFleetSignalRatio is the minimum |delta| / pooledNoiseFloor ratio
// required to classify an A/B metric difference as [FleetVerdictSignal].
const DefaultFleetSignalRatio = 2.0

// DefaultLaunchRateDriftPct is the maximum allowed relative launch-rate spread
// (%) across replicas before a comparability issue is flagged.
const DefaultLaunchRateDriftPct = 5.0

// DefaultCountDriftPct is the maximum allowed pair-relative difference (%)
// in decode-step or collective counts between compared captures before a
// comparability issue is flagged.
const DefaultCountDriftPct = 5.0

// FleetVerdict classifies an A/B metric difference against the pooled
// replica noise floor.
type FleetVerdict string

const (
	// FleetVerdictSignal indicates the A/B median delta exceeds the pooled
	// replica noise floor by at least [DefaultFleetSignalRatio].
	FleetVerdictSignal FleetVerdict = "SIGNAL"

	// FleetVerdictNoise indicates the A/B median delta falls within the
	// tray-to-tray replica noise floor.
	FleetVerdictNoise FleetVerdict = "NOISE"

	// FleetVerdictInsufficientReplicas indicates at least one arm has fewer
	// than two measured replicas for this metric, so a noise floor cannot be
	// established on both arms.
	FleetVerdictInsufficientReplicas FleetVerdict = "INSUFFICIENT_REPLICAS"
)

// FleetSample is the per-capture tensor-parallel summary vector extracted from
// one tray's multi-rank capture.
type FleetSample struct {
	Name               string         `json:"name"`
	Ranks              int            `json:"ranks"`
	Collectives        int            `json:"collectives"`
	CollectiveByKernel map[string]int `json:"collective_by_kernel,omitempty"`
	Steps              int            `json:"steps,omitempty"`

	WindowNanos             int64              `json:"window_nanos"`
	MeanRankComputeNanos    int64              `json:"mean_rank_compute_nanos"`
	MaxRankComputeNanos     int64              `json:"max_rank_compute_nanos"`
	MeanCollectiveWaitNanos int64              `json:"mean_collective_wait_nanos"`
	MaxCollectiveWaitNanos  int64              `json:"max_collective_wait_nanos"`
	ExposedCommPct          float64            `json:"exposed_comm_pct"`
	HasGPUActive            bool               `json:"has_gpu_active,omitempty"`
	GPUActivePct            float64            `json:"gpu_active_pct,omitempty"`
	HasPhaseSplit           bool               `json:"has_phase_split,omitempty"`
	PrefillNanos            int64              `json:"prefill_nanos,omitempty"`
	DecodeNanos             int64              `json:"decode_nanos,omitempty"`
	PrefillPct              float64            `json:"prefill_pct,omitempty"`
	DecodePct               float64            `json:"decode_pct,omitempty"`
	BatchM                  *BatchMHistogram   `json:"batch_m,omitempty"`
	GPUTelemetry            *FleetGPUTelemetry `json:"gpu_telemetry,omitempty"`

	HasStepSkew  bool  `json:"has_step_skew,omitempty"`
	SkewP50Nanos int64 `json:"skew_p50_nanos,omitempty"`
	SkewP95Nanos int64 `json:"skew_p95_nanos,omitempty"`
	SkewP99Nanos int64 `json:"skew_p99_nanos,omitempty"`

	TotalLaunchRatePerSec float64 `json:"total_launch_rate_per_sec,omitempty"`

	EagerKernels     int     `json:"eager_kernels,omitempty"`
	GraphedKernels   int     `json:"graphed_kernels,omitempty"`
	EagerKernelRatio float64 `json:"eager_kernel_ratio"`

	HasIKET            bool               `json:"has_iket,omitempty"`
	IKETSpinMS         float64            `json:"iket_spin_ms,omitempty"`
	IKETTransferMS     float64            `json:"iket_transfer_ms,omitempty"`
	IKETSpinPct        float64            `json:"iket_spin_pct,omitempty"`
	RankIKETTransferMS map[string]float64 `json:"rank_iket_transfer_ms,omitempty"`
	RankIKETSpinMS     map[string]float64 `json:"rank_iket_spin_ms,omitempty"`

	ComputeByClass     map[string]float64            `json:"compute_by_class,omitempty"`
	RankComputeByClass map[string]map[string]float64 `json:"rank_compute_by_class,omitempty"`

	SMClockMHz      float64            `json:"sm_clock_mhz,omitempty"`
	MemClockMHz     float64            `json:"mem_clock_mhz,omitempty"`
	RankSMClockMHz  map[string]float64 `json:"rank_sm_clock_mhz,omitempty"`
	RankMemClockMHz map[string]float64 `json:"rank_mem_clock_mhz,omitempty"`

	BuildVersion   string `json:"build_version,omitempty"`
	WindowName     string `json:"window_name,omitempty"`
	AnnotateGraphs bool   `json:"annotate_graphs,omitempty"`
	GraphTraceMode string `json:"graph_trace_mode,omitempty"`

	SGLangMetrics *SGLangMetrics        `json:"sglang_metrics,omitempty"`
	PrefixCache   *PrefixCacheTelemetry `json:"prefix_cache,omitempty"`

	RunID         string `json:"run_id,omitempty"`
	HarnessCommit string `json:"harness_commit,omitempty"`
	PodUID        string `json:"pod_uid,omitempty"`
	ProfilerMode  string `json:"profiler_mode,omitempty"`
	GenerationID  string `json:"generation_id,omitempty"`

	Straggler string `json:"straggler,omitempty"`
}

// FleetMetricStats summarizes one metric across a set of replica captures.
type FleetMetricStats struct {
	Metric     string  `json:"metric"`
	Label      string  `json:"label"`
	Unit       string  `json:"unit"`
	Count      int     `json:"count"`
	Median     float64 `json:"median"`
	Mean       float64 `json:"mean"`
	Min        float64 `json:"min"`
	Max        float64 `json:"max"`
	StdDev     float64 `json:"stddev"`
	IQR        float64 `json:"iqr"`
	HalfRange  float64 `json:"half_range"`
	NoiseFloor float64 `json:"noise_floor"`
	CVPct      float64 `json:"cv_pct"`
}

// StragglerCount records how often a rank was the dominant straggler across
// trays in a replica set.
type StragglerCount struct {
	Rank  string  `json:"rank"`
	Count int     `json:"count"`
	Share float64 `json:"share"`
}

// ComparabilityIssue describes one workload or capture-shape discrepancy that
// makes replicas or A/B arms not directly comparable.
type ComparabilityIssue struct {
	Scope    string   `json:"scope"`
	Kind     string   `json:"kind"`
	Kernel   string   `json:"kernel,omitempty"`
	Expected string   `json:"expected"`
	Observed string   `json:"observed"`
	Samples  []string `json:"samples,omitempty"`
	Detail   string   `json:"detail"`
}

// FleetReport is the replica-mode noise-floor summary across N captures of one
// configuration.
type FleetReport struct {
	Replicas            int                  `json:"replicas"`
	Samples             []FleetSample        `json:"samples"`
	Metrics             []FleetMetricStats   `json:"metrics"`
	Stragglers          []StragglerCount     `json:"stragglers,omitempty"`
	Comparable          bool                 `json:"comparable"`
	ComparabilityIssues []ComparabilityIssue `json:"comparability_issues,omitempty"`
	HardwareBaseline    *HWBaselineSummary   `json:"hardware_baseline,omitempty"`
}

// FleetMetricComparison scores one metric's A/B delta against the pooled
// replica noise floor.
type FleetMetricComparison struct {
	Metric           string           `json:"metric"`
	Label            string           `json:"label"`
	Unit             string           `json:"unit"`
	A                FleetMetricStats `json:"a"`
	B                FleetMetricStats `json:"b"`
	Delta            float64          `json:"delta"`
	DeltaPct         float64          `json:"delta_pct"`
	PooledNoiseFloor float64          `json:"pooled_noise_floor"`
	EffectNoiseRatio float64          `json:"effect_noise_ratio"`
	Verdict          FleetVerdict     `json:"verdict"`
}

// FleetCompareReport is the A/B comparison of two replica sets against their
// pooled tray-to-tray noise floor.
type FleetCompareReport struct {
	SignalRatio         float64                 `json:"signal_ratio"`
	A                   FleetReport             `json:"a"`
	B                   FleetReport             `json:"b"`
	Metrics             []FleetMetricComparison `json:"metrics"`
	Comparable          bool                    `json:"comparable"`
	ComparabilityIssues []ComparabilityIssue    `json:"comparability_issues,omitempty"`
	HardwareBaseline    *HWBaselineSummary      `json:"hardware_baseline,omitempty"`
}

// SummarizeFleetCapture extracts a [FleetSample] from the ranks of one
// capture (single-process or multi-rank). Any [Rank.Keep] window filter on
// ranks is honored for both timeline metrics and per-step skew percentiles.
func SummarizeFleetCapture(name string, ranks []Rank, align Alignment) (FleetSample, error) {
	if len(ranks) == 0 {
		return FleetSample{}, fmt.Errorf("summarize fleet capture: need at least one rank")
	}
	if len(ranks) == 1 {
		return summarizeSingleRankFleetCapture(name, ranks[0])
	}
	report, err := AnalyzeRanks(ranks, align)
	if err != nil {
		return FleetSample{}, err
	}
	tl := report.Ranks
	sample := FleetSample{
		Name:        name,
		Ranks:       len(tl.Ranks),
		Collectives: tl.Collectives,
		Straggler:   tl.Straggler,
	}
	applyFleetStatusMeta(&sample, ranks)
	sample.SGLangMetrics = extractFleetSGLangMetrics(ranks)
	if len(tl.CollectiveByKernel) > 0 {
		sample.CollectiveByKernel = make(map[string]int, len(tl.CollectiveByKernel))
		for k, v := range tl.CollectiveByKernel {
			sample.CollectiveByKernel[k] = v
		}
	}
	if tl.IKETCollective != nil {
		sample.HasIKET = true
		sample.IKETSpinMS = float64(tl.IKETCollective.MeanSpinNanos) / 1e6
		sample.IKETTransferMS = float64(tl.IKETCollective.MeanTransferNanos) / 1e6
		sample.IKETSpinPct = tl.IKETCollective.SpinPct
		if len(tl.IKETCollective.Ranks) > 0 {
			rankXfer := make(map[string]float64, len(tl.IKETCollective.Ranks))
			rankSpin := make(map[string]float64, len(tl.IKETCollective.Ranks))
			for _, rk := range tl.IKETCollective.Ranks {
				if rk.JoinedLaunches > 0 || rk.SpinNanos > 0 || rk.TransferNanos > 0 {
					rankXfer[rk.Rank] = float64(rk.TransferNanos) / 1e6
					rankSpin[rk.Rank] = float64(rk.SpinNanos) / 1e6
				}
			}
			if len(rankXfer) > 0 {
				sample.RankIKETTransferMS = rankXfer
				sample.RankIKETSpinMS = rankSpin
			}
		}
	}

	var (
		hasBounds          bool
		minStart           int64
		maxEnd             int64
		computeSum         int64
		maxCompute         int64
		waitSum            int64
		maxWait            int64
		exposedSum         int64
		spanSum            int64
		launchRateSum      float64
		eagerKernels       int
		graphedKernels     int
		trayClassSum       = make(map[string]float64)
		rankComputeByClass = make(map[string]map[string]float64)
		rankPrimaryDev     = make([]uint32, len(ranks))
		rankHasDev         = make([]bool, len(ranks))
	)

	for i, r := range ranks {
		rs := tl.Ranks[i]
		off := rs.OffsetNanos
		streams, _ := timeline.Events(r.Capture)

		var rankSpanMin, rankSpanMax int64
		var rankHasEv bool
		var computeIvs []interval
		rankClassMS := make(map[string]float64)
		devCounts := make(map[uint32]int)

		for _, evs := range streams {
			for _, ev := range evs {
				if ev.End <= ev.Start {
					continue
				}
				if r.Keep != nil && !r.Keep(ev.Start, ev.End) {
					continue
				}
				s := int64(ev.Start) + off
				e := int64(ev.End) + off
				if !hasBounds {
					minStart, maxEnd, hasBounds = s, e, true
				} else {
					minStart = min(minStart, s)
					maxEnd = max(maxEnd, e)
				}
				if !rankHasEv {
					rankSpanMin, rankSpanMax, rankHasEv = s, e, true
				} else {
					rankSpanMin = min(rankSpanMin, s)
					rankSpanMax = max(rankSpanMax, e)
				}
				if strings.EqualFold(ev.Subtype, "kernel") {
					if ev.GraphID != 0 {
						graphedKernels++
					} else {
						eagerKernels++
					}
					cls := fleetKernelClass(ev)
					durMS := float64(ev.End-ev.Start) / 1e6
					rankClassMS[cls] += durMS
					trayClassSum[cls] += durMS
					devCounts[ev.Device]++
					if commKind(ev) == "" {
						computeIvs = append(computeIvs, interval{ev.Start, ev.End})
					}
				} else if strings.EqualFold(ev.Subtype, "memcpy") && ClassifyKVEvent(ev) == KVClassIO {
					durMS := float64(ev.End-ev.Start) / 1e6
					rankClassMS[string(KVClassIO)] += durMS
					trayClassSum[string(KVClassIO)] += durMS
					devCounts[ev.Device]++
				}
			}
		}

		if len(rankClassMS) > 0 {
			rankName := rs.Name
			if rankName == "" {
				rankName = r.Name
			}
			rankComputeByClass[rankName] = rankClassMS
		}
		if len(devCounts) > 0 {
			var bestDev uint32
			bestCount := -1
			for dev, cnt := range devCounts {
				if cnt > bestCount || (cnt == bestCount && dev < bestDev) {
					bestDev = dev
					bestCount = cnt
				}
			}
			rankPrimaryDev[i] = bestDev
			rankHasDev[i] = true
		}

		rankSpan := rs.SpanNanos
		if rankSpan == 0 && rankHasEv && rankSpanMax > rankSpanMin {
			rankSpan = rankSpanMax - rankSpanMin
		}
		rankCompute := rs.ComputeNanos
		if rankCompute == 0 && len(computeIvs) > 0 {
			rankCompute = int64(total(union(computeIvs)))
		}

		spanSum += rankSpan
		exposedSum += rs.ExposedCommNanos
		computeSum += rankCompute
		maxCompute = max(maxCompute, rankCompute)
		waitSum += rs.WaitNanos
		maxWait = max(maxWait, rs.WaitNanos)
		launchRateSum += rs.HostLaunchRatePerSec
	}

	if hasBounds && maxEnd > minStart {
		sample.WindowNanos = maxEnd - minStart
	} else {
		for _, rs := range tl.Ranks {
			sample.WindowNanos = max(sample.WindowNanos, rs.SpanNanos)
		}
	}
	if n := int64(len(tl.Ranks)); n > 0 {
		sample.MeanRankComputeNanos = computeSum / n
		sample.MaxRankComputeNanos = maxCompute
		sample.MeanCollectiveWaitNanos = waitSum / n
		sample.MaxCollectiveWaitNanos = maxWait
		if len(trayClassSum) > 0 {
			sample.ComputeByClass = make(map[string]float64, len(trayClassSum))
			for cls, sum := range trayClassSum {
				sample.ComputeByClass[cls] = sum / float64(n)
			}
		}
	}
	if len(rankComputeByClass) > 0 {
		sample.RankComputeByClass = rankComputeByClass
	}
	sample.SMClockMHz, sample.MemClockMHz, sample.RankSMClockMHz, sample.RankMemClockMHz =
		extractFleetClocks(ranks, tl.Ranks, rankPrimaryDev, rankHasDev)
	sample.PrefixCache = extractFleetPrefixCache(ranks)
	if spanSum > 0 {
		sample.ExposedCommPct = float64(exposedSum) / float64(spanSum) * 100
	}
	sample.TotalLaunchRatePerSec = launchRateSum
	sample.EagerKernels = eagerKernels
	sample.GraphedKernels = graphedKernels
	if totalKernels := eagerKernels + graphedKernels; totalKernels > 0 {
		sample.EagerKernelRatio = float64(eagerKernels) / float64(totalKernels)
	}

	// Optional step-level skew percentiles (CUDA Graph replays or NVTX steps).
	if stepReport, err := AnalyzeRankSteps(ranks, align, StepOptions{}); err == nil && len(stepReport.Steps) > 0 {
		applyStepMetrics(&sample, ranks, stepReport)
	}
	// When no graph or NVTX steps fall inside the selected window (for example
	// an eager-only window), fall back to the matched collective arrival skews
	// already measured within the window by AnalyzeRanks.
	if !sample.HasStepSkew && len(tl.collectiveSkews) > 0 {
		sample.HasStepSkew = true
		sample.SkewP50Nanos = percentileInt64(tl.collectiveSkews, 0.50)
		sample.SkewP95Nanos = percentileInt64(tl.collectiveSkews, 0.95)
		sample.SkewP99Nanos = percentileInt64(tl.collectiveSkews, 0.99)
	}
	if spanSum > 0 {
		activeSum := computeSum + exposedSum
		if activeSum > spanSum {
			activeSum = spanSum
		}
		sample.HasGPUActive = true
		sample.GPUActivePct = float64(activeSum) / float64(spanSum) * 100
	}
	applyFleetExtendedTelemetry(&sample, ranks)

	return sample, nil
}

func applyFleetStatusMeta(sample *FleetSample, ranks []Rank) {
	for _, r := range ranks {
		if r.Capture == nil || len(r.Capture.Files) == 0 {
			continue
		}
		raw, ok := r.Capture.Files["capture-status.json"]
		if !ok || len(raw) == 0 {
			continue
		}
		var envelope struct {
			Status struct {
				Cudaprof struct {
					Revision string `json:"revision"`
				} `json:"cudaprof"`
				AgentIdentity struct {
					AgentRevision string `json:"agent_revision"`
				} `json:"agent_identity"`
				AnnotateGraphs *struct {
					Active bool `json:"active"`
				} `json:"annotate_graphs"`
				RunIdentity *struct {
					RunID         string `json:"run_id"`
					HarnessCommit string `json:"harness_commit"`
					PodUID        string `json:"pod_uid"`
					ProfilerMode  string `json:"profiler_mode"`
					GenerationID  string `json:"generation_id"`
				} `json:"run_identity"`
			} `json:"status"`
		}
		if json.Unmarshal(raw, &envelope) != nil {
			continue
		}
		rev := strings.TrimSpace(envelope.Status.Cudaprof.Revision)
		if rev == "" || strings.EqualFold(rev, "unknown") {
			rev = strings.TrimSpace(envelope.Status.AgentIdentity.AgentRevision)
		}
		if rev != "" && !strings.EqualFold(rev, "unknown") {
			sample.BuildVersion = rev
		}
		if envelope.Status.AnnotateGraphs != nil && envelope.Status.AnnotateGraphs.Active {
			sample.AnnotateGraphs = true
		}
		if ri := envelope.Status.RunIdentity; ri != nil {
			sample.RunID = strings.TrimSpace(ri.RunID)
			sample.HarnessCommit = strings.TrimSpace(ri.HarnessCommit)
			sample.PodUID = strings.TrimSpace(ri.PodUID)
			sample.ProfilerMode = strings.TrimSpace(ri.ProfilerMode)
			sample.GenerationID = strings.TrimSpace(ri.GenerationID)
		}
		return
	}
}

func extractFleetSGLangMetrics(ranks []Rank) *SGLangMetrics {
	for _, r := range ranks {
		if r.Capture == nil || len(r.Capture.Files) == 0 {
			continue
		}
		if raw, ok := r.Capture.Files["sglang-metrics.json"]; ok && len(raw) > 0 {
			var m SGLangMetrics
			if json.Unmarshal(raw, &m) == nil && !m.Empty() {
				return &m
			}
		}
		if raw, ok := r.Capture.Files["sglang-run.json"]; ok && len(raw) > 0 {
			var env struct {
				SGLangMetrics *SGLangMetrics `json:"sglang_metrics"`
			}
			if json.Unmarshal(raw, &env) == nil && !env.SGLangMetrics.Empty() {
				return env.SGLangMetrics
			}
		}
	}
	return nil
}

func applyStepMetrics(sample *FleetSample, ranks []Rank, stepReport *RankStepReport) {
	hasKeep := false
	for _, r := range ranks {
		if r.Keep != nil {
			hasKeep = true
			break
		}
	}
	if !hasKeep {
		sample.Steps = len(stepReport.Steps)
		sample.HasStepSkew = true
		sample.SkewP50Nanos = stepReport.SkewP50Nanos
		sample.SkewP95Nanos = stepReport.SkewP95Nanos
		sample.SkewP99Nanos = stepReport.SkewP99Nanos
		if stepReport.Straggler != "" {
			sample.Straggler = stepReport.Straggler
		}
		return
	}

	var skews []int64
	lastCounts := make([]int, len(ranks))
	for _, sb := range stepReport.Steps {
		kept := true
		for i, rm := range sb.Ranks {
			if i >= len(ranks) || ranks[i].Keep == nil {
				continue
			}
			off := stepReport.Ranks[i].OffsetNanos
			rawStart := rm.StartNanos - off
			rawEnd := rm.EndNanos - off
			if rawStart < 0 || rawEnd < rawStart || !ranks[i].Keep(uint64(rawStart), uint64(rawEnd)) {
				kept = false
				break
			}
		}
		if !kept {
			continue
		}
		skews = append(skews, sb.SkewNanos)
		for i, rm := range sb.Ranks {
			if rm.ArrivedLast && i < len(lastCounts) {
				lastCounts[i]++
			}
		}
	}
	if len(skews) == 0 {
		return
	}
	sample.Steps = len(skews)
	sample.HasStepSkew = true
	sample.SkewP50Nanos = percentileInt64(skews, 0.50)
	sample.SkewP95Nanos = percentileInt64(skews, 0.95)
	sample.SkewP99Nanos = percentileInt64(skews, 0.99)

	best := 0
	for i := range lastCounts {
		if lastCounts[i] > lastCounts[best] {
			best = i
		}
	}
	if lastCounts[best]*2 > len(skews) {
		sample.Straggler = ranks[best].Name
	}
}

type fleetMetricDef struct {
	key     string
	label   string
	unit    string
	extract func(FleetSample) (float64, bool)
}

var fleetMetrics = []fleetMetricDef{
	{
		key: "window_ms", label: "window", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.WindowNanos) / 1e6, true },
	},
	{
		key: "mean_rank_compute_ms", label: "mean rank compute", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.MeanRankComputeNanos) / 1e6, true },
	},
	{
		key: "max_rank_compute_ms", label: "max rank compute", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.MaxRankComputeNanos) / 1e6, true },
	},
	{
		key: "mean_coll_wait_ms", label: "mean coll wait", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.MeanCollectiveWaitNanos) / 1e6, s.Ranks != 1 },
	},
	{
		key: "max_coll_wait_ms", label: "max coll wait", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.MaxCollectiveWaitNanos) / 1e6, s.Ranks != 1 },
	},
	{
		key: "exposed_comm_pct", label: "exposed comm", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.ExposedCommPct, s.Ranks != 1 },
	},
	{
		key: "gpu_active_pct", label: "GPU active", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.GPUActivePct, s.HasGPUActive },
	},
	{
		key: "prefill_pct", label: "prefill share", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.PrefillPct, s.HasPhaseSplit },
	},
	{
		key: "decode_pct", label: "decode share", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.DecodePct, s.HasPhaseSplit },
	},
	{
		key: "skew_p50_us", label: "rank skew p50", unit: "us",
		extract: func(s FleetSample) (float64, bool) { return float64(s.SkewP50Nanos) / 1e3, s.HasStepSkew },
	},
	{
		key: "skew_p95_us", label: "rank skew p95", unit: "us",
		extract: func(s FleetSample) (float64, bool) { return float64(s.SkewP95Nanos) / 1e3, s.HasStepSkew },
	},
	{
		key: "skew_p99_us", label: "rank skew p99", unit: "us",
		extract: func(s FleetSample) (float64, bool) { return float64(s.SkewP99Nanos) / 1e3, s.HasStepSkew },
	},
	{
		key: "launch_rate_per_s", label: "launch API rate", unit: "/s",
		extract: func(s FleetSample) (float64, bool) { return s.TotalLaunchRatePerSec, true },
	},
	{
		key: "eager_kernel_ratio", label: "eager kernel ratio", unit: "ratio",
		extract: func(s FleetSample) (float64, bool) { return s.EagerKernelRatio, true },
	},
	{
		key: "iket_spin_ms", label: "IKET spin", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return s.IKETSpinMS, s.HasIKET },
	},
	{
		key: "iket_transfer_ms", label: "IKET transfer", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return s.IKETTransferMS, s.HasIKET },
	},
	{
		key: "iket_spin_pct", label: "IKET spin share", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.IKETSpinPct, s.HasIKET },
	},
}

// AnalyzeReplicas computes the per-metric distribution and tray-to-tray noise
// floor across a set of replica captures of the same configuration.
func AnalyzeReplicas(samples []FleetSample) FleetReport {
	return analyzeReplicasWithScope(samples, "replicas")
}

func analyzeReplicasWithScope(samples []FleetSample, scope string) FleetReport {
	out := FleetReport{
		Replicas: len(samples),
		Samples:  append([]FleetSample(nil), samples...),
		Metrics:  make([]FleetMetricStats, 0, len(fleetMetrics)),
	}
	for _, def := range fleetMetrics {
		vals := make([]float64, 0, len(samples))
		for _, s := range samples {
			if v, ok := def.extract(s); ok {
				vals = append(vals, v)
			}
		}
		out.Metrics = append(out.Metrics, computeMetricStats(def, vals))
	}
	if len(samples) > 0 && !isSingleProcessSamples(samples) {
		counts := make(map[string]int)
		for _, s := range samples {
			k := s.Straggler
			if k == "" {
				k = "(none)"
			}
			counts[k]++
		}
		dist := make([]StragglerCount, 0, len(counts))
		for rank, c := range counts {
			dist = append(dist, StragglerCount{
				Rank:  rank,
				Count: c,
				Share: float64(c) / float64(len(samples)),
			})
		}
		sort.Slice(dist, func(i, j int) bool {
			if dist[i].Count != dist[j].Count {
				return dist[i].Count > dist[j].Count
			}
			return dist[i].Rank < dist[j].Rank
		})
		out.Stragglers = dist
	}
	out.ComparabilityIssues = checkReplicaComparability(scope, samples)
	out.Comparable = len(out.ComparabilityIssues) == 0
	return out
}

// CompareFleets compares two replica sets (A as baseline, B as candidate) and
// classifies each metric's median delta against the pooled replica noise floor.
func CompareFleets(a, b []FleetSample) FleetCompareReport {
	repA := analyzeReplicasWithScope(a, "A")
	repB := analyzeReplicasWithScope(b, "B")
	out := FleetCompareReport{
		SignalRatio: DefaultFleetSignalRatio,
		A:           repA,
		B:           repB,
		Metrics:     make([]FleetMetricComparison, len(fleetMetrics)),
	}
	for i := range fleetMetrics {
		sa := repA.Metrics[i]
		sb := repB.Metrics[i]
		cmp := FleetMetricComparison{
			Metric: sa.Metric,
			Label:  sa.Label,
			Unit:   sa.Unit,
			A:      sa,
			B:      sb,
		}
		if sa.Count > 0 && sb.Count > 0 {
			cmp.Delta = sb.Median - sa.Median
			if sa.Median != 0 {
				cmp.DeltaPct = cmp.Delta / math.Abs(sa.Median) * 100
			}
		}
		if sa.Count < 2 || sb.Count < 2 {
			cmp.Verdict = FleetVerdictInsufficientReplicas
			out.Metrics[i] = cmp
			continue
		}
		pooled := pooledNoise(sa.NoiseFloor, sa.Count, sb.NoiseFloor, sb.Count)
		cmp.PooledNoiseFloor = pooled
		absDelta := math.Abs(cmp.Delta)
		switch {
		case pooled == 0 && absDelta == 0:
			cmp.EffectNoiseRatio = 0
			cmp.Verdict = FleetVerdictNoise
		case pooled == 0 && absDelta > 0:
			cmp.EffectNoiseRatio = 0
			cmp.Verdict = FleetVerdictSignal
		default:
			cmp.EffectNoiseRatio = absDelta / pooled
			if cmp.EffectNoiseRatio >= out.SignalRatio {
				cmp.Verdict = FleetVerdictSignal
			} else {
				cmp.Verdict = FleetVerdictNoise
			}
		}
		out.Metrics[i] = cmp
	}
	var issues []ComparabilityIssue
	issues = append(issues, repA.ComparabilityIssues...)
	issues = append(issues, repB.ComparabilityIssues...)
	issues = append(issues, checkABComparability(a, b)...)
	out.ComparabilityIssues = issues
	out.Comparable = len(issues) == 0
	return out
}

func checkReplicaComparability(scope string, samples []FleetSample) []ComparabilityIssue {
	if len(samples) < 2 {
		return nil
	}
	var issues []ComparabilityIssue

	// 0a. Graph annotation consistency: never mix annotate_graphs=true and false.
	if issue, ok := checkAnnotateGraphsReplicaConsistency(scope, samples); ok {
		issues = append(issues, issue)
	}

	// 0b. Build version consistency across replicas.
	if issue, ok := checkStringReplicaConsistency(scope, "build_version", "build version", "(unknown)", samples, func(s FleetSample) string { return s.BuildVersion }); ok {
		issues = append(issues, issue)
	}

	// 0c. Window name consistency across replicas.
	if issue, ok := checkStringReplicaConsistency(scope, "window_name", "window name", "(whole capture)", samples, func(s FleetSample) string { return s.WindowName }); ok {
		issues = append(issues, issue)
	}

	// 0d. Profiler mode consistency: never mix profiled captures with unprofiled or different profiler modes.
	if issue, ok := checkStringReplicaConsistency(scope, "profiler_mode", "profiler mode", "(unknown)", samples, func(s FleetSample) string { return s.ProfilerMode }); ok {
		issues = append(issues, issue)
	}

	// 1. Decode-step count consistency (pair-relative tolerance).
	hasSteps := false
	for _, s := range samples {
		if s.Steps > 0 {
			hasSteps = true
			break
		}
	}
	if hasSteps {
		if issue, ok := checkIntReplicaConsistency(scope, "steps", "", "decode step count", samples, func(s FleetSample) int { return s.Steps }); ok {
			issues = append(issues, issue)
		}
	}

	// 2. Total collective count consistency (pair-relative tolerance).
	if issue, ok := checkIntReplicaConsistency(scope, "collectives", "", "total collective count", samples, func(s FleetSample) int { return s.Collectives }); ok {
		issues = append(issues, issue)
	}

	// 3. Per-kernel collective count consistency (pair-relative tolerance).
	kernels := collectKernelNames(samples)
	for _, k := range kernels {
		if issue, ok := checkIntReplicaConsistency(scope, "collective_kernel", k, fmt.Sprintf("collective kernel %s count", k), samples, func(s FleetSample) int { return s.CollectiveByKernel[k] }); ok {
			issues = append(issues, issue)
		}
	}

	// 4. Launch-rate drift > DefaultLaunchRateDriftPct between replicas.
	if issue, ok := checkLaunchRateDrift(scope, samples); ok {
		issues = append(issues, issue)
	}

	// 5. Prefix-cache hit-rate stratification (> DefaultPrefixCacheMismatchPP).
	if issue, ok := checkPrefixCacheReplicaConsistency(scope, samples); ok {
		issues = append(issues, issue)
	}

	return issues
}

func checkABComparability(a, b []FleetSample) []ComparabilityIssue {
	if len(a) == 0 || len(b) == 0 {
		return nil
	}
	var issues []ComparabilityIssue

	// 0a. Refuse comparing graph-annotated vs unannotated captures across A vs B.
	annA, mixedA := uniformBool(a, func(s FleetSample) bool { return s.AnnotateGraphs })
	annB, mixedB := uniformBool(b, func(s FleetSample) bool { return s.AnnotateGraphs })
	if !mixedA && !mixedB && annA != annB {
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "annotate_graphs",
			Expected: fmt.Sprintf("annotate_graphs=%t", annA),
			Observed: fmt.Sprintf("annotate_graphs=%t", annB),
			Detail:   fmt.Sprintf("cannot compare graph-annotated (annotate_graphs=%t) against unannotated (annotate_graphs=%t) captures", annA, annB),
		})
	}

	// 0b. Warn when build version differs between A and B.
	verA := modeString(a, func(s FleetSample) string { return s.BuildVersion })
	verB := modeString(b, func(s FleetSample) string { return s.BuildVersion })
	if (verA != "" || verB != "") && verA != verB {
		dispA, dispB := verA, verB
		if dispA == "" {
			dispA = "(unknown)"
		}
		if dispB == "" {
			dispB = "(unknown)"
		}
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "build_version",
			Expected: dispA,
			Observed: dispB,
			Detail:   fmt.Sprintf("build version differs between A and B: A=%s vs B=%s", dispA, dispB),
		})
	}

	// 0c. Warn when window name differs between A and B.
	winA := modeString(a, func(s FleetSample) string { return s.WindowName })
	winB := modeString(b, func(s FleetSample) string { return s.WindowName })
	if (winA != "" || winB != "") && winA != winB {
		dispA, dispB := winA, winB
		if dispA == "" {
			dispA = "(whole capture)"
		}
		if dispB == "" {
			dispB = "(whole capture)"
		}
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "window_name",
			Expected: dispA,
			Observed: dispB,
			Detail:   fmt.Sprintf("window name differs between A and B: A=%s vs B=%s", dispA, dispB),
		})
	}

	// 0d. Refuse silently mixing different profiler modes (or profiled vs unprofiled) across A vs B.
	pmA := modeString(a, func(s FleetSample) string { return s.ProfilerMode })
	pmB := modeString(b, func(s FleetSample) string { return s.ProfilerMode })
	if (pmA != "" || pmB != "") && pmA != pmB {
		dispA, dispB := pmA, pmB
		if dispA == "" {
			dispA = "(unknown)"
		}
		if dispB == "" {
			dispB = "(unknown)"
		}
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "profiler_mode",
			Expected: dispA,
			Observed: dispB,
			Detail:   fmt.Sprintf("profiler mode differs between A and B: A=%s vs B=%s", dispA, dispB),
		})
	}

	// 1. Decode-step counts across A vs B (pair-relative tolerance).
	stepsA := medianInt(a, func(s FleetSample) int { return s.Steps })
	stepsB := medianInt(b, func(s FleetSample) int { return s.Steps })
	if (stepsA > 0 || stepsB > 0) && relCountDiffPct(stepsA, stepsB) > DefaultCountDriftPct {
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "steps",
			Expected: fmt.Sprintf("%d", stepsA),
			Observed: fmt.Sprintf("%d", stepsB),
			Detail:   fmt.Sprintf("decode step count differs between A and B by %.1f%% (tolerance %.0f%%): A median %d vs B median %d", relCountDiffPct(stepsA, stepsB), DefaultCountDriftPct, stepsA, stepsB),
		})
	}

	// 2. Total collective counts across A vs B (pair-relative tolerance).
	collA := medianInt(a, func(s FleetSample) int { return s.Collectives })
	collB := medianInt(b, func(s FleetSample) int { return s.Collectives })
	if relCountDiffPct(collA, collB) > DefaultCountDriftPct {
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "collectives",
			Expected: fmt.Sprintf("%d", collA),
			Observed: fmt.Sprintf("%d", collB),
			Detail:   fmt.Sprintf("total collective count differs between A and B by %.1f%% (tolerance %.0f%%): A median %d vs B median %d", relCountDiffPct(collA, collB), DefaultCountDriftPct, collA, collB),
		})
	}

	// 3. Per-kernel collective counts across A vs B (pair-relative tolerance).
	kernels := collectKernelNames(a, b)
	for _, k := range kernels {
		medA := medianInt(a, func(s FleetSample) int { return s.CollectiveByKernel[k] })
		medB := medianInt(b, func(s FleetSample) int { return s.CollectiveByKernel[k] })
		if relCountDiffPct(medA, medB) > DefaultCountDriftPct {
			issues = append(issues, ComparabilityIssue{
				Scope:    "A vs B",
				Kind:     "collective_kernel",
				Kernel:   k,
				Expected: fmt.Sprintf("%d", medA),
				Observed: fmt.Sprintf("%d", medB),
				Detail:   fmt.Sprintf("collective kernel %s count differs between A and B by %.1f%% (tolerance %.0f%%): A median %d vs B median %d", k, relCountDiffPct(medA, medB), DefaultCountDriftPct, medA, medB),
			})
		}
	}

	// 4. Prefix-cache hit-rate stratification across A vs B (> DefaultPrefixCacheMismatchPP).
	if issue, ok := checkPrefixCacheABConsistency(a, b); ok {
		issues = append(issues, issue)
	}

	return issues
}

func extractFleetPrefixCache(ranks []Rank) *PrefixCacheTelemetry {
	var (
		cachedSum float64
		totalSum  float64
		rates     []float64
		source    string
	)
	for _, r := range ranks {
		if r.Capture == nil || len(r.Capture.Files) == 0 {
			continue
		}
		pc := ExtractPrefixCacheTelemetry(r.Capture.Files)
		if pc == nil || !pc.Available {
			continue
		}
		if source == "" {
			source = pc.Source
		}
		cachedSum += pc.CachedTokens
		totalSum += pc.TotalSeqTokens
		rates = append(rates, pc.HitRate)
	}
	if len(rates) == 0 {
		return nil
	}
	rate := medianFloat64(rates)
	if totalSum > 0 {
		rate = cachedSum / totalSum
	}
	return &PrefixCacheTelemetry{
		Available:      true,
		Source:         source,
		CachedTokens:   cachedSum,
		TotalSeqTokens: totalSum,
		HitRate:        rate,
		Bucket:         PrefixCacheBucket(rate),
	}
}

func checkPrefixCacheReplicaConsistency(scope string, samples []FleetSample) (ComparabilityIssue, bool) {
	var rates []float64
	var names []string
	for _, s := range samples {
		if s.PrefixCache != nil && s.PrefixCache.Available {
			rates = append(rates, s.PrefixCache.HitRate)
			names = append(names, s.Name)
		}
	}
	if len(rates) < 2 {
		return ComparabilityIssue{}, false
	}
	minR, maxR := rates[0], rates[0]
	for _, r := range rates[1:] {
		if r < minR {
			minR = r
		}
		if r > maxR {
			maxR = r
		}
	}
	spreadPP := (maxR - minR) * 100.0
	if spreadPP <= DefaultPrefixCacheMismatchPP {
		return ComparabilityIssue{}, false
	}
	med := medianFloat64(rates)
	var outliers []string
	var desc []string
	for i, r := range rates {
		if math.Abs(r-med)*100.0 > DefaultPrefixCacheMismatchPP/2.0 {
			outliers = append(outliers, names[i])
			desc = append(desc, fmt.Sprintf("%s=%.1f%% (%s)", names[i], r*100.0, PrefixCacheBucket(r)))
		}
	}
	if len(outliers) == 0 {
		outliers = names
		for i, r := range rates {
			desc = append(desc, fmt.Sprintf("%s=%.1f%% (%s)", names[i], r*100.0, PrefixCacheBucket(r)))
		}
	}
	return ComparabilityIssue{
		Scope:    scope,
		Kind:     "prefix_cache_hit_rate",
		Expected: fmt.Sprintf("%.1f%% (%s)", med*100.0, PrefixCacheBucket(med)),
		Observed: fmt.Sprintf("%.1f%%..%.1f%%", minR*100.0, maxR*100.0),
		Samples:  outliers,
		Detail:   fmt.Sprintf("prefix-cache hit rate spread across %s is %.1f pp (tolerance %.0f pp): %s; stratify by prefix-hit bucket", scope, spreadPP, DefaultPrefixCacheMismatchPP, strings.Join(desc, ", ")),
	}, true
}

func checkPrefixCacheABConsistency(a, b []FleetSample) (ComparabilityIssue, bool) {
	var ratesA, ratesB []float64
	for _, s := range a {
		if s.PrefixCache != nil && s.PrefixCache.Available {
			ratesA = append(ratesA, s.PrefixCache.HitRate)
		}
	}
	for _, s := range b {
		if s.PrefixCache != nil && s.PrefixCache.Available {
			ratesB = append(ratesB, s.PrefixCache.HitRate)
		}
	}
	if len(ratesA) == 0 || len(ratesB) == 0 {
		return ComparabilityIssue{}, false
	}
	medA := medianFloat64(ratesA)
	medB := medianFloat64(ratesB)
	diffPP := math.Abs(medB-medA) * 100.0
	if diffPP <= DefaultPrefixCacheMismatchPP {
		return ComparabilityIssue{}, false
	}
	return ComparabilityIssue{
		Scope:    "A vs B",
		Kind:     "prefix_cache_hit_rate",
		Expected: fmt.Sprintf("%.1f%% (%s)", medA*100.0, PrefixCacheBucket(medA)),
		Observed: fmt.Sprintf("%.1f%% (%s)", medB*100.0, PrefixCacheBucket(medB)),
		Detail:   fmt.Sprintf("prefix-cache hit rate differs between A and B by %.1f pp (tolerance %.0f pp): A median %.1f%% [%s] vs B median %.1f%% [%s]; stratify by prefix-hit bucket before comparing", diffPP, DefaultPrefixCacheMismatchPP, medA*100.0, PrefixCacheBucket(medA), medB*100.0, PrefixCacheBucket(medB)),
	}, true
}

func checkAnnotateGraphsReplicaConsistency(scope string, samples []FleetSample) (ComparabilityIssue, bool) {
	var annotated, unannotated []string
	for _, s := range samples {
		if s.AnnotateGraphs {
			annotated = append(annotated, s.Name)
		} else {
			unannotated = append(unannotated, s.Name)
		}
	}
	if len(annotated) == 0 || len(unannotated) == 0 {
		return ComparabilityIssue{}, false
	}
	expected := "annotate_graphs=false"
	observed := "annotate_graphs=true"
	outliers := annotated
	if len(annotated) > len(unannotated) {
		expected = "annotate_graphs=true"
		observed = "annotate_graphs=false"
		outliers = unannotated
	}
	return ComparabilityIssue{
		Scope:    scope,
		Kind:     "annotate_graphs",
		Expected: expected,
		Observed: observed,
		Samples:  outliers,
		Detail:   fmt.Sprintf("mixed graph-annotated (annotate_graphs=true: %s) and unannotated (annotate_graphs=false: %s) captures in %s", strings.Join(annotated, ", "), strings.Join(unannotated, ", "), scope),
	}, true
}

func checkStringReplicaConsistency(scope, kind, label, emptyLabel string, samples []FleetSample, get func(FleetSample) string) (ComparabilityIssue, bool) {
	hasNonEmpty := false
	counts := make(map[string]int)
	for _, s := range samples {
		v := get(s)
		if v != "" {
			hasNonEmpty = true
		}
		counts[v]++
	}
	if !hasNonEmpty || len(counts) <= 1 {
		return ComparabilityIssue{}, false
	}
	ref := modeString(samples, get)
	var outlierNames []string
	var outlierDesc []string
	seenObs := make(map[string]bool)
	var obsVals []string
	for _, s := range samples {
		v := get(s)
		if v != ref {
			disp := v
			if disp == "" {
				disp = emptyLabel
			}
			outlierNames = append(outlierNames, s.Name)
			outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%s", s.Name, disp))
			if !seenObs[disp] {
				seenObs[disp] = true
				obsVals = append(obsVals, disp)
			}
		}
	}
	sort.Strings(obsVals)
	expDisp := ref
	if expDisp == "" {
		expDisp = emptyLabel
	}
	return ComparabilityIssue{
		Scope:    scope,
		Kind:     kind,
		Expected: expDisp,
		Observed: strings.Join(obsVals, ", "),
		Samples:  outlierNames,
		Detail:   fmt.Sprintf("%s mismatch across %s: expected %s, outliers: %s", label, scope, expDisp, strings.Join(outlierDesc, ", ")),
	}, true
}

func uniformBool(samples []FleetSample, get func(FleetSample) bool) (val bool, mixed bool) {
	if len(samples) == 0 {
		return false, false
	}
	first := get(samples[0])
	for _, s := range samples[1:] {
		if get(s) != first {
			return false, true
		}
	}
	return first, false
}

func modeString(samples []FleetSample, get func(FleetSample) string) string {
	counts := make(map[string]int, len(samples))
	for _, s := range samples {
		counts[get(s)]++
	}
	bestVal := ""
	bestCount := -1
	for v, c := range counts {
		if c > bestCount || (c == bestCount && (bestVal == "" || (v != "" && v < bestVal))) {
			bestVal = v
			bestCount = c
		}
	}
	return bestVal
}

func relCountDiffPct(a, b int) float64 {
	if a == b {
		return 0
	}
	hi := max(a, b)
	if hi <= 0 {
		return 0
	}
	return math.Abs(float64(b-a)) / float64(hi) * 100
}

func checkIntReplicaConsistency(scope, kind, kernel, label string, samples []FleetSample, get func(FleetSample) int) (ComparabilityIssue, bool) {
	vals := make([]int, len(samples))
	minV, maxV := 0, 0
	for i, s := range samples {
		v := get(s)
		vals[i] = v
		if i == 0 || v < minV {
			minV = v
		}
		if i == 0 || v > maxV {
			maxV = v
		}
	}
	if minV == maxV || relCountDiffPct(minV, maxV) <= DefaultCountDriftPct {
		return ComparabilityIssue{}, false
	}
	sorted := append([]int(nil), vals...)
	sort.Ints(sorted)
	ref := sorted[len(sorted)/2]

	var outlierNames []string
	var outlierDesc []string
	for i, s := range samples {
		if relCountDiffPct(vals[i], ref) > DefaultCountDriftPct {
			outlierNames = append(outlierNames, s.Name)
			outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%d", s.Name, vals[i]))
		}
	}
	if len(outlierNames) == 0 {
		for i, s := range samples {
			if vals[i] == minV || vals[i] == maxV {
				outlierNames = append(outlierNames, s.Name)
				outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%d", s.Name, vals[i]))
			}
		}
	}
	observed := fmt.Sprintf("%d..%d", minV, maxV)
	if len(outlierNames) == 1 {
		for i := range samples {
			if relCountDiffPct(vals[i], ref) > DefaultCountDriftPct {
				observed = fmt.Sprintf("%d", vals[i])
				break
			}
		}
	}
	return ComparabilityIssue{
		Scope:    scope,
		Kind:     kind,
		Kernel:   kernel,
		Expected: fmt.Sprintf("%d", ref),
		Observed: observed,
		Samples:  outlierNames,
		Detail:   fmt.Sprintf("%s mismatch across %s (%.1f%% spread, tolerance %.0f%%): median %d, outliers: %s", label, scope, relCountDiffPct(minV, maxV), DefaultCountDriftPct, ref, strings.Join(outlierDesc, ", ")),
	}, true
}

func checkLaunchRateDrift(scope string, samples []FleetSample) (ComparabilityIssue, bool) {
	rates := make([]float64, 0, len(samples))
	hasPositive := false
	for _, s := range samples {
		if s.TotalLaunchRatePerSec > 0 {
			hasPositive = true
		}
		rates = append(rates, s.TotalLaunchRatePerSec)
	}
	if !hasPositive {
		return ComparabilityIssue{}, false
	}
	sorted := append([]float64(nil), rates...)
	sort.Float64s(sorted)
	minR, maxR := sorted[0], sorted[len(sorted)-1]
	med := quantileFloat64(sorted, 0.50)

	var spreadPct float64
	if med > 0 {
		spreadPct = (maxR - minR) / med * 100
	} else {
		spreadPct = 100.0
	}
	if spreadPct <= DefaultLaunchRateDriftPct {
		return ComparabilityIssue{}, false
	}

	var outlierNames []string
	var outlierDesc []string
	for i, s := range samples {
		devPct := 0.0
		if med > 0 {
			devPct = math.Abs(rates[i]-med) / med * 100
		} else if rates[i] > 0 {
			devPct = 100.0
		}
		if devPct > DefaultLaunchRateDriftPct {
			outlierNames = append(outlierNames, s.Name)
			outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%.1f/s (%+.1f%%)", s.Name, rates[i], (rates[i]-med)/max(med, 1e-9)*100))
		}
	}
	if len(outlierNames) == 0 {
		for i, s := range samples {
			if rates[i] == minR || rates[i] == maxR {
				outlierNames = append(outlierNames, s.Name)
				outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%.1f/s", s.Name, rates[i]))
			}
		}
	}
	return ComparabilityIssue{
		Scope:    scope,
		Kind:     "launch_rate",
		Expected: fmt.Sprintf("%.1f/s (±%.0f%%)", med, DefaultLaunchRateDriftPct),
		Observed: fmt.Sprintf("%.1f..%.1f/s (%.1f%% spread)", minR, maxR, spreadPct),
		Samples:  outlierNames,
		Detail:   fmt.Sprintf("launch rate drift %.1f%% exceeds %.0f%% across %s (median %.1f/s; %s)", spreadPct, DefaultLaunchRateDriftPct, scope, med, strings.Join(outlierDesc, ", ")),
	}, true
}

func collectKernelNames(groups ...[]FleetSample) []string {
	seen := make(map[string]bool)
	for _, g := range groups {
		for _, s := range g {
			for k := range s.CollectiveByKernel {
				seen[k] = true
			}
		}
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]string, 0, len(seen))
	for k := range seen {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func medianInt(samples []FleetSample, get func(FleetSample) int) int {
	if len(samples) == 0 {
		return 0
	}
	vals := make([]int, len(samples))
	for i, s := range samples {
		vals[i] = get(s)
	}
	sort.Ints(vals)
	return vals[len(vals)/2]
}

func computeMetricStats(def fleetMetricDef, vals []float64) FleetMetricStats {
	st := FleetMetricStats{
		Metric: def.key,
		Label:  def.label,
		Unit:   def.unit,
		Count:  len(vals),
	}
	if len(vals) == 0 {
		return st
	}
	sorted := make([]float64, len(vals))
	copy(sorted, vals)
	sort.Float64s(sorted)

	var sum float64
	for _, v := range sorted {
		sum += v
	}
	mean := sum / float64(len(sorted))
	st.Mean = mean
	st.Min = sorted[0]
	st.Max = sorted[len(sorted)-1]
	st.Median = quantileFloat64(sorted, 0.50)
	st.HalfRange = (st.Max - st.Min) / 2
	st.IQR = quantileFloat64(sorted, 0.75) - quantileFloat64(sorted, 0.25)

	if len(sorted) >= 2 {
		var sq float64
		for _, v := range sorted {
			d := v - mean
			sq += d * d
		}
		st.StdDev = math.Sqrt(sq / float64(len(sorted)-1))
	}
	st.NoiseFloor = max(st.StdDev, st.HalfRange)
	if mean != 0 {
		st.CVPct = st.StdDev / math.Abs(mean) * 100
	}
	return st
}

// quantileFloat64 computes the linear-interpolated quantile p in [0, 1] over a
// non-empty ascending slice (R type 7).
func quantileFloat64(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 1 {
		return sorted[0]
	}
	pos := p * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func pooledNoise(noiseA float64, nA int, noiseB float64, nB int) float64 {
	denom := nA + nB - 2
	if denom <= 0 {
		return max(noiseA, noiseB)
	}
	num := float64(nA-1)*noiseA*noiseA + float64(nB-1)*noiseB*noiseB
	return math.Sqrt(num / float64(denom))
}

// Table renders the replica noise-floor report as an aligned plain-text table.
func (r FleetReport) Table() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Fleet replica noise floor (%d capture(s))\n\n", r.Replicas)
	writeComparabilityWarning(&sb, r.ComparabilityIssues)
	tw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "METRIC\tN\tMEDIAN\tMEAN\tMIN\tMAX\tSTDDEV\tIQR\tHALF-RANGE\tNOISE\tCV%")
	singleProc := isSingleProcessSamples(r.Samples)
	for _, m := range r.Metrics {
		if m.Count == 0 {
			if singleProc && isCrossRankOnlyMetric(m.Metric) {
				continue
			}
			fmt.Fprintf(tw, "%s (%s)\t0\t-\t-\t-\t-\t-\t-\t-\t-\t-\n", m.Label, m.Unit)
			continue
		}
		fmt.Fprintf(tw, "%s (%s)\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%.1f%%\n",
			m.Label, m.Unit, m.Count,
			fmtFleetVal(m.Unit, m.Median),
			fmtFleetVal(m.Unit, m.Mean),
			fmtFleetVal(m.Unit, m.Min),
			fmtFleetVal(m.Unit, m.Max),
			fmtFleetVal(m.Unit, m.StdDev),
			fmtFleetVal(m.Unit, m.IQR),
			fmtFleetVal(m.Unit, m.HalfRange),
			fmtFleetVal(m.Unit, m.NoiseFloor),
			m.CVPct,
		)
	}
	tw.Flush()
	if len(r.Stragglers) > 0 {
		sb.WriteString("\nStraggler distribution: ")
		sb.WriteString(formatStragglers(r.Stragglers))
		sb.WriteString("\n")
	}
	if r.HardwareBaseline != nil {
		sb.WriteString("\n")
		sb.WriteString(r.HardwareBaseline.Table())
	}
	return sb.String()
}

// Table renders the A/B fleet comparison as an aligned plain-text table.
func (r FleetCompareReport) Table() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Fleet A/B comparison (A: %d capture(s), B: %d capture(s); signal >= %.1fx noise)\n\n",
		r.A.Replicas, r.B.Replicas, r.SignalRatio)
	writeComparabilityWarning(&sb, r.ComparabilityIssues)
	tw := tabwriter.NewWriter(&sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "METRIC\tA MEDIAN\tB MEDIAN\tDELTA\tDELTA%\tNOISE FLOOR\tEFFECT/NOISE\tVERDICT")
	singleProc := isSingleProcessSamples(r.A.Samples) && isSingleProcessSamples(r.B.Samples)
	for _, m := range r.Metrics {
		if singleProc && m.A.Count == 0 && m.B.Count == 0 && isCrossRankOnlyMetric(m.Metric) {
			continue
		}
		aVal, bVal, deltaStr, pctStr := "-", "-", "-", "-"
		if m.A.Count > 0 {
			aVal = fmtFleetVal(m.Unit, m.A.Median)
		}
		if m.B.Count > 0 {
			bVal = fmtFleetVal(m.Unit, m.B.Median)
		}
		if m.A.Count > 0 && m.B.Count > 0 {
			deltaStr = fmtFleetDelta(m.Unit, m.Delta)
			if m.A.Median != 0 {
				pctStr = fmt.Sprintf("%+.1f%%", m.DeltaPct)
			}
		}
		noiseStr := "-"
		snrStr := "-"
		if m.Verdict != FleetVerdictInsufficientReplicas {
			noiseStr = fmtFleetVal(m.Unit, m.PooledNoiseFloor)
			if m.PooledNoiseFloor == 0 && m.Delta != 0 {
				snrStr = "inf"
			} else {
				snrStr = fmt.Sprintf("%.2fx", m.EffectNoiseRatio)
			}
		}
		fmt.Fprintf(tw, "%s (%s)\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n",
			m.Label, m.Unit, aVal, bVal, deltaStr, pctStr, noiseStr, snrStr, m.Verdict)
	}
	tw.Flush()
	if len(r.A.Stragglers) > 0 || len(r.B.Stragglers) > 0 {
		fmt.Fprintf(&sb, "\nStragglers A: %s\n", formatStragglers(r.A.Stragglers))
		fmt.Fprintf(&sb, "Stragglers B: %s\n", formatStragglers(r.B.Stragglers))
	}
	if r.HardwareBaseline != nil {
		sb.WriteString("\n")
		sb.WriteString(r.HardwareBaseline.Table())
	}
	return sb.String()
}

func writeComparabilityWarning(sb *strings.Builder, issues []ComparabilityIssue) {
	if len(issues) == 0 {
		return
	}
	fmt.Fprintf(sb, "WARNING: INCOMPARABLE CAPTURES (%d issue(s)) -- results may reflect workload/batch mismatch\n\n", len(issues))
	tw := tabwriter.NewWriter(sb, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "SCOPE\tKIND\tKERNEL\tEXPECTED\tOBSERVED\tDETAIL")
	for _, iss := range issues {
		kernel := iss.Kernel
		if kernel == "" {
			kernel = "-"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n",
			iss.Scope, iss.Kind, kernel, iss.Expected, iss.Observed, iss.Detail)
	}
	tw.Flush()
	sb.WriteString("\n")
}

func formatStragglers(dist []StragglerCount) string {
	if len(dist) == 0 {
		return "(none)"
	}
	parts := make([]string, len(dist))
	for i, s := range dist {
		parts[i] = fmt.Sprintf("%s %d (%.0f%%)", s.Rank, s.Count, s.Share*100)
	}
	return strings.Join(parts, ", ")
}

func fmtFleetVal(unit string, v float64) string {
	switch unit {
	case "ms":
		return fmt.Sprintf("%.3f", v)
	case "us", "%", "/s":
		return fmt.Sprintf("%.1f", v)
	case "ratio":
		return fmt.Sprintf("%.3f", v)
	default:
		return fmt.Sprintf("%.3f", v)
	}
}

func fmtFleetDelta(unit string, v float64) string {
	switch unit {
	case "ms":
		return fmt.Sprintf("%+.3f", v)
	case "us", "%", "/s":
		return fmt.Sprintf("%+.1f", v)
	case "ratio":
		return fmt.Sprintf("%+.3f", v)
	default:
		return fmt.Sprintf("%+.3f", v)
	}
}
