package advise

import (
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

	WindowNanos             int64   `json:"window_nanos"`
	MeanRankComputeNanos    int64   `json:"mean_rank_compute_nanos"`
	MaxRankComputeNanos     int64   `json:"max_rank_compute_nanos"`
	MeanCollectiveWaitNanos int64   `json:"mean_collective_wait_nanos"`
	MaxCollectiveWaitNanos  int64   `json:"max_collective_wait_nanos"`
	ExposedCommPct          float64 `json:"exposed_comm_pct"`

	HasStepSkew  bool  `json:"has_step_skew,omitempty"`
	SkewP50Nanos int64 `json:"skew_p50_nanos,omitempty"`
	SkewP95Nanos int64 `json:"skew_p95_nanos,omitempty"`
	SkewP99Nanos int64 `json:"skew_p99_nanos,omitempty"`

	TotalLaunchRatePerSec float64 `json:"total_launch_rate_per_sec,omitempty"`

	EagerKernels     int     `json:"eager_kernels,omitempty"`
	GraphedKernels   int     `json:"graphed_kernels,omitempty"`
	EagerKernelRatio float64 `json:"eager_kernel_ratio"`

	HasIKET        bool    `json:"has_iket,omitempty"`
	IKETSpinMS     float64 `json:"iket_spin_ms,omitempty"`
	IKETTransferMS float64 `json:"iket_transfer_ms,omitempty"`
	IKETSpinPct    float64 `json:"iket_spin_pct,omitempty"`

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
}

// SummarizeFleetCapture extracts a [FleetSample] from the ranks of one
// multi-rank capture. Any [Rank.Keep] window filter on ranks is honored for
// both timeline metrics and per-step skew percentiles.
func SummarizeFleetCapture(name string, ranks []Rank, align Alignment) (FleetSample, error) {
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
	}

	var (
		hasBounds      bool
		minStart       int64
		maxEnd         int64
		computeSum     int64
		maxCompute     int64
		waitSum        int64
		maxWait        int64
		exposedSum     int64
		spanSum        int64
		launchRateSum  float64
		eagerKernels   int
		graphedKernels int
	)

	for i, r := range ranks {
		rs := tl.Ranks[i]
		off := rs.OffsetNanos
		streams, _ := timeline.Events(r.Capture)

		var rankSpanMin, rankSpanMax int64
		var rankHasEv bool
		var computeIvs []interval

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
					if commKind(ev) == "" {
						computeIvs = append(computeIvs, interval{ev.Start, ev.End})
					}
				}
			}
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
	}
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

	return sample, nil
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
		extract: func(s FleetSample) (float64, bool) { return float64(s.MeanCollectiveWaitNanos) / 1e6, true },
	},
	{
		key: "max_coll_wait_ms", label: "max coll wait", unit: "ms",
		extract: func(s FleetSample) (float64, bool) { return float64(s.MaxCollectiveWaitNanos) / 1e6, true },
	},
	{
		key: "exposed_comm_pct", label: "exposed comm", unit: "%",
		extract: func(s FleetSample) (float64, bool) { return s.ExposedCommPct, true },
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
	if len(samples) > 0 {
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

	// 1. Decode-step count consistency.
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

	// 2. Total collective count consistency.
	if issue, ok := checkIntReplicaConsistency(scope, "collectives", "", "total collective count", samples, func(s FleetSample) int { return s.Collectives }); ok {
		issues = append(issues, issue)
	}

	// 3. Per-kernel collective count consistency.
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

	return issues
}

func checkABComparability(a, b []FleetSample) []ComparabilityIssue {
	if len(a) == 0 || len(b) == 0 {
		return nil
	}
	var issues []ComparabilityIssue

	// 1. Decode-step counts across A vs B.
	stepsA := medianInt(a, func(s FleetSample) int { return s.Steps })
	stepsB := medianInt(b, func(s FleetSample) int { return s.Steps })
	if (stepsA > 0 || stepsB > 0) && stepsA != stepsB {
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "steps",
			Expected: fmt.Sprintf("%d", stepsA),
			Observed: fmt.Sprintf("%d", stepsB),
			Detail:   fmt.Sprintf("decode step count differs between A and B: A median %d vs B median %d", stepsA, stepsB),
		})
	}

	// 2. Total collective counts across A vs B.
	collA := medianInt(a, func(s FleetSample) int { return s.Collectives })
	collB := medianInt(b, func(s FleetSample) int { return s.Collectives })
	if collA != collB {
		issues = append(issues, ComparabilityIssue{
			Scope:    "A vs B",
			Kind:     "collectives",
			Expected: fmt.Sprintf("%d", collA),
			Observed: fmt.Sprintf("%d", collB),
			Detail:   fmt.Sprintf("total collective count differs between A and B: A median %d vs B median %d", collA, collB),
		})
	}

	// 3. Per-kernel collective counts across A vs B.
	kernels := collectKernelNames(a, b)
	for _, k := range kernels {
		medA := medianInt(a, func(s FleetSample) int { return s.CollectiveByKernel[k] })
		medB := medianInt(b, func(s FleetSample) int { return s.CollectiveByKernel[k] })
		if medA != medB {
			issues = append(issues, ComparabilityIssue{
				Scope:    "A vs B",
				Kind:     "collective_kernel",
				Kernel:   k,
				Expected: fmt.Sprintf("%d", medA),
				Observed: fmt.Sprintf("%d", medB),
				Detail:   fmt.Sprintf("collective kernel %s count differs between A and B: A median %d vs B median %d", k, medA, medB),
			})
		}
	}

	return issues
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
	if minV == maxV {
		return ComparabilityIssue{}, false
	}
	sorted := append([]int(nil), vals...)
	sort.Ints(sorted)
	ref := sorted[len(sorted)/2]

	var outlierNames []string
	var outlierDesc []string
	for i, s := range samples {
		if vals[i] != ref {
			outlierNames = append(outlierNames, s.Name)
			outlierDesc = append(outlierDesc, fmt.Sprintf("%s=%d", s.Name, vals[i]))
		}
	}
	observed := fmt.Sprintf("%d..%d", minV, maxV)
	if len(outlierNames) == 1 {
		for i := range samples {
			if vals[i] != ref {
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
		Detail:   fmt.Sprintf("%s mismatch across %s: median %d, outliers: %s", label, scope, ref, strings.Join(outlierDesc, ", ")),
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
	for _, m := range r.Metrics {
		if m.Count == 0 {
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
	for _, m := range r.Metrics {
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
