package timeline

import (
	"math"
	"sort"
	"strings"
)

// DefaultPMMetrics is the default CUPTI PM sampling metric preset covering SM
// activity, tensor pipe activity, and NVLink RX/TX throughput.
var DefaultPMMetrics = []string{
	"sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
	"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
	"nvlrx__bytes.sum.per_second",
	"nvltx__bytes.sum.per_second",
}

// PMSample is one periodic hardware performance monitor sample decoded from a
// capture journal (wire.KindPMSample, kind="pmsample").
type PMSample struct {
	Sequence uint64             `json:"sequence,omitempty"`
	Journal  string             `json:"journal,omitempty"`
	Device   uint32             `json:"device"`
	Start    int64              `json:"start_ns"`
	End      int64              `json:"end_ns"`
	Metrics  map[string]float64 `json:"metrics"`
}

// PMSamplingOverhead records the PM sampling collector's own runtime and loss
// counters from the journal summary record (kind="pmsampling").
type PMSamplingOverhead struct {
	Requested       bool     `json:"requested"`
	Active          bool     `json:"active"`
	IntervalUS      uint64   `json:"interval_us,omitempty"`
	Samples         uint64   `json:"samples"`
	Written         uint64   `json:"written"`
	Dropped         uint64   `json:"dropped,omitempty"`
	Overflows       uint64   `json:"overflows,omitempty"`
	DecodeCalls     uint64   `json:"decode_calls,omitempty"`
	DecodeNanos     uint64   `json:"decode_nanos,omitempty"`
	CollectionNanos uint64   `json:"collection_nanos,omitempty"`
	Metrics         []string `json:"metrics,omitempty"`
	Error           string   `json:"error,omitempty"`
}

// PMMetricStat summarizes one PM sampling metric over the aligned timeline.
type PMMetricStat struct {
	Name    string  `json:"name"`
	Samples int     `json:"samples"`
	Mean    float64 `json:"mean"`
	P50     float64 `json:"p50"`
	P95     float64 `json:"p95"`
	Max     float64 `json:"max"`
}

// PMSamplingSummary aggregates timeline-aligned PM samples into SM active,
// tensor pipe active, and NVLink throughput summaries alongside collector
// overhead statistics.
type PMSamplingSummary struct {
	Samples              int                 `json:"samples"`
	AlignedSamples       int                 `json:"aligned_samples"`
	WindowStart          int64               `json:"window_start_ns,omitempty"`
	WindowEnd            int64               `json:"window_end_ns,omitempty"`
	SMActivePct          *PMMetricStat       `json:"sm_active_pct,omitempty"`
	TensorPipePct        *PMMetricStat       `json:"tensor_pipe_pct,omitempty"`
	NVLinkRxBytesPerSec  *PMMetricStat       `json:"nvlink_rx_bytes_per_sec,omitempty"`
	NVLinkTxBytesPerSec  *PMMetricStat       `json:"nvlink_tx_bytes_per_sec,omitempty"`
	NVLinkThroughputGBps *float64            `json:"nvlink_throughput_gbps,omitempty"`
	Metrics              []PMMetricStat      `json:"metrics,omitempty"`
	Overhead             *PMSamplingOverhead `json:"overhead,omitempty"`
}

// PMSamplingSummary computes the timeline-aligned PM sampling summary for r, or
// nil when r carries neither PM samples nor PM sampling overhead records.
func (r Records) PMSamplingSummary() *PMSamplingSummary {
	return summarizePMSampling(r.PMSamples, r.PMSampling, r.Activities, r.Graphs)
}

// SummarizePMSampling aligns samples to the device activity span in activities
// (when present) and aggregates SM active, tensor pipe active, NVLink
// throughput, and per-metric statistics.
func SummarizePMSampling(samples []PMSample, activities []Activity, overhead *PMSamplingOverhead) *PMSamplingSummary {
	return summarizePMSampling(samples, overhead, activities)
}

func summarizePMSampling(samples []PMSample, overhead *PMSamplingOverhead, activitySlices ...[]Activity) *PMSamplingSummary {
	var winStart, winEnd int64
	hasWindow := false
	for _, activities := range activitySlices {
		for _, a := range activities {
			if a.Start <= 0 || a.End < a.Start {
				continue
			}
			if !hasWindow {
				winStart, winEnd = a.Start, a.End
				hasWindow = true
				continue
			}
			if a.Start < winStart {
				winStart = a.Start
			}
			if a.End > winEnd {
				winEnd = a.End
			}
		}
	}
	return SummarizePMSamplingWindow(samples, winStart, winEnd, hasWindow, overhead)
}

// SummarizePMSamplingWindow aligns samples to the explicit [winStart, winEnd]
// window (when hasWindow is true) without copying the activity or sample slices,
// and aggregates SM active, tensor pipe active, NVLink throughput, and
// per-metric statistics.
func SummarizePMSamplingWindow(samples []PMSample, winStart, winEnd int64, hasWindow bool, overhead *PMSamplingOverhead) *PMSamplingSummary {
	if len(samples) == 0 && overhead == nil {
		return nil
	}
	summary := &PMSamplingSummary{
		Samples: len(samples),
	}
	if overhead != nil {
		cp := *overhead
		if len(overhead.Metrics) > 0 {
			cp.Metrics = append([]string(nil), overhead.Metrics...)
		}
		summary.Overhead = &cp
	}
	if len(samples) == 0 {
		return summary
	}

	aligned := 0
	if hasWindow {
		summary.WindowStart = winStart
		summary.WindowEnd = winEnd
		for i := range samples {
			if samples[i].End >= winStart && samples[i].Start <= winEnd {
				aligned++
			}
		}
	}
	summary.AlignedSamples = aligned
	useWindow := hasWindow && aligned > 0
	sampleCap := aligned
	if !useWindow {
		// No sample overlapped the activity window (or no activities were
		// present); summarize all retained samples while keeping AlignedSamples=0
		// when a window existed so callers can see alignment coverage.
		sampleCap = len(samples)
		if !hasWindow {
			summary.AlignedSamples = len(samples)
			for i := range samples {
				if i == 0 || samples[i].Start < summary.WindowStart {
					summary.WindowStart = samples[i].Start
				}
				if i == 0 || samples[i].End > summary.WindowEnd {
					summary.WindowEnd = samples[i].End
				}
			}
		}
	}

	byMetric := make(map[string][]float64)
	for i := range samples {
		s := &samples[i]
		if useWindow && (s.End < winStart || s.Start > winEnd) {
			continue
		}
		for k, v := range s.Metrics {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				continue
			}
			vals, ok := byMetric[k]
			if !ok {
				vals = make([]float64, 0, sampleCap)
			}
			byMetric[k] = append(vals, v)
		}
	}
	names := make([]string, 0, len(byMetric))
	for k := range byMetric {
		names = append(names, k)
	}
	sort.Strings(names)

	summary.Metrics = make([]PMMetricStat, 0, len(names))
	for _, name := range names {
		stat := computePMMetricStatInPlace(name, byMetric[name])
		summary.Metrics = append(summary.Metrics, stat)
		cp := stat
		switch classifyPMMetric(name) {
		case "sm_active":
			if summary.SMActivePct == nil {
				summary.SMActivePct = &cp
			}
		case "tensor_pipe":
			if summary.TensorPipePct == nil {
				summary.TensorPipePct = &cp
			}
		case "nvlink_rx":
			if summary.NVLinkRxBytesPerSec == nil {
				summary.NVLinkRxBytesPerSec = &cp
			}
		case "nvlink_tx":
			if summary.NVLinkTxBytesPerSec == nil {
				summary.NVLinkTxBytesPerSec = &cp
			}
		}
	}
	if summary.NVLinkRxBytesPerSec != nil || summary.NVLinkTxBytesPerSec != nil {
		var totalBytesPerSec float64
		if summary.NVLinkRxBytesPerSec != nil {
			totalBytesPerSec += summary.NVLinkRxBytesPerSec.Mean
		}
		if summary.NVLinkTxBytesPerSec != nil {
			totalBytesPerSec += summary.NVLinkTxBytesPerSec.Mean
		}
		gbps := totalBytesPerSec / 1e9
		summary.NVLinkThroughputGBps = &gbps
	}
	return summary
}

func classifyPMMetric(name string) string {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "pipe_tensor") || strings.Contains(lower, "tensor_op"):
		return "tensor_pipe"
	case strings.HasPrefix(lower, "sm__cycles_active") || strings.HasPrefix(lower, "sm__throughput"):
		return "sm_active"
	case strings.HasPrefix(lower, "nvlrx__"):
		return "nvlink_rx"
	case strings.HasPrefix(lower, "nvltx__"):
		return "nvlink_tx"
	default:
		return ""
	}
}

func computePMMetricStatInPlace(name string, vals []float64) PMMetricStat {
	sort.Float64s(vals)
	var sum float64
	for _, v := range vals {
		sum += v
	}
	n := len(vals)
	return PMMetricStat{
		Name:    name,
		Samples: n,
		Mean:    sum / float64(n),
		P50:     pmQuantile(vals, 0.50),
		P95:     pmQuantile(vals, 0.95),
		Max:     vals[n-1],
	}
}

func pmQuantile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}
	pos := q * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

// MergePMSamplingOverhead combines two PM sampling overhead summaries across
// process generations.
func MergePMSamplingOverhead(dst, src *PMSamplingOverhead) *PMSamplingOverhead {
	if src == nil {
		return dst
	}
	if dst == nil {
		cp := *src
		if len(src.Metrics) > 0 {
			cp.Metrics = append([]string(nil), src.Metrics...)
		}
		return &cp
	}
	out := *dst
	out.Requested = out.Requested || src.Requested
	out.Active = out.Active || src.Active
	if out.IntervalUS == 0 {
		out.IntervalUS = src.IntervalUS
	}
	out.Samples += src.Samples
	out.Written += src.Written
	out.Dropped += src.Dropped
	out.Overflows += src.Overflows
	out.DecodeCalls += src.DecodeCalls
	out.DecodeNanos += src.DecodeNanos
	if src.CollectionNanos > out.CollectionNanos {
		out.CollectionNanos = src.CollectionNanos
	}
	if len(out.Metrics) == 0 && len(src.Metrics) > 0 {
		out.Metrics = append([]string(nil), src.Metrics...)
	}
	if out.Error == "" {
		out.Error = src.Error
	}
	return &out
}
