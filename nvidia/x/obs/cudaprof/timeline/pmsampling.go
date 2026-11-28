package timeline

import (
	"encoding/json"
	"errors"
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
	CollectionWindowRequired bool               `json:"collection_window_required,omitempty"`
	Sequence                 uint64             `json:"sequence,omitempty"`
	Journal                  string             `json:"journal,omitempty"`
	Device                   uint32             `json:"device"`
	Start                    int64              `json:"start_ns"`
	End                      int64              `json:"end_ns"`
	Metrics                  map[string]float64 `json:"metrics"`
}

// PMWindow is one bounded collection or device interval from a journal.
type PMWindow struct {
	Journal    string
	Device     uint32
	Start, End int64
}

// DecodePMWindow decodes a successful native PM collection interval.
func DecodePMWindow(data []byte, journal string) (PMWindow, error) {
	var v struct {
		Device *uint32 `json:"device"`
		Start  int64   `json:"start"`
		End    int64   `json:"end"`
	}
	if err := json.Unmarshal(data, &v); err != nil {
		return PMWindow{}, err
	}
	if v.Device == nil || v.Start <= 0 || v.End <= v.Start {
		return PMWindow{}, errors.New("invalid PM collection window")
	}
	return PMWindow{Journal: journal, Device: *v.Device, Start: v.Start, End: v.End}, nil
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
	AlignmentBasis       string              `json:"alignment_basis"`
	DeviceOverlapSamples *int                `json:"device_overlap_samples"`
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
	var device []PMWindow
	if len(r.PMSamples) != 0 {
		for _, spans := range [][]Activity{r.Activities, r.Graphs} {
			for _, a := range spans {
				switch a.Subtype {
				case "", "kernel", "memcpy", "memset", "graph_trace":
				default:
					continue
				}
				device = append(device, PMWindow{Journal: a.Journal, Device: a.Device, Start: a.Start, End: a.End})
			}
		}
	}
	return SummarizePMSamplingWindows(r.PMSamples, r.PMWindows, device, r.PMSampling)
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
	basis := "none"
	var missing, legacy bool
	for _, s := range samples {
		if s.CollectionWindowRequired {
			missing = true
		} else {
			legacy = true
		}
	}
	var match func(int) bool
	if hasWindow && legacy {
		basis = "device_span"
		match = func(i int) bool {
			s := samples[i]
			return !s.CollectionWindowRequired && s.End >= winStart && s.Start <= winEnd
		}
	}
	if missing {
		if basis == "none" {
			basis = "unavailable"
		} else {
			basis = "mixed"
		}
	}
	summary := summarizePMMetrics(samples, overhead, basis, match, missing)
	if summary != nil && hasWindow && legacy {
		summary.WindowStart, summary.WindowEnd = winStart, winEnd
		overlap := summary.AlignedSamples
		summary.DeviceOverlapSamples = &overlap
	}
	return summary
}

type pmWindowKey struct {
	journal string
	device  uint32
}

func pmWindowIndex(windows []PMWindow) map[pmWindowKey][]PMWindow {
	out := make(map[pmWindowKey][]PMWindow)
	for _, w := range windows {
		if w.Start > 0 && w.End > w.Start {
			key := pmWindowKey{w.Journal, w.Device}
			out[key] = append(out[key], w)
		}
	}
	for key, spans := range out {
		sort.Slice(spans, func(i, j int) bool { return spans[i].Start < spans[j].Start })
		merged := spans[:0]
		for _, w := range spans {
			if n := len(merged); n > 0 && w.Start <= merged[n-1].End {
				merged[n-1].End = max(merged[n-1].End, w.End)
			} else {
				merged = append(merged, w)
			}
		}
		out[key] = merged
	}
	return out
}

func pmOverlaps(spans []PMWindow, sample PMSample) bool {
	if sample.Start <= 0 || sample.End <= sample.Start {
		return false
	}
	i := sort.Search(len(spans), func(i int) bool { return spans[i].End > sample.Start })
	return i < len(spans) && spans[i].Start < sample.End
}

// SummarizePMSamplingWindows aligns PM samples to successful collection
// intervals for the same journal and device. Legacy captures use device
// intervals as their alignment basis. Device overlap is reported separately.
func SummarizePMSamplingWindows(samples []PMSample, collection, device []PMWindow, overhead *PMSamplingOverhead) *PMSamplingSummary {
	deviceIndex := pmWindowIndex(device)
	collectionIndex := pmWindowIndex(collection)
	var collectionUsed, legacyUsed, unavailable bool
	var start, end int64
	var deviceObserved bool
	var deviceOverlap int
	selected := make([]bool, len(samples))
	for i, s := range samples {
		key := pmWindowKey{s.Journal, s.Device}
		deviceSpans := deviceIndex[key]
		if len(deviceSpans) > 0 {
			deviceObserved = true
			if pmOverlaps(deviceSpans, s) {
				deviceOverlap++
			}
		}
		spans := collectionIndex[key]
		switch {
		case len(spans) > 0:
			collectionUsed = true
		case s.CollectionWindowRequired:
			unavailable = true
		case len(deviceSpans) > 0:
			legacyUsed = true
			spans = deviceSpans
		}
		selected[i] = pmOverlaps(spans, s)
		if len(spans) > 0 {
			if start == 0 || spans[0].Start < start {
				start = spans[0].Start
			}
			end = max(end, spans[len(spans)-1].End)
		}
	}
	basis := "none"
	switch {
	case collectionUsed && legacyUsed, unavailable && (collectionUsed || legacyUsed):
		basis = "mixed"
	case unavailable:
		basis = "unavailable"
	case collectionUsed:
		basis = "pm_collection"
	case legacyUsed:
		basis = "device_intervals"
	}
	summary := summarizePMMetrics(samples, overhead, basis, func(i int) bool { return selected[i] }, collectionUsed || unavailable)
	if summary != nil {
		summary.WindowStart, summary.WindowEnd = start, end
		if deviceObserved {
			summary.DeviceOverlapSamples = &deviceOverlap
		}
	}
	return summary
}

func summarizePMMetrics(samples []PMSample, overhead *PMSamplingOverhead, basis string, match func(int) bool, requireMatch bool) *PMSamplingSummary {
	if len(samples) == 0 && overhead == nil {
		return nil
	}
	summary := &PMSamplingSummary{Samples: len(samples), AlignmentBasis: basis}
	if overhead != nil {
		cp := *overhead
		cp.Metrics = append([]string(nil), overhead.Metrics...)
		summary.Overhead = &cp
	}
	aligned := make([]bool, len(samples))
	if match != nil {
		for i := range samples {
			if match(i) {
				aligned[i] = true
				summary.AlignedSamples++
			}
		}
	}
	useWindow := requireMatch || summary.AlignedSamples > 0
	sampleCap := len(samples)
	if useWindow {
		sampleCap = summary.AlignedSamples
	}

	byMetric := make(map[string][]float64)
	for i := range samples {
		s := &samples[i]
		if useWindow && !aligned[i] {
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
