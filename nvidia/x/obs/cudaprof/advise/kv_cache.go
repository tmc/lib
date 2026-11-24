package advise

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

// KVKernelClass classifies KV-cache-related device activities into three
// explicit classes instead of lumping them into generic elementwise or memcpy.
type KVKernelClass string

const (
	// KVClassNone marks an activity that is not a KV-cache operation.
	KVClassNone KVKernelClass = ""

	// KVClassWrite marks KV-cache write and quantization/scale kernels
	// (reshape_and_cache, store_kv_cache, MXFP8 KV quant/scale writes).
	KVClassWrite KVKernelClass = "kv_write"

	// KVClassMeta marks KV-cache metadata and page-table builder kernels
	// (create_chunked_prefix_cache_kv_indices, MLA metadata, page tables).
	KVClassMeta KVKernelClass = "kv_meta"

	// KVClassIO marks KV-cache transfer kernels and HiCache H2D/D2H transfers
	// (transfer_kv_per_layer, HiCache H2D/D2H, async KV memcpy).
	KVClassIO KVKernelClass = "kv_io"
)

// DefaultPrefixCacheMismatchPP is the maximum allowed prefix-cache hit-rate
// difference in percentage points (10.0 pp = 0.10 hit-rate delta) before a
// comparability issue or stratification warning is flagged.
const DefaultPrefixCacheMismatchPP = 10.0

// KVClassSummary aggregates activity count and time for one KV kernel class.
type KVClassSummary struct {
	Class        KVKernelClass `json:"class"`
	Count        int           `json:"count"`
	TotalMS      float64       `json:"total_ms"`
	OverlappedMS float64       `json:"overlapped_ms,omitempty"`
	ExposedMS    float64       `json:"exposed_ms,omitempty"`
}

// HiCacheLaneSummary summarizes per-capture HiCache / kv_io transfer lane
// metrics, separating side-stream overlapped transfers from forward-stream
// exposed waits.
type HiCacheLaneSummary struct {
	Transfers              int     `json:"transfers"`
	SideStreamTransfers    int     `json:"side_stream_transfers,omitempty"`
	ForwardStreamTransfers int     `json:"forward_stream_transfers,omitempty"`
	TotalBytes             uint64  `json:"total_bytes,omitempty"`
	H2DBytes               uint64  `json:"h2d_bytes,omitempty"`
	D2HBytes               uint64  `json:"d2h_bytes,omitempty"`
	TotalTransferMS        float64 `json:"total_transfer_ms"`
	OverlappedMS           float64 `json:"overlapped_ms"`
	ExposedWaitMS          float64 `json:"exposed_wait_ms"`
	OverlappedPct          float64 `json:"overlapped_pct,omitempty"`
	EffectiveBandwidthGBps float64 `json:"effective_bandwidth_gbps,omitempty"`
}

// PlanStreamOverlapSummary summarizes plan-stream metadata/prep kernels
// (for example under SGLANG_ENABLE_OVERLAP_PLAN_STREAM) running concurrently
// with forward-stream GPU work so overlapped prep is not counted as exposed
// GPU or host time.
type PlanStreamOverlapSummary struct {
	Detected         bool     `json:"detected"`
	PlanStreams      []uint32 `json:"plan_streams,omitempty"`
	ForwardStream    uint32   `json:"forward_stream,omitempty"`
	PrepKernels      int      `json:"prep_kernels"`
	TotalPrepMS      float64  `json:"total_prep_ms"`
	OverlappedPrepMS float64  `json:"overlapped_prep_ms"`
	ExposedPrepMS    float64  `json:"exposed_prep_ms"`
	OverlappedPct    float64  `json:"overlapped_pct,omitempty"`
}

// KVCacheSummary is the per-capture KV-cache taxonomy, HiCache transfer lane,
// and plan-stream overlap analysis.
type KVCacheSummary struct {
	ForwardStream           uint32                    `json:"forward_stream,omitempty"`
	KVWrite                 KVClassSummary            `json:"kv_write"`
	KVMeta                  KVClassSummary            `json:"kv_meta"`
	KVIO                    KVClassSummary            `json:"kv_io"`
	HiCache                 *HiCacheLaneSummary       `json:"hicache,omitempty"`
	PlanStream              *PlanStreamOverlapSummary `json:"plan_stream,omitempty"`
	OverlappedPlanSequences []uint64                  `json:"overlapped_plan_sequences,omitempty"`
}

// PrefixCacheTelemetry holds prefix-cache hit-rate telemetry for a capture or
// step, computed from cached_tokens / total_seq_tokens (or Prometheus /metrics
// counters such as sglang:cached_tokens / sglang:prompt_tokens).
type PrefixCacheTelemetry struct {
	Available      bool    `json:"available"`
	Source         string  `json:"source,omitempty"`
	CachedTokens   float64 `json:"cached_tokens"`
	TotalSeqTokens float64 `json:"total_seq_tokens"`
	HitRate        float64 `json:"hit_rate"`
	Bucket         string  `json:"bucket,omitempty"`
}

// PrefixCacheBucket returns the stratification bucket label for a prefix-cache
// hit rate in [0, 1].
func PrefixCacheBucket(hitRate float64) string {
	switch {
	case hitRate < 0.10:
		return "cold (<10%)"
	case hitRate < 0.50:
		return "warm (10-50%)"
	default:
		return "hot (>=50%)"
	}
}

// ClassifyKVKernel classifies a kernel name into one of the three KV-cache
// classes (kv_write, kv_meta, kv_io) or [KVClassNone].
func ClassifyKVKernel(name string) KVKernelClass {
	return ClassifyKVActivity("kernel", name, 0)
}

// ClassifyKVEvent classifies a [timeline.Event] into one of the three KV-cache
// classes (kv_write, kv_meta, kv_io) or [KVClassNone].
func ClassifyKVEvent(ev timeline.Event) KVKernelClass {
	return ClassifyKVActivity(ev.Subtype, ev.Name, ev.CopyKind)
}

// ClassifyKVTimelineActivity classifies a [timeline.Activity] into one of the
// three KV-cache classes (kv_write, kv_meta, kv_io) or [KVClassNone].
func ClassifyKVTimelineActivity(a timeline.Activity) KVKernelClass {
	return ClassifyKVActivity(a.Subtype, a.Name, a.CopyKind)
}

// ClassifyKVActivity classifies a device activity by subtype, name, and CUPTI
// memcpy kind into kv_write, kv_meta, kv_io, or [KVClassNone].
func ClassifyKVActivity(subtype, name string, copyKind uint8) KVKernelClass {
	n := strings.ToLower(name)
	isMemcpy := strings.EqualFold(subtype, "memcpy")
	ck := cupti.ActivityMemcpyKind(copyKind)
	isH2DOrD2H := ck == cupti.ActivityMemcpyKindHtod || ck == cupti.ActivityMemcpyKindDtoh

	// 1. kv_io: transfer_kv_per_layer*, HiCache H2D/D2H, async KV memcpy.
	if strings.Contains(n, "transfer_kv_per_layer") {
		return KVClassIO
	}
	if strings.Contains(n, "hicache") {
		if isMemcpy || isH2DOrD2H ||
			strings.Contains(n, "h2d") || strings.Contains(n, "d2h") ||
			strings.Contains(n, "htod") || strings.Contains(n, "dtoh") ||
			strings.Contains(n, "transfer") || strings.Contains(n, "copy") {
			return KVClassIO
		}
	}
	if isMemcpy {
		if isH2DOrD2H && (strings.Contains(n, "kv") || strings.Contains(n, "hicache")) {
			return KVClassIO
		}
		if strings.Contains(n, "kv") && (strings.Contains(n, "h2d") || strings.Contains(n, "d2h") ||
			strings.Contains(n, "htod") || strings.Contains(n, "dtoh") ||
			strings.Contains(n, "async") || strings.Contains(n, "memcpy") ||
			strings.Contains(n, "transfer")) {
			return KVClassIO
		}
		return KVClassNone
	}

	// 2. kv_meta: prefix-cache KV index builders, MLA metadata, page-table builders.
	if strings.Contains(n, "create_chunked_prefix_cache_kv_indices") ||
		strings.Contains(n, "kv_indices") ||
		strings.Contains(n, "kv_indptr") ||
		strings.Contains(n, "kv_last_page") ||
		strings.Contains(n, "page_table") ||
		(strings.Contains(n, "mla") && strings.Contains(n, "metadata")) {
		return KVClassMeta
	}

	// 3. kv_write: reshape_and_cache*, store_kv_cache*, MXFP8 KV quant/scale writes.
	if strings.Contains(n, "reshape_and_cache") ||
		strings.Contains(n, "store_kv_cache") ||
		strings.Contains(n, "store_kvcache") ||
		strings.Contains(n, "set_kv_buffer") ||
		strings.Contains(n, "fp8_kv_quantize") ||
		(strings.Contains(n, "kv_cache") && strings.Contains(n, "quant")) ||
		(strings.Contains(n, "kv") && strings.Contains(n, "scale") && strings.Contains(n, "write")) ||
		(strings.Contains(n, "mxfp8") && strings.Contains(n, "kv")) {
		return KVClassWrite
	}

	return KVClassNone
}

func isPlanStreamName(name string) bool {
	n := strings.ToLower(name)
	return strings.Contains(n, "plan_stream") ||
		strings.Contains(n, "overlap_plan") ||
		strings.Contains(n, "plan_metadata") ||
		strings.Contains(n, "prepare_metadata") ||
		strings.Contains(n, "prep_metadata") ||
		strings.Contains(n, "build_metadata")
}

func isHiCacheRangeName(name string) bool {
	n := strings.ToLower(name)
	return strings.Contains(n, "hicache") ||
		strings.Contains(n, "transfer_kv") ||
		strings.Contains(n, "kv_io")
}

type kvActivityItem struct {
	seq      uint64
	stream   uint32
	start    uint64
	end      uint64
	subtype  string
	name     string
	bytes    uint64
	copyKind uint8
	kvClass  KVKernelClass
	planPrep bool
}

// AnalyzeKVCache analyzes decoded journal [timeline.Records] for the 3-class
// KV kernel taxonomy (kv_write, kv_meta, kv_io), HiCache transfer lane metrics
// (bytes, overlap vs exposed wait, effective GB/s), and plan-stream overlap
// tagging (SGLANG_ENABLE_OVERLAP_PLAN_STREAM).
func AnalyzeKVCache(records timeline.Records) KVCacheSummary {
	var hicacheRanges, planRanges []interval
	for _, r := range records.Ranges {
		if r.End <= r.Start || r.Start < 0 {
			continue
		}
		iv := interval{uint64(r.Start), uint64(r.End)}
		if isHiCacheRangeName(r.Name) {
			hicacheRanges = append(hicacheRanges, iv)
		}
		if isPlanStreamName(r.Name) {
			planRanges = append(planRanges, iv)
		}
	}
	hicacheRanges = union(hicacheRanges)
	planRanges = union(planRanges)

	items := make([]kvActivityItem, 0, len(records.Activities))
	for _, a := range records.Activities {
		if a.End <= a.Start || a.Start < 0 {
			continue
		}
		iv := interval{uint64(a.Start), uint64(a.End)}
		cls := ClassifyKVTimelineActivity(a)
		if cls == KVClassNone && strings.EqualFold(a.Subtype, "memcpy") {
			ck := cupti.ActivityMemcpyKind(a.CopyKind)
			if (ck == cupti.ActivityMemcpyKindHtod || ck == cupti.ActivityMemcpyKindDtoh) &&
				len(hicacheRanges) > 0 && uncovered(iv, hicacheRanges) < iv.end-iv.start {
				cls = KVClassIO
			}
		}
		inPlanRange := len(planRanges) > 0 && uncovered(iv, planRanges) < iv.end-iv.start
		planPrep := cls == KVClassMeta || isPlanStreamName(a.Name) || inPlanRange
		items = append(items, kvActivityItem{
			seq:      a.Sequence,
			stream:   a.Stream,
			start:    uint64(a.Start),
			end:      uint64(a.End),
			subtype:  a.Subtype,
			name:     a.Name,
			bytes:    a.Bytes,
			copyKind: a.CopyKind,
			kvClass:  cls,
			planPrep: planPrep,
		})
	}
	return analyzeKVItems(items)
}

// AnalyzeKVCacheEvents analyzes timeline events when full [timeline.Records]
// are unavailable (note: memcpy byte counts require [AnalyzeKVCache]).
func AnalyzeKVCacheEvents(events []timeline.Event) KVCacheSummary {
	items := make([]kvActivityItem, 0, len(events))
	for _, ev := range events {
		if ev.End <= ev.Start {
			continue
		}
		cls := ClassifyKVEvent(ev)
		items = append(items, kvActivityItem{
			stream:   ev.Stream,
			start:    ev.Start,
			end:      ev.End,
			subtype:  ev.Subtype,
			name:     ev.Name,
			copyKind: ev.CopyKind,
			kvClass:  cls,
			planPrep: cls == KVClassMeta || isPlanStreamName(ev.Name),
		})
	}
	return analyzeKVItems(items)
}

func analyzeKVItems(items []kvActivityItem) KVCacheSummary {
	out := KVCacheSummary{
		KVWrite: KVClassSummary{Class: KVClassWrite},
		KVMeta:  KVClassSummary{Class: KVClassMeta},
		KVIO:    KVClassSummary{Class: KVClassIO},
	}
	if len(items) == 0 {
		return out
	}

	// 1. Determine primary forward stream from non-kv_io, non-plan compute work.
	streamDur := make(map[uint32]uint64)
	for _, it := range items {
		if it.kvClass == KVClassIO || it.planPrep {
			continue
		}
		if !strings.EqualFold(it.subtype, "kernel") && it.subtype != "" {
			continue
		}
		streamDur[it.stream] += it.end - it.start
	}
	var forwardStream uint32
	var bestDur uint64
	hasForward := false
	for s, d := range streamDur {
		if !hasForward || d > bestDur || (d == bestDur && s < forwardStream) {
			forwardStream = s
			bestDur = d
			hasForward = true
		}
	}
	out.ForwardStream = forwardStream

	// 2. Build forward-stream compute coverage (excluding kv_io and non-forward plan prep).
	var forwardComputeIvs []interval
	for _, it := range items {
		if it.kvClass == KVClassIO {
			continue
		}
		if it.planPrep {
			continue
		}
		if !strings.EqualFold(it.subtype, "kernel") && it.subtype != "" {
			continue
		}
		forwardComputeIvs = append(forwardComputeIvs, interval{it.start, it.end})
	}
	forwardComputeUnion := union(forwardComputeIvs)

	// 3. Bucket KV classes, HiCache IO lane, and plan-stream prep.
	var (
		writeIvs []interval
		metaIvs  []interval
		ioIvs    []interval
		prepIvs  []interval

		sideStreamIO    int
		forwardStreamIO int
		totalIOBytes    uint64
		h2dBytes        uint64
		d2hBytes        uint64
		prepCount       int
		planStreamSet   = make(map[uint32]bool)
		overlappedSeqs  []uint64
	)

	for _, it := range items {
		iv := interval{it.start, it.end}
		switch it.kvClass {
		case KVClassWrite:
			out.KVWrite.Count++
			writeIvs = append(writeIvs, iv)
		case KVClassMeta:
			out.KVMeta.Count++
			metaIvs = append(metaIvs, iv)
		case KVClassIO:
			out.KVIO.Count++
			ioIvs = append(ioIvs, iv)
			if hasForward && it.stream != forwardStream {
				sideStreamIO++
			} else {
				forwardStreamIO++
			}
			if it.bytes > 0 {
				totalIOBytes += it.bytes
				switch cupti.ActivityMemcpyKind(it.copyKind) {
				case cupti.ActivityMemcpyKindHtod:
					h2dBytes += it.bytes
				case cupti.ActivityMemcpyKindDtoh:
					d2hBytes += it.bytes
				}
			}
		}

		if it.planPrep {
			prepCount++
			prepIvs = append(prepIvs, iv)
			exp := uncovered(iv, forwardComputeUnion)
			ov := (iv.end - iv.start) - exp
			if ov > 0 && (!hasForward || it.stream != forwardStream) {
				planStreamSet[it.stream] = true
				if it.seq != 0 {
					overlappedSeqs = append(overlappedSeqs, it.seq)
				}
			}
		}
	}

	if len(writeIvs) > 0 {
		wu := union(writeIvs)
		out.KVWrite.TotalMS = float64(total(wu)) / 1e6
	}

	if len(metaIvs) > 0 {
		mu := union(metaIvs)
		tot := total(mu)
		var exp uint64
		for _, iv := range mu {
			exp += uncovered(iv, forwardComputeUnion)
		}
		ov := tot - exp
		out.KVMeta.TotalMS = float64(tot) / 1e6
		out.KVMeta.OverlappedMS = float64(ov) / 1e6
		out.KVMeta.ExposedMS = float64(exp) / 1e6
	}

	if len(ioIvs) > 0 {
		iu := union(ioIvs)
		tot := total(iu)
		var exp uint64
		for _, iv := range iu {
			exp += uncovered(iv, forwardComputeUnion)
		}
		ov := tot - exp
		out.KVIO.TotalMS = float64(tot) / 1e6
		out.KVIO.OverlappedMS = float64(ov) / 1e6
		out.KVIO.ExposedMS = float64(exp) / 1e6

		lane := &HiCacheLaneSummary{
			Transfers:              out.KVIO.Count,
			SideStreamTransfers:    sideStreamIO,
			ForwardStreamTransfers: forwardStreamIO,
			TotalBytes:             totalIOBytes,
			H2DBytes:               h2dBytes,
			D2HBytes:               d2hBytes,
			TotalTransferMS:        out.KVIO.TotalMS,
			OverlappedMS:           out.KVIO.OverlappedMS,
			ExposedWaitMS:          out.KVIO.ExposedMS,
		}
		if tot > 0 {
			lane.OverlappedPct = float64(ov) / float64(tot) * 100.0
			if totalIOBytes > 0 {
				// bytes / ns == GB/s (1e9 bytes / 1e9 ns).
				lane.EffectiveBandwidthGBps = float64(totalIOBytes) / float64(tot)
			}
		}
		out.HiCache = lane
	}

	if prepCount > 0 {
		pu := union(prepIvs)
		tot := total(pu)
		var exp uint64
		for _, iv := range pu {
			exp += uncovered(iv, forwardComputeUnion)
		}
		ov := tot - exp
		var planStreams []uint32
		for s := range planStreamSet {
			planStreams = append(planStreams, s)
		}
		sort.Slice(planStreams, func(i, j int) bool { return planStreams[i] < planStreams[j] })
		sort.Slice(overlappedSeqs, func(i, j int) bool { return overlappedSeqs[i] < overlappedSeqs[j] })

		ps := &PlanStreamOverlapSummary{
			Detected:         ov > 0 && len(planStreams) > 0,
			PlanStreams:      planStreams,
			ForwardStream:    forwardStream,
			PrepKernels:      prepCount,
			TotalPrepMS:      float64(tot) / 1e6,
			OverlappedPrepMS: float64(ov) / 1e6,
			ExposedPrepMS:    float64(exp) / 1e6,
		}
		if tot > 0 {
			ps.OverlappedPct = float64(ov) / float64(tot) * 100.0
		}
		out.PlanStream = ps
		out.OverlappedPlanSequences = overlappedSeqs
	}

	return out
}

func (s KVCacheSummary) empty() bool {
	return s.KVWrite.Count == 0 && s.KVMeta.Count == 0 && s.KVIO.Count == 0 && s.PlanStream == nil
}

// auditKVCache populates report.KVCache and emits advisory items for exposed
// HiCache transfers and overlapped plan-stream prep.
func auditKVCache(cap *obsprofcore.Capture, report *Report) {
	if cap == nil || report == nil {
		return
	}
	var summary KVCacheSummary
	if journals, err := timeline.Journals(cap); err == nil && len(journals) > 0 {
		if recs, err := timeline.Decode(journals, timeline.MaxRecords, obsprofcore.MaxCaptureInputBytes); err == nil {
			summary = AnalyzeKVCache(recs)
		}
	}
	if summary.empty() {
		streams, _ := timeline.Events(cap)
		var flat []timeline.Event
		for _, evs := range streams {
			flat = append(flat, evs...)
		}
		summary = AnalyzeKVCacheEvents(flat)
	}
	if summary.empty() {
		return
	}
	report.KVCache = &summary

	if lane := summary.HiCache; lane != nil && lane.ExposedWaitMS > 0 {
		bw := ""
		if lane.EffectiveBandwidthGBps > 0 {
			bw = fmt.Sprintf(", %.2f GB/s over %d bytes", lane.EffectiveBandwidthGBps, lane.TotalBytes)
		}
		report.Items = append(report.Items, Item{
			Rule:            "kv-hicache-exposed",
			Severity:        SeverityCost,
			Category:        CategoryMemory,
			EvidenceLevel:   EvidenceObserved,
			DeviceTimeNanos: int64(math.Round(lane.ExposedWaitMS * 1e6)),
			Finding: fmt.Sprintf("HiCache / kv_io transfers exposed %.3f ms of %.3f ms total (%.1f%% overlapped across %d transfers%s).",
				lane.ExposedWaitMS, lane.TotalTransferMS, lane.OverlappedPct, lane.Transfers, bw),
			ActionableRecommendation: "Issue HiCache H2D/D2H and transfer_kv_per_layer operations asynchronously on a dedicated copy side stream overlapped with forward-stream compute instead of serializing on the forward stream.",
			NextMeasurement:          "verify side-stream overlap with timeline stream concurrency and effective transfer GB/s",
		})
	}

	if ps := summary.PlanStream; ps != nil && ps.Detected {
		report.Items = append(report.Items, Item{
			Rule:                 "plan-stream-overlap",
			Severity:             SeverityContext,
			Category:             CategoryDispatch,
			EvidenceLevel:        EvidenceObserved,
			NoRuntimeAttribution: true,
			Finding: fmt.Sprintf("Plan-stream overlap detected (SGLANG_ENABLE_OVERLAP_PLAN_STREAM): %.3f ms of %.3f ms (%.1f%%) kv_meta/prep ran concurrently with forward stream %d on plan stream(s) %v; %.3f ms exposed.",
				ps.OverlappedPrepMS, ps.TotalPrepMS, ps.OverlappedPct, ps.ForwardStream, ps.PlanStreams, ps.ExposedPrepMS),
			ActionableRecommendation: "Overlapped plan-stream prep is hidden behind forward-stream GPU work and excluded from exposed GPU/host time; optimize only the remaining exposed prep window.",
		})
	}
}

var kvPromSuffixRE = regexp.MustCompile(`(_total)?(\{.*\})?$`)

// ParsePrefixCacheMetrics parses Prometheus /metrics text (or a before/after
// pair when passed separately) and returns prefix-cache telemetry when
// cached_tokens / total_seq_tokens (or SGLang/vLLM prefix-cache counters) are
// present.
func ParsePrefixCacheMetrics(beforeText, afterText string) *PrefixCacheTelemetry {
	parseMap := func(text string) map[string]float64 {
		if strings.TrimSpace(text) == "" {
			return nil
		}
		out := make(map[string]float64)
		for _, line := range strings.Split(text, "\n") {
			line = strings.TrimSpace(line)
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			fields := strings.Fields(line)
			if len(fields) < 2 {
				continue
			}
			v, err := strconv.ParseFloat(fields[len(fields)-1], 64)
			if err != nil {
				continue
			}
			name := kvPromSuffixRE.ReplaceAllString(fields[0], "")
			out[name] += v
		}
		return out
	}
	b := parseMap(afterText)
	if len(b) == 0 {
		return nil
	}
	a := parseMap(beforeText)
	pairs := [][2]string{
		{"sglang:cached_tokens", "sglang:total_seq_tokens"},
		{"sglang:cached_tokens", "sglang:prompt_tokens"},
		{"cached_tokens", "total_seq_tokens"},
		{"vllm:prefix_cache_hits", "vllm:prefix_cache_queries"},
		{"llamaserver:prefix_cache_hits", "llamaserver:prefix_cache_queries"},
	}
	for _, pair := range pairs {
		hKey, qKey := pair[0], pair[1]
		if _, ok := b[qKey]; ok || b[hKey] > 0 {
			h := b[hKey] - a[hKey]
			q := b[qKey] - a[qKey]
			if h < 0 {
				h = 0
			}
			if q < 0 {
				q = 0
			}
			rate := 0.0
			if q > 0 {
				rate = h / q
			} else if h > 0 {
				rate = 1.0
			}
			return &PrefixCacheTelemetry{
				Available:      true,
				Source:         hKey + "/" + qKey,
				CachedTokens:   h,
				TotalSeqTokens: q,
				HitRate:        rate,
				Bucket:         PrefixCacheBucket(rate),
			}
		}
	}
	return nil
}

// ExtractPrefixCacheTelemetry extracts prefix-cache telemetry
// (cached_tokens / total_seq_tokens or /metrics counters) from capture sidecar
// files (capture-status.json, prefix-cache.json, telemetry.json, metrics*.txt).
func ExtractPrefixCacheTelemetry(files map[string][]byte) *PrefixCacheTelemetry {
	if len(files) == 0 {
		return nil
	}
	// 1. Check Prometheus metrics before/after or single metrics.txt.
	var beforeMetrics, afterMetrics string
	if raw, ok := files["metrics-before.txt"]; ok {
		beforeMetrics = string(raw)
	}
	if raw, ok := files["metrics-after.txt"]; ok {
		afterMetrics = string(raw)
	} else if raw, ok := files["metrics.txt"]; ok {
		afterMetrics = string(raw)
	}
	if pc := ParsePrefixCacheMetrics(beforeMetrics, afterMetrics); pc != nil {
		return pc
	}

	// 2. Check structured JSON telemetry files.
	type rawStep struct {
		CachedTokens   float64 `json:"cached_tokens"`
		TotalSeqTokens float64 `json:"total_seq_tokens"`
	}
	type rawPC struct {
		Available      *bool     `json:"available"`
		Source         string    `json:"source"`
		Metric         string    `json:"metric"`
		CachedTokens   float64   `json:"cached_tokens"`
		TotalSeqTokens float64   `json:"total_seq_tokens"`
		Hits           float64   `json:"hits"`
		Queries        float64   `json:"queries"`
		HitRate        *float64  `json:"hit_rate"`
		Steps          []rawStep `json:"steps"`
	}
	fromRaw := func(r *rawPC, defaultSrc string) *PrefixCacheTelemetry {
		if r == nil {
			return nil
		}
		if r.Available != nil && !*r.Available {
			return nil
		}
		cached := r.CachedTokens
		total := r.TotalSeqTokens
		if len(r.Steps) > 0 && cached == 0 && total == 0 {
			for _, st := range r.Steps {
				cached += st.CachedTokens
				total += st.TotalSeqTokens
			}
		}
		if cached == 0 && total == 0 && (r.Hits > 0 || r.Queries > 0) {
			cached = r.Hits
			total = r.Queries
		}
		var rate float64
		hasRate := false
		if total > 0 {
			rate = cached / total
			hasRate = true
		} else if r.HitRate != nil {
			rate = *r.HitRate
			hasRate = true
		}
		if !hasRate {
			return nil
		}
		src := r.Source
		if src == "" {
			src = r.Metric
		}
		if src == "" {
			src = defaultSrc
		}
		return &PrefixCacheTelemetry{
			Available:      true,
			Source:         src,
			CachedTokens:   cached,
			TotalSeqTokens: total,
			HitRate:        rate,
			Bucket:         PrefixCacheBucket(rate),
		}
	}

	for _, fname := range []string{"prefix-cache.json", "telemetry.json"} {
		if raw, ok := files[fname]; ok && len(raw) > 0 {
			var doc rawPC
			if json.Unmarshal(raw, &doc) == nil {
				if pc := fromRaw(&doc, fname); pc != nil {
					return pc
				}
			}
		}
	}

	if raw, ok := files["capture-status.json"]; ok && len(raw) > 0 {
		var env struct {
			Status struct {
				PrefixCache *rawPC    `json:"prefix_cache"`
				Telemetry   *rawPC    `json:"telemetry"`
				Steps       []rawStep `json:"steps"`
			} `json:"status"`
		}
		if json.Unmarshal(raw, &env) == nil {
			if pc := fromRaw(env.Status.PrefixCache, "capture-status.json:prefix_cache"); pc != nil {
				return pc
			}
			if pc := fromRaw(env.Status.Telemetry, "capture-status.json:telemetry"); pc != nil {
				return pc
			}
			if len(env.Status.Steps) > 0 {
				if pc := fromRaw(&rawPC{Steps: env.Status.Steps}, "capture-status.json:steps"); pc != nil {
					return pc
				}
			}
		}
	}

	return nil
}
