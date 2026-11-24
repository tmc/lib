package advise

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path"
	"sort"
	"strings"
	"time"
)

// KVCapacityBreakdown records the startup KV cache allocation split, such as
// target KV cache vs speculative draft-cache reservation.
type KVCapacityBreakdown struct {
	TotalBytes    int64   `json:"total_bytes,omitempty"`
	TargetBytes   int64   `json:"target_bytes,omitempty"`
	DraftBytes    int64   `json:"draft_bytes,omitempty"`
	TotalTokens   int64   `json:"total_tokens,omitempty"`
	TargetTokens  int64   `json:"target_tokens,omitempty"`
	DraftTokens   int64   `json:"draft_tokens,omitempty"`
	PageSize      int     `json:"page_size,omitempty"`
	DraftSharePct float64 `json:"draft_share_pct,omitempty"`
}

// String renders a concise single-line summary of the startup KV capacity split.
func (c *KVCapacityBreakdown) String() string {
	if c == nil {
		return ""
	}
	var parts []string
	if c.TotalBytes > 0 || c.TargetBytes > 0 || c.DraftBytes > 0 {
		parts = append(parts, fmt.Sprintf("total=%.1fMiB target=%.1fMiB draft=%.1fMiB",
			float64(c.TotalBytes)/(1024*1024),
			float64(c.TargetBytes)/(1024*1024),
			float64(c.DraftBytes)/(1024*1024)))
	}
	if c.TotalTokens > 0 || c.TargetTokens > 0 || c.DraftTokens > 0 {
		parts = append(parts, fmt.Sprintf("tokens(total=%d target=%d draft=%d)",
			c.TotalTokens, c.TargetTokens, c.DraftTokens))
	}
	if c.DraftSharePct > 0 {
		parts = append(parts, fmt.Sprintf("draft_share=%.1f%%", c.DraftSharePct))
	}
	if c.PageSize > 0 {
		parts = append(parts, fmt.Sprintf("page_size=%d", c.PageSize))
	}
	return strings.Join(parts, " ")
}

// KVTelemetrySample is one timestamped KV cache telemetry observation from
// SGLang /metrics or a load-test sidecar JSONL file.
type KVTelemetrySample struct {
	TimestampNanos   int64   `json:"ts_ns"`
	KVOccupancyPct   float64 `json:"kv_occupancy_pct"`
	Evictions        int64   `json:"evictions,omitempty"`
	Preemptions      int64   `json:"preemptions,omitempty"`
	Retractions      int64   `json:"retractions,omitempty"`
	EvictionsDelta   int64   `json:"evictions_delta,omitempty"`
	PreemptionsDelta int64   `json:"preemptions_delta,omitempty"`
	RetractionsDelta int64   `json:"retractions_delta,omitempty"`
}

// KVTelemetry holds parsed timestamped KV cache samples and an optional startup
// KV capacity breakdown.
type KVTelemetry struct {
	Source   string               `json:"source,omitempty"`
	Capacity *KVCapacityBreakdown `json:"capacity,omitempty"`
	Samples  []KVTelemetrySample  `json:"samples,omitempty"`
}

// OutlierKVPressure summarizes concurrent KV cache occupancy and
// eviction/preemption/retraction deltas joined onto an outlier step.
type OutlierKVPressure struct {
	KVOccupancyPct   float64 `json:"kv_occupancy_pct"`
	EvictionsDelta   int64   `json:"evictions_delta,omitempty"`
	PreemptionsDelta int64   `json:"preemptions_delta,omitempty"`
	RetractionsDelta int64   `json:"retractions_delta,omitempty"`
	SampleCount      int     `json:"sample_count,omitempty"`
	WindowStartNanos int64   `json:"window_start_nanos,omitempty"`
	WindowEndNanos   int64   `json:"window_end_nanos,omitempty"`
}

// String formats KV pressure for table output, for example:
// "kv_pressure: occupancy=98.4% evictions=+3 preemptions=+1".
func (p *OutlierKVPressure) String() string {
	if p == nil {
		return ""
	}
	var sb strings.Builder
	fmt.Fprintf(&sb, "kv_pressure: occupancy=%.1f%%", p.KVOccupancyPct)
	if p.EvictionsDelta > 0 {
		fmt.Fprintf(&sb, " evictions=+%d", p.EvictionsDelta)
	}
	if p.PreemptionsDelta > 0 {
		fmt.Fprintf(&sb, " preemptions=+%d", p.PreemptionsDelta)
	}
	if p.RetractionsDelta > 0 {
		fmt.Fprintf(&sb, " retractions=+%d", p.RetractionsDelta)
	}
	return sb.String()
}

var embeddedKVSidecarNames = []string{
	"sglang-metrics.jsonl",
	"kv-telemetry.jsonl",
}

// ParseKVTelemetryFile reads and parses a timestamped KV telemetry JSONL file.
func ParseKVTelemetryFile(filePath string) (*KVTelemetry, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return nil, fmt.Errorf("open kv telemetry %s: %w", filePath, err)
	}
	defer f.Close()
	return ParseKVTelemetry(f, filePath)
}

// ParseKVTelemetry parses a JSONL stream of periodic KV cache samples and
// optional startup KV capacity breakdown records.
func ParseKVTelemetry(r io.Reader, source string) (*KVTelemetry, error) {
	tel := &KVTelemetry{Source: source}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			return nil, fmt.Errorf("parse kv telemetry %s line %d: %w", source, lineNo, err)
		}

		if capBreakdown := parseKVCapacityFromRecord(raw); capBreakdown != nil {
			tel.Capacity = capBreakdown
		}

		kind := strings.ToLower(stringField(raw, "kind", "type"))
		if kind == "capacity" || kind == "startup" || kind == "kv_capacity" {
			continue
		}

		ts, ok := parseKVTimestampNanos(raw)
		if !ok {
			if tel.Capacity != nil && !hasKVSampleFields(raw) {
				continue
			}
			return nil, fmt.Errorf("parse kv telemetry %s line %d: missing timestamp", source, lineNo)
		}

		sample := KVTelemetrySample{
			TimestampNanos:   ts,
			KVOccupancyPct:   parseKVOccupancyPct(raw),
			Evictions:        int64Field(raw, "evictions", "evictions_total", "kv_evictions", "sglang:num_evictions_total"),
			Preemptions:      int64Field(raw, "preemptions", "preemptions_total", "kv_preemptions", "sglang:num_preemptions_total"),
			Retractions:      int64Field(raw, "retractions", "retractions_total", "kv_retractions", "num_retracted_reqs", "sglang:num_retracted_reqs"),
			EvictionsDelta:   int64Field(raw, "evictions_delta"),
			PreemptionsDelta: int64Field(raw, "preemptions_delta"),
			RetractionsDelta: int64Field(raw, "retractions_delta"),
		}
		tel.Samples = append(tel.Samples, sample)
	}
	if err := sc.Err(); err != nil {
		return nil, fmt.Errorf("read kv telemetry %s: %w", source, err)
	}

	sortKVTelemetrySamples(tel.Samples)
	return tel, nil
}

func discoverEmbeddedKVTelemetry(ranks []Rank) (*KVTelemetry, error) {
	for _, wantName := range embeddedKVSidecarNames {
		for _, r := range ranks {
			if r.Capture == nil || len(r.Capture.Files) == 0 {
				continue
			}
			if data, ok := r.Capture.Files[wantName]; ok && len(data) > 0 {
				return ParseKVTelemetry(bytes.NewReader(data), wantName)
			}
			var matched []string
			for name, data := range r.Capture.Files {
				if len(data) == 0 {
					continue
				}
				if path.Base(name) == wantName {
					matched = append(matched, name)
				}
			}
			if len(matched) > 0 {
				sort.Strings(matched)
				name := matched[0]
				return ParseKVTelemetry(bytes.NewReader(r.Capture.Files[name]), name)
			}
		}
	}
	return nil, nil
}

func sortKVTelemetrySamples(samples []KVTelemetrySample) {
	sort.SliceStable(samples, func(i, j int) bool {
		return samples[i].TimestampNanos < samples[j].TimestampNanos
	})
}

func joinOutlierKVPressure(samples []KVTelemetrySample, startNanos, endNanos int64) *OutlierKVPressure {
	if len(samples) == 0 {
		return nil
	}
	if endNanos < startNanos {
		endNanos = startNanos
	}

	// Find all samples overlapping [startNanos, endNanos].
	firstOverlap := sort.Search(len(samples), func(i int) bool {
		return samples[i].TimestampNanos >= startNanos
	})
	lastOverlap := firstOverlap
	for lastOverlap < len(samples) && samples[lastOverlap].TimestampNanos <= endNanos {
		lastOverlap++
	}

	if firstOverlap < lastOverlap {
		overlap := samples[firstOverlap:lastOverlap]
		base := overlap[0]
		winStart := overlap[0].TimestampNanos
		if firstOverlap > 0 {
			base = samples[firstOverlap-1]
			winStart = base.TimestampNanos
		}
		last := overlap[len(overlap)-1]
		maxOcc := overlap[0].KVOccupancyPct
		var expEvict, expPreempt, expRetract int64
		for _, s := range overlap {
			if s.KVOccupancyPct > maxOcc {
				maxOcc = s.KVOccupancyPct
			}
			expEvict += max(int64(0), s.EvictionsDelta)
			expPreempt += max(int64(0), s.PreemptionsDelta)
			expRetract += max(int64(0), s.RetractionsDelta)
		}
		return &OutlierKVPressure{
			KVOccupancyPct:   maxOcc,
			EvictionsDelta:   counterDelta(base.Evictions, last.Evictions, expEvict),
			PreemptionsDelta: counterDelta(base.Preemptions, last.Preemptions, expPreempt),
			RetractionsDelta: counterDelta(base.Retractions, last.Retractions, expRetract),
			SampleCount:      len(overlap),
			WindowStartNanos: winStart,
			WindowEndNanos:   last.TimestampNanos,
		}
	}

	// No sample falls strictly inside [startNanos, endNanos].
	// Check bracketing (prev, next] or preceding sample.
	prevIdx := firstOverlap - 1
	nextIdx := firstOverlap
	if prevIdx < 0 {
		// All telemetry samples are strictly after the step.
		return nil
	}
	prev := samples[prevIdx]
	if nextIdx < len(samples) {
		next := samples[nextIdx]
		return &OutlierKVPressure{
			KVOccupancyPct:   max(prev.KVOccupancyPct, next.KVOccupancyPct),
			EvictionsDelta:   counterDelta(prev.Evictions, next.Evictions, max(int64(0), next.EvictionsDelta)),
			PreemptionsDelta: counterDelta(prev.Preemptions, next.Preemptions, max(int64(0), next.PreemptionsDelta)),
			RetractionsDelta: counterDelta(prev.Retractions, next.Retractions, max(int64(0), next.RetractionsDelta)),
			SampleCount:      2,
			WindowStartNanos: prev.TimestampNanos,
			WindowEndNanos:   next.TimestampNanos,
		}
	}

	// Only preceding telemetry exists; use the latest preceding sample.
	var evictD, preemptD, retractD int64
	if prevIdx > 0 {
		before := samples[prevIdx-1]
		evictD = counterDelta(before.Evictions, prev.Evictions, max(int64(0), prev.EvictionsDelta))
		preemptD = counterDelta(before.Preemptions, prev.Preemptions, max(int64(0), prev.PreemptionsDelta))
		retractD = counterDelta(before.Retractions, prev.Retractions, max(int64(0), prev.RetractionsDelta))
	} else {
		evictD = max(int64(0), prev.EvictionsDelta)
		preemptD = max(int64(0), prev.PreemptionsDelta)
		retractD = max(int64(0), prev.RetractionsDelta)
	}
	return &OutlierKVPressure{
		KVOccupancyPct:   prev.KVOccupancyPct,
		EvictionsDelta:   evictD,
		PreemptionsDelta: preemptD,
		RetractionsDelta: retractD,
		SampleCount:      1,
		WindowStartNanos: prev.TimestampNanos,
		WindowEndNanos:   prev.TimestampNanos,
	}
}

func counterDelta(before, after, explicit int64) int64 {
	if before > 0 || after > 0 {
		if after >= before {
			return after - before
		}
		return 0
	}
	return explicit
}

func parseKVCapacityFromRecord(raw map[string]any) *KVCapacityBreakdown {
	src := raw
	if nested, ok := raw["kv_capacity"].(map[string]any); ok {
		src = nested
	} else if nested, ok := raw["capacity"].(map[string]any); ok {
		src = nested
	}
	cb := &KVCapacityBreakdown{
		TotalBytes:   int64Field(src, "total_bytes", "total_kv_bytes"),
		TargetBytes:  int64Field(src, "target_bytes", "target_kv_bytes"),
		DraftBytes:   int64Field(src, "draft_bytes", "draft_kv_bytes", "draft_reservation_bytes"),
		TotalTokens:  int64Field(src, "total_tokens", "total_kv_tokens"),
		TargetTokens: int64Field(src, "target_tokens", "target_kv_tokens"),
		DraftTokens:  int64Field(src, "draft_tokens", "draft_kv_tokens", "draft_reservation_tokens"),
		PageSize:     int(int64Field(src, "page_size")),
	}
	if cb.TotalBytes == 0 && cb.TargetBytes > 0 && cb.DraftBytes > 0 {
		cb.TotalBytes = cb.TargetBytes + cb.DraftBytes
	}
	if cb.TotalTokens == 0 && cb.TargetTokens > 0 && cb.DraftTokens > 0 {
		cb.TotalTokens = cb.TargetTokens + cb.DraftTokens
	}
	if cb.TotalBytes == 0 && cb.TargetBytes == 0 && cb.DraftBytes == 0 &&
		cb.TotalTokens == 0 && cb.TargetTokens == 0 && cb.DraftTokens == 0 {
		return nil
	}
	if pct, ok := float64Field(src, "draft_share_pct"); ok && pct > 0 {
		cb.DraftSharePct = pct
	} else if cb.TotalBytes > 0 && cb.DraftBytes > 0 {
		cb.DraftSharePct = float64(cb.DraftBytes) * 100.0 / float64(cb.TotalBytes)
	} else if cb.TotalTokens > 0 && cb.DraftTokens > 0 {
		cb.DraftSharePct = float64(cb.DraftTokens) * 100.0 / float64(cb.TotalTokens)
	}
	return cb
}

func hasKVSampleFields(raw map[string]any) bool {
	for _, k := range []string{
		"kv_occupancy_pct", "token_usage", "sglang:token_usage",
		"evictions", "evictions_total", "kv_evictions", "sglang:num_evictions_total", "evictions_delta",
		"preemptions", "preemptions_total", "kv_preemptions", "sglang:num_preemptions_total", "preemptions_delta",
		"retractions", "retractions_total", "kv_retractions", "num_retracted_reqs", "sglang:num_retracted_reqs", "retractions_delta",
	} {
		if _, ok := raw[k]; ok {
			return true
		}
	}
	return false
}

func parseKVTimestampNanos(raw map[string]any) (int64, bool) {
	if v, ok := float64Field(raw, "ts_ns", "timestamp_ns", "ts_unix_ns"); ok {
		return int64(v), true
	}
	if v, ok := float64Field(raw, "ts_ms", "timestamp_ms"); ok {
		return int64(v * 1e6), true
	}
	for _, k := range []string{"timestamp", "ts"} {
		val, ok := raw[k]
		if !ok || val == nil {
			continue
		}
		switch t := val.(type) {
		case float64:
			// Treat values >= 1e15 as nanoseconds, >= 1e12 as milliseconds, else seconds.
			switch {
			case t >= 1e15:
				return int64(t), true
			case t >= 1e12:
				return int64(t * 1e6), true
			default:
				return int64(t * 1e9), true
			}
		case string:
			if parsed, err := time.Parse(time.RFC3339Nano, t); err == nil {
				return parsed.UnixNano(), true
			}
		}
	}
	return 0, false
}

func parseKVOccupancyPct(raw map[string]any) float64 {
	if v, ok := float64Field(raw, "kv_occupancy_pct", "kv_cache_occupancy_pct", "occupancy_pct"); ok {
		return v
	}
	if v, ok := float64Field(raw, "token_usage", "sglang:token_usage", "kv_cache_usage_perc"); ok {
		if v >= 0 && v <= 1.0 {
			return v * 100.0
		}
		return v
	}
	return 0
}

func stringField(raw map[string]any, keys ...string) string {
	for _, k := range keys {
		if s, ok := raw[k].(string); ok {
			return s
		}
	}
	return ""
}

func float64Field(raw map[string]any, keys ...string) (float64, bool) {
	for _, k := range keys {
		val, ok := raw[k]
		if !ok || val == nil {
			continue
		}
		if f, ok := val.(float64); ok {
			return f, true
		}
	}
	return 0, false
}

func int64Field(raw map[string]any, keys ...string) int64 {
	if f, ok := float64Field(raw, keys...); ok {
		return int64(f)
	}
	return 0
}
