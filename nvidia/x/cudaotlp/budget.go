package cudaotlp

import (
	"fmt"
	"maps"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// ContinuousEventsPerMinute is the proposed shared continuous-export budget
// at both c=16 and c=64. Lanes 44 and 50 each receive half. This is a target,
// not a measurement or a rate limiter; callers must meter exports over time.
const ContinuousEventsPerMinute = 60000

// ExportOptions controls offline continuous-export preparation.
type ExportOptions struct {
	// FullDetail retains individual warp spans. The zero value aggregates them.
	FullDetail bool
	// MaxSpans limits output spans. Zero selects 32000; negative is invalid.
	MaxSpans int
	// MaxCardinality limits distinct values of each named attribute across
	// output span and event attributes. Unlisted attributes have no limit.
	MaxCardinality map[string]int
}

// PrepareExport validates and copies a batch, aggregating per-warp stages
// into iket.stage_summary events on their parent kernel unless FullDetail
// is set. A summary event keeps the pcsamp.* attributes its stage spans
// share (see [AttachIKETPCSamples]). Input spans are never changed. Limits fail the whole batch rather
// than truncating it. The returned stats include summary events.
func PrepareExport(spans []Span, opts ExportOptions) ([]Span, ExportStats, error) {
	var zero ExportStats
	if len(spans) == 0 {
		return nil, zero, ErrEmptyOTLPBatch
	}
	if opts.MaxSpans < 0 {
		return nil, zero, fmt.Errorf("cudaotlp: negative span limit")
	}
	limit := opts.MaxSpans
	if limit == 0 {
		limit = 32000
	}
	for key, n := range opts.MaxCardinality {
		if !spanschema.Valid(key) || n < 1 {
			return nil, zero, fmt.Errorf("cudaotlp: invalid cardinality limit for %q", key)
		}
	}
	if _, err := InspectExport(spans); err != nil {
		return nil, zero, err
	}
	out := make([]Span, len(spans))
	for i, span := range spans {
		out[i] = span
		out[i].Attrs = maps.Clone(span.Attrs)
		if span.Links != nil {
			out[i].Links = append([]SpanLink(nil), span.Links...)
			for j, link := range span.Links {
				out[i].Links[j].Attrs = maps.Clone(link.Attrs)
			}
		}
		if span.Events != nil {
			out[i].Events = make([]Event, len(span.Events))
		}
		for j, event := range span.Events {
			out[i].Events[j] = event
			out[i].Events[j].Attrs = maps.Clone(event.Attrs)
		}
	}
	if !opts.FullDetail {
		var err error
		out, err = aggregateStages(out)
		if err != nil {
			return nil, zero, err
		}
	}
	stats, err := InspectExport(out)
	if err != nil {
		return nil, zero, err
	}
	if len(out) > limit {
		return nil, stats, fmt.Errorf("cudaotlp: %d spans exceed limit %d", len(out), limit)
	}
	for key, n := range opts.MaxCardinality {
		if stats.Cardinality[key] > n {
			return nil, stats, fmt.Errorf("cudaotlp: attribute %q cardinality %d exceeds limit %d", key, stats.Cardinality[key], n)
		}
	}
	return out, stats, nil
}

func aggregateStages(spans []Span) ([]Span, error) {
	type identity struct{ trace, span string }
	type groupKey struct {
		parent identity
		stage  string
	}
	parents := make(map[identity]int)
	children := make(map[identity]bool)
	for i, span := range spans {
		id := identity{span.TraceID, span.SpanID}
		if _, exists := parents[id]; exists {
			return nil, fmt.Errorf("cudaotlp: duplicate span %q", span.SpanID)
		}
		parents[id] = i
		if span.Attrs["span_kind"] == SpanKindIKETStage {
			children[id] = true
		}
	}
	groups := make(map[groupKey][]int)
	var order []groupKey
	for i, span := range spans {
		if span.Attrs["span_kind"] != SpanKindIKETStage {
			continue
		}
		// Sub-stage spans can themselves be parented to warp spans. Walk to the
		// owning kernel, detecting cycles instead of leaving dangling parents.
		parent := identity{span.TraceID, span.ParentID}
		seen := make(map[identity]bool)
		for children[parent] {
			if seen[parent] {
				return nil, fmt.Errorf("cudaotlp: cyclic stage ancestry")
			}
			seen[parent] = true
			parent = identity{span.TraceID, spans[parents[parent]].ParentID}
		}
		pi, ok := parents[parent]
		if !ok || spans[pi].Attrs["span_kind"] != SpanKindKernel {
			return nil, fmt.Errorf("cudaotlp: stage %q has no parent kernel", span.Name)
		}
		stage, _ := span.Attrs["stage_name"].(string)
		if stage == "" {
			return nil, fmt.Errorf("cudaotlp: stage %q has no stage_name", span.Name)
		}
		key := groupKey{parent, stage}
		if _, ok := groups[key]; !ok {
			order = append(order, key)
		}
		groups[key] = append(groups[key], i)
	}
	// Refuse to remove a warp span that owns a non-stage child.
	for _, span := range spans {
		if span.Attrs["span_kind"] != SpanKindIKETStage && children[identity{span.TraceID, span.ParentID}] {
			return nil, fmt.Errorf("cudaotlp: non-stage child of aggregated stage")
		}
	}
	for _, key := range order {
		indices := groups[key]
		durations := make([]uint64, len(indices))
		var total uint64
		slowest := indices[0]
		var maxDuration uint64
		omitted := 0
		for j, i := range indices {
			span := spans[i]
			// duration_ns is the device interval; calibrated host endpoints can
			// have a different scale. Preserve the device accounting exactly.
			d, err := stageDuration(span)
			if err != nil {
				return nil, err
			}
			durations[j] = d
			if ^uint64(0)-total < d {
				return nil, fmt.Errorf("cudaotlp: stage duration total overflow")
			}
			total += d
			omitted += len(span.Events)
			if j == 0 || d > maxDuration {
				slowest = i
				maxDuration = d
			}
		}
		sort.Slice(durations, func(i, j int) bool { return durations[i] < durations[j] })
		percentile := func(p int) uint64 { return durations[(p*len(durations)+99)/100-1] }
		attrs := map[string]any{
			"iket.stage.name": key.stage, "iket.stage.count": len(indices),
			"iket.stage.total_ns": total, "iket.stage.min_ns": durations[0],
			"iket.stage.p50_ns": percentile(50), "iket.stage.p99_ns": percentile(99),
			"iket.stage.max_ns":   durations[len(durations)-1],
			"iket.stage.skew_ns":  durations[len(durations)-1] - durations[0],
			"iket.events_omitted": omitted,
		}
		pcsamp := pcSampleAttrs(spans[indices[0]].Attrs)
		for _, i := range indices[1:] {
			if !maps.Equal(pcSampleAttrs(spans[i].Attrs), pcsamp) {
				return nil, fmt.Errorf("cudaotlp: stage %q spans disagree on pc sampling attributes", key.stage)
			}
		}
		maps.Copy(attrs, pcsamp)
		for source, dest := range map[string]string{"sm_id": "iket.stage.straggler_sm", "warp_id": "iket.stage.straggler_warp", "block_id": "iket.stage.straggler_block"} {
			if v, ok := spans[slowest].Attrs[source]; ok {
				attrs[dest] = v
			}
		}
		parent := &spans[parents[key.parent]]
		parent.Events = append(parent.Events, Event{Time: parent.Start, Name: "iket.stage_summary", Attrs: attrs})
	}
	out := spans[:0]
	for _, span := range spans {
		if span.Attrs["span_kind"] != SpanKindIKETStage {
			out = append(out, span)
		}
	}
	return out, nil
}

// pcSampleAttrs returns the pcsamp.* attributes of attrs. They describe a
// stage over a whole sampling run, so every span of the stage carries the
// same ones.
func pcSampleAttrs(attrs map[string]any) map[string]any {
	out := make(map[string]any)
	for k, v := range attrs {
		if strings.HasPrefix(k, "pcsamp.") {
			out[k] = v
		}
	}
	return out
}

func stageDuration(span Span) (uint64, error) {
	value, ok := span.Attrs["duration_ns"]
	if !ok {
		return span.End - span.Start, nil
	}
	// InspectExport has already rejected non-scalars. Parse the decimal form
	// without a float conversion so large integer durations remain exact.
	d, err := strconv.ParseUint(fmt.Sprint(value), 10, 64)
	if err != nil {
		return 0, fmt.Errorf("cudaotlp: invalid stage duration %v: %w", value, err)
	}
	return d, nil
}
