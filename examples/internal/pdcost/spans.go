package pdcost

import (
	"fmt"
	"io"
	"sort"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// ReadSpans converts a complete serial-kernel OTLP JSONL capture into fit
// samples. Each step/prefill span must explicitly carry serve.decode_rows,
// serve.prompt_rows, serve.context_tokens and serve.host_overhead_ms. Kernels
// require an op attribute and complete parent ancestry. Overlapping kernels,
// missing capture/root ancestry, missing quality markers, and missing
// composition/host measurements are rejected.
// IKET warp spans are never summed as operation wall times.
func ReadSpans(r io.Reader, provenance Provenance) (Capture, error) {
	out := Capture{Provenance: provenance}
	spans, err := cudaprof.ReadSpansJSONL(r)
	if err != nil {
		return out, err
	}
	type identity struct{ trace, span string }
	index := map[identity]int{}
	steps := map[identity]int{}
	roots := map[identity]bool{}
	number := func(attrs map[string]any, key string) (float64, error) {
		v, ok := attrs[key]
		if !ok || v == nil {
			return 0, fmt.Errorf("pdcost: missing measured attribute %q", key)
		}
		n, err := strconv.ParseFloat(fmt.Sprint(v), 64)
		if err != nil || !finite(n) || n < 0 {
			return 0, fmt.Errorf("pdcost: invalid measured attribute %q", key)
		}
		return n, nil
	}
	integer := func(attrs map[string]any, key string) (int, error) {
		n, err := number(attrs, key)
		if err != nil {
			return 0, err
		}
		if n != float64(int(n)) || n > float64(int(^uint(0)>>1)) {
			return 0, fmt.Errorf("pdcost: noninteger composition %q", key)
		}
		return int(n), nil
	}
	for _, span := range spans {
		for _, key := range []string{"capture_complete", "valid"} {
			if value, ok := span.Attrs[key].(bool); ok && !value {
				return out, fmt.Errorf("pdcost: capture reports %s=false", key)
			}
		}
		if _, ok := span.Attrs["dropped_records"]; ok {
			n, err := number(span.Attrs, "dropped_records")
			if err != nil {
				return out, err
			}
			if n > 0 {
				return out, fmt.Errorf("pdcost: capture has dropped records")
			}
		}
	}
	for i, s := range spans {
		id := identity{s.TraceID, s.SpanID}
		if _, ok := index[id]; ok {
			return out, fmt.Errorf("pdcost: duplicate span")
		}
		index[id] = i
		if s.Attrs["span_kind"] == "capture" {
			roots[id] = true
		}
		if s.Attrs["span_kind"] != "step" && s.Attrs["span_kind"] != "prefill" {
			continue
		}
		d, err := integer(s.Attrs, "serve.decode_rows")
		if err != nil {
			return out, err
		}
		p, err := integer(s.Attrs, "serve.prompt_rows")
		if err != nil {
			return out, err
		}
		if d > int(^uint(0)>>1)-p {
			return out, fmt.Errorf("pdcost: row count overflow")
		}
		if _, ok := s.Attrs["batch_rows"]; ok {
			total, err := integer(s.Attrs, "batch_rows")
			if err != nil {
				return out, err
			}
			if total != d+p {
				return out, fmt.Errorf("pdcost: batch_rows does not equal decode plus prompt rows")
			}
		}
		if _, ok := s.Attrs["padded_rows"]; ok {
			padded, err := integer(s.Attrs, "padded_rows")
			if err != nil {
				return out, err
			}
			if padded < d+p {
				return out, fmt.Errorf("pdcost: padded_rows smaller than active rows")
			}
		}
		context, err := integer(s.Attrs, "serve.context_tokens")
		if err != nil {
			return out, err
		}
		host, err := number(s.Attrs, "serve.host_overhead_ms")
		if err != nil {
			return out, err
		}
		steps[id] = len(out.Samples)
		out.Samples = append(out.Samples, Sample{ID: s.TraceID + "/" + s.SpanID, Composition: Composition{d, p, context}, HostMS: host, StepMS: float64(s.End-s.Start) / 1e6, OpMS: map[string]float64{}})
	}
	if len(roots) == 0 {
		return out, fmt.Errorf("pdcost: capture root required")
	}
	for root := range roots {
		attrs := spans[index[root]].Attrs
		complete, ok := attrs["capture_complete"].(bool)
		if !ok || !complete {
			return out, fmt.Errorf("pdcost: capture completeness not established")
		}
		dropped, err := number(attrs, "dropped_records")
		if err != nil {
			return out, err
		}
		if dropped > 0 {
			return out, fmt.Errorf("pdcost: capture has dropped records")
		}
	}
	for step := range steps {
		parent := step
		seen := map[identity]bool{}
		for !roots[parent] {
			if seen[parent] {
				return out, fmt.Errorf("pdcost: cyclic step ancestry")
			}
			seen[parent] = true
			i, ok := index[parent]
			if !ok {
				return out, fmt.Errorf("pdcost: missing capture root ancestry")
			}
			parent = identity{parent.trace, spans[i].ParentID}
		}
	}
	if _, err := cudaprof.InspectExport(spans); err != nil {
		return out, fmt.Errorf("pdcost: span schema: %w", err)
	}
	intervals := map[int][]cudaprof.Span{}
	for _, s := range spans {
		if s.Attrs["span_kind"] != "kernel" {
			continue
		}
		op, ok := s.Attrs["op"].(string)
		if !ok || op == "" {
			return out, fmt.Errorf("pdcost: kernel missing measured op")
		}
		parent := identity{s.TraceID, s.ParentID}
		seen := map[identity]bool{}
		for {
			if seen[parent] {
				return out, fmt.Errorf("pdcost: cyclic kernel ancestry")
			}
			seen[parent] = true
			if sample, ok := steps[parent]; ok {
				step := spans[index[parent]]
				if s.Start < step.Start || s.End > step.End {
					return out, fmt.Errorf("pdcost: kernel outside step")
				}
				intervals[sample] = append(intervals[sample], s)
				out.Samples[sample].OpMS[op] += float64(s.End-s.Start) / 1e6
				break
			}
			i, ok := index[parent]
			if !ok {
				return out, fmt.Errorf("pdcost: partial kernel ancestry")
			}
			parent = identity{s.TraceID, spans[i].ParentID}
		}
	}
	for _, list := range intervals {
		sort.Slice(list, func(i, j int) bool { return list[i].Start < list[j].Start })
		for i := 1; i < len(list); i++ {
			if list[i].Start < list[i-1].End {
				return out, fmt.Errorf("pdcost: overlapping kernel wall intervals")
			}
		}
	}
	return out, validateCapture(out)
}
