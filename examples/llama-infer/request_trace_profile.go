//go:build !tpu

package main

import (
	"fmt"
	"maps"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/spanschema"
)

func filterRequestTrace(input []cudaotlp.Span, o IKETTraceOptions) ([]cudaotlp.Span, error) {
	byID := make(map[string]int, len(input))
	for i, s := range input {
		byID[s.SpanID] = i
	}
	kernelOf := func(s cudaotlp.Span) (int, bool) {
		for n := 0; n < len(input); n++ {
			i, ok := byID[s.ParentID]
			if !ok {
				return 0, false
			}
			s = input[i]
			if s.Attrs["span_kind"] == "kernel" {
				return i, true
			}
		}
		return 0, false
	}
	allowed := make(map[string]bool, len(input))
	var scoped []cudaotlp.Span
	// Layer filtering follows actual parents rather than copying a layer index
	// onto every warp. Iterate until children of kept layers can be classified.
	for _, s := range input {
		kind := s.Attrs["span_kind"]
		if kind == "step" || kind == "prefill" || kind == "capture" {
			allowed[s.SpanID] = true
		}
	}
	for n := 0; n < len(input); n++ {
		changed := false
		for _, s := range input {
			if allowed[s.SpanID] || !allowed[s.ParentID] {
				continue
			}
			kind := s.Attrs["span_kind"]
			if kind == "layer" && o.HasLayerFilter {
				idx, ok := traceCoordinate(s.Attrs, "layer.index")
				if !ok || idx < o.LayerStart || idx > o.LayerEnd {
					continue
				}
			}
			allowed[s.SpanID] = true
			changed = true
		}
		if !changed {
			break
		}
	}
	for _, s := range input {
		if !allowed[s.SpanID] {
			continue
		}
		kind := s.Attrs["span_kind"]
		if o.Level == "step" && kind != "step" && kind != "prefill" {
			continue
		}
		if o.Level == "layer" && (kind == "kernel" || kind == "iket_stage") {
			continue
		}
		if o.Level == "kernel" && kind == "iket_stage" {
			continue
		}
		if kind == "iket_stage" && !o.SubStages {
			if depth, ok := traceCoordinate(s.Attrs, "iket_depth"); ok && depth > 0 {
				continue
			}
		}
		s.Attrs = maps.Clone(s.Attrs)
		s.Events = append([]cudaotlp.Event(nil), s.Events...)
		if !o.Payloads {
			deletePayloadAttrs(s.Attrs)
			for i := range s.Events {
				s.Events[i].Attrs = maps.Clone(s.Events[i].Attrs)
				deletePayloadAttrs(s.Events[i].Attrs)
			}
		}
		scoped = append(scoped, s)
	}
	if o.Level != IKETLevelExemplar {
		return scoped, nil
	}
	aggregated, _, err := cudaotlp.PrepareExport(scoped, cudaotlp.ExportOptions{MaxSpans: len(scoped) + 1})
	if err != nil {
		return nil, err
	}
	// One slowest coarse warp per owning kernel; keep its coarse spans and
	// requested descendants. Percentile events still summarize every warp.
	winners := make(map[int]cudaotlp.Span)
	for _, s := range scoped {
		if s.Attrs["span_kind"] != "iket_stage" {
			continue
		}
		if depth, _ := traceCoordinate(s.Attrs, "iket_depth"); depth > 0 {
			continue
		}
		k, ok := kernelOf(s)
		if !ok {
			continue
		}
		w, found := winners[k]
		if !found || s.End-s.Start > w.End-w.Start {
			winners[k] = s
		}
	}
	for i := range aggregated {
		s := &aggregated[i]
		for _, ev := range s.Events {
			if ev.Name != "iket.stage_summary" {
				continue
			}
			stage, _ := ev.Attrs["iket.stage.name"].(string)
			for _, q := range []string{"p50_ns", "p99_ns", "max_ns"} {
				key := "iket." + stage + "." + q
				if spanschema.Valid(key) {
					s.Attrs[key] = ev.Attrs["iket.stage."+q]
				}
			}
		}
	}
	for _, s := range scoped {
		if s.Attrs["span_kind"] != "iket_stage" {
			continue
		}
		k, ok := kernelOf(s)
		if !ok {
			continue
		}
		w, ok := winners[k]
		if !ok {
			continue
		}
		match := true
		for _, key := range []string{"cta_x", "cta_y", "cta_z", "block_id", "warp_id"} {
			if s.Attrs[key] != w.Attrs[key] {
				match = false
				break
			}
		}
		if match {
			s.Attrs["iket.exemplar"] = true
			aggregated = append(aggregated, s)
			// Summary counts describe omitted events; exemplar events are retained.
			for i := range aggregated {
				parent := &aggregated[i]
				if parent.SpanID != input[k].SpanID {
					continue
				}
				for j := range parent.Events {
					ev := &parent.Events[j]
					if ev.Name == "iket.stage_summary" && ev.Attrs["iket.stage.name"] == s.Attrs["stage_name"] {
						if omitted, ok := ev.Attrs["iket.events_omitted"].(int); ok {
							ev.Attrs["iket.events_omitted"] = max(0, omitted-len(s.Events))
						}
					}
				}
			}

		}
	}
	return aggregated, nil
}

func (o IKETTraceOptions) headerValue() string {
	value := "iket"
	if o.SubStages {
		value = "iket=sub"
	}
	if o.Level != IKETLevelAllWarps {
		value += ";level=" + o.Level
	}
	if o.HasLayerFilter {
		value += fmt.Sprintf(";layers=%d-%d", o.LayerStart, o.LayerEnd)
	}
	if o.StepPhase != "" {
		value += ";steps=" + o.StepPhase
		if o.StepPhase == "decode" {
			value += fmt.Sprintf(":%d", o.DecodeSteps)
		}
	}
	if o.Perfetto {
		value += ";perfetto=1"
	}
	if o.MaxSpans != 32000 {
		value += fmt.Sprintf(";max_spans=%d", o.MaxSpans)
	}
	return value
}

// deletePayloadAttrs deletes the IKET register payload attributes from
// attrs: a stage's or event's payload and a kernel's per-stage payload
// summaries.
func deletePayloadAttrs(attrs map[string]any) {
	for k := range attrs {
		switch {
		case k == "payload_type", k == "payload_val", k == "payload_value",
			strings.HasPrefix(k, "iket.") && (strings.HasSuffix(k, ".payload_min") || strings.HasSuffix(k, ".payload_p50") || strings.HasSuffix(k, ".payload_max")):
			delete(attrs, k)
		}
	}
}
