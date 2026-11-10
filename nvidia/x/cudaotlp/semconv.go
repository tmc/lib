package cudaotlp

import (
	"encoding/json"
	"fmt"
	"sort"

	"github.com/tmc/lib/nvidia/x/spanschema"
)

// ExportStats describes spans and distinct attribute values in one export.
// Event attributes are included in Cardinality. Counts never stand for drops.
type ExportStats struct {
	Spans       int
	Events      int
	ByKind      map[string]int
	Cardinality map[string]int
}

// InspectExport inventories spans and validates the registered vocabulary.
// It rejects missing or unknown span kinds and unregistered span/event keys.
// Custom attributes can still be encoded by the general OTLP writers.
func InspectExport(spans []Span) (ExportStats, error) {
	stats := ExportStats{Spans: len(spans), ByKind: make(map[string]int), Cardinality: make(map[string]int)}
	values := make(map[string]map[string]bool)
	visit := func(attrs map[string]any) error {
		if err := checkAttrs(attrs); err != nil {
			return err
		}
		for key, value := range attrs {
			if !spanschema.Valid(key) {
				return fmt.Errorf("cudaotlp: unregistered attribute %q", key)
			}
			data, err := json.Marshal(value)
			if err != nil {
				return fmt.Errorf("cudaotlp: attribute %q: %w", key, err)
			}
			if values[key] == nil {
				values[key] = make(map[string]bool)
			}
			values[key][string(data)] = true
		}
		return nil
	}
	kinds := spanschema.Kinds()
	for _, span := range spans {
		if _, err := decodeID(span.TraceID, 16); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q trace_id: %w", span.Name, err)
		}
		if _, err := decodeID(span.SpanID, 8); err != nil {
			return stats, fmt.Errorf("cudaotlp: span %q span_id: %w", span.Name, err)
		}
		if span.ParentID != "" {
			if _, err := decodeID(span.ParentID, 8); err != nil {
				return stats, fmt.Errorf("cudaotlp: span %q parent_id: %w", span.Name, err)
			}
		}
		kind, _ := span.Attrs["span_kind"].(string)
		i := sort.SearchStrings(kinds, kind)
		if i == len(kinds) || kinds[i] != kind {
			return stats, fmt.Errorf("cudaotlp: unregistered span kind %q", kind)
		}
		if span.End < span.Start {
			return stats, ErrInvertedStageSpan
		}
		stats.ByKind[kind]++
		if err := visit(span.Attrs); err != nil {
			return stats, err
		}
		if err := validateLinks(span.Links); err != nil {
			return stats, err
		}
		for _, link := range span.Links {
			if err := visit(link.Attrs); err != nil {
				return stats, err
			}
		}
		for _, event := range span.Events {
			stats.Events++
			if err := visit(event.Attrs); err != nil {
				return stats, err
			}
		}
	}
	for key, distinct := range values {
		stats.Cardinality[key] = len(distinct)
	}
	return stats, nil
}

// General writers also accept spans from other producers.
func exportMetadata(spans []Span) map[string]any {
	counts := make(map[string]int)
	for _, span := range spans {
		kind, _ := span.Attrs["span_kind"].(string)
		if kind == "" {
			kind = "<missing>"
		}
		counts[kind]++
	}
	data, _ := json.Marshal(counts)
	return map[string]any{"cudaotlp.schema_version": spanschema.Version, "cudaotlp.spans_emitted": len(spans), "cudaotlp.span_counts": string(data)}
}
