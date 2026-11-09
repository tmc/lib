package cudaotlp

import (
	"encoding/json"
	"fmt"
)

// MarshalRankStep encodes a complete step with one OTLP ResourceSpans entry
// per rank/device. All entries share traceID, capture and step identity. Clocks
// must meet RankStepSpans' explicit calibration provenance contract; unresolved
// alignment remains unresolved in the emitted span attributes. Parent spans
// may be exported separately on the same trace.
func MarshalRankStep(traceID, parentID, capture string, step uint64, ranks []RankStep, opts *EncodeOptions) ([]byte, error) {
	groups, options, err := rankResourceGroups(traceID, parentID, capture, step, ranks, opts)
	if err != nil {
		return nil, err
	}
	var out []byte
	for i, group := range groups {
		encoded, err := MarshalTraces(group, &options[i])
		if err != nil {
			return nil, err
		}
		// Each request consists of repeated field 1 ResourceSpans messages.
		out = append(out, encoded...)
	}
	return out, nil
}

// MarshalRankStepJSON is MarshalRankStep's OTLP/JSON counterpart. It preserves
// the same per-rank resources, span ordering, trace and step identity.
func MarshalRankStepJSON(traceID, parentID, capture string, step uint64, ranks []RankStep, opts *EncodeOptions) ([]byte, error) {
	groups, options, err := rankResourceGroups(traceID, parentID, capture, step, ranks, opts)
	if err != nil {
		return nil, err
	}
	var resources []json.RawMessage
	for i, group := range groups {
		encoded, err := MarshalTracesJSON(group, &options[i])
		if err != nil {
			return nil, err
		}
		var request struct {
			ResourceSpans []json.RawMessage `json:"resourceSpans"`
		}
		if err := json.Unmarshal(encoded, &request); err != nil {
			return nil, fmt.Errorf("cudaotlp: decode rank resource json: %w", err)
		}
		resources = append(resources, request.ResourceSpans...)
	}
	return json.Marshal(struct {
		ResourceSpans []json.RawMessage `json:"resourceSpans"`
	}{resources})
}

func rankResourceGroups(traceID, parentID, capture string, step uint64, ranks []RankStep, opts *EncodeOptions) ([][]Span, []EncodeOptions, error) {
	spans, err := RankStepSpans(traceID, parentID, capture, step, ranks)
	if err != nil {
		return nil, nil, err
	}
	var groups [][]Span
	var options []EncodeOptions
	for _, span := range spans {
		if span.Attrs["span_kind"] == "rank_step" {
			groups = append(groups, nil)
			var option EncodeOptions
			if opts != nil {
				option = *opts
			}
			option.ResourceAttrs = make(map[string]any)
			if opts != nil {
				for key, value := range opts.ResourceAttrs {
					option.ResourceAttrs[key] = value
				}
			}
			option.ResourceAttrs["rank"] = span.Attrs["rank"]
			option.ResourceAttrs["device"] = span.Attrs["device"]
			options = append(options, option)
		}
		groups[len(groups)-1] = append(groups[len(groups)-1], span)
	}
	return groups, options, nil
}
