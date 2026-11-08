package cudaotlp

import (
	"fmt"
	"strconv"
	"strings"
)

// CandidateLineage records a continual-optimization candidate evaluation (C7)
// for OTLP export.
type CandidateLineage struct {
	CandidateID       string         `json:"candidate_id"`
	ParentCandidateID string         `json:"parent_candidate_id"`
	Generation        int            `json:"generation"`
	EClassID          int            `json:"eclass_id"`
	ENode             string         `json:"enode"`
	ABBADeltaPct      float64        `json:"abba_delta_pct"`
	AANoisePct        float64        `json:"aa_noise_pct"`
	GateStatus        string         `json:"gate_status"`
	Promoted          bool           `json:"promoted"`
	StartNs           uint64         `json:"start_ns"`
	EndNs             uint64         `json:"end_ns"`
	Engine            string         `json:"engine,omitempty"`
	Concurrency       int            `json:"concurrency,omitempty"`
	CaptureID         string         `json:"capture_id,omitempty"`
	ExtraAttrs        map[string]any `json:"extra_attrs,omitempty"`
}

// CandidateLineageSpan converts a single [CandidateLineage] evaluation record
// into an OTLP [Span] with span_kind="candidate".
//
// It fails closed with [ErrInvertedStageSpan] if EndNs < StartNs.
func CandidateLineageSpan(traceID, parentSpanID string, rec CandidateLineage) (Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return Span{}, fmt.Errorf("cudaotlp: candidate lineage trace_id: %w", err)
	}
	if parentSpanID != "" {
		if _, err := decodeID(parentSpanID, 8); err != nil {
			return Span{}, fmt.Errorf("cudaotlp: candidate lineage parent_span_id: %w", err)
		}
	}
	if rec.CandidateID == "" {
		return Span{}, fmt.Errorf("cudaotlp: candidate_id is required")
	}
	if rec.EndNs < rec.StartNs {
		return Span{}, fmt.Errorf("%w: candidate %q end_ns %d < start_ns %d",
			ErrInvertedStageSpan, rec.CandidateID, rec.EndNs, rec.StartNs)
	}

	engine := rec.Engine
	if engine == "" {
		engine = "unknown"
	}
	concurrency := rec.Concurrency
	if concurrency <= 0 {
		concurrency = 1
	}
	captureID := rec.CaptureID
	if captureID == "" {
		captureID = rec.CandidateID
	}

	attrs := map[string]any{
		"pass":                PassLineage,
		"span_kind":           SpanKindCandidate,
		"engine":              engine,
		"concurrency":         concurrency,
		"capture_id":          captureID,
		"candidate_id":        rec.CandidateID,
		"parent_candidate_id": rec.ParentCandidateID,
		"generation":          rec.Generation,
		"eclass_id":           rec.EClassID,
		"enode":               rec.ENode,
		"abba_delta_pct":      rec.ABBADeltaPct,
		"aa_noise_pct":        rec.AANoisePct,
		"gate_status":         rec.GateStatus,
		"promoted":            rec.Promoted,
	}
	for k, v := range rec.ExtraAttrs {
		attrs[k] = v
	}
	if err := checkAttrs(attrs); err != nil {
		return Span{}, fmt.Errorf("cudaotlp: candidate %q: %w", rec.CandidateID, err)
	}

	name := "candidate " + rec.CandidateID
	spanID := DeterministicSpanID(traceID, "candidate", rec.CandidateID, strconv.Itoa(rec.Generation))
	return Span{
		TraceID:  strings.ToLower(traceID),
		SpanID:   spanID,
		ParentID: strings.ToLower(parentSpanID),
		Name:     name,
		Start:    rec.StartNs,
		End:      rec.EndNs,
		Attrs:    attrs,
	}, nil
}

// AppendCandidateLineage converts each [CandidateLineage] record into an OTLP
// [Span] and appends them to spans.
func AppendCandidateLineage(spans []Span, traceID, parentSpanID string, records ...CandidateLineage) ([]Span, error) {
	if traceID == "" && len(spans) > 0 {
		traceID = spans[0].TraceID
	}
	if parentSpanID == "" && len(spans) > 0 {
		parentSpanID = spans[0].SpanID
	}
	out := spans
	for _, rec := range records {
		s, err := CandidateLineageSpan(traceID, parentSpanID, rec)
		if err != nil {
			return nil, err
		}
		out = append(out, s)
	}
	return out, nil
}
