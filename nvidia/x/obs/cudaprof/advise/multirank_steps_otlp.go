package advise

import (
	"fmt"
	"strconv"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

// RankStepOTLPOptions configures [RankStepReport.OTLPSpans].
type RankStepOTLPOptions struct {
	// TraceID overrides the 32-hex-character OTLP trace_id. When empty, a
	// deterministic trace_id is derived from CaptureID and Window.
	TraceID string

	// ParentID optionally sets the 16-hex-character parent span_id for every
	// emitted tp.step.<N> parent span.
	ParentID string

	// CaptureID identifies the capture or run attached as capture_id and used
	// to derive deterministic trace and span IDs.
	CaptureID string

	// Window names the measurement window (for example "steady" or a
	// user-selected -window name) attached as the window attribute.
	Window string

	// WallClockOff is added to every aligned step timestamp before encoding.
	WallClockOff int64
}

// OTLPSpans converts r's multi-rank per-step breakdown into OTLP spans: one
// parent span ("tp.step.<N>") per matched decode step and one child span
// ("tp.step.<N>.<rank>") per rank carrying compute time, collective wait time,
// skew, straggler flag, window, and rank name.
func (r *RankStepReport) OTLPSpans(opts *RankStepOTLPOptions) ([]otlp.Span, error) {
	if r == nil || len(r.Steps) == 0 {
		return nil, otlp.ErrEmptyOTLPBatch
	}
	var cfg RankStepOTLPOptions
	if opts != nil {
		cfg = *opts
	}

	// Validate intervals and compute rebase shift if any aligned timestamp is negative.
	var minStart int64
	haveMin := false
	for _, step := range r.Steps {
		if len(step.Ranks) == 0 {
			return nil, fmt.Errorf("advise: step %d has no rank metrics", step.Index)
		}
		for _, rm := range step.Ranks {
			if rm.EndNanos < rm.StartNanos {
				return nil, fmt.Errorf("%w: step %d rank %s end %d < start %d",
					otlp.ErrInvertedStageSpan, step.Index, rm.Name, rm.EndNanos, rm.StartNanos)
			}
			ts := rm.StartNanos + cfg.WallClockOff
			if !haveMin || ts < minStart {
				minStart = ts
				haveMin = true
			}
		}
	}
	shift := cfg.WallClockOff
	if haveMin && minStart < 0 {
		shift -= minStart
	}

	traceID := cfg.TraceID
	if traceID == "" {
		traceID = otlp.DeterministicTraceID("tp.steps", cfg.CaptureID, cfg.Window)
	}

	totalSpans := 0
	for _, step := range r.Steps {
		totalSpans += 1 + len(step.Ranks)
	}
	spans := make([]otlp.Span, 0, totalSpans)

	for _, step := range r.Steps {
		stepStart := step.Ranks[0].StartNanos
		stepEnd := step.Ranks[0].EndNanos
		for _, rm := range step.Ranks[1:] {
			stepStart = min(stepStart, rm.StartNanos)
			stepEnd = max(stepEnd, rm.EndNanos)
		}

		stepName := fmt.Sprintf("tp.step.%d", step.Index)
		stepSpanID := otlp.DeterministicSpanID(traceID, "tp.step", strconv.Itoa(step.Index))

		parentAttrs := map[string]any{
			"span_kind":        otlp.SpanKindStep,
			"step.index":       step.Index,
			"step.boundary":    string(step.Boundary),
			"step.alignment":   string(r.Alignment),
			"step.collectives": step.Collectives,
			"step.ranks":       len(step.Ranks),
			"skew_ns":          step.SkewNanos,
			"skew_basis":       step.SkewBasis,
		}
		if step.Straggler != "" {
			parentAttrs["straggler_rank"] = step.Straggler
		}
		if step.StepID != "" {
			parentAttrs["step.id"] = step.StepID
		}
		if cfg.Window != "" {
			parentAttrs["window"] = cfg.Window
		}
		if cfg.CaptureID != "" {
			parentAttrs["capture_id"] = cfg.CaptureID
		}
		if r.SteadyStartNanos > 0 {
			parentAttrs["steady_start_ns"] = r.SteadyStartNanos
		}

		spans = append(spans, otlp.Span{
			TraceID:  traceID,
			SpanID:   stepSpanID,
			ParentID: cfg.ParentID,
			Name:     stepName,
			Start:    uint64(stepStart + shift),
			End:      uint64(stepEnd + shift),
			Attrs:    parentAttrs,
		})

		for _, rm := range step.Ranks {
			computeNs := max(int64(0), rm.BusyNanos-rm.CollectiveWaitNanos)
			childName := fmt.Sprintf("tp.step.%d.%s", step.Index, rm.Name)
			childSpanID := otlp.DeterministicSpanID(traceID, "tp.step", strconv.Itoa(step.Index), rm.Name)

			childAttrs := map[string]any{
				"span_kind":          "rank_step",
				"step.index":         step.Index,
				"rank":               rm.Name,
				"compute_ns":         computeNs,
				"busy_ns":            rm.BusyNanos,
				"idle_ns":            rm.IdleNanos,
				"span_ns":            rm.SpanNanos,
				"collective_wait_ns": rm.CollectiveWaitNanos,
				"skew_ns":            step.SkewNanos,
				"straggler":          rm.ArrivedLast,
				"arrived_last":       rm.ArrivedLast,
			}
			if cfg.Window != "" {
				childAttrs["window"] = cfg.Window
			}
			if rm.GraphID != 0 {
				childAttrs["graph_id"] = int64(rm.GraphID)
			}
			if cfg.CaptureID != "" {
				childAttrs["capture_id"] = cfg.CaptureID
			}

			spans = append(spans, otlp.Span{
				TraceID:  traceID,
				SpanID:   childSpanID,
				ParentID: stepSpanID,
				Name:     childName,
				Start:    uint64(rm.StartNanos + shift),
				End:      uint64(rm.EndNanos + shift),
				Attrs:    childAttrs,
			})
		}
	}

	return spans, nil
}
