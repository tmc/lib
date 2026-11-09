//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"

	fr "github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// flightSpanEncoder converts only selected snapshots. Its half of the shared
// lane44/50 budget is 30000 spans plus events per minute; this is an admission
// bound, not a measured overhead or export-volume claim.
//
// The total never exceeds the budget. Half of it is reserved for incident
// (tail) captures: healthy baseline captures may spend only from the other
// half, so incidents always have at least half the budget per minute and
// all of it while healthy capture is idle. See admitLocked.
type flightSpanEncoder struct {
	budget      int
	mu          sync.Mutex
	minute      time.Time
	used        int // incident spans and events this minute
	healthyUsed int // healthy spans and events this minute
	cfg         iket.Config
}

func (e *flightSpanEncoder) encode(ctx context.Context, w io.Writer, d fr.TailDecision) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	now := time.Now()
	if e.minute.IsZero() || now.Sub(e.minute) >= time.Minute {
		e.minute = now
		e.used = 0
		e.healthyUsed = 0
	}
	traceID := deriveServeHexID(fmt.Sprintf("flight:%s:%s:%d", d.RequestID, d.Reason, now.UnixNano()), 16)
	var count int
	for _, step := range d.Steps {
		if err := ctx.Err(); err != nil {
			return err
		}
		tr, err := iket.Decode(step.IKET, iket.LaunchInfo{KernelName: "llama_serve_step", Grid: e.cfg.Grid, Block: e.cfg.Block, Names: serveIKETStageNames()})
		if err != nil {
			return fmt.Errorf("serve flight recorder: decode step %d: %w", step.ID, err)
		}
		var cal iket.ClockCalibration
		if err := json.Unmarshal(step.Calibration, &cal); err != nil {
			return fmt.Errorf("serve flight recorder: calibration: %w", err)
		}
		parent := deriveServeHexID(fmt.Sprintf("%s:%d", traceID, step.ID), 8)
		spans, _, err := cudaotlp.IKETChildSpans(traceID, parent, tr, &cal, &cudaotlp.IKETOptions{Engine: "llama-infer", Pass: "flight", CaptureID: traceID})
		if err != nil {
			return err
		}
		stepID := deriveServeHexID(parent+":step", 8)
		// The kernel parent is explicitly an aggregate envelope, not attribution to
		// an individual launch. The raw buffer remains authoritative for reprocessing.
		spans = append([]cudaotlp.Span{
			{TraceID: traceID, SpanID: stepID, Name: "serve_step", Start: uint64(step.StartNs), End: uint64(step.EndNs), Attrs: map[string]any{"span_kind": cudaotlp.SpanKindStep, "step.index": step.ID, "flight.batch_request_ids": flightRequestIDs(step.RequestIDs), "flight.clock_domain": "monotonic"}},
			{TraceID: traceID, SpanID: parent, ParentID: stepID, Name: "iket_capture_envelope", Start: uint64(step.StartNs), End: uint64(step.EndNs), Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "flight.timing_source": "host_step_envelope", "flight.kernel_attribution": "aggregate_capture", "flight.clock_domain": "monotonic"}},
		}, spans...)
		if tick := step.TestDelayTicks; tick[1] > tick[0] {
			spans = append(spans, cudaotlp.Span{TraceID: traceID, SpanID: deriveServeHexID(parent+":delay", 8), ParentID: stepID, Name: "flight_test_delay", Start: cal.MapTimestamp(tick[0]), End: cal.MapTimestamp(tick[1]), Attrs: map[string]any{"span_kind": cudaotlp.SpanKindKernel, "flight.timing_source": "globaltimer_bracket", "flight.test_control": true}})
		}
		known := make(map[string]bool)
		for _, link := range step.RequestLinks {
			if id, ok := link.Attrs["request.id"].(string); ok {
				known[id] = true
			}
		}
		unknown := 0
		for _, id := range step.RequestIDs {
			if !known[id] {
				unknown++
			}
		}
		contextStatus := "known"
		if len(step.RequestLinks) == 0 {
			contextStatus = "unknown"
		} else if unknown > 0 {
			contextStatus = "partial"
		}
		for i := range spans {
			if spans[i].Attrs == nil {
				spans[i].Attrs = make(map[string]any)
			}
			spans[i].Links = step.RequestLinks
			spans[i].Attrs["flight.request_context"] = contextStatus
			spans[i].Attrs["flight.unknown_requests"] = unknown
			spans[i].Attrs["SampleRate"] = d.SampleRate
			spans[i].Attrs["flight.reason"] = d.Reason
			spans[i].Attrs["flight.incomplete"] = d.Incomplete
			if d.RequestID != "" {
				spans[i].Attrs["flight.request_id"] = d.RequestID
			}
			count += 1 + len(spans[i].Events)
		}
		if _, err := cudaotlp.InspectExport(spans); err != nil {
			return fmt.Errorf("serve flight recorder: span schema: %w", err)
		}
		if err := e.admitLocked(d.Reason == "healthy", count); err != nil {
			return err
		}
		if err := cudaotlp.WriteSpansJSONL(w, spans); err != nil {
			return err
		}
	}
	if count == 0 {
		return errors.New("serve flight recorder: empty span snapshot")
	}
	e.chargeLocked(d.Reason == "healthy", count)
	return nil
}

// admitLocked reports whether count more spans and events fit this
// minute's budget. Any capture must keep the total within the budget. A
// healthy capture must also keep healthy usage within budget/2, the
// unreserved half: healthy usage can then never leave incidents less than
// budget-budget/2, the reserved half.
func (e *flightSpanEncoder) admitLocked(healthy bool, count int) error {
	budget := e.budget
	if budget == 0 {
		budget = 30000
	}
	if e.used+e.healthyUsed+count > budget {
		return fmt.Errorf("%w: flight spans and events per minute", fr.ErrEscalationRefused)
	}
	if healthy && e.healthyUsed+count > budget/2 {
		return fmt.Errorf("%w: flight spans and events per minute reserved for incidents", fr.ErrEscalationRefused)
	}
	return nil
}

// chargeLocked records count admitted spans and events.
func (e *flightSpanEncoder) chargeLocked(healthy bool, count int) {
	if healthy {
		e.healthyUsed += count
	} else {
		e.used += count
	}
}

// Request IDs are retained as a JSON string because the export schema accepts
// scalar attributes. Structured row provenance lives on the typed SpanLinks.
func flightRequestIDs(ids []string) string { raw, _ := json.Marshal(ids); return string(raw) }

// Freeze only validated contexts supplied by lane43's row bindings. Unknown
// rows remain batch members without links; no context is synthesized for them.
func flightRequestLinks(rows []traceRowBinding) []cudaotlp.SpanLink {
	var known []traceRowBinding
	for _, r := range rows {
		if cudaotlp.FormatTraceparent(r.TraceID, r.SpanID, true) == "" {
			continue
		}
		if _, err := cudaotlp.TraceStateValue(r.TraceState, ""); err != nil {
			continue
		}
		known = append(known, r)
	}
	return requestRowLinks(known)
}
