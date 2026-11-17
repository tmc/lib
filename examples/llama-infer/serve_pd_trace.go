//go:build !tpu

package main

import (
	"errors"
	"fmt"
	"strconv"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// spans returns the recorded hand-offs as transfer spans and the role
// changes as pd_role spans, all in trace traceID. A hand-off is a peer put
// from GPU 0 to GPU 1 timed on the host wall clock, as cudaotlp.Transfer
// requires; a role change spans its drain.
func (s *servePDStats) spans(traceID string) ([]cudaprof.Span, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]cudaprof.Span, 0, len(s.transfers)+len(s.changes))
	var errs []error
	for i, t := range s.transfers {
		span, err := cudaprof.TransferSpan(traceID, "", cudaprof.Transfer{
			ID: fmt.Sprintf("kv/%d/%s", i, t.RequestID), Operation: "put", Backend: "peer",
			SourceDevice: t.Src, DestinationDevice: t.Dst, Bytes: uint64(t.Bytes),
			StartNs: uint64(t.Start.UnixNano()), EndNs: uint64(t.End.UnixNano()),
		})
		if err != nil {
			errs = append(errs, fmt.Errorf("hand-off %d: %w", i, err))
			continue
		}
		span.Attrs["request.id"] = t.RequestID
		out = append(out, span)
	}
	for i, c := range s.changes {
		out = append(out, cudaprof.Span{
			TraceID: traceID,
			SpanID:  cudaprof.DeterministicSpanID(traceID, "pd_role", strconv.Itoa(i)),
			Name:    "pd/role",
			Start:   uint64(c.Start.UnixNano()),
			End:     uint64(c.End.UnixNano()),
			Attrs: map[string]any{
				"span_kind":  "pd_role",
				"pd.from":    c.From.String(),
				"pd.to":      c.To.String(),
				"pd.drained": c.Drained,
			},
		})
	}
	return out, errors.Join(errs...)
}
