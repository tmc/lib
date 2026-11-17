package obsotlp

import (
	"fmt"
)

// Transfer records one synchronous fabric or peer operation. Timestamps use
// the host wall clock, including queueing, compilation, and synchronization.
// They must not be interpreted as device bandwidth measurements. Bytes is
// the requested size; a failed operation does not imply any bytes completed.
type Transfer struct {
	ID                              string
	Operation, Backend              string
	SourceDevice, DestinationDevice int
	Endpoint                        uint32
	Bytes                           uint64
	// CommitGroup is omitted from spans when zero (unknown or inapplicable).
	CommitGroup    uint32
	StartNs, EndNs uint64
	Failed         bool
	Report         uint8
	Message        string
}

// TransferSpan converts a completed transfer into a timeline span. ID must
// distinguish concurrent operations with otherwise identical timestamps.
func TransferSpan(traceID, parentID string, r Transfer) (Span, error) {
	if _, err := decodeID(traceID, 16); err != nil {
		return Span{}, fmt.Errorf("cudaotlp: transfer trace id: %w", err)
	}
	if parentID != "" {
		if _, err := decodeID(parentID, 8); err != nil {
			return Span{}, fmt.Errorf("cudaotlp: transfer parent id: %w", err)
		}
	}
	if r.ID == "" || r.Bytes == 0 || r.EndNs <= r.StartNs || r.SourceDevice < 0 || r.DestinationDevice < 0 {
		return Span{}, fmt.Errorf("cudaotlp: transfer requires id, bytes, device ordinals and increasing timestamps")
	}
	if r.Backend != "fabric" && r.Backend != "peer" {
		return Span{}, fmt.Errorf("cudaotlp: invalid transfer backend %q", r.Backend)
	}
	switch r.Operation {
	case "put", "get", "red", "pullred":
	default:
		return Span{}, fmt.Errorf("cudaotlp: invalid transfer operation %q", r.Operation)
	}
	status := "ok"
	code := 1
	if r.Failed {
		status = "error"
		code = 2
	}
	s := Span{TraceID: traceID, SpanID: DeterministicSpanID(traceID, parentID, r.ID), ParentID: parentID, Name: "transfer/" + r.Operation, Start: r.StartNs, End: r.EndNs, Status: code, Message: r.Message, Attrs: map[string]any{
		"span_kind": "transfer", "transfer.operation": r.Operation, "transfer.backend": r.Backend,
		"transfer.source_device": r.SourceDevice, "transfer.destination_device": r.DestinationDevice,
		"transfer.endpoint": r.Endpoint, "bytes": r.Bytes,
		"transfer.status": status, "transfer.report": r.Report, "transfer.clock": "host_wall",
	}}
	if r.CommitGroup != 0 {
		s.Attrs["transfer.commit_group"] = r.CommitGroup
	}
	if !r.Failed {
		s.Attrs["transfer.host_gbps"] = float64(r.Bytes) / float64(r.EndNs-r.StartNs)
	}
	return s, nil
}
