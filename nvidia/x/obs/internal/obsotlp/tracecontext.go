package obsotlp

import "github.com/tmc/lib/nvidia/x/host/otlp"

// SpanLink links an operation to another trace's active span, for example one
// request participating in a multi-request batch. IDs must be nonzero hex.
type SpanLink = otlp.SpanLink

// ParseTraceparent parses a W3C Trace Context header.
func ParseTraceparent(hdr string) (traceID, spanID string, sampled bool, err error) {
	return otlp.ParseTraceparent(hdr)
}

// FormatTraceparent formats a version-00 header with canonical lowercase IDs.
func FormatTraceparent(traceID, spanID string, sampled bool) string {
	return otlp.FormatTraceparent(traceID, spanID, sampled)
}

// TraceStateValue validates a W3C tracestate list and returns the value for
// key, or an empty string when absent.
func TraceStateValue(state, key string) (string, error) {
	return otlp.TraceStateValue(state, key)
}
