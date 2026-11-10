// Otlpsend posts OTLP spans to an OTLP/HTTP traces endpoint such as
// Honeycomb.
//
// Usage:
//
//	otlpsend [flags] [FILE]
//
// Otlpsend reads spans from FILE, -in, or standard input, either as
// newline-delimited JSON spans written by [cudaotlp.WriteSpansJSONL]
// (-format jsonl, the default) or as one encoded OTLP export request
// (-format proto). It encodes JSON spans with [cudaotlp.MarshalTraces] in
// batches of at most -batch-size spans and posts each batch as
// application/x-protobuf to -endpoint, or to
// $OTEL_EXPORTER_OTLP_TRACES_ENDPOINT, or to Honeycomb's traces endpoint.
// It prints a JSON summary of what was sent and accepted, and fails if the
// endpoint rejected any span.
//
// The x-honeycomb-team header carries the key in $HONEYCOMB_API_KEY, or in
// -key-file, or in the first non-empty file of
// ~/.config/honeycomb/tmc-lib-nvidia-ingest-key,
// ~/.config/honeycomb/ingest-key and ~/.honeykey-ingestion-key. The key is
// never printed.
//
// With -rebase-now, span times are shifted so the latest span ends now,
// for traces whose clock is not wall time.
package main
