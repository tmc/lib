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
// # Redaction
//
// Before it encodes a batch, otlpsend replaces in every span what
// identifies the host, using package [github.com/tmc/lib/nvidia/x/redact]:
// host names, IP and MAC addresses, GPU and other UUIDs, PCI bus IDs,
// serials, user names in home paths, identifying fields such as "host",
// and this host's name and user. Each is replaced by a keyed token, so
// equal values stay equal; with -redact-key the key is kept in a file and
// tokens stay equal across runs. If a span still holds a private key, an
// API token, the ingest key itself, or a term from the -deny file,
// otlpsend sends nothing more and fails, naming the span by position and
// the kind of hit, never the value. The summary counts the replacements
// by class. Protobuf input cannot be rewritten, so it is refused if it
// holds anything redaction would replace. -no-redact sends spans as read.
//
// By default, otlpsend rebases CLOCK_MONOTONIC timestamps (< year 2020) to
// wall clock (using capture-status.json's wall_clock anchor when present, or
// shifting so the trace ends at time.Now()) and mints a fresh random trace ID
// per send so resends do not collide in trace backends. Use -monotonic (or
// -rebase=false) to keep raw monotonic timestamps, -rebase-now to shift even
// wall-clock traces to end now, -trace-salt to derive a salted deterministic
// trace ID, or -deterministic-trace-id to keep deterministic/input trace IDs.
//
// # Dry-Run Plan and Safety Budget
//
// With -plan, otlpsend prints a JSON summary of span counts by kind, estimated
// OTLP protobuf payload bytes, wall-clock start/end bounds, and trace IDs
// without sending or requiring an ingest key. Before sending, otlpsend enforces
// a safety budget of -max-spans (default 2000) and -max-bytes (default 2 MiB),
// refusing to send with an actionable error unless -force is set.
//
// # Streaming
//
// With -stream, otlpsend reads JSON spans line by line and posts a batch
// when -batch-size spans are pending or every -flush-interval (default
// 500ms), without waiting for the end of the input. It stops at the end of
// the input or on SIGINT or SIGTERM, posting what it has read first. Each
// batch is reported on standard error as it is posted; the summary counts
// the step and prefill spans posted as "steps". With -rebase-now the shift
// is fixed by the first batch, so later batches keep their relative times.
//
// With -follow (which implies -stream), -in names a file or FIFO that is
// read until an interrupt rather than to its end, like tail -F. A FIFO is
// reopened each time its writer closes it; a regular file is polled for
// growth, and read from the start again if it is truncated or if its path
// is moved aside and recreated. This is the consumer for a llama-infer
// server that appends each sampled step's IKET spans to
// -serve-iket-otlp-out (trace.iket_otlp_out):
//
//	mkfifo iket.fifo
//	otlpsend -follow -in iket.fifo &
//	llama-infer -trace-sample every:50 -serve-iket-otlp-out iket.fifo ...
//
// The server opens a FIFO once per sampled step and blocks in that open
// until otlpsend has the FIFO open for reading, so start otlpsend first and
// keep it running; with a regular file the server never waits.
//
// # Multi-Rank Steps
//
// With -steps, otlpsend analyzes a multi-process capture (or two or more
// per-rank captures) using [advise.AnalyzeRankSteps]. By default (-detail
// summary), it emits a compact waterfall (~50-300 spans per capture window):
// a root window.<name> span carrying run_identity, consecutive phase burst
// children (phase.prefill.<idx>, phase.decode.<idx>) with skew-peak events,
// per-rank children (rank.<name>), top outlier step spans (outlier.step.<N>,
// capped by -outlier-top), and looped-pass children when -loop-range is set.
// Pass -detail steps to emit the full per-step tp.step.<N> / tp.step.<N>.<rank>
// hierarchy. With -out FILE and no -endpoint, generated spans are written as
// JSONL without posting over HTTP.
package otlpsendcmd
