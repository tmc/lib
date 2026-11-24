// Command otr-chdb serves an interactive OpenTelemetry trace visualizer
// (github.com/tmc/otr) alongside a read-only ClickHouse SQL explorer
// (github.com/chdb-io/chdb-go/v2 or an in-memory SQL adapter).
//
// By default, otr-chdb builds with zero external shared-library dependencies
// using a pure-Go in-memory SQL engine that implements the ClickStack OTel,
// telemetry-review, and closed-loop advise schema (otel_traces, otel_logs,
// receipts, attempts, probe_cells, hypotheses, AGENTS.ROOT, advise_findings,
// advise_outcomes, advise_feedback) and read-only SQL policy.
//
// Build with -tags chdb to execute queries through embedded ClickHouse via
// libchdb:
//
//	go run -tags chdb .
//
// WARNING: libchdb installs and modifies process-wide signal handlers.
// Run -tags chdb builds ONLY in dedicated offline analysis processes; never
// load libchdb into a CUDA, SGLang, or GPU serving/training process.
//
// Flags:
//
//	-http      HTTP listen address (default "127.0.0.1:8080")
//	-trace     optional OTLP/JSON, NDJSON, or ClickHouse JSONEachRow trace file
//	-database  session database name (default "tracedb")
//	-db        chDB data directory when built with -tags chdb (empty = temp)
//	-otr-db    DuckDB path for otr span storage (empty = in-memory)
package main
