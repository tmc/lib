// Package tracedb defines a zero-dependency interface, schema, and read-only
// SQL policy for storing and querying GPU traces and telemetry-review sessions
// in ClickHouse-compatible engines such as chDB.
//
// Core lib/nvidia code imports only the Go standard library through [Engine],
// allowing external modules (such as chdb-go/v2 adapters) to plug in without
// adding third-party dependencies to github.com/tmc/lib/nvidia.
//
// # Schema
//
// [SchemaDDL] returns CREATE TABLE IF NOT EXISTS statements for the ClickStack
// OpenTelemetry tables (otel_traces, otel_logs), the telemetry-review tables
// (receipts, attempts, probe_cells, hypotheses, and AGENTS.ROOT), and the
// advise tables (advise_findings, advise_outcomes, advise_feedback).
// [ApplySchema] applies all statements to an [Engine].
//
// # Backends
//
// Subpackages provide zero-cgo backends implementing [Engine] and [NamedEngine]:
//   - chdbengine: purego libchdb adapter with pinned SHA-256 verification,
//     dedicated ClickHouse RBAC user isolation (`tracedb_ro`), ClickHouse AST
//     classification, and a CUDA process isolation guard.
//   - localengine: strictly fail-closed pure-Go fallback engine returning
//     [ErrUnsupportedLocalSQL] on any unsupported ClickHouse SQL construct.
//
// # Read-Only SQL Policy
//
// [ValidateQuery] enforces a strict read-only subset of ClickHouse SQL: only
// SELECT, DESCRIBE, and EXPLAIN ESTIMATE statements (with {name:Type} parameter
// placeholders) are permitted. External table functions (file, url, s3, remote,
// hdfs, mysql, postgresql, jdbc, odbc), mutating statements, multi-statement
// semicolons, and cross-database references outside the session database are
// rejected. [RestrictedUserDDL] emits ClickHouse GRANT/REVOKE and SETTINGS DDL
// for a least-privilege read-only user.
//
// # MCP Contract and Ingestion
//
// [RunQueryRequest], [RunQueryResponse], [ListDatabasesResponse],
// [ListTablesRequest], and [ListTablesResponse] implement the mcp-clickhouse
// wire contract, including JSON string encoding for 64-bit integers outside the
// IEEE 754 safe integer range (±(2^53-1)) and paginated table listing.
// [TraceSpan], [ReceiptRow], [AttemptRow], [ProbeCellRow], [HypothesisRow],
// [BuildInsertSQL], and [LoadTimeline] construct and load rows into an [Engine].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package tracedb
