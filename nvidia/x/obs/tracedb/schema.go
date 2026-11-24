package tracedb

import (
	"context"
	"fmt"
)

// TableNames returns the canonical table names created by [SchemaDDL].
func TableNames() []string {
	return []string{
		"otel_traces",
		"otel_logs",
		"receipts",
		"attempts",
		"probe_cells",
		"hypotheses",
		"AGENTS.ROOT",
	}
}

// SchemaDDL returns the ClickStack OpenTelemetry and telemetry-review
// CREATE TABLE IF NOT EXISTS statements in creation order.
func SchemaDDL() []string {
	return []string{
		otelTracesDDL,
		otelLogsDDL,
		receiptsDDL,
		attemptsDDL,
		probeCellsDDL,
		hypothesesDDL,
		agentsRootDDL,
	}
}

// ApplySchema executes every statement from [SchemaDDL] on eng.
func ApplySchema(ctx context.Context, eng Engine) error {
	if eng == nil {
		return fmt.Errorf("apply schema: nil engine")
	}
	names := TableNames()
	for i, stmt := range SchemaDDL() {
		if err := eng.Exec(ctx, stmt); err != nil {
			return fmt.Errorf("apply schema %s: %w", names[i], err)
		}
	}
	return nil
}

const otelTracesDDL = `CREATE TABLE IF NOT EXISTS otel_traces (
	Timestamp DateTime64(9) CODEC(Delta, ZSTD(1)),
	TraceId String CODEC(ZSTD(1)),
	SpanId String CODEC(ZSTD(1)),
	ParentSpanId String CODEC(ZSTD(1)),
	TraceState String CODEC(ZSTD(1)),
	SpanName LowCardinality(String) CODEC(ZSTD(1)),
	SpanKind LowCardinality(String) CODEC(ZSTD(1)),
	ServiceName LowCardinality(String) CODEC(ZSTD(1)),
	ResourceAttributes Map(LowCardinality(String), String) CODEC(ZSTD(1)),
	ScopeName String CODEC(ZSTD(1)),
	ScopeVersion String CODEC(ZSTD(1)),
	SpanAttributes Map(LowCardinality(String), String) CODEC(ZSTD(1)),
	Duration Int64 CODEC(ZSTD(1)),
	StatusCode LowCardinality(String) CODEC(ZSTD(1)),
	StatusMessage String CODEC(ZSTD(1)),
	Events Nested (
		Timestamp DateTime64(9),
		Name LowCardinality(String),
		Attributes Map(LowCardinality(String), String)
	) CODEC(ZSTD(1)),
	Links Nested (
		TraceId String,
		SpanId String,
		TraceState String,
		Attributes Map(LowCardinality(String), String)
	) CODEC(ZSTD(1)),
	run_id String DEFAULT '' CODEC(ZSTD(1)),
	generation_id String DEFAULT '' CODEC(ZSTD(1))
) ENGINE = MergeTree()
ORDER BY (ServiceName, SpanName, Timestamp, TraceId)`

const otelLogsDDL = `CREATE TABLE IF NOT EXISTS otel_logs (
	Timestamp DateTime64(9) CODEC(Delta, ZSTD(1)),
	TimestampTime DateTime DEFAULT toDateTime(Timestamp) CODEC(Delta, ZSTD(1)),
	TraceId String CODEC(ZSTD(1)),
	SpanId String CODEC(ZSTD(1)),
	TraceFlags UInt32 CODEC(ZSTD(1)),
	SeverityText LowCardinality(String) CODEC(ZSTD(1)),
	SeverityNumber Int32 CODEC(ZSTD(1)),
	ServiceName LowCardinality(String) CODEC(ZSTD(1)),
	Body String CODEC(ZSTD(1)),
	ResourceSchemaUrl String CODEC(ZSTD(1)),
	ResourceAttributes Map(LowCardinality(String), String) CODEC(ZSTD(1)),
	ScopeSchemaUrl String CODEC(ZSTD(1)),
	ScopeName String CODEC(ZSTD(1)),
	ScopeVersion String CODEC(ZSTD(1)),
	ScopeAttributes Map(LowCardinality(String), String) CODEC(ZSTD(1)),
	LogAttributes Map(LowCardinality(String), String) CODEC(ZSTD(1)),
	run_id String DEFAULT '' CODEC(ZSTD(1)),
	generation_id String DEFAULT '' CODEC(ZSTD(1))
) ENGINE = MergeTree()
ORDER BY (ServiceName, SeverityText, TimestampTime, Timestamp)`

const receiptsDDL = `CREATE TABLE IF NOT EXISTS receipts (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id String,
	run_kind LowCardinality(String),
	eligible UInt8,
	ineligible_reason String,
	warm UInt8,
	profiler_on UInt8,
	sample_count UInt64,
	binary_sha256 String,
	config_sha256 String,
	workload_sha256 String,
	trace_sha256 String,
	env_sha256 String,
	artifact_sha256 String,
	wall_start_ns Int64,
	wall_end_ns Int64,
	mono_start_ns Int64,
	mono_end_ns Int64,
	stage_timings_mono_ns Map(String, Int64),
	stage_timings_wall_ns Map(String, Int64),
	metadata String
) ENGINE = MergeTree()
ORDER BY (run_id, generation_id, event_id)`

const attemptsDDL = `CREATE TABLE IF NOT EXISTS attempts (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id String,
	attempt_index UInt32,
	run_kind LowCardinality(String),
	eligible UInt8,
	ineligible_reason String,
	warm UInt8,
	profiler_on UInt8,
	sample_count UInt64,
	status LowCardinality(String),
	wall_start_ns Int64,
	wall_end_ns Int64,
	mono_start_ns Int64,
	mono_end_ns Int64,
	stage_timings_mono_ns Map(String, Int64),
	stage_timings_wall_ns Map(String, Int64),
	metrics Map(String, Float64),
	error_message String
) ENGINE = MergeTree()
ORDER BY (run_id, generation_id, attempt_index, event_id)`

const probeCellsDDL = `CREATE TABLE IF NOT EXISTS probe_cells (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id String,
	cell_id String,
	probe_name LowCardinality(String),
	dimensions Map(String, String),
	eligible UInt8,
	ineligible_reason String,
	warm UInt8,
	profiler_on UInt8,
	sample_count UInt64,
	value Float64,
	unit LowCardinality(String),
	wall_start_ns Int64,
	wall_end_ns Int64,
	mono_start_ns Int64,
	mono_end_ns Int64
) ENGINE = MergeTree()
ORDER BY (run_id, generation_id, probe_name, cell_id)`

const hypothesesDDL = `CREATE TABLE IF NOT EXISTS hypotheses (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id String,
	hypothesis_id String,
	title String,
	statement String,
	status LowCardinality(String),
	confidence Float64,
	evidence_event_ids Array(String),
	created_wall_ns Int64,
	updated_wall_ns Int64
) ENGINE = MergeTree()
ORDER BY (run_id, generation_id, hypothesis_id)`

const agentsRootDDL = "CREATE TABLE IF NOT EXISTS `AGENTS.ROOT` (\n" +
	"\trun_id String,\n" +
	"\tgeneration_id String,\n" +
	"\tserving_generation_id String,\n" +
	"\tevent_id String,\n" +
	"\trun_kind LowCardinality(String),\n" +
	"\teligible UInt8,\n" +
	"\tineligible_reason String,\n" +
	"\twarm UInt8,\n" +
	"\tprofiler_on UInt8,\n" +
	"\tsample_count UInt64,\n" +
	"\tbinary_sha256 String,\n" +
	"\tconfig_sha256 String,\n" +
	"\tworkload_sha256 String,\n" +
	"\ttrace_sha256 String,\n" +
	"\tenv_sha256 String,\n" +
	"\tartifact_sha256 String,\n" +
	"\twall_start_ns Int64,\n" +
	"\twall_end_ns Int64,\n" +
	"\tmono_start_ns Int64,\n" +
	"\tmono_end_ns Int64,\n" +
	"\tstage_timings_mono_ns Map(String, Int64),\n" +
	"\tstage_timings_wall_ns Map(String, Int64),\n" +
	"\troot_path String,\n" +
	"\tsummary String\n" +
	") ENGINE = MergeTree()\n" +
	"ORDER BY (run_id, generation_id, event_id)"
