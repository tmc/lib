package tracedb

import (
	"context"
	"fmt"
	"strings"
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
		"advise_findings",
		"advise_outcomes",
		"advise_feedback",
	}
}

// SchemaDDL returns the ClickStack OpenTelemetry, telemetry-review, and advise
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
		adviseFindingsDDL,
		adviseOutcomesDDL,
		adviseFeedbackDDL,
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

// Canonical advise_* ClickHouse DDL & catalog schema.
//
// Package tracedb (nvidia/x/obs/tracedb) is the single canonical owner of the
// ClickHouse DDL, TableCatalog, and typed row definitions for advise_findings,
// advise_outcomes, and advise_feedback, aligned with nvidia/x/obs/advisefeedback.
// advise_outcomes.gain stores positive fractional speedup ((baseline - candidate) /
// baseline, e.g. +0.062 = 6.2% speedup).
const adviseFindingsDDL = `CREATE TABLE IF NOT EXISTS advise_findings (
	finding_id String,
	rule_id LowCardinality(String),
	rule_version LowCardinality(String),
	model String,
	device LowCardinality(String),
	kernel String,
	kernel_class LowCardinality(String),
	source_loc String,
	capture_digest String,
	generation_id Int64,
	severity LowCardinality(String),
	summary String,
	metrics_json String,
	thresholds_json String,
	surfaced_at DateTime64(3)
) ENGINE = MergeTree()
ORDER BY (rule_id, rule_version, model, device, kernel_class, surfaced_at, finding_id)`

const adviseOutcomesDDL = `CREATE TABLE IF NOT EXISTS advise_outcomes (
	outcome_id String,
	finding_id String,
	rule_id LowCardinality(String),
	rule_version LowCardinality(String),
	model String,
	device LowCardinality(String),
	kernel_class LowCardinality(String),
	session_id String,
	attempt_id String,
	generation_id Int64,
	receipt_id String,
	verdict LowCardinality(String),
	gain Float64,
	parity_passed UInt8,
	scorer_uid String,
	recorded_at DateTime64(3)
) ENGINE = MergeTree()
ORDER BY (rule_id, rule_version, model, device, kernel_class, recorded_at, outcome_id)`

const adviseFeedbackDDL = `CREATE TABLE IF NOT EXISTS advise_feedback (
	feedback_id String,
	finding_id String,
	rule_id LowCardinality(String),
	model String DEFAULT '',
	kind LowCardinality(String),
	note String,
	evidence_kind LowCardinality(String),
	evidence_ref String,
	actor String,
	session_id String,
	receipt_id String,
	created_at DateTime64(3)
) ENGINE = MergeTree()
ORDER BY (rule_id, model, kind, created_at, feedback_id)`

// TableCatalog returns [TableInfo] metadata (including detailed column schemas)
// for all canonical tables in db (defaults to [DefaultDatabase] when empty).
func TableCatalog(db string) []TableInfo {
	if strings.TrimSpace(db) == "" {
		db = DefaultDatabase
	}
	return []TableInfo{
		{
			Database: db,
			Name:     "otel_traces",
			Engine:   "MergeTree",
			Comment:  "ClickStack OpenTelemetry trace spans correlated by run_id and generation_id.",
			Columns: []Column{
				{Name: "Timestamp", Type: "DateTime64(9)"},
				{Name: "TraceId", Type: "String"},
				{Name: "SpanId", Type: "String"},
				{Name: "ParentSpanId", Type: "String"},
				{Name: "TraceState", Type: "String"},
				{Name: "SpanName", Type: "LowCardinality(String)"},
				{Name: "SpanKind", Type: "LowCardinality(String)"},
				{Name: "ServiceName", Type: "LowCardinality(String)"},
				{Name: "ResourceAttributes", Type: "Map(LowCardinality(String), String)"},
				{Name: "ScopeName", Type: "String"},
				{Name: "ScopeVersion", Type: "String"},
				{Name: "SpanAttributes", Type: "Map(LowCardinality(String), String)"},
				{Name: "Duration", Type: "Int64"},
				{Name: "StatusCode", Type: "LowCardinality(String)"},
				{Name: "StatusMessage", Type: "String"},
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
			},
		},
		{
			Database: db,
			Name:     "otel_logs",
			Engine:   "MergeTree",
			Comment:  "ClickStack OpenTelemetry structured logs correlated by run_id and generation_id.",
			Columns: []Column{
				{Name: "Timestamp", Type: "DateTime64(9)"},
				{Name: "TimestampTime", Type: "DateTime"},
				{Name: "TraceId", Type: "String"},
				{Name: "SpanId", Type: "String"},
				{Name: "TraceFlags", Type: "UInt32"},
				{Name: "SeverityText", Type: "LowCardinality(String)"},
				{Name: "SeverityNumber", Type: "Int32"},
				{Name: "ServiceName", Type: "LowCardinality(String)"},
				{Name: "Body", Type: "String"},
				{Name: "ResourceSchemaUrl", Type: "String"},
				{Name: "ResourceAttributes", Type: "Map(LowCardinality(String), String)"},
				{Name: "ScopeSchemaUrl", Type: "String"},
				{Name: "ScopeName", Type: "String"},
				{Name: "ScopeVersion", Type: "String"},
				{Name: "ScopeAttributes", Type: "Map(LowCardinality(String), String)"},
				{Name: "LogAttributes", Type: "Map(LowCardinality(String), String)"},
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
			},
		},
		{
			Database: db,
			Name:     "receipts",
			Engine:   "MergeTree",
			Comment:  "Audited telemetry-review receipts linking runs, generations, digests, and stage timings.",
			Columns: []Column{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "String"},
				{Name: "run_kind", Type: "LowCardinality(String)"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "warm", Type: "UInt8"},
				{Name: "profiler_on", Type: "UInt8"},
				{Name: "sample_count", Type: "UInt64"},
				{Name: "binary_sha256", Type: "String"},
				{Name: "config_sha256", Type: "String"},
				{Name: "workload_sha256", Type: "String"},
				{Name: "trace_sha256", Type: "String"},
				{Name: "env_sha256", Type: "String"},
				{Name: "artifact_sha256", Type: "String"},
				{Name: "wall_start_ns", Type: "Int64"},
				{Name: "wall_end_ns", Type: "Int64"},
				{Name: "mono_start_ns", Type: "Int64"},
				{Name: "mono_end_ns", Type: "Int64"},
				{Name: "stage_timings_mono_ns", Type: "Map(String, Int64)"},
				{Name: "stage_timings_wall_ns", Type: "Map(String, Int64)"},
				{Name: "metadata", Type: "String"},
			},
		},
		{
			Database: db,
			Name:     "attempts",
			Engine:   "MergeTree",
			Comment:  "Telemetry-review run attempts recording status, stage timings, and metrics.",
			Columns: []Column{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "String"},
				{Name: "attempt_index", Type: "UInt32"},
				{Name: "run_kind", Type: "LowCardinality(String)"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "warm", Type: "UInt8"},
				{Name: "profiler_on", Type: "UInt8"},
				{Name: "sample_count", Type: "UInt64"},
				{Name: "status", Type: "LowCardinality(String)"},
				{Name: "wall_start_ns", Type: "Int64"},
				{Name: "wall_end_ns", Type: "Int64"},
				{Name: "mono_start_ns", Type: "Int64"},
				{Name: "mono_end_ns", Type: "Int64"},
				{Name: "stage_timings_mono_ns", Type: "Map(String, Int64)"},
				{Name: "stage_timings_wall_ns", Type: "Map(String, Int64)"},
				{Name: "metrics", Type: "Map(String, Float64)"},
				{Name: "error_message", Type: "String"},
			},
		},
		{
			Database: db,
			Name:     "probe_cells",
			Engine:   "MergeTree",
			Comment:  "Probe matrix cell measurements with dimensions, eligibility, and timings.",
			Columns: []Column{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "String"},
				{Name: "cell_id", Type: "String"},
				{Name: "probe_name", Type: "LowCardinality(String)"},
				{Name: "dimensions", Type: "Map(String, String)"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "warm", Type: "UInt8"},
				{Name: "profiler_on", Type: "UInt8"},
				{Name: "sample_count", Type: "UInt64"},
				{Name: "value", Type: "Float64"},
				{Name: "unit", Type: "LowCardinality(String)"},
				{Name: "wall_start_ns", Type: "Int64"},
				{Name: "wall_end_ns", Type: "Int64"},
				{Name: "mono_start_ns", Type: "Int64"},
				{Name: "mono_end_ns", Type: "Int64"},
			},
		},
		{
			Database: db,
			Name:     "hypotheses",
			Engine:   "MergeTree",
			Comment:  "Telemetry-review hypotheses with claims, confidence, and evidence event IDs.",
			Columns: []Column{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "String"},
				{Name: "hypothesis_id", Type: "String"},
				{Name: "title", Type: "String"},
				{Name: "statement", Type: "String"},
				{Name: "status", Type: "LowCardinality(String)"},
				{Name: "confidence", Type: "Float64"},
				{Name: "evidence_event_ids", Type: "Array(String)"},
				{Name: "created_wall_ns", Type: "Int64"},
				{Name: "updated_wall_ns", Type: "Int64"},
			},
		},
		{
			Database: db,
			Name:     AgentsRootTable,
			Engine:   "MergeTree",
			Comment:  "ClickHouse MCP discovery root table enumerating session tables, roots, and summaries.",
			Columns: []Column{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "String"},
				{Name: "run_kind", Type: "LowCardinality(String)"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "warm", Type: "UInt8"},
				{Name: "profiler_on", Type: "UInt8"},
				{Name: "sample_count", Type: "UInt64"},
				{Name: "binary_sha256", Type: "String"},
				{Name: "config_sha256", Type: "String"},
				{Name: "workload_sha256", Type: "String"},
				{Name: "trace_sha256", Type: "String"},
				{Name: "env_sha256", Type: "String"},
				{Name: "artifact_sha256", Type: "String"},
				{Name: "wall_start_ns", Type: "Int64"},
				{Name: "wall_end_ns", Type: "Int64"},
				{Name: "mono_start_ns", Type: "Int64"},
				{Name: "mono_end_ns", Type: "Int64"},
				{Name: "stage_timings_mono_ns", Type: "Map(String, Int64)"},
				{Name: "stage_timings_wall_ns", Type: "Map(String, Int64)"},
				{Name: "root_path", Type: "String"},
				{Name: "summary", Type: "String"},
			},
		},
		{
			Database: db,
			Name:     "advise_findings",
			Engine:   "MergeTree",
			Comment:  "Deterministic advise findings keyed by rule x model x kernel_class with metrics and thresholds.",
			Columns: []Column{
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "LowCardinality(String)"},
				{Name: "rule_version", Type: "LowCardinality(String)"},
				{Name: "model", Type: "String"},
				{Name: "device", Type: "LowCardinality(String)"},
				{Name: "kernel", Type: "String"},
				{Name: "kernel_class", Type: "LowCardinality(String)"},
				{Name: "source_loc", Type: "String"},
				{Name: "capture_digest", Type: "String"},
				{Name: "generation_id", Type: "Int64"},
				{Name: "severity", Type: "LowCardinality(String)"},
				{Name: "summary", Type: "String"},
				{Name: "metrics_json", Type: "String"},
				{Name: "thresholds_json", Type: "String"},
				{Name: "surfaced_at", Type: "DateTime64(3)"},
			},
		},
		{
			Database: db,
			Name:     "advise_outcomes",
			Engine:   "MergeTree",
			Comment:  "Scorer-verified attempt outcomes attributed to advise findings keyed by rule x model x kernel_class.",
			Columns: []Column{
				{Name: "outcome_id", Type: "String"},
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "LowCardinality(String)"},
				{Name: "rule_version", Type: "LowCardinality(String)"},
				{Name: "model", Type: "String"},
				{Name: "device", Type: "LowCardinality(String)"},
				{Name: "kernel_class", Type: "LowCardinality(String)"},
				{Name: "session_id", Type: "String"},
				{Name: "attempt_id", Type: "String"},
				{Name: "generation_id", Type: "Int64"},
				{Name: "receipt_id", Type: "String"},
				{Name: "verdict", Type: "LowCardinality(String)"},
				{Name: "gain", Type: "Float64"},
				{Name: "parity_passed", Type: "UInt8"},
				{Name: "scorer_uid", Type: "String"},
				{Name: "recorded_at", Type: "DateTime64(3)"},
			},
		},
		{
			Database: db,
			Name:     "advise_feedback",
			Engine:   "MergeTree",
			Comment:  "Explicit agent or human feedback on advise findings keyed by rule x model with verifiable evidence.",
			Columns: []Column{
				{Name: "feedback_id", Type: "String"},
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "LowCardinality(String)"},
				{Name: "model", Type: "String"},
				{Name: "kind", Type: "LowCardinality(String)"},
				{Name: "note", Type: "String"},
				{Name: "evidence_kind", Type: "LowCardinality(String)"},
				{Name: "evidence_ref", Type: "String"},
				{Name: "actor", Type: "String"},
				{Name: "session_id", Type: "String"},
				{Name: "receipt_id", Type: "String"},
				{Name: "created_at", Type: "DateTime64(3)"},
			},
		},
	}
}

// AgentsRootCatalogRows returns canonical discovery rows for [AGENTS.ROOT]
// describing every table in [TableCatalog], including the advise tables.
func AgentsRootCatalogRows(db string) []AgentsRootRow {
	catalog := TableCatalog(db)
	rows := make([]AgentsRootRow, 0, len(catalog))
	for _, tbl := range catalog {
		rows = append(rows, AgentsRootRow{
			RunID:    "schema",
			EventID:  tbl.Name,
			RunKind:  "catalog",
			Eligible: true,
			RootPath: tbl.Database + "." + tbl.Name,
			Summary:  tbl.Comment,
		})
	}
	return rows
}
