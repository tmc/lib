package main

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"time"

	otrstore "github.com/tmc/otr/store"
)

// DefaultDatabase is the default session database name.
const DefaultDatabase = "tracedb"

// TableNames lists the ten ClickStack OTel, telemetry-review, and closed-loop
// advise tables.
var TableNames = []string{
	"AGENTS.ROOT",
	"advise_feedback",
	"advise_findings",
	"advise_outcomes",
	"attempts",
	"hypotheses",
	"otel_logs",
	"otel_traces",
	"probe_cells",
	"receipts",
}

// ColumnInfo describes one column in a table schema.
type ColumnInfo struct {
	Name    string `json:"name"`
	Type    string `json:"type"`
	Comment string `json:"comment,omitempty"`
}

// TableSchema holds the schema metadata for one table.
type TableSchema struct {
	Name    string       `json:"name"`
	Engine  string       `json:"engine"`
	Comment string       `json:"comment"`
	Columns []ColumnInfo `json:"columns"`
}

// TraceSpan represents one row in otel_traces.
type TraceSpan struct {
	Timestamp          time.Time         `json:"Timestamp"`
	TimestampUnixNano  int64             `json:"TimestampUnixNano"`
	TraceID            string            `json:"TraceId"`
	SpanID             string            `json:"SpanId"`
	ParentSpanID       string            `json:"ParentSpanId"`
	TraceState         string            `json:"TraceState"`
	SpanName           string            `json:"SpanName"`
	SpanKind           string            `json:"SpanKind"`
	ServiceName        string            `json:"ServiceName"`
	ResourceAttributes map[string]string `json:"ResourceAttributes"`
	ScopeName          string            `json:"ScopeName"`
	ScopeVersion       string            `json:"ScopeVersion"`
	SpanAttributes     map[string]string `json:"SpanAttributes"`
	Duration           int64             `json:"Duration"`
	StatusCode         string            `json:"StatusCode"`
	StatusMessage      string            `json:"StatusMessage"`
	RunID              string            `json:"run_id"`
	GenerationID       string            `json:"generation_id"`
	EventID            uint64            `json:"event_id"`
}

// LogRow represents one row in otel_logs.
type LogRow struct {
	Timestamp         time.Time         `json:"Timestamp"`
	TimestampUnixNano int64             `json:"TimestampUnixNano"`
	TraceID           string            `json:"TraceId"`
	SpanID            string            `json:"SpanId"`
	SeverityText      string            `json:"SeverityText"`
	SeverityNumber    int32             `json:"SeverityNumber"`
	ServiceName       string            `json:"ServiceName"`
	Body              string            `json:"Body"`
	LogAttributes     map[string]string `json:"LogAttributes"`
	RunID             string            `json:"run_id"`
	EventID           uint64            `json:"event_id"`
}

// ReceiptRow represents one row in receipts using the telemetry-review schema.
type ReceiptRow struct {
	RunID               string `json:"run_id"`
	GenerationID        string `json:"generation_id"`
	ServingGenerationID string `json:"serving_generation_id"`
	EventID             uint64 `json:"event_id"`
	RunKind             string `json:"run_kind"`
	Eligible            uint8  `json:"eligible"`
	IneligibleReason    string `json:"ineligible_reason"`
	Warm                uint8  `json:"warm"`
	ProfilerOn          uint8  `json:"profiler_on"`
	SampleCount         uint64 `json:"sample_count"`
	BinarySHA256        string `json:"binary_sha256"`
	ConfigSHA256        string `json:"config_sha256"`
	WeightsSHA256       string `json:"weights_sha256"`
	TokenizerSHA256     string `json:"tokenizer_sha256"`
	KernelSHA256        string `json:"kernel_sha256"`
	TraceSHA256         string `json:"trace_sha256"`
	StageMonoStartNs    int64  `json:"stage_mono_start_ns"`
	StageMonoEndNs      int64  `json:"stage_mono_end_ns"`
	StageWallStartNs    int64  `json:"stage_wall_start_ns"`
	StageWallEndNs      int64  `json:"stage_wall_end_ns"`
}

// AttemptRow represents one row in attempts.
type AttemptRow struct {
	RunID               string  `json:"run_id"`
	GenerationID        string  `json:"generation_id"`
	ServingGenerationID string  `json:"serving_generation_id"`
	EventID             uint64  `json:"event_id"`
	AttemptIndex        uint32  `json:"attempt_index"`
	RunKind             string  `json:"run_kind"`
	Eligible            uint8   `json:"eligible"`
	IneligibleReason    string  `json:"ineligible_reason"`
	Status              string  `json:"status"`
	DurationMs          float64 `json:"duration_ms"`
	ThroughputTokPerSec float64 `json:"throughput_tok_s"`
}

// ProbeCellRow represents one row in probe_cells.
type ProbeCellRow struct {
	RunID           string  `json:"run_id"`
	GenerationID    string  `json:"generation_id"`
	EventID         uint64  `json:"event_id"`
	CellID          string  `json:"cell_id"`
	BatchSize       uint32  `json:"batch_size"`
	SeqLen          uint32  `json:"seq_len"`
	TPSize          uint32  `json:"tp_size"`
	TTFTMs          float64 `json:"ttft_ms"`
	TPOTMs          float64 `json:"tpot_ms"`
	NCCLFractionPct float64 `json:"nccl_fraction_pct"`
}

// HypothesisRow represents one row in hypotheses.
type HypothesisRow struct {
	HypothesisID string  `json:"hypothesis_id"`
	RunID        string  `json:"run_id"`
	GenerationID string  `json:"generation_id"`
	EventID      uint64  `json:"event_id"`
	Status       string  `json:"status"`
	Title        string  `json:"title"`
	Evidence     string  `json:"evidence"`
	Confidence   float64 `json:"confidence"`
}

// AgentRootRow represents one row in AGENTS.ROOT.
type AgentRootRow struct {
	RootID              string `json:"root_id"`
	RunID               string `json:"run_id"`
	GenerationID        string `json:"generation_id"`
	ServingGenerationID string `json:"serving_generation_id"`
	EventID             uint64 `json:"event_id"`
	Policy              string `json:"policy"`
	Summary             string `json:"summary"`
}

// AdviseFindingRow represents one row in advise_findings.
type AdviseFindingRow struct {
	FindingID     string `json:"finding_id"`
	RuleID        string `json:"rule_id"`
	RuleVersion   string `json:"rule_version"`
	Kernel        string `json:"kernel"`
	SourceLoc     string `json:"source_loc"`
	CaptureDigest string `json:"capture_digest"`
	Device        string `json:"device"`
	KernelClass   string `json:"kernel_class"`
	BoundClass    string `json:"bound_class"`
	EvidenceJSON  string `json:"evidence_json"`
	SurfacedAtNs  int64  `json:"surfaced_at_ns"`
}

// AdviseOutcomeRow represents one row in advise_outcomes.
type AdviseOutcomeRow struct {
	FindingID    string  `json:"finding_id"`
	RuleID       string  `json:"rule_id"`
	RuleVersion  string  `json:"rule_version"`
	Device       string  `json:"device"`
	KernelClass  string  `json:"kernel_class"`
	AttemptID    string  `json:"attempt_id"`
	ReceiptID    string  `json:"receipt_id"`
	GenerationID int64   `json:"generation_id"`
	Outcome      string  `json:"outcome"`
	VerifiedGain float64 `json:"verified_gain"`
	RecordedAtNs int64   `json:"recorded_at_ns"`
}

// AdviseFeedbackRow represents one row in advise_feedback.
type AdviseFeedbackRow struct {
	FeedbackID   string `json:"feedback_id"`
	FindingID    string `json:"finding_id"`
	RuleID       string `json:"rule_id"`
	Kind         string `json:"kind"`
	Note         string `json:"note"`
	Evidence     string `json:"evidence"`
	Actor        string `json:"actor"`
	RecordedAtNs int64  `json:"recorded_at_ns"`
}

// Dataset groups all tables loaded into both otr and the SQL engine.
type Dataset struct {
	Spans          []TraceSpan
	Logs           []LogRow
	Receipts       []ReceiptRow
	Attempts       []AttemptRow
	ProbeCells     []ProbeCellRow
	Hypotheses     []HypothesisRow
	AgentsRoot     []AgentRootRow
	AdviseFindings []AdviseFindingRow
	AdviseOutcomes []AdviseOutcomeRow
	AdviseFeedback []AdviseFeedbackRow
}

// TableSchemas returns the canonical schema definitions for all 10 tables.
func TableSchemas() []TableSchema {
	return []TableSchema{
		{
			Name:    "AGENTS.ROOT",
			Engine:  "MergeTree",
			Comment: "Root session provenance and agent policy records",
			Columns: []ColumnInfo{
				{Name: "root_id", Type: "String"},
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
				{Name: "policy", Type: "String"},
				{Name: "summary", Type: "String"},
			},
		},
		{
			Name:    "advise_feedback",
			Engine:  "MergeTree",
			Comment: "Closed-loop review feedback and evidence-backed corrections on advise findings",
			Columns: []ColumnInfo{
				{Name: "feedback_id", Type: "String"},
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "String"},
				{Name: "kind", Type: "String"},
				{Name: "note", Type: "String"},
				{Name: "evidence", Type: "String"},
				{Name: "actor", Type: "String"},
				{Name: "recorded_at_ns", Type: "Int64"},
			},
		},
		{
			Name:    "advise_findings",
			Engine:  "MergeTree",
			Comment: "Surfaced cudaprof/advise findings keyed by rule, kernel, source location, and capture digest",
			Columns: []ColumnInfo{
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "String"},
				{Name: "rule_version", Type: "String"},
				{Name: "kernel", Type: "String"},
				{Name: "source_loc", Type: "String"},
				{Name: "capture_digest", Type: "String"},
				{Name: "device", Type: "String"},
				{Name: "kernel_class", Type: "String"},
				{Name: "bound_class", Type: "String"},
				{Name: "evidence_json", Type: "String"},
				{Name: "surfaced_at_ns", Type: "Int64"},
			},
		},
		{
			Name:    "advise_outcomes",
			Engine:  "MergeTree",
			Comment: "Receipt-verified optimization outcomes (helped, no_effect, hurt, invalid) for advise findings",
			Columns: []ColumnInfo{
				{Name: "finding_id", Type: "String"},
				{Name: "rule_id", Type: "String"},
				{Name: "rule_version", Type: "String"},
				{Name: "device", Type: "String"},
				{Name: "kernel_class", Type: "String"},
				{Name: "attempt_id", Type: "String"},
				{Name: "receipt_id", Type: "String"},
				{Name: "generation_id", Type: "Int64"},
				{Name: "outcome", Type: "String"},
				{Name: "verified_gain", Type: "Float64"},
				{Name: "recorded_at_ns", Type: "Int64"},
			},
		},
		{
			Name:    "attempts",
			Engine:  "MergeTree",
			Comment: "Per-attempt execution metrics and eligibility status",
			Columns: []ColumnInfo{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
				{Name: "attempt_index", Type: "UInt32"},
				{Name: "run_kind", Type: "String"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "status", Type: "String"},
				{Name: "duration_ms", Type: "Float64"},
				{Name: "throughput_tok_s", Type: "Float64"},
			},
		},
		{
			Name:    "hypotheses",
			Engine:  "MergeTree",
			Comment: "Telemetry-backed performance hypotheses and verdicts",
			Columns: []ColumnInfo{
				{Name: "hypothesis_id", Type: "String"},
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
				{Name: "status", Type: "String"},
				{Name: "title", Type: "String"},
				{Name: "evidence", Type: "String"},
				{Name: "confidence", Type: "Float64"},
			},
		},
		{
			Name:    "otel_logs",
			Engine:  "MergeTree",
			Comment: "ClickStack OpenTelemetry structured log events",
			Columns: []ColumnInfo{
				{Name: "Timestamp", Type: "DateTime64(9, 'UTC')"},
				{Name: "TimestampUnixNano", Type: "Int64"},
				{Name: "TraceId", Type: "String"},
				{Name: "SpanId", Type: "String"},
				{Name: "SeverityText", Type: "String"},
				{Name: "SeverityNumber", Type: "Int32"},
				{Name: "ServiceName", Type: "String"},
				{Name: "Body", Type: "String"},
				{Name: "LogAttributes", Type: "Map(String, String)"},
				{Name: "run_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
			},
		},
		{
			Name:    "otel_traces",
			Engine:  "MergeTree",
			Comment: "ClickStack OpenTelemetry GPU inference trace spans",
			Columns: []ColumnInfo{
				{Name: "Timestamp", Type: "DateTime64(9, 'UTC')"},
				{Name: "TimestampUnixNano", Type: "Int64"},
				{Name: "TraceId", Type: "String"},
				{Name: "SpanId", Type: "String"},
				{Name: "ParentSpanId", Type: "String"},
				{Name: "TraceState", Type: "String"},
				{Name: "SpanName", Type: "String"},
				{Name: "SpanKind", Type: "String"},
				{Name: "ServiceName", Type: "String"},
				{Name: "ResourceAttributes", Type: "Map(String, String)"},
				{Name: "ScopeName", Type: "String"},
				{Name: "ScopeVersion", Type: "String"},
				{Name: "SpanAttributes", Type: "Map(String, String)"},
				{Name: "Duration", Type: "Int64"},
				{Name: "StatusCode", Type: "String"},
				{Name: "StatusMessage", Type: "String"},
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
			},
		},
		{
			Name:    "probe_cells",
			Engine:  "MergeTree",
			Comment: "Sweep matrix probe cells across batch/sequence/TP shapes",
			Columns: []ColumnInfo{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
				{Name: "cell_id", Type: "String"},
				{Name: "batch_size", Type: "UInt32"},
				{Name: "seq_len", Type: "UInt32"},
				{Name: "tp_size", Type: "UInt32"},
				{Name: "ttft_ms", Type: "Float64"},
				{Name: "tpot_ms", Type: "Float64"},
				{Name: "nccl_fraction_pct", Type: "Float64"},
			},
		},
		{
			Name:    "receipts",
			Engine:  "MergeTree",
			Comment: "Telemetry-review receipts with 6x SHA-256 provenance digests and monotonic+wall timings",
			Columns: []ColumnInfo{
				{Name: "run_id", Type: "String"},
				{Name: "generation_id", Type: "String"},
				{Name: "serving_generation_id", Type: "String"},
				{Name: "event_id", Type: "UInt64"},
				{Name: "run_kind", Type: "String"},
				{Name: "eligible", Type: "UInt8"},
				{Name: "ineligible_reason", Type: "String"},
				{Name: "warm", Type: "UInt8"},
				{Name: "profiler_on", Type: "UInt8"},
				{Name: "sample_count", Type: "UInt64"},
				{Name: "binary_sha256", Type: "String"},
				{Name: "config_sha256", Type: "String"},
				{Name: "weights_sha256", Type: "String"},
				{Name: "tokenizer_sha256", Type: "String"},
				{Name: "kernel_sha256", Type: "String"},
				{Name: "trace_sha256", Type: "String"},
				{Name: "stage_mono_start_ns", Type: "Int64"},
				{Name: "stage_mono_end_ns", Type: "Int64"},
				{Name: "stage_wall_start_ns", Type: "Int64"},
				{Name: "stage_wall_end_ns", Type: "Int64"},
			},
		},
	}
}

// SchemaDDL returns ClickHouse DDL statements to initialize database and all 10 tables.
func SchemaDDL(database string) []string {
	if database == "" {
		database = DefaultDatabase
	}
	db := quoteIdent(database)
	return []string{
		fmt.Sprintf("CREATE DATABASE IF NOT EXISTS %s", db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.otel_traces (
	Timestamp DateTime64(9, 'UTC'),
	TimestampUnixNano Int64,
	TraceId String,
	SpanId String,
	ParentSpanId String,
	TraceState String,
	SpanName String,
	SpanKind String,
	ServiceName String,
	ResourceAttributes Map(String, String),
	ScopeName String,
	ScopeVersion String,
	SpanAttributes Map(String, String),
	Duration Int64,
	StatusCode String,
	StatusMessage String,
	run_id String,
	generation_id String,
	event_id UInt64
) ENGINE = MergeTree ORDER BY (ServiceName, SpanName, Timestamp)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.otel_logs (
	Timestamp DateTime64(9, 'UTC'),
	TimestampUnixNano Int64,
	TraceId String,
	SpanId String,
	SeverityText String,
	SeverityNumber Int32,
	ServiceName String,
	Body String,
	LogAttributes Map(String, String),
	run_id String,
	event_id UInt64
) ENGINE = MergeTree ORDER BY (ServiceName, Timestamp)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.receipts (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id UInt64,
	run_kind String,
	eligible UInt8,
	ineligible_reason String,
	warm UInt8,
	profiler_on UInt8,
	sample_count UInt64,
	binary_sha256 String,
	config_sha256 String,
	weights_sha256 String,
	tokenizer_sha256 String,
	kernel_sha256 String,
	trace_sha256 String,
	stage_mono_start_ns Int64,
	stage_mono_end_ns Int64,
	stage_wall_start_ns Int64,
	stage_wall_end_ns Int64
) ENGINE = MergeTree ORDER BY (run_id, generation_id, event_id)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.attempts (
	run_id String,
	generation_id String,
	serving_generation_id String,
	event_id UInt64,
	attempt_index UInt32,
	run_kind String,
	eligible UInt8,
	ineligible_reason String,
	status String,
	duration_ms Float64,
	throughput_tok_s Float64
) ENGINE = MergeTree ORDER BY (run_id, attempt_index)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.probe_cells (
	run_id String,
	generation_id String,
	event_id UInt64,
	cell_id String,
	batch_size UInt32,
	seq_len UInt32,
	tp_size UInt32,
	ttft_ms Float64,
	tpot_ms Float64,
	nccl_fraction_pct Float64
) ENGINE = MergeTree ORDER BY (run_id, cell_id)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.hypotheses (
	hypothesis_id String,
	run_id String,
	generation_id String,
	event_id UInt64,
	status String,
	title String,
	evidence String,
	confidence Float64
) ENGINE = MergeTree ORDER BY (run_id, hypothesis_id)`, db),
		fmt.Sprintf("CREATE TABLE IF NOT EXISTS %s.`AGENTS.ROOT` (\n"+
			"\troot_id String,\n"+
			"\trun_id String,\n"+
			"\tgeneration_id String,\n"+
			"\tserving_generation_id String,\n"+
			"\tevent_id UInt64,\n"+
			"\tpolicy String,\n"+
			"\tsummary String\n"+
			") ENGINE = MergeTree ORDER BY (run_id, root_id)", db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.advise_findings (
	finding_id String,
	rule_id String,
	rule_version String,
	kernel String,
	source_loc String,
	capture_digest String,
	device String,
	kernel_class String,
	bound_class String,
	evidence_json String,
	surfaced_at_ns Int64
) ENGINE = MergeTree ORDER BY (rule_id, device, kernel_class, finding_id)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.advise_outcomes (
	finding_id String,
	rule_id String,
	rule_version String,
	device String,
	kernel_class String,
	attempt_id String,
	receipt_id String,
	generation_id Int64,
	outcome String,
	verified_gain Float64,
	recorded_at_ns Int64
) ENGINE = MergeTree ORDER BY (rule_id, device, kernel_class, recorded_at_ns, finding_id)`, db),
		fmt.Sprintf(`CREATE TABLE IF NOT EXISTS %s.advise_feedback (
	feedback_id String,
	finding_id String,
	rule_id String,
	kind String,
	note String,
	evidence String,
	actor String,
	recorded_at_ns Int64
) ENGINE = MergeTree ORDER BY (rule_id, kind, recorded_at_ns, feedback_id)`, db),
	}
}

func quoteIdent(ident string) string {
	return "`" + strings.ReplaceAll(ident, "`", "``") + "`"
}

// SampleDataset builds a realistic TP4 GPU inference trace with prefill/decode
// steps, CUDA graph launches, NCCL collectives, receipts, attempts, probe cells,
// hypotheses, logs, and AGENTS.ROOT provenance.
func SampleDataset() *Dataset {
	base := time.Date(2026, 11, 24, 0, 0, 0, 0, time.UTC)
	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	runID := "run-tp4-gb10-20261124"
	genID := "gen-0007"
	srvGenID := "srv-gen-0042"
	resAttrs := map[string]string{
		"service.name":    "sglang-tp4-worker",
		"gpu.arch":        "sm_121a",
		"gpu.tp_size":     "4",
		"cuda.version":    "12.8",
		"host.name":       "dgx-gb10-01",
		"deployment.mode": "offline-analysis",
	}

	mkSpan := func(spanID, parentID, name, kind string, offMs, durUs int64, eventID uint64, attrs map[string]string) TraceSpan {
		ts := base.Add(time.Duration(offMs) * time.Millisecond)
		durNs := durUs * 1000
		return TraceSpan{
			Timestamp:          ts,
			TimestampUnixNano:  ts.UnixNano(), // > 2^53 (1.79e18)
			TraceID:            traceID,
			SpanID:             spanID,
			ParentSpanID:       parentID,
			SpanName:           name,
			SpanKind:           kind,
			ServiceName:        "sglang-tp4-worker",
			ResourceAttributes: resAttrs,
			ScopeName:          "github.com/tmc/lib/nvidia/x/obs/cudaprof",
			ScopeVersion:       "0.1.0",
			SpanAttributes:     attrs,
			Duration:           durNs,
			StatusCode:         "STATUS_CODE_OK",
			RunID:              runID,
			GenerationID:       genID,
			EventID:            eventID,
		}
	}

	spans := []TraceSpan{
		mkSpan("1000000000000001", "", "inference.request", "SPAN_KIND_SERVER", 0, 46800, 9007199254741001, map[string]string{
			"llm.model": "Qwen3-32B-FP8", "llm.prompt_tokens": "2048", "llm.decode_tokens": "4", "gpu.tp_size": "4",
		}),
		mkSpan("1000000000000002", "1000000000000001", "prefill.step", "SPAN_KIND_INTERNAL", 1, 24200, 9007199254741002, map[string]string{
			"phase": "prefill", "batch_size": "8", "seq_len": "2048", "kv.prefix_hit_rate": "0.62",
		}),
		mkSpan("1000000000000003", "1000000000000002", "cuda.kernel.flash_attn_prefill_fp8", "SPAN_KIND_INTERNAL", 2, 11800, 9007199254741003, map[string]string{
			"cuda.stream": "7", "gpu.rank": "0", "cuda.grid": "256x32x1", "cuda.block": "128x1x1",
		}),
		mkSpan("1000000000000004", "1000000000000002", "cuda.kernel.gemm_fp8_mlp_gate_up", "SPAN_KIND_INTERNAL", 14, 6100, 9007199254741004, map[string]string{
			"cuda.stream": "7", "gpu.rank": "0", "tensor_core": "fp8_e4m3",
		}),
		mkSpan("1000000000000005", "1000000000000002", "nccl.all_reduce.tp4_prefill", "SPAN_KIND_CLIENT", 20, 4400, 9007199254741005, map[string]string{
			"nccl.op": "AllReduce", "nccl.bytes": "33554432", "nccl.comm_ranks": "4", "nccl.algo": "Ring",
		}),
		mkSpan("1000000000000006", "1000000000000001", "decode.step.0", "SPAN_KIND_INTERNAL", 26, 5200, 9007199254741006, map[string]string{
			"phase": "decode", "step": "0", "cuda.graph_captured": "true",
		}),
		mkSpan("1000000000000007", "1000000000000006", "cuda.graph.launch.decode_b8", "SPAN_KIND_INTERNAL", 26, 3600, 9007199254741007, map[string]string{
			"cuda.graph_id": "graph-decode-b8", "cuda.nodes": "148", "cuda.stream": "7",
		}),
		mkSpan("1000000000000008", "1000000000000006", "nccl.all_reduce.tp4_decode_0", "SPAN_KIND_CLIENT", 30, 1150, 9007199254741008, map[string]string{
			"nccl.op": "AllReduce", "nccl.bytes": "131072", "nccl.comm_ranks": "4", "nccl.algo": "Tree",
		}),
		mkSpan("1000000000000009", "1000000000000001", "decode.step.1", "SPAN_KIND_INTERNAL", 32, 4950, 9007199254741009, map[string]string{
			"phase": "decode", "step": "1", "cuda.graph_captured": "true",
		}),
		mkSpan("100000000000000a", "1000000000000009", "cuda.graph.launch.decode_b8", "SPAN_KIND_INTERNAL", 32, 3450, 9007199254741010, map[string]string{
			"cuda.graph_id": "graph-decode-b8", "cuda.nodes": "148", "cuda.stream": "7",
		}),
		mkSpan("100000000000000b", "1000000000000009", "nccl.all_gather.tp4_logits", "SPAN_KIND_CLIENT", 36, 980, 9007199254741011, map[string]string{
			"nccl.op": "AllGather", "nccl.bytes": "262144", "nccl.comm_ranks": "4", "nccl.algo": "NVLS",
		}),
		mkSpan("100000000000000c", "1000000000000001", "kv_cache.hicache_prefetch", "SPAN_KIND_INTERNAL", 38, 2800, 9007199254741012, map[string]string{
			"kv.class": "kv_io", "kv.direction": "H2D", "kv.bytes": "67108864", "kv.overlapped": "true",
		}),
	}

	logs := []LogRow{
		{
			Timestamp:         base.Add(2 * time.Millisecond),
			TimestampUnixNano: base.Add(2 * time.Millisecond).UnixNano(),
			TraceID:           traceID,
			SpanID:            "1000000000000002",
			SeverityText:      "INFO",
			SeverityNumber:    9,
			ServiceName:       "sglang-tp4-worker",
			Body:              "prefill batch=8 seq=2048 prefix_hit=0.62 launched on stream 7",
			LogAttributes:     map[string]string{"gpu.rank": "0", "phase": "prefill"},
			RunID:             runID,
			EventID:           9007199254742001,
		},
		{
			Timestamp:         base.Add(30 * time.Millisecond),
			TimestampUnixNano: base.Add(30 * time.Millisecond).UnixNano(),
			TraceID:           traceID,
			SpanID:            "1000000000000008",
			SeverityText:      "WARN",
			SeverityNumber:    13,
			ServiceName:       "sglang-tp4-worker",
			Body:              "nccl.all_reduce.tp4_decode_0 accounted for 22.1% of decode step 0",
			LogAttributes:     map[string]string{"nccl.op": "AllReduce", "phase": "decode"},
			RunID:             runID,
			EventID:           9007199254742002,
		},
	}

	receipts := []ReceiptRow{
		{
			RunID:               runID,
			GenerationID:        genID,
			ServingGenerationID: srvGenID,
			EventID:             9007199254743001,
			RunKind:             "ab_benchmark",
			Eligible:            1,
			IneligibleReason:    "",
			Warm:                1,
			ProfilerOn:          1,
			SampleCount:         128,
			BinarySHA256:        "a1b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0",
			ConfigSHA256:        "b2c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0a1",
			WeightsSHA256:       "c3d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0a1b2",
			TokenizerSHA256:     "d4e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0a1b2c3",
			KernelSHA256:        "e5f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0a1b2c3d4",
			TraceSHA256:         "f60718293a4b5c6d7e8f90123456789abcdef0123456789abcdef0a1b2c3d4e5",
			StageMonoStartNs:    18446744073709551,
			StageMonoEndNs:      18446744120509551,
			StageWallStartNs:    base.UnixNano(),
			StageWallEndNs:      base.Add(46800 * time.Microsecond).UnixNano(),
		},
	}

	attempts := []AttemptRow{
		{
			RunID:               runID,
			GenerationID:        genID,
			ServingGenerationID: srvGenID,
			EventID:             9007199254744001,
			AttemptIndex:        0,
			RunKind:             "warmup",
			Eligible:            0,
			IneligibleReason:    "cold_warmup",
			Status:              "ok",
			DurationMs:          61.4,
			ThroughputTokPerSec: 1210.5,
		},
		{
			RunID:               runID,
			GenerationID:        genID,
			ServingGenerationID: srvGenID,
			EventID:             9007199254744002,
			AttemptIndex:        1,
			RunKind:             "ab_benchmark",
			Eligible:            1,
			IneligibleReason:    "",
			Status:              "ok",
			DurationMs:          46.8,
			ThroughputTokPerSec: 1584.2,
		},
	}

	probeCells := []ProbeCellRow{
		{
			RunID:           runID,
			GenerationID:    genID,
			EventID:         9007199254745001,
			CellID:          "b8_s2048_tp4",
			BatchSize:       8,
			SeqLen:          2048,
			TPSize:          4,
			TTFTMs:          24.2,
			TPOTMs:          5.08,
			NCCLFractionPct: 21.4,
		},
		{
			RunID:           runID,
			GenerationID:    genID,
			EventID:         9007199254745002,
			CellID:          "b16_s2048_tp4",
			BatchSize:       16,
			SeqLen:          2048,
			TPSize:          4,
			TTFTMs:          41.7,
			TPOTMs:          6.12,
			NCCLFractionPct: 18.9,
		},
	}

	hypotheses := []HypothesisRow{
		{
			HypothesisID: "hyp-nccl-decode-allreduce",
			RunID:        runID,
			GenerationID: genID,
			EventID:      9007199254746001,
			Status:       "supported",
			Title:        "TP4 decode AllReduce latency dominates small-batch TPOT",
			Evidence:     "nccl.all_reduce.tp4_decode_0 takes 1.15ms of 5.20ms step (22.1%); custom AR fusion candidate",
			Confidence:   0.88,
		},
		{
			HypothesisID: "hyp-hicache-overlap",
			RunID:        runID,
			GenerationID: genID,
			EventID:      9007199254746002,
			Status:       "confirmed",
			Title:        "HiCache H2D prefetch fully overlaps decode step",
			Evidence:     "kv_cache.hicache_prefetch runs on side stream with kv.overlapped=true",
			Confidence:   0.94,
		},
	}

	agentsRoot := []AgentRootRow{
		{
			RootID:              "root-0001",
			RunID:               runID,
			GenerationID:        genID,
			ServingGenerationID: srvGenID,
			EventID:             9007199254747001,
			Policy:              "readonly_session_db_only",
			Summary:             "Offline TP4 inference trace session for OTR waterfall + chDB SQL analysis",
		},
	}

	adviseFindings := []AdviseFindingRow{
		{
			FindingID:     "fnd-7a91c3e0b2d4",
			RuleID:        "memory.uncoalesced_load",
			RuleVersion:   "v1",
			Kernel:        "gatherTopK",
			SourceLoc:     "gather_topk.cu:42",
			CaptureDigest: "sha256:3a7bd3e2360a3d29eea436fcfb7e44c7",
			Device:        "sm_121",
			KernelClass:   "topk",
			BoundClass:    "memory",
			EvidenceJSON:  `{"sectors_per_request":12.4,"threshold":4.0,"dram_bw_pct":78.6,"capture_digest":"sha256:3a7bd3e2360a3d29eea436fcfb7e44c7"}`,
			SurfacedAtNs:  base.Add(50 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:     "fnd-4c28e1f9a017",
			RuleID:        "launch.small_batch_allreduce_stall",
			RuleVersion:   "v1",
			Kernel:        "nccl.all_reduce.tp4_decode_0",
			SourceLoc:     "decode_tp4.cu:188",
			CaptureDigest: "sha256:8e4f91a0c7d231b5e6f0123456789abc",
			Device:        "sm_121",
			KernelClass:   "decode_attention",
			BoundClass:    "latency",
			EvidenceJSON:  `{"nccl_share_pct":22.1,"threshold_pct":15.0,"step_us":5200,"capture_digest":"sha256:8e4f91a0c7d231b5e6f0123456789abc"}`,
			SurfacedAtNs:  base.Add(55 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:     "fnd-9d04b6a2c531",
			RuleID:        "occupancy.register_spill_prefill",
			RuleVersion:   "v1",
			Kernel:        "cuda.kernel.flash_attn_prefill_fp8",
			SourceLoc:     "flash_attn_prefill.cu:314",
			CaptureDigest: "sha256:c1d2e3f4a5b60718293a4b5c6d7e8f90",
			Device:        "sm_121",
			KernelClass:   "decode_attention",
			BoundClass:    "occupancy",
			EvidenceJSON:  `{"registers_per_thread":168,"local_spill_bytes":256,"achieved_occupancy":0.31,"capture_digest":"sha256:c1d2e3f4a5b60718293a4b5c6d7e8f90"}`,
			SurfacedAtNs:  base.Add(60 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:     "fnd-2f51d8e3b904",
			RuleID:        "memory.l2_thrash_tile_order",
			RuleVersion:   "v1",
			Kernel:        "cuda.kernel.gemm_fp8_mlp_gate_up",
			SourceLoc:     "gemm_fp8_mlp.cu:97",
			CaptureDigest: "sha256:5b6c7d8e9f0a1b2c3d4e5f60718293a4",
			Device:        "sm_121",
			KernelClass:   "gemm",
			BoundClass:    "memory",
			EvidenceJSON:  `{"l2_hit_rate":0.44,"threshold":0.65,"tile_m":128,"tile_n":256,"capture_digest":"sha256:5b6c7d8e9f0a1b2c3d4e5f60718293a4"}`,
			SurfacedAtNs:  base.Add(65 * time.Millisecond).UnixNano(),
		},
	}

	adviseOutcomes := []AdviseOutcomeRow{
		{
			FindingID:    "fnd-7a91c3e0b2d4",
			RuleID:       "memory.uncoalesced_load",
			RuleVersion:  "v1",
			Device:       "sm_121",
			KernelClass:  "topk",
			AttemptID:    "001",
			ReceiptID:    "rcpt-tp4-001",
			GenerationID: 7,
			Outcome:      "helped",
			VerifiedGain: 0.142,
			RecordedAtNs: base.Add(72 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:    "fnd-7a91c3e0b2d4",
			RuleID:       "memory.uncoalesced_load",
			RuleVersion:  "v1",
			Device:       "sm_121",
			KernelClass:  "topk",
			AttemptID:    "002",
			ReceiptID:    "rcpt-tp4-002",
			GenerationID: 8,
			Outcome:      "helped",
			VerifiedGain: 0.118,
			RecordedAtNs: base.Add(78 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:    "fnd-4c28e1f9a017",
			RuleID:       "launch.small_batch_allreduce_stall",
			RuleVersion:  "v1",
			Device:       "sm_121",
			KernelClass:  "decode_attention",
			AttemptID:    "003",
			ReceiptID:    "rcpt-tp4-003",
			GenerationID: 9,
			Outcome:      "helped",
			VerifiedGain: 0.089,
			RecordedAtNs: base.Add(84 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:    "fnd-9d04b6a2c531",
			RuleID:       "occupancy.register_spill_prefill",
			RuleVersion:  "v1",
			Device:       "sm_121",
			KernelClass:  "decode_attention",
			AttemptID:    "004",
			ReceiptID:    "rcpt-tp4-004",
			GenerationID: 10,
			Outcome:      "no_effect",
			VerifiedGain: 0.004,
			RecordedAtNs: base.Add(89 * time.Millisecond).UnixNano(),
		},
		{
			FindingID:    "fnd-2f51d8e3b904",
			RuleID:       "memory.l2_thrash_tile_order",
			RuleVersion:  "v1",
			Device:       "sm_121",
			KernelClass:  "gemm",
			AttemptID:    "005",
			ReceiptID:    "rcpt-tp4-005",
			GenerationID: 11,
			Outcome:      "hurt",
			VerifiedGain: -0.037,
			RecordedAtNs: base.Add(93 * time.Millisecond).UnixNano(),
		},
	}

	adviseFeedback := []AdviseFeedbackRow{
		{
			FeedbackID:   "fb-0001",
			FindingID:    "fnd-2f51d8e3b904",
			RuleID:       "memory.l2_thrash_tile_order",
			Kind:         "correction",
			Note:         "Swizzling tile order regressed FP8 MLP GEMM by 3.7% on sm_121; guard rule on M >= 4096",
			Evidence:     "query_sha256:9f86d081884c7d659a2feaa0c55ad015;attempt:005;receipt:rcpt-tp4-005",
			Actor:        "perf-review-bot",
			RecordedAtNs: base.Add(96 * time.Millisecond).UnixNano(),
		},
		{
			FeedbackID:   "fb-0002",
			FindingID:    "fnd-7a91c3e0b2d4",
			RuleID:       "memory.uncoalesced_load",
			Kind:         "suggestion",
			Note:         "Emit vectorized float4 load hint when gatherTopK stride is 16-byte aligned",
			Evidence:     "capture_digest:sha256:3a7bd3e2360a3d29eea436fcfb7e44c7",
			Actor:        "kernel-eng",
			RecordedAtNs: base.Add(99 * time.Millisecond).UnixNano(),
		},
	}

	return &Dataset{
		Spans:          spans,
		Logs:           logs,
		Receipts:       receipts,
		Attempts:       attempts,
		ProbeCells:     probeCells,
		Hypotheses:     hypotheses,
		AgentsRoot:     agentsRoot,
		AdviseFindings: adviseFindings,
		AdviseOutcomes: adviseOutcomes,
		AdviseFeedback: adviseFeedback,
	}
}

// ToOTRSpans converts TraceSpans to github.com/tmc/otr/store.Span values so
// the exact same spans appear in OTR's interactive waterfall UI.
func ToOTRSpans(spans []TraceSpan) []otrstore.Span {
	out := make([]otrstore.Span, 0, len(spans))
	for _, sp := range spans {
		attrs := make(map[string]any, len(sp.SpanAttributes)+3)
		for k, v := range sp.SpanAttributes {
			attrs[k] = v
		}
		if sp.RunID != "" {
			attrs["run_id"] = sp.RunID
		}
		if sp.GenerationID != "" {
			attrs["generation_id"] = sp.GenerationID
		}
		if sp.EventID != 0 {
			attrs["event_id"] = strconv.FormatUint(sp.EventID, 10)
		}
		attrJSON, _ := json.Marshal(attrs)
		resJSON, _ := json.Marshal(sp.ResourceAttributes)

		end := sp.Timestamp.Add(time.Duration(sp.Duration))
		out = append(out, otrstore.Span{
			TraceID:       sp.TraceID,
			SpanID:        sp.SpanID,
			ParentSpanID:  sp.ParentSpanID,
			Name:          sp.SpanName,
			Kind:          spanKindToInt(sp.SpanKind),
			StatusCode:    statusCodeToInt(sp.StatusCode),
			StatusMessage: sp.StatusMessage,
			StartTime:     sp.Timestamp.UTC(),
			EndTime:       end.UTC(),
			DurationNs:    sp.Duration,
			ServiceName:   sp.ServiceName,
			Attributes:    string(attrJSON),
			Resource:      string(resJSON),
			ScopeName:     sp.ScopeName,
			ScopeVersion:  sp.ScopeVersion,
		})
	}
	return out
}

func spanKindToInt(kind string) int {
	switch strings.ToUpper(kind) {
	case "SPAN_KIND_INTERNAL", "INTERNAL":
		return 1
	case "SPAN_KIND_SERVER", "SERVER":
		return 2
	case "SPAN_KIND_CLIENT", "CLIENT":
		return 3
	case "SPAN_KIND_PRODUCER", "PRODUCER":
		return 4
	case "SPAN_KIND_CONSUMER", "CONSUMER":
		return 5
	default:
		return 1
	}
}

func statusCodeToInt(code string) int {
	switch strings.ToUpper(code) {
	case "STATUS_CODE_OK", "OK":
		return 1
	case "STATUS_CODE_ERROR", "ERROR":
		return 2
	default:
		return 0
	}
}

// LoadTraceFile reads spans from an OTLP/JSON file (containing "resourceSpans")
// or an NDJSON / JSONEachRow file into a Dataset.
func LoadTraceFile(path string) (*Dataset, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read trace file: %w", err)
	}
	spans, err := ParseTraceBytes(raw)
	if err != nil {
		return nil, fmt.Errorf("parse trace file %s: %w", path, err)
	}
	ds := SampleDataset()
	ds.Spans = spans
	return ds, nil
}

// ParseTraceBytes parses either an OTLP/JSON document or NDJSON span lines.
func ParseTraceBytes(raw []byte) ([]TraceSpan, error) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return nil, fmt.Errorf("empty trace input")
	}

	// Detect OTLP/JSON envelope.
	if trimmed[0] == '{' && bytes.Contains(trimmed, []byte(`"resourceSpans"`)) {
		return parseOTLPJSON(trimmed)
	}

	// Otherwise parse NDJSON (OTR span NDJSON or ClickHouse otel_traces JSONEachRow).
	var spans []TraceSpan
	sc := bufio.NewScanner(bytes.NewReader(trimmed))
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := bytes.TrimSpace(sc.Bytes())
		if len(line) == 0 {
			continue
		}
		var obj map[string]any
		if err := json.Unmarshal(line, &obj); err != nil {
			return nil, fmt.Errorf("line %d: %w", lineNo, err)
		}
		spans = append(spans, spanFromMap(obj, uint64(lineNo)))
	}
	if err := sc.Err(); err != nil && err != io.EOF {
		return nil, fmt.Errorf("scan ndjson: %w", err)
	}
	if len(spans) == 0 {
		return nil, fmt.Errorf("no spans found")
	}
	return spans, nil
}

type otlpDoc struct {
	ResourceSpans []struct {
		Resource struct {
			Attributes []otlpKV `json:"attributes"`
		} `json:"resource"`
		ScopeSpans []struct {
			Scope struct {
				Name    string `json:"name"`
				Version string `json:"version"`
			} `json:"scope"`
			Spans []struct {
				TraceID           string   `json:"traceId"`
				SpanID            string   `json:"spanId"`
				ParentSpanID      string   `json:"parentSpanId"`
				Name              string   `json:"name"`
				Kind              any      `json:"kind"`
				StartTimeUnixNano any      `json:"startTimeUnixNano"`
				EndTimeUnixNano   any      `json:"endTimeUnixNano"`
				Attributes        []otlpKV `json:"attributes"`
				Status            struct {
					Code    any    `json:"code"`
					Message string `json:"message"`
				} `json:"status"`
			} `json:"spans"`
		} `json:"scopeSpans"`
	} `json:"resourceSpans"`
}

type otlpKV struct {
	Key   string `json:"key"`
	Value struct {
		StringValue *string  `json:"stringValue"`
		IntValue    any      `json:"intValue"`
		DoubleValue *float64 `json:"doubleValue"`
		BoolValue   *bool    `json:"boolValue"`
	} `json:"value"`
}

func otlpAttrs(kvs []otlpKV) map[string]string {
	m := make(map[string]string, len(kvs))
	for _, kv := range kvs {
		switch {
		case kv.Value.StringValue != nil:
			m[kv.Key] = *kv.Value.StringValue
		case kv.Value.IntValue != nil:
			m[kv.Key] = fmt.Sprint(kv.Value.IntValue)
		case kv.Value.DoubleValue != nil:
			m[kv.Key] = strconv.FormatFloat(*kv.Value.DoubleValue, 'f', -1, 64)
		case kv.Value.BoolValue != nil:
			m[kv.Key] = strconv.FormatBool(*kv.Value.BoolValue)
		}
	}
	return m
}

func parseOTLPJSON(raw []byte) ([]TraceSpan, error) {
	var doc otlpDoc
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("decode otlp json: %w", err)
	}
	var out []TraceSpan
	var seq uint64
	for _, rs := range doc.ResourceSpans {
		resAttrs := otlpAttrs(rs.Resource.Attributes)
		svc := resAttrs["service.name"]
		if svc == "" {
			svc = "unknown"
		}
		for _, ss := range rs.ScopeSpans {
			for _, sp := range ss.Spans {
				seq++
				startNs := parseNano(sp.StartTimeUnixNano)
				endNs := parseNano(sp.EndTimeUnixNano)
				dur := endNs - startNs
				if dur < 0 {
					dur = 0
				}
				ts := time.Unix(0, startNs).UTC()
				attrs := otlpAttrs(sp.Attributes)
				out = append(out, TraceSpan{
					Timestamp:          ts,
					TimestampUnixNano:  startNs,
					TraceID:            normalizeHexID(sp.TraceID),
					SpanID:             normalizeHexID(sp.SpanID),
					ParentSpanID:       normalizeHexID(sp.ParentSpanID),
					SpanName:           sp.Name,
					SpanKind:           normalizeKind(sp.Kind),
					ServiceName:        svc,
					ResourceAttributes: resAttrs,
					ScopeName:          ss.Scope.Name,
					ScopeVersion:       ss.Scope.Version,
					SpanAttributes:     attrs,
					Duration:           dur,
					StatusCode:         fmt.Sprint(sp.Status.Code),
					StatusMessage:      sp.Status.Message,
					RunID:              attrs["run_id"],
					GenerationID:       attrs["generation_id"],
					EventID:            9007199254741000 + seq,
				})
			}
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("otlp document contained no spans")
	}
	return out, nil
}

func spanFromMap(obj map[string]any, seq uint64) TraceSpan {
	getStr := func(keys ...string) string {
		for _, k := range keys {
			if v, ok := obj[k]; ok && v != nil {
				if s, ok := v.(string); ok {
					return s
				}
				return fmt.Sprint(v)
			}
		}
		return ""
	}
	ts := time.Now().UTC()
	if s := getStr("Timestamp", "start_time"); s != "" {
		if parsed, err := time.Parse(time.RFC3339Nano, s); err == nil {
			ts = parsed.UTC()
		}
	}
	var dur int64
	if v, ok := obj["Duration"]; ok {
		dur = parseNano(v)
	} else if v, ok := obj["duration_ns"]; ok {
		dur = parseNano(v)
	} else if endStr := getStr("end_time"); endStr != "" {
		if endT, err := time.Parse(time.RFC3339Nano, endStr); err == nil {
			dur = endT.Sub(ts).Nanoseconds()
		}
	}
	attrs := map[string]string{}
	if m, ok := obj["SpanAttributes"].(map[string]any); ok {
		for k, v := range m {
			attrs[k] = fmt.Sprint(v)
		}
	} else if m, ok := obj["attributes"].(map[string]any); ok {
		for k, v := range m {
			attrs[k] = fmt.Sprint(v)
		}
	}
	return TraceSpan{
		Timestamp:          ts,
		TimestampUnixNano:  ts.UnixNano(),
		TraceID:            getStr("TraceId", "trace_id"),
		SpanID:             getStr("SpanId", "span_id"),
		ParentSpanID:       getStr("ParentSpanId", "parent_span_id"),
		SpanName:           getStr("SpanName", "name"),
		SpanKind:           normalizeKind(obj["SpanKind"]),
		ServiceName:        getStr("ServiceName", "service_name"),
		ResourceAttributes: map[string]string{},
		ScopeName:          getStr("ScopeName", "scope_name"),
		ScopeVersion:       getStr("ScopeVersion", "scope_version"),
		SpanAttributes:     attrs,
		Duration:           dur,
		StatusCode:         getStr("StatusCode", "status_code"),
		StatusMessage:      getStr("StatusMessage", "status_message"),
		RunID:              getStr("run_id"),
		GenerationID:       getStr("generation_id"),
		EventID:            9007199254741000 + seq,
	}
}

func parseNano(v any) int64 {
	switch x := v.(type) {
	case string:
		n, _ := strconv.ParseInt(strings.TrimSpace(x), 10, 64)
		return n
	case float64:
		return int64(x)
	case int64:
		return x
	case json.Number:
		n, _ := x.Int64()
		return n
	default:
		return 0
	}
}

func normalizeHexID(s string) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return ""
	}
	if _, err := hex.DecodeString(s); err == nil {
		return strings.ToLower(s)
	}
	return s
}

func normalizeKind(v any) string {
	switch x := v.(type) {
	case string:
		if x != "" {
			return x
		}
	case float64:
		switch int(x) {
		case 2:
			return "SPAN_KIND_SERVER"
		case 3:
			return "SPAN_KIND_CLIENT"
		case 4:
			return "SPAN_KIND_PRODUCER"
		case 5:
			return "SPAN_KIND_CONSUMER"
		}
	}
	return "SPAN_KIND_INTERNAL"
}
