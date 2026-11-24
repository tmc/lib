package tracedb

import (
	"context"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"time"
)

// TraceSpan represents a single OpenTelemetry span row in otel_traces.
type TraceSpan struct {
	Timestamp          time.Time
	TraceID            string
	SpanID             string
	ParentSpanID       string
	TraceState         string
	SpanName           string
	SpanKind           string
	ServiceName        string
	ResourceAttributes map[string]string
	ScopeName          string
	ScopeVersion       string
	SpanAttributes     map[string]string
	DurationNs         int64
	StatusCode         string
	StatusMessage      string
	RunID              string
	GenerationID       string
}

// ReceiptRow represents a telemetry-review receipt row in receipts.
type ReceiptRow struct {
	RunID               string
	GenerationID        string
	ServingGenerationID string
	EventID             string
	RunKind             string
	Eligible            bool
	IneligibleReason    string
	Warm                bool
	ProfilerOn          bool
	SampleCount         uint64
	BinarySHA256        string
	ConfigSHA256        string
	WorkloadSHA256      string
	TraceSHA256         string
	EnvSHA256           string
	ArtifactSHA256      string
	WallStartNs         int64
	WallEndNs           int64
	MonoStartNs         int64
	MonoEndNs           int64
	StageTimingsMonoNs  map[string]int64
	StageTimingsWallNs  map[string]int64
	Metadata            string
}

// AttemptRow represents a single run attempt row in attempts.
type AttemptRow struct {
	RunID               string
	GenerationID        string
	ServingGenerationID string
	EventID             string
	AttemptIndex        uint32
	RunKind             string
	Eligible            bool
	IneligibleReason    string
	Warm                bool
	ProfilerOn          bool
	SampleCount         uint64
	Status              string
	WallStartNs         int64
	WallEndNs           int64
	MonoStartNs         int64
	MonoEndNs           int64
	StageTimingsMonoNs  map[string]int64
	StageTimingsWallNs  map[string]int64
	Metrics             map[string]float64
	ErrorMessage        string
}

// ProbeCellRow represents a single probe matrix cell in probe_cells.
type ProbeCellRow struct {
	RunID               string
	GenerationID        string
	ServingGenerationID string
	EventID             string
	CellID              string
	ProbeName           string
	Dimensions          map[string]string
	Eligible            bool
	IneligibleReason    string
	Warm                bool
	ProfilerOn          bool
	SampleCount         uint64
	Value               float64
	Unit                string
	WallStartNs         int64
	WallEndNs           int64
	MonoStartNs         int64
	MonoEndNs           int64
}

// HypothesisRow represents a telemetry-review hypothesis in hypotheses.
type HypothesisRow struct {
	RunID               string
	GenerationID        string
	ServingGenerationID string
	EventID             string
	HypothesisID        string
	Title               string
	Statement           string
	Status              string
	Confidence          float64
	EvidenceEventIDs    []string
	CreatedWallNs       int64
	UpdatedWallNs       int64
}

// AgentsRootRow represents a discovery entry in `AGENTS.ROOT`.
type AgentsRootRow struct {
	RunID               string
	GenerationID        string
	ServingGenerationID string
	EventID             string
	RunKind             string
	Eligible            bool
	IneligibleReason    string
	Warm                bool
	ProfilerOn          bool
	SampleCount         uint64
	BinarySHA256        string
	ConfigSHA256        string
	WorkloadSHA256      string
	TraceSHA256         string
	EnvSHA256           string
	ArtifactSHA256      string
	WallStartNs         int64
	WallEndNs           int64
	MonoStartNs         int64
	MonoEndNs           int64
	StageTimingsMonoNs  map[string]int64
	StageTimingsWallNs  map[string]int64
	RootPath            string
	Summary             string
}

// AdviseFindingRow represents a single canonical row in advise_findings.
//
// Package tracedb (nvidia/x/obs/tracedb) owns the single canonical advise_*
// DDL and row schema aligned with nvidia/x/obs/advisefeedback.
type AdviseFindingRow struct {
	FindingID      string    `json:"finding_id"`
	RuleID         string    `json:"rule_id"`
	RuleVersion    string    `json:"rule_version"`
	Model          string    `json:"model,omitempty"`
	Device         string    `json:"device"`
	Kernel         string    `json:"kernel"`
	KernelClass    string    `json:"kernel_class"`
	SourceLoc      string    `json:"source_loc"`
	CaptureDigest  string    `json:"capture_digest"`
	GenerationID   int64     `json:"generation_id,omitempty"`
	Severity       string    `json:"severity,omitempty"`
	Summary        string    `json:"summary,omitempty"`
	MetricsJSON    string    `json:"metrics_json,omitempty"`
	ThresholdsJSON string    `json:"thresholds_json,omitempty"`
	SurfacedAt     time.Time `json:"surfaced_at"`
}

// AdviseOutcomeRow represents a single canonical row in advise_outcomes.
//
// Gain is the positive fractional speedup ((baseline - candidate) / baseline,
// e.g. +0.062 = 6.2% speedup; negative values indicate regression), matching
// nvidia/x/obs/advisefeedback's canonical gain sign and unit.
type AdviseOutcomeRow struct {
	OutcomeID    string    `json:"outcome_id,omitempty"`
	FindingID    string    `json:"finding_id"`
	RuleID       string    `json:"rule_id"`
	RuleVersion  string    `json:"rule_version"`
	Model        string    `json:"model,omitempty"`
	Device       string    `json:"device"`
	KernelClass  string    `json:"kernel_class"`
	SessionID    string    `json:"session_id,omitempty"`
	AttemptID    string    `json:"attempt_id"`
	GenerationID int64     `json:"generation_id,omitempty"`
	ReceiptID    string    `json:"receipt_id"`
	Verdict      string    `json:"verdict"`
	Gain         float64   `json:"gain"`
	ParityPassed bool      `json:"parity_passed"`
	ScorerUID    string    `json:"scorer_uid,omitempty"`
	RecordedAt   time.Time `json:"recorded_at"`
}

// AdviseFeedbackRow represents a single canonical row in advise_feedback.
//
// Package tracedb (nvidia/x/obs/tracedb) owns the single canonical advise_*
// DDL and row schema aligned with nvidia/x/obs/advisefeedback.
type AdviseFeedbackRow struct {
	FeedbackID   string    `json:"feedback_id"`
	FindingID    string    `json:"finding_id"`
	RuleID       string    `json:"rule_id"`
	Model        string    `json:"model,omitempty"`
	Kind         string    `json:"kind"`
	Note         string    `json:"note"`
	EvidenceKind string    `json:"evidence_kind,omitempty"`
	EvidenceRef  string    `json:"evidence_ref,omitempty"`
	Actor        string    `json:"actor"`
	SessionID    string    `json:"session_id,omitempty"`
	ReceiptID    string    `json:"receipt_id,omitempty"`
	CreatedAt    time.Time `json:"created_at"`
}

var traceSpanColumns = []string{
	"Timestamp",
	"TraceId",
	"SpanId",
	"ParentSpanId",
	"TraceState",
	"SpanName",
	"SpanKind",
	"ServiceName",
	"ResourceAttributes",
	"ScopeName",
	"ScopeVersion",
	"SpanAttributes",
	"Duration",
	"StatusCode",
	"StatusMessage",
	"run_id",
	"generation_id",
}

var receiptColumns = []string{
	"run_id",
	"generation_id",
	"serving_generation_id",
	"event_id",
	"run_kind",
	"eligible",
	"ineligible_reason",
	"warm",
	"profiler_on",
	"sample_count",
	"binary_sha256",
	"config_sha256",
	"workload_sha256",
	"trace_sha256",
	"env_sha256",
	"artifact_sha256",
	"wall_start_ns",
	"wall_end_ns",
	"mono_start_ns",
	"mono_end_ns",
	"stage_timings_mono_ns",
	"stage_timings_wall_ns",
	"metadata",
}

var attemptColumns = []string{
	"run_id",
	"generation_id",
	"serving_generation_id",
	"event_id",
	"attempt_index",
	"run_kind",
	"eligible",
	"ineligible_reason",
	"warm",
	"profiler_on",
	"sample_count",
	"status",
	"wall_start_ns",
	"wall_end_ns",
	"mono_start_ns",
	"mono_end_ns",
	"stage_timings_mono_ns",
	"stage_timings_wall_ns",
	"metrics",
	"error_message",
}

var probeCellColumns = []string{
	"run_id",
	"generation_id",
	"serving_generation_id",
	"event_id",
	"cell_id",
	"probe_name",
	"dimensions",
	"eligible",
	"ineligible_reason",
	"warm",
	"profiler_on",
	"sample_count",
	"value",
	"unit",
	"wall_start_ns",
	"wall_end_ns",
	"mono_start_ns",
	"mono_end_ns",
}

var hypothesisColumns = []string{
	"run_id",
	"generation_id",
	"serving_generation_id",
	"event_id",
	"hypothesis_id",
	"title",
	"statement",
	"status",
	"confidence",
	"evidence_event_ids",
	"created_wall_ns",
	"updated_wall_ns",
}

var agentsRootColumns = []string{
	"run_id",
	"generation_id",
	"serving_generation_id",
	"event_id",
	"run_kind",
	"eligible",
	"ineligible_reason",
	"warm",
	"profiler_on",
	"sample_count",
	"binary_sha256",
	"config_sha256",
	"workload_sha256",
	"trace_sha256",
	"env_sha256",
	"artifact_sha256",
	"wall_start_ns",
	"wall_end_ns",
	"mono_start_ns",
	"mono_end_ns",
	"stage_timings_mono_ns",
	"stage_timings_wall_ns",
	"root_path",
	"summary",
}

var adviseFindingColumns = []string{
	"finding_id",
	"rule_id",
	"rule_version",
	"model",
	"device",
	"kernel",
	"kernel_class",
	"source_loc",
	"capture_digest",
	"generation_id",
	"severity",
	"summary",
	"metrics_json",
	"thresholds_json",
	"surfaced_at",
}

var adviseOutcomeColumns = []string{
	"outcome_id",
	"finding_id",
	"rule_id",
	"rule_version",
	"model",
	"device",
	"kernel_class",
	"session_id",
	"attempt_id",
	"generation_id",
	"receipt_id",
	"verdict",
	"gain",
	"parity_passed",
	"scorer_uid",
	"recorded_at",
}

var adviseFeedbackColumns = []string{
	"feedback_id",
	"finding_id",
	"rule_id",
	"model",
	"kind",
	"note",
	"evidence_kind",
	"evidence_ref",
	"actor",
	"session_id",
	"receipt_id",
	"created_at",
}

// TraceSpanColumns returns the column names for otel_traces in insert order.
func TraceSpanColumns() []string {
	out := make([]string, len(traceSpanColumns))
	copy(out, traceSpanColumns)
	return out
}

// AdviseFindingColumns returns the column names for advise_findings in insert order.
func AdviseFindingColumns() []string {
	out := make([]string, len(adviseFindingColumns))
	copy(out, adviseFindingColumns)
	return out
}

// AdviseOutcomeColumns returns the column names for advise_outcomes in insert order.
func AdviseOutcomeColumns() []string {
	out := make([]string, len(adviseOutcomeColumns))
	copy(out, adviseOutcomeColumns)
	return out
}

// AdviseFeedbackColumns returns the column names for advise_feedback in insert order.
func AdviseFeedbackColumns() []string {
	out := make([]string, len(adviseFeedbackColumns))
	copy(out, adviseFeedbackColumns)
	return out
}

// Values returns the row values in [otel_traces] insert column order.
func (s TraceSpan) Values() []any {
	return []any{
		s.Timestamp,
		s.TraceID,
		s.SpanID,
		s.ParentSpanID,
		s.TraceState,
		s.SpanName,
		s.SpanKind,
		s.ServiceName,
		s.ResourceAttributes,
		s.ScopeName,
		s.ScopeVersion,
		s.SpanAttributes,
		s.DurationNs,
		s.StatusCode,
		s.StatusMessage,
		s.RunID,
		s.GenerationID,
	}
}

// Values returns the row values in receipts insert column order.
func (r ReceiptRow) Values() []any {
	return []any{
		r.RunID,
		r.GenerationID,
		r.ServingGenerationID,
		r.EventID,
		r.RunKind,
		boolToUInt8(r.Eligible),
		r.IneligibleReason,
		boolToUInt8(r.Warm),
		boolToUInt8(r.ProfilerOn),
		r.SampleCount,
		r.BinarySHA256,
		r.ConfigSHA256,
		r.WorkloadSHA256,
		r.TraceSHA256,
		r.EnvSHA256,
		r.ArtifactSHA256,
		r.WallStartNs,
		r.WallEndNs,
		r.MonoStartNs,
		r.MonoEndNs,
		r.StageTimingsMonoNs,
		r.StageTimingsWallNs,
		r.Metadata,
	}
}

// Values returns the row values in attempts insert column order.
func (a AttemptRow) Values() []any {
	return []any{
		a.RunID,
		a.GenerationID,
		a.ServingGenerationID,
		a.EventID,
		a.AttemptIndex,
		a.RunKind,
		boolToUInt8(a.Eligible),
		a.IneligibleReason,
		boolToUInt8(a.Warm),
		boolToUInt8(a.ProfilerOn),
		a.SampleCount,
		a.Status,
		a.WallStartNs,
		a.WallEndNs,
		a.MonoStartNs,
		a.MonoEndNs,
		a.StageTimingsMonoNs,
		a.StageTimingsWallNs,
		a.Metrics,
		a.ErrorMessage,
	}
}

// Values returns the row values in probe_cells insert column order.
func (p ProbeCellRow) Values() []any {
	return []any{
		p.RunID,
		p.GenerationID,
		p.ServingGenerationID,
		p.EventID,
		p.CellID,
		p.ProbeName,
		p.Dimensions,
		boolToUInt8(p.Eligible),
		p.IneligibleReason,
		boolToUInt8(p.Warm),
		boolToUInt8(p.ProfilerOn),
		p.SampleCount,
		p.Value,
		p.Unit,
		p.WallStartNs,
		p.WallEndNs,
		p.MonoStartNs,
		p.MonoEndNs,
	}
}

// Values returns the row values in hypotheses insert column order.
func (h HypothesisRow) Values() []any {
	return []any{
		h.RunID,
		h.GenerationID,
		h.ServingGenerationID,
		h.EventID,
		h.HypothesisID,
		h.Title,
		h.Statement,
		h.Status,
		h.Confidence,
		h.EvidenceEventIDs,
		h.CreatedWallNs,
		h.UpdatedWallNs,
	}
}

// Values returns the row values in `AGENTS.ROOT` insert column order.
func (a AgentsRootRow) Values() []any {
	return []any{
		a.RunID,
		a.GenerationID,
		a.ServingGenerationID,
		a.EventID,
		a.RunKind,
		boolToUInt8(a.Eligible),
		a.IneligibleReason,
		boolToUInt8(a.Warm),
		boolToUInt8(a.ProfilerOn),
		a.SampleCount,
		a.BinarySHA256,
		a.ConfigSHA256,
		a.WorkloadSHA256,
		a.TraceSHA256,
		a.EnvSHA256,
		a.ArtifactSHA256,
		a.WallStartNs,
		a.WallEndNs,
		a.MonoStartNs,
		a.MonoEndNs,
		a.StageTimingsMonoNs,
		a.StageTimingsWallNs,
		a.RootPath,
		a.Summary,
	}
}

// Values returns the row values in advise_findings insert column order.
func (f AdviseFindingRow) Values() []any {
	return []any{
		f.FindingID,
		f.RuleID,
		f.RuleVersion,
		f.Model,
		f.Device,
		f.Kernel,
		f.KernelClass,
		f.SourceLoc,
		f.CaptureDigest,
		f.GenerationID,
		f.Severity,
		f.Summary,
		f.MetricsJSON,
		f.ThresholdsJSON,
		f.SurfacedAt,
	}
}

// Values returns the row values in advise_outcomes insert column order.
func (o AdviseOutcomeRow) Values() []any {
	return []any{
		o.OutcomeID,
		o.FindingID,
		o.RuleID,
		o.RuleVersion,
		o.Model,
		o.Device,
		o.KernelClass,
		o.SessionID,
		o.AttemptID,
		o.GenerationID,
		o.ReceiptID,
		o.Verdict,
		o.Gain,
		boolToUInt8(o.ParityPassed),
		o.ScorerUID,
		o.RecordedAt,
	}
}

// Values returns the row values in advise_feedback insert column order.
func (f AdviseFeedbackRow) Values() []any {
	return []any{
		f.FeedbackID,
		f.FindingID,
		f.RuleID,
		f.Model,
		f.Kind,
		f.Note,
		f.EvidenceKind,
		f.EvidenceRef,
		f.Actor,
		f.SessionID,
		f.ReceiptID,
		f.CreatedAt,
	}
}

// BuildInsertSQL builds a ClickHouse INSERT INTO <table> (<columns>) VALUES ...
// statement with properly escaped literals.
func BuildInsertSQL(table string, columns []string, rows [][]any) (string, error) {
	if !isSafeTableName(table) {
		return "", fmt.Errorf("build insert sql: invalid table name %q", table)
	}
	if len(columns) == 0 {
		return "", fmt.Errorf("build insert sql: no columns specified")
	}
	if len(rows) == 0 {
		return "", fmt.Errorf("build insert sql: no rows specified")
	}
	for _, col := range columns {
		if !isSafeIdentifier(col) {
			return "", fmt.Errorf("build insert sql: invalid column name %q", col)
		}
	}

	var b strings.Builder
	b.WriteString("INSERT INTO ")
	if strings.Contains(table, ".") {
		b.WriteByte('`')
		b.WriteString(table)
		b.WriteByte('`')
	} else {
		b.WriteString(table)
	}
	b.WriteString(" (")
	b.WriteString(strings.Join(columns, ", "))
	b.WriteString(") VALUES ")

	for i, row := range rows {
		if len(row) != len(columns) {
			return "", fmt.Errorf("build insert sql: row %d has %d values, want %d", i, len(row), len(columns))
		}
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteByte('(')
		for j, val := range row {
			if j > 0 {
				b.WriteString(", ")
			}
			lit, err := formatSQLLiteral(val)
			if err != nil {
				return "", fmt.Errorf("build insert sql: row %d col %s: %w", i, columns[j], err)
			}
			b.WriteString(lit)
		}
		b.WriteByte(')')
	}
	return b.String(), nil
}

const insertBatchSize = 500

// LoadTimeline inserts spans into otel_traces on eng in batches.
func LoadTimeline(ctx context.Context, eng Engine, spans []TraceSpan) error {
	if eng == nil {
		return fmt.Errorf("load timeline: nil engine")
	}
	if len(spans) == 0 {
		return nil
	}
	for start := 0; start < len(spans); start += insertBatchSize {
		end := start + insertBatchSize
		if end > len(spans) {
			end = len(spans)
		}
		rows := make([][]any, 0, end-start)
		for _, s := range spans[start:end] {
			rows = append(rows, s.Values())
		}
		sql, err := BuildInsertSQL("otel_traces", traceSpanColumns, rows)
		if err != nil {
			return fmt.Errorf("load timeline: %w", err)
		}
		if err := eng.Exec(ctx, sql); err != nil {
			return fmt.Errorf("load timeline: %w", err)
		}
	}
	return nil
}

// LoadReceipts inserts receipt rows into receipts on eng.
func LoadReceipts(ctx context.Context, eng Engine, receipts []ReceiptRow) error {
	if eng == nil {
		return fmt.Errorf("load receipts: nil engine")
	}
	if len(receipts) == 0 {
		return nil
	}
	rows := make([][]any, len(receipts))
	for i, r := range receipts {
		rows[i] = r.Values()
	}
	sql, err := BuildInsertSQL("receipts", receiptColumns, rows)
	if err != nil {
		return fmt.Errorf("load receipts: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadAttempts inserts attempt rows into attempts on eng.
func LoadAttempts(ctx context.Context, eng Engine, attempts []AttemptRow) error {
	if eng == nil {
		return fmt.Errorf("load attempts: nil engine")
	}
	if len(attempts) == 0 {
		return nil
	}
	rows := make([][]any, len(attempts))
	for i, a := range attempts {
		rows[i] = a.Values()
	}
	sql, err := BuildInsertSQL("attempts", attemptColumns, rows)
	if err != nil {
		return fmt.Errorf("load attempts: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadProbeCells inserts probe cell rows into probe_cells on eng.
func LoadProbeCells(ctx context.Context, eng Engine, cells []ProbeCellRow) error {
	if eng == nil {
		return fmt.Errorf("load probe cells: nil engine")
	}
	if len(cells) == 0 {
		return nil
	}
	rows := make([][]any, len(cells))
	for i, c := range cells {
		rows[i] = c.Values()
	}
	sql, err := BuildInsertSQL("probe_cells", probeCellColumns, rows)
	if err != nil {
		return fmt.Errorf("load probe cells: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadHypotheses inserts hypothesis rows into hypotheses on eng.
func LoadHypotheses(ctx context.Context, eng Engine, hypotheses []HypothesisRow) error {
	if eng == nil {
		return fmt.Errorf("load hypotheses: nil engine")
	}
	if len(hypotheses) == 0 {
		return nil
	}
	rows := make([][]any, len(hypotheses))
	for i, h := range hypotheses {
		rows[i] = h.Values()
	}
	sql, err := BuildInsertSQL("hypotheses", hypothesisColumns, rows)
	if err != nil {
		return fmt.Errorf("load hypotheses: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadAgentsRoot inserts discovery rows into `AGENTS.ROOT` on eng.
func LoadAgentsRoot(ctx context.Context, eng Engine, entries []AgentsRootRow) error {
	if eng == nil {
		return fmt.Errorf("load agents root: nil engine")
	}
	if len(entries) == 0 {
		return nil
	}
	rows := make([][]any, len(entries))
	for i, a := range entries {
		rows[i] = a.Values()
	}
	sql, err := BuildInsertSQL(AgentsRootTable, agentsRootColumns, rows)
	if err != nil {
		return fmt.Errorf("load agents root: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadAdviseFindings inserts advise finding rows into advise_findings on eng.
func LoadAdviseFindings(ctx context.Context, eng Engine, findings []AdviseFindingRow) error {
	if eng == nil {
		return fmt.Errorf("load advise findings: nil engine")
	}
	if len(findings) == 0 {
		return nil
	}
	rows := make([][]any, len(findings))
	for i, f := range findings {
		rows[i] = f.Values()
	}
	sql, err := BuildInsertSQL("advise_findings", adviseFindingColumns, rows)
	if err != nil {
		return fmt.Errorf("load advise findings: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadAdviseOutcomes inserts advise outcome rows into advise_outcomes on eng.
func LoadAdviseOutcomes(ctx context.Context, eng Engine, outcomes []AdviseOutcomeRow) error {
	if eng == nil {
		return fmt.Errorf("load advise outcomes: nil engine")
	}
	if len(outcomes) == 0 {
		return nil
	}
	rows := make([][]any, len(outcomes))
	for i, o := range outcomes {
		switch o.Verdict {
		case "helped", "no_effect", "hurt", "invalid":
		default:
			return fmt.Errorf("load advise outcomes: invalid verdict %q", o.Verdict)
		}
		rows[i] = o.Values()
	}
	sql, err := BuildInsertSQL("advise_outcomes", adviseOutcomeColumns, rows)
	if err != nil {
		return fmt.Errorf("load advise outcomes: %w", err)
	}
	return eng.Exec(ctx, sql)
}

// LoadAdviseFeedback validates and inserts advise feedback rows into advise_feedback on eng.
func LoadAdviseFeedback(ctx context.Context, eng Engine, feedback []AdviseFeedbackRow) error {
	if eng == nil {
		return fmt.Errorf("load advise feedback: nil engine")
	}
	if len(feedback) == 0 {
		return nil
	}
	rows := make([][]any, len(feedback))
	for i, f := range feedback {
		if err := ValidateFeedback(f); err != nil {
			return fmt.Errorf("load advise feedback row %d: %w", i, err)
		}
		rows[i] = f.Values()
	}
	sql, err := BuildInsertSQL("advise_feedback", adviseFeedbackColumns, rows)
	if err != nil {
		return fmt.Errorf("load advise feedback: %w", err)
	}
	return eng.Exec(ctx, sql)
}

func isSafeTableName(name string) bool {
	if name == "AGENTS.ROOT" {
		return true
	}
	return isSafeIdentifier(name)
}

func boolToUInt8(b bool) uint8 {
	if b {
		return 1
	}
	return 0
}

func formatSQLLiteral(v any) (string, error) {
	switch x := v.(type) {
	case nil:
		return "NULL", nil
	case string:
		return quoteSQLString(x), nil
	case bool:
		if x {
			return "1", nil
		}
		return "0", nil
	case int:
		return strconv.Itoa(x), nil
	case int8:
		return strconv.FormatInt(int64(x), 10), nil
	case int16:
		return strconv.FormatInt(int64(x), 10), nil
	case int32:
		return strconv.FormatInt(int64(x), 10), nil
	case int64:
		return strconv.FormatInt(x, 10), nil
	case uint:
		return strconv.FormatUint(uint64(x), 10), nil
	case uint8:
		return strconv.FormatUint(uint64(x), 10), nil
	case uint16:
		return strconv.FormatUint(uint64(x), 10), nil
	case uint32:
		return strconv.FormatUint(uint64(x), 10), nil
	case uint64:
		return strconv.FormatUint(x, 10), nil
	case float32:
		return strconv.FormatFloat(float64(x), 'g', -1, 32), nil
	case float64:
		return strconv.FormatFloat(x, 'g', -1, 64), nil
	case time.Time:
		return quoteSQLString(x.UTC().Format("2006-01-02 15:04:05.999999999")), nil
	case []string:
		var b strings.Builder
		b.WriteByte('[')
		for i, s := range x {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(quoteSQLString(s))
		}
		b.WriteByte(']')
		return b.String(), nil
	case map[string]string:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var b strings.Builder
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(quoteSQLString(k))
			b.WriteString(": ")
			b.WriteString(quoteSQLString(x[k]))
		}
		b.WriteByte('}')
		return b.String(), nil
	case map[string]int64:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var b strings.Builder
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(quoteSQLString(k))
			b.WriteString(": ")
			b.WriteString(strconv.FormatInt(x[k], 10))
		}
		b.WriteByte('}')
		return b.String(), nil
	case map[string]float64:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var b strings.Builder
		b.WriteByte('{')
		for i, k := range keys {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(quoteSQLString(k))
			b.WriteString(": ")
			b.WriteString(strconv.FormatFloat(x[k], 'g', -1, 64))
		}
		b.WriteByte('}')
		return b.String(), nil
	default:
		return "", fmt.Errorf("unsupported SQL literal type %T", v)
	}
}

func quoteSQLString(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 2)
	b.WriteByte('\'')
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			b.WriteString(`\\`)
		case '\'':
			b.WriteString(`\'`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case 0:
			b.WriteString(`\0`)
		default:
			b.WriteByte(s[i])
		}
	}
	b.WriteByte('\'')
	return b.String()
}
