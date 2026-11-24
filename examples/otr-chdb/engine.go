package main

import (
	"context"
	"encoding/base64"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Engine is the minimal SQL backend interface implemented by both the default
// pure-Go MemoryEngine and the -tags chdb ClickHouse engine.
type Engine interface {
	BackendName() string
	Database() string
	LoadDataset(ctx context.Context, ds *Dataset) error
	ListDatabases(ctx context.Context) (*ListDatabasesResponse, error)
	ListTables(ctx context.Context, req ListTablesRequest) (*ListTablesResponse, error)
	RunQuery(ctx context.Context, req RunQueryRequest) (*RunQueryResponse, error)
	Close() error
}

// MemoryEngine is a dependency-free, in-memory SQL engine aligned with the
// ClickStack OTel and telemetry-review schema. It is used by default when
// built without -tags chdb.
type MemoryEngine struct {
	mu      sync.RWMutex
	db      string
	schemas map[string]TableSchema
	tables  map[string][]map[string]any
}

// NewMemoryEngine creates an initialized MemoryEngine for database.
func NewMemoryEngine(database string) *MemoryEngine {
	if database == "" {
		database = DefaultDatabase
	}
	schemas := make(map[string]TableSchema, len(TableNames))
	tables := make(map[string][]map[string]any, len(TableNames))
	for _, ts := range TableSchemas() {
		schemas[strings.ToLower(ts.Name)] = ts
		tables[strings.ToLower(ts.Name)] = nil
	}
	return &MemoryEngine{
		db:      database,
		schemas: schemas,
		tables:  tables,
	}
}

func (e *MemoryEngine) BackendName() string { return "memory" }
func (e *MemoryEngine) Database() string    { return e.db }
func (e *MemoryEngine) Close() error        { return nil }

// LoadDataset populates all ten tables from ds.
func (e *MemoryEngine) LoadDataset(_ context.Context, ds *Dataset) error {
	if ds == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()

	spans := make([]map[string]any, 0, len(ds.Spans))
	for _, s := range ds.Spans {
		spans = append(spans, map[string]any{
			"Timestamp":          s.Timestamp.UTC().Format(time.RFC3339Nano),
			"TimestampUnixNano":  s.TimestampUnixNano,
			"TraceId":            s.TraceID,
			"SpanId":             s.SpanID,
			"ParentSpanId":       s.ParentSpanID,
			"TraceState":         s.TraceState,
			"SpanName":           s.SpanName,
			"SpanKind":           s.SpanKind,
			"ServiceName":        s.ServiceName,
			"ResourceAttributes": s.ResourceAttributes,
			"ScopeName":          s.ScopeName,
			"ScopeVersion":       s.ScopeVersion,
			"SpanAttributes":     s.SpanAttributes,
			"Duration":           s.Duration,
			"StatusCode":         s.StatusCode,
			"StatusMessage":      s.StatusMessage,
			"run_id":             s.RunID,
			"generation_id":      s.GenerationID,
			"event_id":           s.EventID,
		})
	}
	e.tables["otel_traces"] = spans

	logs := make([]map[string]any, 0, len(ds.Logs))
	for _, l := range ds.Logs {
		logs = append(logs, map[string]any{
			"Timestamp":         l.Timestamp.UTC().Format(time.RFC3339Nano),
			"TimestampUnixNano": l.TimestampUnixNano,
			"TraceId":           l.TraceID,
			"SpanId":            l.SpanID,
			"SeverityText":      l.SeverityText,
			"SeverityNumber":    l.SeverityNumber,
			"ServiceName":       l.ServiceName,
			"Body":              l.Body,
			"LogAttributes":     l.LogAttributes,
			"run_id":            l.RunID,
			"event_id":          l.EventID,
		})
	}
	e.tables["otel_logs"] = logs

	receipts := make([]map[string]any, 0, len(ds.Receipts))
	for _, r := range ds.Receipts {
		receipts = append(receipts, map[string]any{
			"run_id":                r.RunID,
			"generation_id":         r.GenerationID,
			"serving_generation_id": r.ServingGenerationID,
			"event_id":              r.EventID,
			"run_kind":              r.RunKind,
			"eligible":              r.Eligible,
			"ineligible_reason":     r.IneligibleReason,
			"warm":                  r.Warm,
			"profiler_on":           r.ProfilerOn,
			"sample_count":          r.SampleCount,
			"binary_sha256":         r.BinarySHA256,
			"config_sha256":         r.ConfigSHA256,
			"weights_sha256":        r.WeightsSHA256,
			"tokenizer_sha256":      r.TokenizerSHA256,
			"kernel_sha256":         r.KernelSHA256,
			"trace_sha256":          r.TraceSHA256,
			"stage_mono_start_ns":   r.StageMonoStartNs,
			"stage_mono_end_ns":     r.StageMonoEndNs,
			"stage_wall_start_ns":   r.StageWallStartNs,
			"stage_wall_end_ns":     r.StageWallEndNs,
		})
	}
	e.tables["receipts"] = receipts

	attempts := make([]map[string]any, 0, len(ds.Attempts))
	for _, a := range ds.Attempts {
		attempts = append(attempts, map[string]any{
			"run_id":                a.RunID,
			"generation_id":         a.GenerationID,
			"serving_generation_id": a.ServingGenerationID,
			"event_id":              a.EventID,
			"attempt_index":         a.AttemptIndex,
			"run_kind":              a.RunKind,
			"eligible":              a.Eligible,
			"ineligible_reason":     a.IneligibleReason,
			"status":                a.Status,
			"duration_ms":           a.DurationMs,
			"throughput_tok_s":      a.ThroughputTokPerSec,
		})
	}
	e.tables["attempts"] = attempts

	cells := make([]map[string]any, 0, len(ds.ProbeCells))
	for _, c := range ds.ProbeCells {
		cells = append(cells, map[string]any{
			"run_id":            c.RunID,
			"generation_id":     c.GenerationID,
			"event_id":          c.EventID,
			"cell_id":           c.CellID,
			"batch_size":        c.BatchSize,
			"seq_len":           c.SeqLen,
			"tp_size":           c.TPSize,
			"ttft_ms":           c.TTFTMs,
			"tpot_ms":           c.TPOTMs,
			"nccl_fraction_pct": c.NCCLFractionPct,
		})
	}
	e.tables["probe_cells"] = cells

	hyps := make([]map[string]any, 0, len(ds.Hypotheses))
	for _, h := range ds.Hypotheses {
		hyps = append(hyps, map[string]any{
			"hypothesis_id": h.HypothesisID,
			"run_id":        h.RunID,
			"generation_id": h.GenerationID,
			"event_id":      h.EventID,
			"status":        h.Status,
			"title":         h.Title,
			"evidence":      h.Evidence,
			"confidence":    h.Confidence,
		})
	}
	e.tables["hypotheses"] = hyps

	roots := make([]map[string]any, 0, len(ds.AgentsRoot))
	for _, r := range ds.AgentsRoot {
		roots = append(roots, map[string]any{
			"root_id":               r.RootID,
			"run_id":                r.RunID,
			"generation_id":         r.GenerationID,
			"serving_generation_id": r.ServingGenerationID,
			"event_id":              r.EventID,
			"policy":                r.Policy,
			"summary":               r.Summary,
		})
	}
	e.tables["agents.root"] = roots

	findings := make([]map[string]any, 0, len(ds.AdviseFindings))
	for _, f := range ds.AdviseFindings {
		findings = append(findings, map[string]any{
			"finding_id":     f.FindingID,
			"rule_id":        f.RuleID,
			"rule_version":   f.RuleVersion,
			"kernel":         f.Kernel,
			"source_loc":     f.SourceLoc,
			"capture_digest": f.CaptureDigest,
			"device":         f.Device,
			"kernel_class":   f.KernelClass,
			"bound_class":    f.BoundClass,
			"evidence_json":  f.EvidenceJSON,
			"surfaced_at_ns": f.SurfacedAtNs,
		})
	}
	e.tables["advise_findings"] = findings

	outcomes := make([]map[string]any, 0, len(ds.AdviseOutcomes))
	for _, o := range ds.AdviseOutcomes {
		outcomes = append(outcomes, map[string]any{
			"finding_id":     o.FindingID,
			"rule_id":        o.RuleID,
			"rule_version":   o.RuleVersion,
			"device":         o.Device,
			"kernel_class":   o.KernelClass,
			"attempt_id":     o.AttemptID,
			"receipt_id":     o.ReceiptID,
			"generation_id":  o.GenerationID,
			"outcome":        o.Outcome,
			"verified_gain":  o.VerifiedGain,
			"recorded_at_ns": o.RecordedAtNs,
		})
	}
	e.tables["advise_outcomes"] = outcomes

	feedback := make([]map[string]any, 0, len(ds.AdviseFeedback))
	for _, fb := range ds.AdviseFeedback {
		feedback = append(feedback, map[string]any{
			"feedback_id":    fb.FeedbackID,
			"finding_id":     fb.FindingID,
			"rule_id":        fb.RuleID,
			"kind":           fb.Kind,
			"note":           fb.Note,
			"evidence":       fb.Evidence,
			"actor":          fb.Actor,
			"recorded_at_ns": fb.RecordedAtNs,
		})
	}
	e.tables["advise_feedback"] = feedback

	return nil
}

// ListDatabases returns the session database.
func (e *MemoryEngine) ListDatabases(_ context.Context) (*ListDatabasesResponse, error) {
	return &ListDatabasesResponse{Databases: []string{e.db}}, nil
}

// ListTables filters and paginates tables in the session database.
func (e *MemoryEngine) ListTables(_ context.Context, req ListTablesRequest) (*ListTablesResponse, error) {
	db := req.Database
	if db == "" {
		db = e.db
	}
	if !strings.EqualFold(db, e.db) {
		return nil, fmt.Errorf("database %q is not accessible; session database is %q", db, e.db)
	}
	pageSize := req.PageSize
	if pageSize <= 0 {
		pageSize = 50
	}
	offset := 0
	if req.PageToken != "" {
		dec, err := base64.RawURLEncoding.DecodeString(req.PageToken)
		if err != nil {
			return nil, fmt.Errorf("invalid page_token: %w", err)
		}
		n, err := strconv.Atoi(string(dec))
		if err != nil || n < 0 {
			return nil, fmt.Errorf("invalid page_token offset")
		}
		offset = n
	}

	e.mu.RLock()
	defer e.mu.RUnlock()

	var matched []TableEntry
	for _, name := range TableNames {
		if req.Like != "" && !sqlLikeMatch(name, req.Like) {
			continue
		}
		if req.NotLike != "" && sqlLikeMatch(name, req.NotLike) {
			continue
		}
		key := strings.ToLower(name)
		ts := e.schemas[key]
		entry := TableEntry{
			Database: e.db,
			Name:     ts.Name,
			Engine:   ts.Engine,
			Comment:  ts.Comment,
			RowCount: len(e.tables[key]),
		}
		if req.IncludeDetailedColumns {
			entry.Columns = append([]ColumnInfo(nil), ts.Columns...)
		}
		matched = append(matched, entry)
	}

	total := len(matched)
	if offset > total {
		offset = total
	}
	end := offset + pageSize
	if end > total {
		end = total
	}
	page := matched[offset:end]
	nextToken := ""
	if end < total {
		nextToken = base64.RawURLEncoding.EncodeToString([]byte(strconv.Itoa(end)))
	}

	return &ListTablesResponse{
		Database:      e.db,
		Tables:        page,
		NextPageToken: nextToken,
		TotalTables:   total,
	}, nil
}

var paramPlaceholderRe = regexp.MustCompile(`\{([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([A-Za-z0-9_]+)\}`)

func substituteParams(sql string, params map[string]any) (string, error) {
	if len(params) == 0 {
		if m := paramPlaceholderRe.FindStringSubmatch(sql); m != nil {
			return "", fmt.Errorf("missing query parameter %q", m[1])
		}
		return sql, nil
	}
	var substErr error
	out := paramPlaceholderRe.ReplaceAllStringFunc(sql, func(tok string) string {
		m := paramPlaceholderRe.FindStringSubmatch(tok)
		if m == nil {
			return tok
		}
		name, typ := m[1], strings.ToLower(m[2])
		val, ok := params[name]
		if !ok {
			substErr = fmt.Errorf("missing query parameter %q", name)
			return tok
		}
		switch {
		case strings.Contains(typ, "int") || strings.Contains(typ, "float"):
			return fmt.Sprint(val)
		default:
			s := strings.ReplaceAll(fmt.Sprint(val), "'", "''")
			return "'" + s + "'"
		}
	})
	if substErr != nil {
		return "", substErr
	}
	return out, nil
}

// RunQuery validates and executes a read-only SELECT, DESCRIBE, or EXPLAIN ESTIMATE query.
func (e *MemoryEngine) RunQuery(_ context.Context, req RunQueryRequest) (*RunQueryResponse, error) {
	start := time.Now()
	db := req.Database
	if db == "" {
		db = e.db
	}
	if !strings.EqualFold(db, e.db) {
		return nil, fmt.Errorf("database %q is not accessible; session database is %q", db, e.db)
	}
	if err := ValidateQuery(req.SQL, e.db); err != nil {
		return nil, err
	}
	sqlText, err := substituteParams(req.SQL, req.Params)
	if err != nil {
		return nil, err
	}
	// Re-validate after parameter substitution so parameters cannot inject SQL.
	if err := ValidateQuery(sqlText, e.db); err != nil {
		return nil, err
	}

	sqlText = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(sqlText), ";"))
	upper := strings.ToUpper(sqlText)

	var cols []ColumnInfo
	var rows []map[string]any

	switch {
	case strings.HasPrefix(upper, "DESCRIBE ") || strings.HasPrefix(upper, "DESC "):
		cols, rows, err = e.execDescribe(sqlText)
	case strings.HasPrefix(upper, "EXPLAIN "):
		cols, rows, err = e.execExplainEstimate(sqlText)
	case strings.HasPrefix(upper, "SELECT "):
		cols, rows, err = e.execSelect(sqlText, req.Limit)
	default:
		return nil, fmt.Errorf("unsupported statement")
	}
	if err != nil {
		return nil, err
	}

	// Normalize >2^53 integers as JSON strings across all returned rows.
	normRows := make([]map[string]any, len(rows))
	for i, r := range rows {
		m := make(map[string]any, len(r))
		for k, v := range r {
			m[k] = NormalizeJSONValue(v)
		}
		normRows[i] = m
	}

	return &RunQueryResponse{
		Backend:   e.BackendName(),
		Database:  e.db,
		Columns:   cols,
		Rows:      normRows,
		RowCount:  len(normRows),
		ElapsedMs: float64(time.Since(start).Microseconds()) / 1000.0,
	}, nil
}

func (e *MemoryEngine) resolveTable(ref string) (TableSchema, []map[string]any, error) {
	ref = strings.TrimSpace(ref)
	if dot := indexDotOutsideQuotes(ref); dot >= 0 && !strings.EqualFold(ref, "AGENTS.ROOT") {
		ref = strings.TrimSpace(ref[dot+1:])
	}
	ref = strings.Trim(ref, "`\"")
	key := strings.ToLower(ref)

	e.mu.RLock()
	defer e.mu.RUnlock()
	ts, ok := e.schemas[key]
	if !ok {
		return TableSchema{}, nil, fmt.Errorf("unknown table %q in database %q", ref, e.db)
	}
	rows := append([]map[string]any(nil), e.tables[key]...)
	return ts, rows, nil
}

func (e *MemoryEngine) execDescribe(sqlText string) ([]ColumnInfo, []map[string]any, error) {
	fields := strings.Fields(sqlText)
	if len(fields) < 2 {
		return nil, nil, fmt.Errorf("DESCRIBE requires a table name")
	}
	tableRef := fields[len(fields)-1]
	ts, _, err := e.resolveTable(tableRef)
	if err != nil {
		return nil, nil, err
	}
	cols := []ColumnInfo{
		{Name: "name", Type: "String"},
		{Name: "type", Type: "String"},
		{Name: "comment", Type: "String"},
	}
	rows := make([]map[string]any, 0, len(ts.Columns))
	for _, c := range ts.Columns {
		rows = append(rows, map[string]any{
			"name":    c.Name,
			"type":    c.Type,
			"comment": c.Comment,
		})
	}
	return cols, rows, nil
}

func (e *MemoryEngine) execExplainEstimate(sqlText string) ([]ColumnInfo, []map[string]any, error) {
	fromIdx := indexKeyword(sqlText, "FROM")
	if fromIdx < 0 {
		return nil, nil, fmt.Errorf("EXPLAIN ESTIMATE requires a FROM clause")
	}
	rest := strings.TrimSpace(sqlText[fromIdx+4:])
	tableRef := strings.Fields(rest)[0]
	ts, rows, err := e.resolveTable(tableRef)
	if err != nil {
		return nil, nil, err
	}
	cols := []ColumnInfo{
		{Name: "database", Type: "String"},
		{Name: "table", Type: "String"},
		{Name: "parts", Type: "UInt64"},
		{Name: "rows", Type: "UInt64"},
		{Name: "marks", Type: "UInt64"},
	}
	return cols, []map[string]any{
		{
			"database": e.db,
			"table":    ts.Name,
			"parts":    uint64(1),
			"rows":     uint64(len(rows)),
			"marks":    uint64(1),
		},
	}, nil
}

func (e *MemoryEngine) execSelect(sqlText string, reqLimit int) ([]ColumnInfo, []map[string]any, error) {
	fromIdx := indexKeyword(sqlText, "FROM")
	if fromIdx < 0 {
		return nil, nil, fmt.Errorf("SELECT requires a FROM clause")
	}
	selectExpr := strings.TrimSpace(sqlText[len("SELECT"):fromIdx])
	tail := strings.TrimSpace(sqlText[fromIdx+len("FROM"):])

	// Extract table name (first token of tail).
	tableRef, rest := splitFirstToken(tail)
	ts, rows, err := e.resolveTable(tableRef)
	if err != nil {
		return nil, nil, err
	}

	// Split optional clauses: WHERE, GROUP BY, ORDER BY, LIMIT, OFFSET.
	whereClause, groupByClause, orderByClause, limitVal, offsetVal, err := parseSelectClauses(rest)
	if err != nil {
		return nil, nil, err
	}
	if reqLimit > 0 && (limitVal <= 0 || reqLimit < limitVal) {
		limitVal = reqLimit
	}
	if limitVal <= 0 {
		limitVal = DefaultQueryLimits().MaxResultRows
	}

	// Filter rows via WHERE.
	if whereClause != "" {
		filtered := make([]map[string]any, 0, len(rows))
		for _, r := range rows {
			ok, err := evalWhere(r, whereClause)
			if err != nil {
				return nil, nil, err
			}
			if ok {
				filtered = append(filtered, r)
			}
		}
		rows = filtered
	}

	// Parse projection list.
	projItems := splitCommaOutsideParens(selectExpr)
	isAgg := groupByClause != "" || hasAggregate(projItems)

	var outCols []ColumnInfo
	var outRows []map[string]any

	if isAgg {
		outCols, outRows, err = evalAggregate(ts, rows, projItems, groupByClause)
		if err != nil {
			return nil, nil, err
		}
	} else {
		outCols, outRows, err = evalProjection(ts, rows, projItems)
		if err != nil {
			return nil, nil, err
		}
	}

	// ORDER BY.
	if orderByClause != "" {
		sortRows(outRows, orderByClause)
	}

	// OFFSET & LIMIT.
	if offsetVal > 0 {
		if offsetVal >= len(outRows) {
			outRows = nil
		} else {
			outRows = outRows[offsetVal:]
		}
	}
	if limitVal > 0 && len(outRows) > limitVal {
		outRows = outRows[:limitVal]
	}

	return outCols, outRows, nil
}

func splitFirstToken(s string) (string, string) {
	s = strings.TrimSpace(s)
	if s == "" {
		return "", ""
	}
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		if quote != 0 {
			if c == quote {
				quote = 0
			}
			continue
		}
		if c == '`' || c == '"' {
			quote = c
			continue
		}
		if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
			return s[:i], strings.TrimSpace(s[i:])
		}
	}
	return s, ""
}

func indexKeyword(s, kw string) int {
	upper := strings.ToUpper(s)
	kwLen := len(kw)
	inQuote := byte(0)
	depth := 0
	for i := 0; i <= len(upper)-kwLen; i++ {
		c := upper[i]
		if inQuote != 0 {
			if c == inQuote {
				inQuote = 0
			}
			continue
		}
		if c == '\'' || c == '"' || c == '`' {
			inQuote = c
			continue
		}
		if c == '(' {
			depth++
			continue
		}
		if c == ')' && depth > 0 {
			depth--
			continue
		}
		if depth != 0 {
			continue
		}
		if upper[i:i+kwLen] == kw {
			beforeOK := i == 0 || !isIdentChar(upper[i-1])
			afterOK := i+kwLen == len(upper) || !isIdentChar(upper[i+kwLen])
			if beforeOK && afterOK {
				return i
			}
		}
	}
	return -1
}

func isIdentChar(c byte) bool {
	return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_'
}

func parseSelectClauses(rest string) (where, groupBy, orderBy string, limit, offset int, err error) {
	type span struct {
		name string
		pos  int
		len  int
	}
	var found []span
	for _, kw := range []string{"WHERE", "GROUP BY", "ORDER BY", "LIMIT", "OFFSET"} {
		if idx := indexKeyword(rest, kw); idx >= 0 {
			found = append(found, span{name: kw, pos: idx, len: len(kw)})
		}
	}
	sort.Slice(found, func(i, j int) bool { return found[i].pos < found[j].pos })
	for i, f := range found {
		end := len(rest)
		if i+1 < len(found) {
			end = found[i+1].pos
		}
		body := strings.TrimSpace(rest[f.pos+f.len : end])
		switch f.name {
		case "WHERE":
			where = body
		case "GROUP BY":
			groupBy = body
		case "ORDER BY":
			orderBy = body
		case "LIMIT":
			n, convErr := strconv.Atoi(strings.Fields(body)[0])
			if convErr != nil || n < 0 {
				return "", "", "", 0, 0, fmt.Errorf("invalid LIMIT %q", body)
			}
			limit = n
		case "OFFSET":
			n, convErr := strconv.Atoi(strings.Fields(body)[0])
			if convErr != nil || n < 0 {
				return "", "", "", 0, 0, fmt.Errorf("invalid OFFSET %q", body)
			}
			offset = n
		}
	}
	return where, groupBy, orderBy, limit, offset, nil
}

func evalWhere(row map[string]any, clause string) (bool, error) {
	parts := splitAndConditions(clause)
	for _, cond := range parts {
		ok, err := evalSingleCond(row, strings.TrimSpace(cond))
		if err != nil {
			return false, err
		}
		if !ok {
			return false, nil
		}
	}
	return true, nil
}

func splitAndConditions(clause string) []string {
	var parts []string
	start := 0
	for {
		idx := indexKeyword(clause[start:], "AND")
		if idx < 0 {
			parts = append(parts, clause[start:])
			break
		}
		parts = append(parts, clause[start:start+idx])
		start = start + idx + 3
	}
	return parts
}

var condRe = regexp.MustCompile(`(?i)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(=|!=|<>|>=|<=|>|<|LIKE|NOT\s+LIKE)\s*(.+?)\s*$`)

func evalSingleCond(row map[string]any, cond string) (bool, error) {
	m := condRe.FindStringSubmatch(cond)
	if m == nil {
		return false, fmt.Errorf("unsupported WHERE predicate %q", cond)
	}
	col, op, rhsRaw := m[1], strings.ToUpper(strings.Join(strings.Fields(m[2]), " ")), strings.TrimSpace(m[3])
	val, ok := lookupCol(row, col)
	if !ok {
		return false, fmt.Errorf("unknown column %q in WHERE clause", col)
	}
	rhsStr := strings.Trim(rhsRaw, "'")
	switch op {
	case "LIKE":
		return sqlLikeMatch(fmt.Sprint(val), rhsStr), nil
	case "NOT LIKE":
		return !sqlLikeMatch(fmt.Sprint(val), rhsStr), nil
	}
	// Numeric comparison if both sides parse as float64 and rhs is unquoted.
	if !strings.HasPrefix(rhsRaw, "'") {
		if lf, lok := toFloat64(val); lok {
			if rf, err := strconv.ParseFloat(rhsRaw, 64); err == nil {
				switch op {
				case "=":
					return lf == rf, nil
				case "!=", "<>":
					return lf != rf, nil
				case ">":
					return lf > rf, nil
				case ">=":
					return lf >= rf, nil
				case "<":
					return lf < rf, nil
				case "<=":
					return lf <= rf, nil
				}
			}
		}
	}
	ls := fmt.Sprint(val)
	switch op {
	case "=":
		return ls == rhsStr, nil
	case "!=", "<>":
		return ls != rhsStr, nil
	case ">":
		return ls > rhsStr, nil
	case ">=":
		return ls >= rhsStr, nil
	case "<":
		return ls < rhsStr, nil
	case "<=":
		return ls <= rhsStr, nil
	default:
		return false, fmt.Errorf("unsupported operator %q", op)
	}
}

func lookupCol(row map[string]any, name string) (any, bool) {
	if v, ok := row[name]; ok {
		return v, true
	}
	for k, v := range row {
		if strings.EqualFold(k, name) {
			return v, true
		}
	}
	return nil, false
}

func splitCommaOutsideParens(s string) []string {
	var out []string
	depth := 0
	start := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '(':
			depth++
		case ')':
			if depth > 0 {
				depth--
			}
		case ',':
			if depth == 0 {
				out = append(out, strings.TrimSpace(s[start:i]))
				start = i + 1
			}
		}
	}
	out = append(out, strings.TrimSpace(s[start:]))
	return out
}

type projSpec struct {
	expr  string
	alias string
}

func parseProjItem(raw string) projSpec {
	raw = strings.TrimSpace(raw)
	if idx := indexKeyword(raw, "AS"); idx >= 0 {
		expr := strings.TrimSpace(raw[:idx])
		alias := strings.Trim(strings.TrimSpace(raw[idx+2:]), "`\"")
		return projSpec{expr: expr, alias: alias}
	}
	return projSpec{expr: raw, alias: strings.Trim(raw, "`\"")}
}

var aggExprRe = regexp.MustCompile(`(?i)^(COUNT|SUM|AVG|MIN|MAX)\s*\(\s*(\*|[A-Za-z_][A-Za-z0-9_]*)\s*\)$`)

func hasAggregate(items []string) bool {
	for _, raw := range items {
		p := parseProjItem(raw)
		if aggExprRe.MatchString(p.expr) {
			return true
		}
	}
	return false
}

func evalProjection(ts TableSchema, rows []map[string]any, items []string) ([]ColumnInfo, []map[string]any, error) {
	if len(items) == 1 && strings.TrimSpace(items[0]) == "*" {
		out := make([]map[string]any, len(rows))
		for i, r := range rows {
			m := make(map[string]any, len(ts.Columns))
			for _, c := range ts.Columns {
				m[c.Name] = r[c.Name]
			}
			out[i] = m
		}
		return append([]ColumnInfo(nil), ts.Columns...), out, nil
	}

	specs := make([]projSpec, 0, len(items))
	cols := make([]ColumnInfo, 0, len(items))
	for _, raw := range items {
		sp := parseProjItem(raw)
		specs = append(specs, sp)
		colType := "String"
		for _, c := range ts.Columns {
			if strings.EqualFold(c.Name, sp.expr) {
				colType = c.Type
				break
			}
		}
		cols = append(cols, ColumnInfo{Name: sp.alias, Type: colType})
	}

	out := make([]map[string]any, 0, len(rows))
	for _, r := range rows {
		m := make(map[string]any, len(specs))
		for _, sp := range specs {
			v, ok := lookupCol(r, sp.expr)
			if !ok {
				return nil, nil, fmt.Errorf("unknown column %q", sp.expr)
			}
			m[sp.alias] = v
		}
		out = append(out, m)
	}
	return cols, out, nil
}

func evalAggregate(ts TableSchema, rows []map[string]any, items []string, groupBy string) ([]ColumnInfo, []map[string]any, error) {
	var groupCols []string
	if groupBy != "" {
		for _, g := range strings.Split(groupBy, ",") {
			groupCols = append(groupCols, strings.TrimSpace(g))
		}
	}

	type groupBucket struct {
		keyRow map[string]any
		rows   []map[string]any
	}
	var order []string
	buckets := map[string]*groupBucket{}

	if len(groupCols) == 0 {
		buckets[""] = &groupBucket{rows: rows}
		order = []string{""}
	} else {
		for _, r := range rows {
			var kb strings.Builder
			for _, gc := range groupCols {
				v, _ := lookupCol(r, gc)
				kb.WriteString(fmt.Sprint(v))
				kb.WriteByte('\x00')
			}
			k := kb.String()
			b, ok := buckets[k]
			if !ok {
				b = &groupBucket{keyRow: r}
				buckets[k] = b
				order = append(order, k)
			}
			b.rows = append(b.rows, r)
		}
	}

	specs := make([]projSpec, 0, len(items))
	cols := make([]ColumnInfo, 0, len(items))
	for _, raw := range items {
		sp := parseProjItem(raw)
		specs = append(specs, sp)
		colType := "Float64"
		if m := aggExprRe.FindStringSubmatch(sp.expr); m != nil {
			if strings.EqualFold(m[1], "COUNT") {
				colType = "UInt64"
			}
		} else {
			for _, c := range ts.Columns {
				if strings.EqualFold(c.Name, sp.expr) {
					colType = c.Type
					break
				}
			}
		}
		cols = append(cols, ColumnInfo{Name: sp.alias, Type: colType})
	}

	out := make([]map[string]any, 0, len(order))
	for _, k := range order {
		b := buckets[k]
		m := make(map[string]any, len(specs))
		for _, sp := range specs {
			if match := aggExprRe.FindStringSubmatch(sp.expr); match != nil {
				fn, arg := strings.ToUpper(match[1]), match[2]
				m[sp.alias] = computeAgg(fn, arg, b.rows)
			} else if b.keyRow != nil {
				v, _ := lookupCol(b.keyRow, sp.expr)
				m[sp.alias] = v
			}
		}
		out = append(out, m)
	}
	return cols, out, nil
}

func computeAgg(fn, arg string, rows []map[string]any) any {
	if fn == "COUNT" {
		return uint64(len(rows))
	}
	if len(rows) == 0 {
		return float64(0)
	}
	sum := 0.0
	minV := math.Inf(1)
	maxV := math.Inf(-1)
	count := 0
	for _, r := range rows {
		v, ok := lookupCol(r, arg)
		if !ok {
			continue
		}
		f, ok := toFloat64(v)
		if !ok {
			continue
		}
		sum += f
		if f < minV {
			minV = f
		}
		if f > maxV {
			maxV = f
		}
		count++
	}
	if count == 0 {
		return float64(0)
	}
	switch fn {
	case "SUM":
		return sum
	case "AVG":
		return sum / float64(count)
	case "MIN":
		return minV
	case "MAX":
		return maxV
	default:
		return float64(0)
	}
}

func sortRows(rows []map[string]any, orderBy string) {
	fields := strings.Fields(orderBy)
	if len(fields) == 0 {
		return
	}
	col := strings.Trim(strings.TrimSuffix(fields[0], ","), "`\"")
	desc := len(fields) > 1 && strings.EqualFold(fields[1], "DESC")
	sort.SliceStable(rows, func(i, j int) bool {
		vi, _ := lookupCol(rows[i], col)
		vj, _ := lookupCol(rows[j], col)
		var less bool
		fi, iok := toFloat64(vi)
		fj, jok := toFloat64(vj)
		if iok && jok {
			less = fi < fj
		} else {
			less = fmt.Sprint(vi) < fmt.Sprint(vj)
		}
		if desc {
			return !less
		}
		return less
	})
}

func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case int:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint8:
		return float64(x), true
	case uint32:
		return float64(x), true
	case uint64:
		return float64(x), true
	case float64:
		return x, true
	case string:
		f, err := strconv.ParseFloat(x, 64)
		return f, err == nil
	default:
		return 0, false
	}
}

func sqlLikeMatch(s, pattern string) bool {
	var b strings.Builder
	b.WriteString("(?is)^")
	for i := 0; i < len(pattern); i++ {
		switch pattern[i] {
		case '%':
			b.WriteString(".*")
		case '_':
			b.WriteByte('.')
		default:
			b.WriteString(regexp.QuoteMeta(string(pattern[i])))
		}
	}
	b.WriteByte('$')
	re, err := regexp.Compile(b.String())
	if err != nil {
		return false
	}
	return re.MatchString(s)
}
