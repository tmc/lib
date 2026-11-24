// Package localengine provides a strictly fail-closed, zero-cgo, pure-Go
// fallback [tracedb.Engine] backed by JSONL files (or in-memory storage).
//
// Any ClickHouse SQL construct that localengine cannot evaluate with exact
// ClickHouse semantics (such as quantile(), window functions OVER (...),
// HAVING, DISTINCT, UNION, subqueries, CASE/WHEN, CAST, arithmetic operators,
// functions in WHERE, or multi-table joins) is explicitly refused with
// [tracedb.ErrUnsupportedLocalSQL] rather than silently approximated.
package localengine

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

// Engine is a zero-cgo, pure-Go ClickHouse-subset fallback engine implementing
// [tracedb.Engine] and [tracedb.NamedEngine].
type Engine struct {
	mu       sync.RWMutex
	database string
	dataDir  string
	schemas  map[string]tracedb.TableInfo // lowercase table name -> TableInfo
	tables   map[string][]map[string]any  // lowercase table name -> rows
	closed   bool
}

var (
	_ tracedb.Engine      = (*Engine)(nil)
	_ tracedb.NamedEngine = (*Engine)(nil)
)

// New creates or opens a local fallback engine for [tracedb.DefaultDatabase]
// stored in <sessionDir>/tracedb/ (or purely in memory when sessionDir == "").
func New(sessionDir string) (*Engine, error) {
	return Open(sessionDir, tracedb.DefaultDatabase)
}

// Open creates or opens a local fallback engine for db stored in
// <sessionDir>/tracedb/ (or purely in memory when sessionDir == "").
func Open(sessionDir, db string) (*Engine, error) {
	if strings.TrimSpace(db) == "" {
		db = tracedb.DefaultDatabase
	}
	if !tracedb.IsSafeIdentifier(db) {
		return nil, fmt.Errorf("localengine: invalid database identifier %q", db)
	}
	e := &Engine{
		database: db,
		schemas:  make(map[string]tracedb.TableInfo),
		tables:   make(map[string][]map[string]any),
	}
	for _, info := range tracedb.TableCatalog(db) {
		key := strings.ToLower(info.Name)
		e.schemas[key] = info
		e.tables[key] = nil
	}
	if strings.TrimSpace(sessionDir) != "" {
		e.dataDir = filepath.Join(sessionDir, "tracedb")
		if err := os.MkdirAll(e.dataDir, 0o755); err != nil {
			return nil, fmt.Errorf("localengine: create data dir: %w", err)
		}
		if err := e.loadExistingJSONL(); err != nil {
			return nil, err
		}
	}
	rootKey := strings.ToLower(tracedb.AgentsRootTable)
	if len(e.tables[rootKey]) == 0 {
		e.seedAgentsRootLocked()
	}
	return e, nil
}

func (e *Engine) seedAgentsRootLocked() {
	rootKey := strings.ToLower(tracedb.AgentsRootTable)
	rootSchema, ok := e.schemas[rootKey]
	if !ok {
		return
	}
	catalogRows := tracedb.AgentsRootCatalogRows(e.database)
	rows := make([]map[string]any, 0, len(catalogRows))
	for _, cr := range catalogRows {
		vals := cr.Values()
		m := make(map[string]any, len(rootSchema.Columns))
		for i, col := range rootSchema.Columns {
			if i < len(vals) {
				m[col.Name] = normalizeStoredValue(vals[i])
			}
		}
		rows = append(rows, m)
	}
	e.tables[rootKey] = rows
}

func (e *Engine) loadExistingJSONL() error {
	for key, info := range e.schemas {
		path, err := e.tableFilePath(info.Name)
		if err != nil {
			return err
		}
		f, err := os.Open(path)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil {
			return fmt.Errorf("localengine: open %s: %w", path, err)
		}
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
		for scanner.Scan() {
			line := bytes.TrimSpace(scanner.Bytes())
			if len(line) == 0 {
				continue
			}
			row, err := decodeJSONLRow(line)
			if err != nil {
				_ = f.Close()
				return fmt.Errorf("localengine: decode %s: %w", path, err)
			}
			e.tables[key] = append(e.tables[key], row)
		}
		if err := scanner.Err(); err != nil {
			_ = f.Close()
			return fmt.Errorf("localengine: scan %s: %w", path, err)
		}
		_ = f.Close()
	}
	return nil
}

func validateTableName(tableName string) error {
	if tableName == "" {
		return errors.New("localengine: empty table name")
	}
	if strings.EqualFold(tableName, tracedb.AgentsRootTable) {
		return nil
	}
	if strings.Contains(tableName, "..") || strings.ContainsAny(tableName, "/\\\x00") || !tracedb.IsSafeIdentifier(tableName) {
		return fmt.Errorf("localengine: invalid table name %q", tableName)
	}
	return nil
}

func (e *Engine) tableFilePath(tableName string) (string, error) {
	if err := validateTableName(tableName); err != nil {
		return "", err
	}
	base := strings.ToLower(tableName) + ".jsonl"
	if strings.Contains(base, "..") || strings.ContainsAny(base, "/\\\x00") {
		return "", fmt.Errorf("localengine: unsafe table file path for %q", tableName)
	}
	cleanDir := filepath.Clean(e.dataDir)
	full := filepath.Join(cleanDir, base)
	if filepath.Dir(full) != cleanDir {
		return "", fmt.Errorf("localengine: table %q resolves outside data directory", tableName)
	}
	return full, nil
}

func decodeJSONLRow(line []byte) (map[string]any, error) {
	dec := json.NewDecoder(bytes.NewReader(line))
	dec.UseNumber()
	var raw map[string]any
	if err := dec.Decode(&raw); err != nil {
		return nil, err
	}
	return convertJSONNumbers(raw).(map[string]any), nil
}

func convertJSONNumbers(v any) any {
	switch x := v.(type) {
	case json.Number:
		s := x.String()
		if !strings.ContainsAny(s, ".eE") {
			if i, err := strconv.ParseInt(s, 10, 64); err == nil {
				return i
			}
			if u, err := strconv.ParseUint(s, 10, 64); err == nil {
				return u
			}
		}
		if f, err := strconv.ParseFloat(s, 64); err == nil {
			return f
		}
		return s
	case map[string]any:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = convertJSONNumbers(val)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, val := range x {
			out[i] = convertJSONNumbers(val)
		}
		return out
	default:
		return v
	}
}

func normalizeStoredValue(v any) any {
	switch x := v.(type) {
	case uint8:
		return int64(x)
	case uint16:
		return int64(x)
	case uint32:
		return int64(x)
	case int:
		return int64(x)
	case int8:
		return int64(x)
	case int16:
		return int64(x)
	case int32:
		return int64(x)
	case float32:
		return float64(x)
	case []string:
		out := make([]any, len(x))
		for i, s := range x {
			out[i] = s
		}
		return out
	case map[string]string:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = val
		}
		return out
	case map[string]int64:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = val
		}
		return out
	case map[string]float64:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = val
		}
		return out
	default:
		return v
	}
}

// EngineName returns [tracedb.EngineLocalFallback] ("local_fallback").
func (e *Engine) EngineName() string {
	return tracedb.EngineLocalFallback
}

// Database returns the session database configured for this engine.
func (e *Engine) Database() string {
	return e.database
}

// Databases returns the single session database owned by this engine.
func (e *Engine) Databases() []string {
	return []string{e.database}
}

// Tables returns schema metadata for all tables in db.
func (e *Engine) Tables(db string) []tracedb.TableInfo {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if db != "" && !strings.EqualFold(db, e.database) {
		return nil
	}
	out := make([]tracedb.TableInfo, 0, len(e.schemas))
	for _, info := range e.schemas {
		m := info
		cols := make([]tracedb.Column, len(info.Columns))
		copy(cols, info.Columns)
		m.Columns = cols
		out = append(out, m)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// Close marks the engine closed.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.closed = true
	return nil
}

// Exec executes supported DDL (`CREATE DATABASE`, `CREATE TABLE`) and
// ingestion (`INSERT INTO <table> (<cols>) VALUES ...` or `FORMAT JSONEachRow`)
// statements on the local fallback engine.
func (e *Engine) Exec(ctx context.Context, sql string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	trimmed := strings.TrimSpace(sql)
	if trimmed == "" {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return errors.New("localengine: engine closed")
	}

	upper := strings.ToUpper(trimmed)
	switch {
	case strings.HasPrefix(upper, "CREATE DATABASE"):
		return nil
	case strings.HasPrefix(upper, "CREATE TABLE"):
		return e.execCreateTableLocked(trimmed)
	case strings.HasPrefix(upper, "INSERT INTO"):
		return e.execInsertLocked(trimmed)
	default:
		return fmt.Errorf("%w: Exec does not support statement %q", tracedb.ErrUnsupportedLocalSQL, firstWords(trimmed, 3))
	}
}

func (e *Engine) execCreateTableLocked(sql string) error {
	toks, err := tokenizeSQL(sql)
	if err != nil {
		return err
	}
	i := 2 // past CREATE TABLE
	if i+2 < len(toks) && toks[i].upper == "IF" && toks[i+1].upper == "NOT" && toks[i+2].upper == "EXISTS" {
		i += 3
	}
	tbl, nextI, err := parseTableName(toks, i, e.database)
	if err != nil {
		return err
	}
	key := strings.ToLower(tbl)
	if _, exists := e.schemas[key]; exists {
		return nil
	}
	var cols []tracedb.Column
	if nextI < len(toks) && toks[nextI].kind == tokLParen {
		depth := 0
		end := -1
		for j := nextI; j < len(toks); j++ {
			if toks[j].kind == tokLParen {
				depth++
			} else if toks[j].kind == tokRParen {
				depth--
				if depth == 0 {
					end = j
					break
				}
			}
		}
		if end > nextI+1 {
			parts := splitTopLevelComma(toks[nextI+1 : end])
			for _, p := range parts {
				if len(p) >= 2 && (p[0].kind == tokWord || p[0].kind == tokQuotedIdent) {
					colName := p[0].val
					typeEnd := len(p)
					for k := 1; k < len(p); k++ {
						if p[k].kind == tokWord && (p[k].upper == "DEFAULT" || p[k].upper == "CODEC" || p[k].upper == "MATERIALIZED" || p[k].upper == "COMMENT") {
							typeEnd = k
							break
						}
					}
					cols = append(cols, tracedb.Column{
						Name: colName,
						Type: joinRawTokens(p[1:typeEnd]),
					})
				}
			}
		}
	}
	e.schemas[key] = tracedb.TableInfo{
		Database: e.database,
		Name:     tbl,
		Engine:   "MergeTree",
		Columns:  cols,
	}
	if _, ok := e.tables[key]; !ok {
		e.tables[key] = nil
	}
	return nil
}

func (e *Engine) execInsertLocked(sql string) error {
	// Support FORMAT JSONEachRow\n...
	if idx := strings.Index(strings.ToUpper(sql), "FORMAT JSONEACHROW"); idx >= 0 {
		header := strings.TrimSpace(sql[:idx])
		body := strings.TrimSpace(sql[idx+len("FORMAT JSONEACHROW"):])
		toks, err := tokenizeSQL(header)
		if err != nil {
			return err
		}
		if len(toks) < 3 {
			return errors.New("localengine: malformed INSERT")
		}
		tbl, _, err := parseTableName(toks, 2, e.database)
		if err != nil {
			return err
		}
		var rows []map[string]any
		for _, line := range strings.Split(body, "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			row, err := decodeJSONLRow([]byte(line))
			if err != nil {
				return fmt.Errorf("localengine: decode JSONEachRow: %w", err)
			}
			rows = append(rows, row)
		}
		return e.appendRowsLocked(tbl, rows)
	}

	toks, err := tokenizeSQL(sql)
	if err != nil {
		return err
	}
	if len(toks) > 0 && toks[len(toks)-1].kind == tokSemicolon {
		toks = toks[:len(toks)-1]
	}
	if len(toks) < 4 || toks[0].upper != "INSERT" || toks[1].upper != "INTO" {
		return errors.New("localengine: malformed INSERT statement")
	}
	tbl, i, err := parseTableName(toks, 2, e.database)
	if err != nil {
		return err
	}
	var cols []string
	if i < len(toks) && toks[i].kind == tokLParen {
		i++
		for i < len(toks) && toks[i].kind != tokRParen {
			if toks[i].kind == tokWord || toks[i].kind == tokQuotedIdent {
				cols = append(cols, toks[i].val)
			}
			i++
			if i < len(toks) && toks[i].kind == tokComma {
				i++
			}
		}
		if i >= len(toks) || toks[i].kind != tokRParen {
			return errors.New("localengine: unterminated INSERT column list")
		}
		i++
	} else if schema, ok := e.schemas[strings.ToLower(tbl)]; ok {
		for _, c := range schema.Columns {
			cols = append(cols, c.Name)
		}
	}
	if i >= len(toks) || toks[i].kind != tokWord || toks[i].upper != "VALUES" {
		return fmt.Errorf("%w: INSERT requires VALUES or FORMAT JSONEachRow", tracedb.ErrUnsupportedLocalSQL)
	}
	i++

	var rows []map[string]any
	for i < len(toks) {
		if toks[i].kind != tokLParen {
			return fmt.Errorf("localengine: expected '(' in VALUES, got %q", toks[i].raw)
		}
		i++
		var vals []any
		for i < len(toks) && toks[i].kind != tokRParen {
			v, nextI, err := parseInsertValue(toks, i)
			if err != nil {
				return err
			}
			vals = append(vals, v)
			i = nextI
			if i < len(toks) && toks[i].kind == tokComma {
				i++
			}
		}
		if i >= len(toks) || toks[i].kind != tokRParen {
			return errors.New("localengine: unterminated VALUES tuple")
		}
		i++
		if len(cols) > 0 && len(vals) != len(cols) {
			return fmt.Errorf("localengine: INSERT values count %d != column count %d", len(vals), len(cols))
		}
		row := make(map[string]any, len(vals))
		for idx, val := range vals {
			row[cols[idx]] = val
		}
		rows = append(rows, row)
		if i < len(toks) && toks[i].kind == tokComma {
			i++
		}
	}
	return e.appendRowsLocked(tbl, rows)
}

func parseInsertValue(toks []sqlToken, i int) (any, int, error) {
	if i >= len(toks) {
		return nil, i, errors.New("localengine: unexpected end of VALUES")
	}
	tok := toks[i]
	switch tok.kind {
	case tokLBracket:
		// Array literal: [v1, v2, ...]
		i++
		var arr []any
		for i < len(toks) && toks[i].kind != tokRBracket {
			elem, nextI, err := parseInsertValue(toks, i)
			if err != nil {
				return nil, nextI, err
			}
			arr = append(arr, elem)
			i = nextI
			if i < len(toks) && toks[i].kind == tokComma {
				i++
			}
		}
		if i >= len(toks) || toks[i].kind != tokRBracket {
			return nil, i, errors.New("localengine: unterminated array literal")
		}
		if arr == nil {
			arr = []any{}
		}
		return arr, i + 1, nil
	case tokLBrace:
		// Map literal: {'k': v, ...}
		i++
		m := make(map[string]any)
		for i < len(toks) && toks[i].kind != tokRBrace {
			kVal, nextI, err := parseInsertValue(toks, i)
			if err != nil {
				return nil, nextI, err
			}
			i = nextI
			if i >= len(toks) || toks[i].kind != tokColon {
				return nil, i, errors.New("localengine: expected ':' in map literal")
			}
			i++
			vVal, nextI, err := parseInsertValue(toks, i)
			if err != nil {
				return nil, nextI, err
			}
			m[fmt.Sprint(kVal)] = vVal
			i = nextI
			if i < len(toks) && toks[i].kind == tokComma {
				i++
			}
		}
		if i >= len(toks) || toks[i].kind != tokRBrace {
			return nil, i, errors.New("localengine: unterminated map literal")
		}
		return m, i + 1, nil
	default:
		return parseLiteralToken(tok), i + 1, nil
	}
}

func (e *Engine) appendRowsLocked(table string, rows []map[string]any) error {
	if len(rows) == 0 {
		return nil
	}
	key := strings.ToLower(strings.TrimSpace(table))
	info, ok := e.schemas[key]
	if !ok {
		return fmt.Errorf("localengine: unknown table %q", table)
	}
	copied := make([]map[string]any, 0, len(rows))
	var buf bytes.Buffer
	for _, r := range rows {
		c := cloneRow(r)
		copied = append(copied, c)
		if e.dataDir != "" {
			line, err := json.Marshal(c)
			if err != nil {
				return fmt.Errorf("localengine: marshal row: %w", err)
			}
			buf.Write(line)
			buf.WriteByte('\n')
		}
	}
	if e.dataDir != "" {
		path, err := e.tableFilePath(info.Name)
		if err != nil {
			return err
		}
		f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return fmt.Errorf("localengine: open %s: %w", path, err)
		}
		if _, err := f.Write(buf.Bytes()); err != nil {
			_ = f.Close()
			return fmt.Errorf("localengine: append %s: %w", path, err)
		}
		if err := f.Sync(); err != nil {
			_ = f.Close()
			return fmt.Errorf("localengine: sync %s: %w", path, err)
		}
		if err := f.Close(); err != nil {
			return fmt.Errorf("localengine: close %s: %w", path, err)
		}
	}
	e.tables[key] = append(e.tables[key], copied...)
	return nil
}

// Query validates sql against [tracedb.ValidateQuery], binds any {name:Type}
// parameters, and executes supported read-only queries with strict fail-closed
// semantics, returning [tracedb.ErrUnsupportedLocalSQL] on any unsupported
// ClickHouse SQL construct.
func (e *Engine) Query(ctx context.Context, sql string, params map[string]tracedb.Param) (*tracedb.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := tracedb.ValidateQuery(sql, e.database); err != nil {
		return nil, err
	}
	boundSQL := sql
	if len(params) > 0 || strings.ContainsRune(sql, '{') {
		var err error
		boundSQL, err = tracedb.BindParams(sql, params)
		if err != nil {
			return nil, err
		}
		if err := tracedb.ValidateQuery(boundSQL, e.database); err != nil {
			return nil, err
		}
	}
	tokens, err := tokenizeSQL(boundSQL)
	if err != nil {
		return nil, err
	}
	if len(tokens) > 0 && tokens[len(tokens)-1].kind == tokSemicolon {
		tokens = tokens[:len(tokens)-1]
	}
	if len(tokens) == 0 {
		return nil, errors.New("localengine: empty query")
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed {
		return nil, errors.New("localengine: engine closed")
	}

	switch tokens[0].upper {
	case "DESCRIBE":
		return e.execDescribe(ctx, tokens[1:])
	case "EXPLAIN":
		if len(tokens) < 3 || tokens[1].upper != "ESTIMATE" {
			return nil, fmt.Errorf("%w: only EXPLAIN ESTIMATE is supported", tracedb.ErrUnsupportedLocalSQL)
		}
		return e.execExplainEstimate(ctx, tokens[2:])
	case "SELECT", "WITH":
		return e.execSelectOrWith(ctx, tokens, nil)
	default:
		return nil, fmt.Errorf("%w: unsupported statement %q", tracedb.ErrUnsupportedLocalSQL, tokens[0].raw)
	}
}

// --- Pure-Go Fail-Closed ClickHouse SQL Subset Executor ---

type selectItem struct {
	star    bool
	rawExpr string
	alias   string
	aggFunc string // "", "COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "ANY"
	aggArg  string
	aggStar bool
	colName string
	litVal  any
	hasLit  bool
}

type joinClause struct {
	joinType  string // "INNER" or "LEFT"
	tableName string
	alias     string
	leftCol   string
	rightCol  string
}

type orderItem struct {
	col  string
	desc bool
}

type parsedSelect struct {
	items     []selectItem
	fromTable string
	fromAlias string
	joins     []joinClause
	whereToks []sqlToken
	groupBy   []string
	orderBy   []orderItem
	limit     int // -1 means unset
	offset    int
}

func (e *Engine) execDescribe(ctx context.Context, tokens []sqlToken) (*tracedb.Result, error) {
	cols := []tracedb.Column{
		{Name: "name", Type: "String"},
		{Name: "type", Type: "String"},
		{Name: "default_type", Type: "String"},
		{Name: "default_expression", Type: "String"},
		{Name: "comment", Type: "String"},
	}
	if len(tokens) == 0 {
		return nil, errors.New("localengine: empty DESCRIBE target")
	}
	// DESCRIBE (<select>)
	if tokens[0].kind == tokLParen && tokens[len(tokens)-1].kind == tokRParen {
		inner := tokens[1 : len(tokens)-1]
		ctes, mainToks, err := e.evalCTEs(ctx, inner)
		if err != nil {
			return nil, err
		}
		ps, err := parseSelect(mainToks, e.database)
		if err != nil {
			return nil, err
		}
		colTypes := e.resolveTableColumnTypes(ps)
		rows := make([][]any, 0)
		for _, it := range ps.items {
			if it.star {
				if info, ok := e.schemas[strings.ToLower(ps.fromTable)]; ok {
					for _, c := range info.Columns {
						rows = append(rows, []any{c.Name, c.Type, "", "", ""})
					}
				} else if cteRows, ok := ctes[strings.ToLower(ps.fromTable)]; ok && len(cteRows) > 0 {
					var names []string
					for k := range cteRows[0] {
						names = append(names, k)
					}
					sort.Strings(names)
					for _, k := range names {
						rows = append(rows, []any{k, inferClickHouseType(cteRows[0][k]), "", "", ""})
					}
				}
				continue
			}
			name := it.outputName()
			chType := "String"
			switch it.aggFunc {
			case "COUNT":
				chType = "UInt64"
			case "SUM", "AVG", "MEDIAN":
				chType = "Float64"
			case "MIN", "MAX", "ANY":
				if t, ok := colTypes[strings.ToLower(stripTablePrefix(it.aggArg))]; ok {
					chType = t
				} else {
					chType = "Float64"
				}
			default:
				if it.hasLit {
					chType = inferClickHouseType(it.litVal)
				} else if t, ok := colTypes[strings.ToLower(stripTablePrefix(it.colName))]; ok {
					chType = t
				}
			}
			rows = append(rows, []any{name, chType, "", "", ""})
		}
		return &tracedb.Result{Columns: cols, Rows: rows}, nil
	}

	// DESCRIBE [TABLE] <tbl>
	i := 0
	if tokens[i].kind == tokWord && tokens[i].upper == "TABLE" {
		i++
	}
	tbl, nextI, err := parseTableName(tokens, i, e.database)
	if err != nil {
		return nil, err
	}
	if nextI != len(tokens) {
		return nil, fmt.Errorf("%w: unexpected tokens in DESCRIBE", tracedb.ErrUnsupportedLocalSQL)
	}
	info, ok := e.schemas[strings.ToLower(tbl)]
	if !ok {
		return nil, fmt.Errorf("localengine: table %q does not exist in database %q", tbl, e.database)
	}
	rows := make([][]any, 0, len(info.Columns))
	for _, c := range info.Columns {
		rows = append(rows, []any{c.Name, c.Type, "", "", ""})
	}
	return &tracedb.Result{Columns: cols, Rows: rows}, nil
}

func (e *Engine) execExplainEstimate(ctx context.Context, tokens []sqlToken) (*tracedb.Result, error) {
	ctes, mainToks, err := e.evalCTEs(ctx, tokens)
	if err != nil {
		return nil, err
	}
	ps, err := parseSelect(mainToks, e.database)
	if err != nil {
		return nil, err
	}
	sourceRows, err := e.loadSourceRows(ps.fromTable, ctes)
	if err != nil {
		return nil, err
	}
	rowCount := uint64(len(sourceRows))
	marks := uint64(0)
	parts := uint64(0)
	if rowCount > 0 {
		marks = (rowCount + 8191) / 8192
		if marks < 1 {
			marks = 1
		}
		parts = 1
	}
	return &tracedb.Result{
		Columns: []tracedb.Column{
			{Name: "database", Type: "String"},
			{Name: "table", Type: "String"},
			{Name: "parts", Type: "UInt64"},
			{Name: "rows", Type: "UInt64"},
			{Name: "marks", Type: "UInt64"},
		},
		Rows: [][]any{
			{e.database, ps.fromTable, parts, rowCount, marks},
		},
	}, nil
}

func (e *Engine) evalCTEs(ctx context.Context, tokens []sqlToken) (map[string][]map[string]any, []sqlToken, error) {
	ctes := make(map[string][]map[string]any)
	if len(tokens) == 0 || tokens[0].kind != tokWord || tokens[0].upper != "WITH" {
		return ctes, tokens, nil
	}
	i := 1
	for i < len(tokens) {
		if tokens[i].kind != tokWord && tokens[i].kind != tokQuotedIdent {
			return nil, nil, fmt.Errorf("%w: expected CTE name, got %q", tracedb.ErrUnsupportedLocalSQL, tokens[i].raw)
		}
		cteName := strings.ToLower(tokens[i].val)
		i++
		if i >= len(tokens) || tokens[i].kind != tokWord || tokens[i].upper != "AS" {
			return nil, nil, fmt.Errorf("%w: expected AS after CTE %q", tracedb.ErrUnsupportedLocalSQL, cteName)
		}
		i++
		if i >= len(tokens) || tokens[i].kind != tokLParen {
			return nil, nil, fmt.Errorf("%w: expected '(' after CTE %q AS", tracedb.ErrUnsupportedLocalSQL, cteName)
		}
		start := i + 1
		depth := 0
		end := -1
		for j := i; j < len(tokens); j++ {
			if tokens[j].kind == tokLParen {
				depth++
			} else if tokens[j].kind == tokRParen {
				depth--
				if depth == 0 {
					end = j
					break
				}
			}
		}
		if end < 0 {
			return nil, nil, errors.New("localengine: unterminated CTE")
		}
		res, err := e.execSelectOrWith(ctx, tokens[start:end], ctes)
		if err != nil {
			return nil, nil, err
		}
		cteRows := make([]map[string]any, len(res.Rows))
		for rIdx, row := range res.Rows {
			m := make(map[string]any, len(res.Columns))
			for cIdx, col := range res.Columns {
				if cIdx < len(row) {
					m[col.Name] = row[cIdx]
				}
			}
			cteRows[rIdx] = m
		}
		ctes[cteName] = cteRows
		i = end + 1
		if i < len(tokens) && tokens[i].kind == tokComma {
			i++
			continue
		}
		break
	}
	return ctes, tokens[i:], nil
}

func (e *Engine) execSelectOrWith(ctx context.Context, tokens []sqlToken, parentCTEs map[string][]map[string]any) (*tracedb.Result, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ctes := make(map[string][]map[string]any, len(parentCTEs))
	for k, v := range parentCTEs {
		ctes[k] = v
	}
	localCTEs, mainToks, err := e.evalCTEs(ctx, tokens)
	if err != nil {
		return nil, err
	}
	for k, v := range localCTEs {
		ctes[k] = v
	}

	ps, err := parseSelect(mainToks, e.database)
	if err != nil {
		return nil, err
	}

	var working []map[string]any
	if ps.fromTable == "" {
		working = []map[string]any{{}}
	} else {
		baseRows, err := e.loadSourceRows(ps.fromTable, ctes)
		if err != nil {
			return nil, err
		}
		working = make([]map[string]any, 0, len(baseRows))
		for _, r := range baseRows {
			working = append(working, scopeRow(r, ps.fromTable, ps.fromAlias))
		}
		for _, jc := range ps.joins {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			rightRows, err := e.loadSourceRows(jc.tableName, ctes)
			if err != nil {
				return nil, err
			}
			var joined []map[string]any
			for _, left := range working {
				matched := false
				lVal, _ := lookupField(left, jc.leftCol)
				for _, rr := range rightRows {
					rScoped := scopeRow(rr, jc.tableName, jc.alias)
					rVal, _ := lookupField(rScoped, jc.rightCol)
					if compareValues(lVal, rVal) == 0 && lVal != nil && rVal != nil {
						joined = append(joined, mergeRows(left, rScoped))
						matched = true
					}
				}
				if !matched && jc.joinType == "LEFT" {
					joined = append(joined, cloneRow(left))
				}
			}
			working = joined
		}
	}

	if len(ps.whereToks) > 0 {
		expr, err := parseBoolExpr(ps.whereToks)
		if err != nil {
			return nil, err
		}
		filtered := make([]map[string]any, 0, len(working))
		for _, r := range working {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			ok, err := expr.eval(r)
			if err != nil {
				return nil, err
			}
			if ok {
				filtered = append(filtered, r)
			}
		}
		working = filtered
	}

	hasAgg := len(ps.groupBy) > 0
	for _, it := range ps.items {
		if it.aggFunc != "" {
			hasAgg = true
			break
		}
	}

	var projected []map[string]any
	var outCols []tracedb.Column
	colTypes := e.resolveTableColumnTypes(ps)

	if hasAgg {
		projected, outCols, err = e.executeAggregate(ctx, ps, working, colTypes)
		if err != nil {
			return nil, err
		}
	} else {
		projected, outCols = e.executeProjection(ps, working, colTypes)
	}

	if len(ps.orderBy) > 0 {
		sort.SliceStable(projected, func(i, j int) bool {
			for _, ob := range ps.orderBy {
				vi, _ := lookupField(projected[i], ob.col)
				vj, _ := lookupField(projected[j], ob.col)
				cmp := compareValues(vi, vj)
				if cmp != 0 {
					if ob.desc {
						return cmp > 0
					}
					return cmp < 0
				}
			}
			return false
		})
	}

	if ps.offset > 0 {
		if ps.offset >= len(projected) {
			projected = nil
		} else {
			projected = projected[ps.offset:]
		}
	}
	if ps.limit >= 0 && len(projected) > ps.limit {
		projected = projected[:ps.limit]
	}

	outRows := make([][]any, len(projected))
	for rIdx, m := range projected {
		row := make([]any, len(outCols))
		for cIdx, col := range outCols {
			row[cIdx] = m[col.Name]
		}
		outRows[rIdx] = row
	}
	if outCols == nil {
		outCols = []tracedb.Column{}
	}
	return &tracedb.Result{
		Columns: outCols,
		Rows:    outRows,
	}, nil
}

func (e *Engine) loadSourceRows(tableName string, ctes map[string][]map[string]any) ([]map[string]any, error) {
	key := strings.ToLower(tableName)
	if rows, ok := ctes[key]; ok {
		return rows, nil
	}
	rows, ok := e.tables[key]
	if !ok {
		return nil, fmt.Errorf("localengine: table %q does not exist in database %q", tableName, e.database)
	}
	return rows, nil
}

func (e *Engine) resolveTableColumnTypes(ps *parsedSelect) map[string]string {
	m := make(map[string]string)
	addTable := func(name string) {
		if info, ok := e.schemas[strings.ToLower(name)]; ok {
			for _, c := range info.Columns {
				m[strings.ToLower(c.Name)] = c.Type
			}
		}
	}
	if ps.fromTable != "" {
		addTable(ps.fromTable)
	}
	for _, jc := range ps.joins {
		addTable(jc.tableName)
	}
	return m
}

func (e *Engine) executeProjection(ps *parsedSelect, working []map[string]any, colTypes map[string]string) ([]map[string]any, []tracedb.Column) {
	var outCols []tracedb.Column
	var starCols []string
	hasStar := false
	for _, it := range ps.items {
		if it.star {
			hasStar = true
			if info, ok := e.schemas[strings.ToLower(ps.fromTable)]; ok {
				for _, c := range info.Columns {
					starCols = append(starCols, c.Name)
					outCols = append(outCols, c)
				}
			} else if len(working) > 0 {
				for k := range working[0] {
					if !strings.Contains(k, ".") {
						starCols = append(starCols, k)
					}
				}
				sort.Strings(starCols)
				for _, k := range starCols {
					outCols = append(outCols, tracedb.Column{Name: k, Type: inferClickHouseType(working[0][k])})
				}
			}
		} else {
			name := it.outputName()
			chType := "String"
			if it.hasLit {
				chType = inferClickHouseType(it.litVal)
			} else if t, ok := colTypes[strings.ToLower(stripTablePrefix(it.colName))]; ok {
				chType = t
			}
			outCols = append(outCols, tracedb.Column{Name: name, Type: chType})
		}
	}

	out := make([]map[string]any, 0, len(working))
	for _, r := range working {
		row := make(map[string]any, len(outCols))
		for _, it := range ps.items {
			if it.star {
				if hasStar && len(starCols) > 0 {
					for _, col := range starCols {
						if val, ok := lookupField(r, col); ok {
							row[col] = val
						} else {
							row[col] = nil
						}
					}
				} else {
					for k, v := range r {
						if !strings.Contains(k, ".") {
							row[k] = v
						}
					}
				}
				continue
			}
			name := it.outputName()
			if it.hasLit {
				row[name] = it.litVal
			} else {
				val, _ := lookupField(r, it.colName)
				row[name] = val
			}
		}
		out = append(out, row)
	}
	return out, outCols
}

func (e *Engine) executeAggregate(ctx context.Context, ps *parsedSelect, working []map[string]any, colTypes map[string]string) ([]map[string]any, []tracedb.Column, error) {
	type groupBucket struct {
		keyVals map[string]any
		rows    []map[string]any
	}
	buckets := make(map[string]*groupBucket)
	var order []string

	if len(ps.groupBy) == 0 {
		buckets[""] = &groupBucket{keyVals: map[string]any{}, rows: working}
		order = []string{""}
	} else {
		for _, r := range working {
			if err := ctx.Err(); err != nil {
				return nil, nil, err
			}
			keyParts := make([]string, len(ps.groupBy))
			keyVals := make(map[string]any, len(ps.groupBy))
			for idx, col := range ps.groupBy {
				v, _ := lookupField(r, col)
				keyVals[col] = v
				keyVals[stripTablePrefix(col)] = v
				keyParts[idx] = fmt.Sprintf("%T:%v", v, v)
			}
			gk := strings.Join(keyParts, "\x00")
			b, ok := buckets[gk]
			if !ok {
				b = &groupBucket{keyVals: keyVals}
				buckets[gk] = b
				order = append(order, gk)
			}
			b.rows = append(b.rows, r)
		}
	}

	outCols := make([]tracedb.Column, 0, len(ps.items))
	for _, it := range ps.items {
		name := it.outputName()
		chType := "String"
		switch it.aggFunc {
		case "COUNT":
			chType = "UInt64"
		case "SUM", "AVG", "MEDIAN":
			chType = "Float64"
		case "MIN", "MAX", "ANY":
			if t, ok := colTypes[strings.ToLower(stripTablePrefix(it.aggArg))]; ok {
				chType = t
			} else {
				chType = "Float64"
			}
		default:
			if t, ok := colTypes[strings.ToLower(stripTablePrefix(it.colName))]; ok {
				chType = t
			}
		}
		outCols = append(outCols, tracedb.Column{Name: name, Type: chType})
	}

	out := make([]map[string]any, 0, len(order))
	for _, gk := range order {
		b := buckets[gk]
		row := make(map[string]any, len(ps.items))
		for _, it := range ps.items {
			name := it.outputName()
			var val any
			if it.aggFunc != "" {
				val = evalAggregate(it.aggFunc, it.aggArg, it.aggStar, b.rows)
			} else if it.hasLit {
				val = it.litVal
			} else {
				if v, ok := b.keyVals[it.colName]; ok {
					val = v
				} else if v, ok := b.keyVals[stripTablePrefix(it.colName)]; ok {
					val = v
				} else if len(b.rows) > 0 {
					val, _ = lookupField(b.rows[0], it.colName)
				}
			}
			row[name] = val
		}
		out = append(out, row)
	}
	return out, outCols, nil
}

func evalAggregate(fn, arg string, star bool, rows []map[string]any) any {
	switch fn {
	case "COUNT":
		if star || arg == "" || arg == "*" {
			return uint64(len(rows))
		}
		var n uint64
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok && v != nil {
				n++
			}
		}
		return n
	case "SUM":
		var sum float64
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok {
				if f, ok := asFloat64(v); ok {
					sum += f
				}
			}
		}
		return sum
	case "AVG":
		var sum float64
		var count int
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok {
				if f, ok := asFloat64(v); ok {
					sum += f
					count++
				}
			}
		}
		if count == 0 {
			return 0.0
		}
		return sum / float64(count)
	case "MEDIAN":
		vals := make([]float64, 0, len(rows))
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok {
				if f, ok := asFloat64(v); ok {
					vals = append(vals, f)
				}
			}
		}
		if len(vals) == 0 {
			return 0.0
		}
		sort.Float64s(vals)
		mid := len(vals) / 2
		if len(vals)%2 == 1 {
			return vals[mid]
		}
		return (vals[mid-1] + vals[mid]) / 2.0
	case "MIN":
		var best any
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok && v != nil {
				if best == nil || compareValues(v, best) < 0 {
					best = v
				}
			}
		}
		return best
	case "MAX":
		var best any
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok && v != nil {
				if best == nil || compareValues(v, best) > 0 {
					best = v
				}
			}
		}
		return best
	case "ANY":
		for _, r := range rows {
			if v, ok := lookupField(r, arg); ok && v != nil {
				return v
			}
		}
		return nil
	default:
		return nil
	}
}

func (it selectItem) outputName() string {
	if it.alias != "" {
		return it.alias
	}
	if it.aggFunc != "" {
		return it.rawExpr
	}
	if it.colName != "" {
		return stripTablePrefix(it.colName)
	}
	return it.rawExpr
}

// --- SQL Tokenizer & Fail-Closed Subset Parser ---

type tokenKind int

const (
	tokWord tokenKind = iota
	tokQuotedIdent
	tokString
	tokNumber
	tokLParen
	tokRParen
	tokLBracket
	tokRBracket
	tokLBrace
	tokRBrace
	tokColon
	tokComma
	tokDot
	tokSemicolon
	tokOperator
)

type sqlToken struct {
	kind  tokenKind
	raw   string
	val   string
	upper string
}

func tokenizeSQL(input string) ([]sqlToken, error) {
	var tokens []sqlToken
	n := len(input)
	i := 0
	for i < n {
		ch := input[i]
		if unicode.IsSpace(rune(ch)) {
			i++
			continue
		}
		if ch == '-' && i+1 < n && input[i+1] == '-' {
			i += 2
			for i < n && input[i] != '\n' {
				i++
			}
			continue
		}
		if ch == '/' && i+1 < n && input[i+1] == '*' {
			i += 2
			depth := 1
			for i+1 < n && depth > 0 {
				if input[i] == '/' && input[i+1] == '*' {
					depth++
					i += 2
					continue
				}
				if input[i] == '*' && input[i+1] == '/' {
					depth--
					i += 2
					continue
				}
				i++
			}
			if depth != 0 {
				return nil, errors.New("localengine: unterminated block comment")
			}
			continue
		}
		if ch == '\'' {
			start := i
			i++
			var sb strings.Builder
			closed := false
			for i < n {
				if input[i] == '\\' && i+1 < n {
					switch input[i+1] {
					case 'n':
						sb.WriteByte('\n')
					case 'r':
						sb.WriteByte('\r')
					case 't':
						sb.WriteByte('\t')
					case '0':
						sb.WriteByte(0)
					default:
						sb.WriteByte(input[i+1])
					}
					i += 2
					continue
				}
				if input[i] == '\'' {
					if i+1 < n && input[i+1] == '\'' {
						sb.WriteByte('\'')
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				sb.WriteByte(input[i])
				i++
			}
			if !closed {
				return nil, errors.New("localengine: unterminated string literal")
			}
			tokens = append(tokens, sqlToken{kind: tokString, raw: input[start:i], val: sb.String()})
			continue
		}
		if ch == '`' || ch == '"' {
			quote := ch
			start := i
			i++
			var sb strings.Builder
			closed := false
			for i < n {
				if input[i] == '\\' && i+1 < n {
					sb.WriteByte(input[i+1])
					i += 2
					continue
				}
				if input[i] == quote {
					if i+1 < n && input[i+1] == quote {
						sb.WriteByte(quote)
						i += 2
						continue
					}
					i++
					closed = true
					break
				}
				sb.WriteByte(input[i])
				i++
			}
			if !closed {
				return nil, errors.New("localengine: unterminated quoted identifier")
			}
			s := sb.String()
			tokens = append(tokens, sqlToken{kind: tokQuotedIdent, raw: input[start:i], val: s, upper: strings.ToUpper(s)})
			continue
		}
		switch ch {
		case '(':
			tokens = append(tokens, sqlToken{kind: tokLParen, raw: "(", val: "("})
			i++
			continue
		case ')':
			tokens = append(tokens, sqlToken{kind: tokRParen, raw: ")", val: ")"})
			i++
			continue
		case '[':
			tokens = append(tokens, sqlToken{kind: tokLBracket, raw: "[", val: "["})
			i++
			continue
		case ']':
			tokens = append(tokens, sqlToken{kind: tokRBracket, raw: "]", val: "]"})
			i++
			continue
		case '{':
			tokens = append(tokens, sqlToken{kind: tokLBrace, raw: "{", val: "{"})
			i++
			continue
		case '}':
			tokens = append(tokens, sqlToken{kind: tokRBrace, raw: "}", val: "}"})
			i++
			continue
		case ':':
			if i+1 < n && input[i+1] == ':' {
				tokens = append(tokens, sqlToken{kind: tokOperator, raw: "::", val: "::"})
				i += 2
				continue
			}
			tokens = append(tokens, sqlToken{kind: tokColon, raw: ":", val: ":"})
			i++
			continue
		case ',':
			tokens = append(tokens, sqlToken{kind: tokComma, raw: ",", val: ","})
			i++
			continue
		case '.':
			tokens = append(tokens, sqlToken{kind: tokDot, raw: ".", val: "."})
			i++
			continue
		case ';':
			tokens = append(tokens, sqlToken{kind: tokSemicolon, raw: ";", val: ";"})
			i++
			continue
		}
		// Numbers (including negative numbers after operators/punctuation/keywords)
		if (ch >= '0' && ch <= '9') || (ch == '-' && i+1 < n && input[i+1] >= '0' && input[i+1] <= '9' && canPrecedeUnaryMinus(tokens)) {
			start := i
			if ch == '-' {
				i++
			}
			for i < n && input[i] >= '0' && input[i] <= '9' {
				i++
			}
			if i < n && input[i] == '.' && i+1 < n && input[i+1] >= '0' && input[i+1] <= '9' {
				i++
				for i < n && input[i] >= '0' && input[i] <= '9' {
					i++
				}
			}
			if i < n && (input[i] == 'e' || input[i] == 'E') {
				j := i + 1
				if j < n && (input[j] == '+' || input[j] == '-') {
					j++
				}
				if j < n && input[j] >= '0' && input[j] <= '9' {
					i = j
					for i < n && input[i] >= '0' && input[i] <= '9' {
						i++
					}
				}
			}
			raw := input[start:i]
			tokens = append(tokens, sqlToken{kind: tokNumber, raw: raw, val: raw})
			continue
		}
		if isIdentStart(ch) {
			start := i
			i++
			for i < n && isIdentPart(input[i]) {
				i++
			}
			raw := input[start:i]
			tokens = append(tokens, sqlToken{kind: tokWord, raw: raw, val: raw, upper: strings.ToUpper(raw)})
			continue
		}
		if i+1 < n {
			two := input[i : i+2]
			switch two {
			case "!=", "<>", "<=", ">=", "||", "&&":
				tokens = append(tokens, sqlToken{kind: tokOperator, raw: two, val: two})
				i += 2
				continue
			}
		}
		raw := input[i : i+1]
		tokens = append(tokens, sqlToken{kind: tokOperator, raw: raw, val: raw})
		i++
	}
	return tokens, nil
}

func canPrecedeUnaryMinus(tokens []sqlToken) bool {
	if len(tokens) == 0 {
		return true
	}
	prev := tokens[len(tokens)-1]
	switch prev.kind {
	case tokOperator, tokLParen, tokLBracket, tokColon, tokComma:
		return true
	case tokWord:
		switch prev.upper {
		case "SELECT", "WHERE", "AND", "OR", "NOT", "HAVING", "LIMIT", "OFFSET", "BY", "ON", "VALUES":
			return true
		}
	}
	return false
}

func isIdentStart(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'
}

func isIdentPart(c byte) bool {
	return isIdentStart(c) || (c >= '0' && c <= '9')
}

func isClauseBoundary(upper string) bool {
	switch upper {
	case "WHERE", "GROUP", "ORDER", "LIMIT", "OFFSET", "HAVING", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "CROSS", "ON", "USING", "UNION", "EXCEPT", "INTERSECT", "WINDOW", "PREWHERE", "FINAL", "SAMPLE", "ARRAY":
		return true
	}
	return false
}

// rejectUnsupportedLocalTokens enforces fail-closed semantics on Engine:
// any ClickHouse SQL construct that cannot be evaluated with exact ClickHouse
// semantics is refused upfront with tracedb.ErrUnsupportedLocalSQL.
func rejectUnsupportedLocalTokens(tokens []sqlToken) error {
	for i, tok := range tokens {
		if tok.kind == tokOperator {
			switch tok.val {
			case "::":
				return fmt.Errorf("%w: type cast operator '::'", tracedb.ErrUnsupportedLocalSQL)
			case "+", "-", "/", "%", "||", "&", "|", "^", "~":
				return fmt.Errorf("%w: arithmetic/expression operator %q", tracedb.ErrUnsupportedLocalSQL, tok.val)
			case "*":
				isSelectStar := i > 0 && tokens[i-1].kind == tokWord && tokens[i-1].upper == "SELECT"
				isCommaStar := i > 0 && tokens[i-1].kind == tokComma
				isCountStar := i >= 2 && tokens[i-1].kind == tokLParen && tokens[i-2].kind == tokWord && tokens[i-2].upper == "COUNT"
				if !isSelectStar && !isCommaStar && !isCountStar {
					return fmt.Errorf("%w: multiplication/arithmetic operator '*'", tracedb.ErrUnsupportedLocalSQL)
				}
			}
			continue
		}
		if tok.kind == tokLParen && i+1 < len(tokens) && tokens[i+1].kind == tokWord {
			nextUpper := tokens[i+1].upper
			if nextUpper == "SELECT" || nextUpper == "WITH" {
				return fmt.Errorf("%w: subqueries '(%s ...)' are not supported", tracedb.ErrUnsupportedLocalSQL, nextUpper)
			}
		}
		if tok.kind != tokWord {
			continue
		}
		switch tok.upper {
		case "HAVING", "UNION", "INTERSECT", "EXCEPT", "DISTINCT",
			"WINDOW", "PREWHERE", "SAMPLE", "FINAL", "QUALIFY",
			"ROLLUP", "CUBE", "TOTALS", "CASE", "WHEN", "CAST",
			"ARRAY", "FORMAT", "RIGHT", "FULL", "CROSS", "USING",
			"ASOF", "PASTE", "GLOBAL", "FETCH", "TIES", "BETWEEN":
			return fmt.Errorf("%w: unsupported clause/keyword %s", tracedb.ErrUnsupportedLocalSQL, tok.upper)
		case "OVER":
			return fmt.Errorf("%w: window functions (OVER (...)) are not supported", tracedb.ErrUnsupportedLocalSQL)
		case "ALL":
			return fmt.Errorf("%w: unsupported modifier ALL", tracedb.ErrUnsupportedLocalSQL)
		case "ANY":
			if i+1 >= len(tokens) || tokens[i+1].kind != tokLParen {
				return fmt.Errorf("%w: unsupported modifier ANY", tracedb.ErrUnsupportedLocalSQL)
			}
		}
	}
	return nil
}

func parseSelect(tokens []sqlToken, allowedDB string) (*parsedSelect, error) {
	if len(tokens) == 0 || tokens[0].kind != tokWord || tokens[0].upper != "SELECT" {
		return nil, fmt.Errorf("%w: expected SELECT", tracedb.ErrUnsupportedLocalSQL)
	}
	if err := rejectUnsupportedLocalTokens(tokens); err != nil {
		return nil, err
	}
	ps := &parsedSelect{limit: -1}
	i := 1

	selectEnd := findTopLevelClause(tokens, i, "FROM", "WHERE", "GROUP", "HAVING", "ORDER", "LIMIT")
	items, err := parseSelectItems(tokens[i:selectEnd])
	if err != nil {
		return nil, err
	}
	ps.items = items
	i = selectEnd

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "FROM" {
		i++
		if i < len(tokens) && tokens[i].kind == tokLParen {
			return nil, fmt.Errorf("%w: subquery in FROM", tracedb.ErrUnsupportedLocalSQL)
		}
		tbl, nextI, err := parseTableName(tokens, i, allowedDB)
		if err != nil {
			return nil, err
		}
		ps.fromTable = tbl
		i = nextI
		if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "AS" && i+1 < len(tokens) {
			ps.fromAlias = tokens[i+1].val
			i += 2
		} else if i < len(tokens) && (tokens[i].kind == tokWord || tokens[i].kind == tokQuotedIdent) && !isClauseBoundary(tokens[i].upper) {
			ps.fromAlias = tokens[i].val
			i++
		}
	}

	// At most one verified equijoin.
	for i < len(tokens) {
		jType := ""
		if tokens[i].kind == tokWord && tokens[i].upper == "JOIN" {
			jType = "INNER"
			i++
		} else if tokens[i].kind == tokWord && (tokens[i].upper == "INNER" || tokens[i].upper == "LEFT") && i+1 < len(tokens) {
			jType = tokens[i].upper
			i++
			if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "OUTER" {
				i++
			}
			if i >= len(tokens) || tokens[i].kind != tokWord || tokens[i].upper != "JOIN" {
				return nil, fmt.Errorf("%w: expected JOIN after %s", tracedb.ErrUnsupportedLocalSQL, jType)
			}
			i++
		} else {
			break
		}
		if len(ps.joins) >= 1 {
			return nil, fmt.Errorf("%w: multi-table joins beyond a single equijoin are not supported", tracedb.ErrUnsupportedLocalSQL)
		}
		if i < len(tokens) && tokens[i].kind == tokLParen {
			return nil, fmt.Errorf("%w: subquery in JOIN", tracedb.ErrUnsupportedLocalSQL)
		}
		tbl, nextI, err := parseTableName(tokens, i, allowedDB)
		if err != nil {
			return nil, err
		}
		i = nextI
		alias := ""
		if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "AS" && i+1 < len(tokens) {
			alias = tokens[i+1].val
			i += 2
		} else if i < len(tokens) && (tokens[i].kind == tokWord || tokens[i].kind == tokQuotedIdent) && !isClauseBoundary(tokens[i].upper) {
			alias = tokens[i].val
			i++
		}
		if i >= len(tokens) || tokens[i].kind != tokWord || tokens[i].upper != "ON" {
			return nil, fmt.Errorf("%w: JOIN requires ON <left> = <right>", tracedb.ErrUnsupportedLocalSQL)
		}
		i++
		leftCol, nextI, err := parseColumnRef(tokens, i)
		if err != nil {
			return nil, fmt.Errorf("%w: %v", tracedb.ErrUnsupportedLocalSQL, err)
		}
		i = nextI
		if i >= len(tokens) || tokens[i].kind != tokOperator || tokens[i].val != "=" {
			return nil, fmt.Errorf("%w: JOIN ON only supports exact equality (=)", tracedb.ErrUnsupportedLocalSQL)
		}
		i++
		rightCol, nextI, err := parseColumnRef(tokens, i)
		if err != nil {
			return nil, fmt.Errorf("%w: %v", tracedb.ErrUnsupportedLocalSQL, err)
		}
		i = nextI
		if i < len(tokens) && tokens[i].kind == tokWord && (tokens[i].upper == "AND" || tokens[i].upper == "OR") {
			return nil, fmt.Errorf("%w: compound JOIN ON predicates are not supported", tracedb.ErrUnsupportedLocalSQL)
		}
		ps.joins = append(ps.joins, joinClause{
			joinType:  jType,
			tableName: tbl,
			alias:     alias,
			leftCol:   leftCol,
			rightCol:  rightCol,
		})
	}

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "WHERE" {
		i++
		end := findTopLevelClause(tokens, i, "GROUP", "HAVING", "ORDER", "LIMIT")
		if end == i {
			return nil, fmt.Errorf("%w: empty WHERE clause", tracedb.ErrUnsupportedLocalSQL)
		}
		ps.whereToks = tokens[i:end]
		i = end
	}

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "GROUP" {
		i++
		if i >= len(tokens) || tokens[i].kind != tokWord || tokens[i].upper != "BY" {
			return nil, fmt.Errorf("%w: expected BY after GROUP", tracedb.ErrUnsupportedLocalSQL)
		}
		i++
		end := findTopLevelClause(tokens, i, "HAVING", "ORDER", "LIMIT")
		cols, err := parseColumnList(tokens[i:end])
		if err != nil {
			return nil, err
		}
		if len(cols) == 0 {
			return nil, fmt.Errorf("%w: empty GROUP BY clause", tracedb.ErrUnsupportedLocalSQL)
		}
		ps.groupBy = cols
		i = end
	}

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "HAVING" {
		return nil, fmt.Errorf("%w: HAVING clause is not supported", tracedb.ErrUnsupportedLocalSQL)
	}

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "ORDER" {
		i++
		if i >= len(tokens) || tokens[i].kind != tokWord || tokens[i].upper != "BY" {
			return nil, fmt.Errorf("%w: expected BY after ORDER", tracedb.ErrUnsupportedLocalSQL)
		}
		i++
		end := findTopLevelClause(tokens, i, "LIMIT")
		items, err := parseOrderBy(tokens[i:end])
		if err != nil {
			return nil, err
		}
		if len(items) == 0 {
			return nil, fmt.Errorf("%w: empty ORDER BY clause", tracedb.ErrUnsupportedLocalSQL)
		}
		ps.orderBy = items
		i = end
	}

	if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "LIMIT" {
		i++
		if i >= len(tokens) || tokens[i].kind != tokNumber {
			return nil, fmt.Errorf("%w: expected integer after LIMIT", tracedb.ErrUnsupportedLocalSQL)
		}
		n, err := strconv.Atoi(tokens[i].val)
		if err != nil || n < 0 {
			return nil, fmt.Errorf("%w: invalid LIMIT %q", tracedb.ErrUnsupportedLocalSQL, tokens[i].val)
		}
		ps.limit = n
		i++
		if i < len(tokens) && tokens[i].kind == tokWord && tokens[i].upper == "OFFSET" {
			i++
			if i >= len(tokens) || tokens[i].kind != tokNumber {
				return nil, fmt.Errorf("%w: expected integer after OFFSET", tracedb.ErrUnsupportedLocalSQL)
			}
			off, err := strconv.Atoi(tokens[i].val)
			if err != nil || off < 0 {
				return nil, fmt.Errorf("%w: invalid OFFSET %q", tracedb.ErrUnsupportedLocalSQL, tokens[i].val)
			}
			ps.offset = off
			i++
		}
	}

	if i < len(tokens) {
		return nil, fmt.Errorf("%w: unexpected trailing clause/token %q", tracedb.ErrUnsupportedLocalSQL, tokens[i].raw)
	}
	return ps, nil
}

func findTopLevelClause(tokens []sqlToken, start int, keywords ...string) int {
	kwSet := make(map[string]struct{}, len(keywords))
	for _, k := range keywords {
		kwSet[k] = struct{}{}
	}
	depth := 0
	for i := start; i < len(tokens); i++ {
		switch tokens[i].kind {
		case tokLParen:
			depth++
		case tokRParen:
			depth--
		case tokWord:
			if depth == 0 {
				if _, ok := kwSet[tokens[i].upper]; ok {
					return i
				}
			}
		}
	}
	return len(tokens)
}

func parseTableName(tokens []sqlToken, i int, allowedDB string) (string, int, error) {
	if i >= len(tokens) {
		return "", i, errors.New("localengine: missing table name")
	}
	first := tokens[i]
	if first.kind == tokQuotedIdent && first.upper == "AGENTS.ROOT" {
		return tracedb.AgentsRootTable, i + 1, nil
	}
	if i+2 < len(tokens) && tokens[i+1].kind == tokDot {
		second := tokens[i+2]
		if first.upper == "AGENTS" && second.upper == "ROOT" {
			return tracedb.AgentsRootTable, i + 3, nil
		}
		if !strings.EqualFold(first.val, allowedDB) {
			return "", i, fmt.Errorf("localengine: cross-database access %s.%s forbidden", first.val, second.val)
		}
		if i+4 < len(tokens) && second.upper == "AGENTS" && tokens[i+3].kind == tokDot && tokens[i+4].upper == "ROOT" {
			return tracedb.AgentsRootTable, i + 5, nil
		}
		if err := validateTableName(second.val); err != nil {
			return "", i, err
		}
		return second.val, i + 3, nil
	}
	if err := validateTableName(first.val); err != nil {
		return "", i, err
	}
	return first.val, i + 1, nil
}

func parseSelectItems(tokens []sqlToken) ([]selectItem, error) {
	if len(tokens) == 0 {
		return nil, errors.New("localengine: empty SELECT projection")
	}
	parts := splitTopLevelComma(tokens)
	items := make([]selectItem, 0, len(parts))
	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		it, err := parseOneSelectItem(p)
		if err != nil {
			return nil, err
		}
		items = append(items, it)
	}
	return items, nil
}

func parseOneSelectItem(tokens []sqlToken) (selectItem, error) {
	alias := ""
	exprToks := tokens
	if len(tokens) >= 3 && tokens[len(tokens)-2].kind == tokWord && tokens[len(tokens)-2].upper == "AS" {
		alias = tokens[len(tokens)-1].val
		exprToks = tokens[:len(tokens)-2]
	} else if len(tokens) >= 2 && (tokens[len(tokens)-1].kind == tokWord || tokens[len(tokens)-1].kind == tokQuotedIdent) &&
		tokens[len(tokens)-2].kind != tokDot && tokens[len(tokens)-2].kind != tokOperator && tokens[len(tokens)-2].kind != tokLParen {
		prevKind := tokens[len(tokens)-2].kind
		if prevKind == tokRParen || prevKind == tokWord || prevKind == tokQuotedIdent || prevKind == tokNumber || prevKind == tokString {
			alias = tokens[len(tokens)-1].val
			exprToks = tokens[:len(tokens)-1]
		}
	}

	raw := joinRawTokens(exprToks)
	if len(exprToks) == 1 && exprToks[0].kind == tokOperator && exprToks[0].val == "*" {
		return selectItem{star: true, rawExpr: "*"}, nil
	}
	if len(exprToks) == 1 && (exprToks[0].kind == tokNumber || exprToks[0].kind == tokString) {
		val := parseLiteralToken(exprToks[0])
		return selectItem{rawExpr: raw, alias: alias, litVal: val, hasLit: true}, nil
	}
	if len(exprToks) == 1 && exprToks[0].kind == tokWord && (exprToks[0].upper == "TRUE" || exprToks[0].upper == "FALSE") {
		return selectItem{rawExpr: raw, alias: alias, litVal: exprToks[0].upper == "TRUE", hasLit: true}, nil
	}

	if len(exprToks) >= 3 && (exprToks[0].kind == tokWord || exprToks[0].kind == tokQuotedIdent) && exprToks[1].kind == tokLParen {
		fn := exprToks[0].upper
		switch fn {
		case "COUNT", "SUM", "AVG", "MIN", "MAX", "MEDIAN", "ANY":
			if exprToks[len(exprToks)-1].kind != tokRParen {
				return selectItem{}, fmt.Errorf("%w: unsupported expression %q", tracedb.ErrUnsupportedLocalSQL, raw)
			}
			depth := 0
			for j := 1; j < len(exprToks); j++ {
				if exprToks[j].kind == tokLParen {
					depth++
				} else if exprToks[j].kind == tokRParen {
					depth--
					if depth == 0 && j != len(exprToks)-1 {
						return selectItem{}, fmt.Errorf("%w: unsupported expression %q", tracedb.ErrUnsupportedLocalSQL, raw)
					}
				}
			}
			inner := exprToks[2 : len(exprToks)-1]
			if len(inner) == 0 {
				if fn != "COUNT" {
					return selectItem{}, fmt.Errorf("%w: %s() requires a column argument", tracedb.ErrUnsupportedLocalSQL, fn)
				}
				return selectItem{rawExpr: raw, alias: alias, aggFunc: fn, aggStar: true}, nil
			}
			if len(inner) == 1 && inner[0].kind == tokOperator && inner[0].val == "*" {
				if fn != "COUNT" {
					return selectItem{}, fmt.Errorf("%w: %s(*) is not supported", tracedb.ErrUnsupportedLocalSQL, fn)
				}
				return selectItem{rawExpr: raw, alias: alias, aggFunc: fn, aggStar: true, aggArg: "*"}, nil
			}
			col, nextI, err := parseColumnRef(inner, 0)
			if err != nil || nextI != len(inner) {
				return selectItem{}, fmt.Errorf("%w: unsupported aggregate argument in %q", tracedb.ErrUnsupportedLocalSQL, raw)
			}
			return selectItem{rawExpr: raw, alias: alias, aggFunc: fn, aggArg: col}, nil
		default:
			return selectItem{}, fmt.Errorf("%w: function %s() is not supported by local_fallback", tracedb.ErrUnsupportedLocalSQL, exprToks[0].val)
		}
	}

	col, nextI, err := parseColumnRef(exprToks, 0)
	if err == nil && nextI == len(exprToks) {
		return selectItem{rawExpr: raw, alias: alias, colName: col}, nil
	}
	return selectItem{}, fmt.Errorf("%w: unsupported SELECT expression %q", tracedb.ErrUnsupportedLocalSQL, raw)
}

func parseColumnRef(tokens []sqlToken, i int) (string, int, error) {
	if i >= len(tokens) || (tokens[i].kind != tokWord && tokens[i].kind != tokQuotedIdent) {
		return "", i, errors.New("localengine: expected column identifier")
	}
	name := tokens[i].val
	i++
	for i+1 < len(tokens) && tokens[i].kind == tokDot && (tokens[i+1].kind == tokWord || tokens[i+1].kind == tokQuotedIdent) {
		name += "." + tokens[i+1].val
		i += 2
	}
	return name, i, nil
}

func parseColumnList(tokens []sqlToken) ([]string, error) {
	parts := splitTopLevelComma(tokens)
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		col, nextI, err := parseColumnRef(p, 0)
		if err != nil || nextI != len(p) {
			return nil, fmt.Errorf("%w: unsupported GROUP BY expression %q", tracedb.ErrUnsupportedLocalSQL, joinRawTokens(p))
		}
		out = append(out, col)
	}
	return out, nil
}

func parseOrderBy(tokens []sqlToken) ([]orderItem, error) {
	parts := splitTopLevelComma(tokens)
	out := make([]orderItem, 0, len(parts))
	for _, p := range parts {
		if len(p) == 0 {
			continue
		}
		col, nextI, err := parseColumnRef(p, 0)
		if err != nil {
			return nil, fmt.Errorf("%w: unsupported ORDER BY expression %q", tracedb.ErrUnsupportedLocalSQL, joinRawTokens(p))
		}
		desc := false
		if nextI < len(p) && p[nextI].kind == tokWord {
			if p[nextI].upper == "DESC" {
				desc = true
				nextI++
			} else if p[nextI].upper == "ASC" {
				nextI++
			} else {
				return nil, fmt.Errorf("%w: unexpected ORDER BY modifier %q", tracedb.ErrUnsupportedLocalSQL, p[nextI].raw)
			}
		}
		if nextI < len(p) {
			return nil, fmt.Errorf("%w: unsupported ORDER BY expression %q", tracedb.ErrUnsupportedLocalSQL, joinRawTokens(p))
		}
		out = append(out, orderItem{col: col, desc: desc})
	}
	return out, nil
}

func splitTopLevelComma(tokens []sqlToken) [][]sqlToken {
	var parts [][]sqlToken
	depth := 0
	start := 0
	for i, tok := range tokens {
		switch tok.kind {
		case tokLParen:
			depth++
		case tokRParen:
			depth--
		case tokComma:
			if depth == 0 {
				parts = append(parts, tokens[start:i])
				start = i + 1
			}
		}
	}
	parts = append(parts, tokens[start:])
	return parts
}

func joinRawTokens(tokens []sqlToken) string {
	var sb strings.Builder
	for i, t := range tokens {
		if i > 0 && t.kind != tokRParen && t.kind != tokComma && t.kind != tokDot && tokens[i-1].kind != tokLParen && tokens[i-1].kind != tokDot {
			sb.WriteByte(' ')
		}
		sb.WriteString(t.raw)
	}
	return sb.String()
}

// --- Boolean expression evaluator for WHERE ---

type boolExpr interface {
	eval(row map[string]any) (bool, error)
}

type exprParser struct {
	toks []sqlToken
	pos  int
}

func parseBoolExpr(tokens []sqlToken) (boolExpr, error) {
	p := &exprParser{toks: tokens}
	e, err := p.parseOr()
	if err != nil {
		return nil, err
	}
	if p.pos < len(p.toks) {
		return nil, fmt.Errorf("%w: unexpected token %q in WHERE", tracedb.ErrUnsupportedLocalSQL, p.toks[p.pos].raw)
	}
	return e, nil
}

type orExpr struct{ left, right boolExpr }

func (e orExpr) eval(r map[string]any) (bool, error) {
	lv, err := e.left.eval(r)
	if err != nil || lv {
		return lv, err
	}
	return e.right.eval(r)
}

type andExpr struct{ left, right boolExpr }

func (e andExpr) eval(r map[string]any) (bool, error) {
	lv, err := e.left.eval(r)
	if err != nil || !lv {
		return false, err
	}
	return e.right.eval(r)
}

type notExpr struct{ inner boolExpr }

func (e notExpr) eval(r map[string]any) (bool, error) {
	v, err := e.inner.eval(r)
	return !v, err
}

type cmpExpr struct {
	col      string
	op       string
	rhs      any
	rhsIsCol bool
	rhsCol   string
}

func (e cmpExpr) eval(r map[string]any) (bool, error) {
	lv, _ := lookupField(r, e.col)
	rv := e.rhs
	if e.rhsIsCol {
		rv, _ = lookupField(r, e.rhsCol)
	}
	switch e.op {
	case "IS_NULL":
		return lv == nil, nil
	case "IS_NOT_NULL":
		return lv != nil, nil
	case "LIKE", "ILIKE", "NOT_LIKE", "NOT_ILIKE":
		if lv == nil {
			return false, nil
		}
		ls := fmt.Sprint(lv)
		pat := fmt.Sprint(rv)
		ci := e.op == "ILIKE" || e.op == "NOT_ILIKE"
		matched := sqlLikeMatch(ls, pat, ci)
		if strings.HasPrefix(e.op, "NOT_") {
			return !matched, nil
		}
		return matched, nil
	case "IN", "NOT_IN":
		list, _ := rv.([]any)
		found := false
		for _, item := range list {
			if compareValues(lv, item) == 0 {
				found = true
				break
			}
		}
		if e.op == "NOT_IN" {
			return !found, nil
		}
		return found, nil
	default:
		if lv == nil || rv == nil {
			if e.op == "!=" || e.op == "<>" {
				return lv != rv, nil
			}
			return false, nil
		}
		c := compareValues(lv, rv)
		switch e.op {
		case "=":
			return c == 0, nil
		case "!=", "<>":
			return c != 0, nil
		case "<":
			return c < 0, nil
		case "<=":
			return c <= 0, nil
		case ">":
			return c > 0, nil
		case ">=":
			return c >= 0, nil
		default:
			return false, fmt.Errorf("%w: operator %q", tracedb.ErrUnsupportedLocalSQL, e.op)
		}
	}
}

func (p *exprParser) parseOr() (boolExpr, error) {
	left, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for p.pos < len(p.toks) && p.toks[p.pos].kind == tokWord && p.toks[p.pos].upper == "OR" {
		p.pos++
		right, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		left = orExpr{left: left, right: right}
	}
	return left, nil
}

func (p *exprParser) parseAnd() (boolExpr, error) {
	left, err := p.parseNot()
	if err != nil {
		return nil, err
	}
	for p.pos < len(p.toks) && p.toks[p.pos].kind == tokWord && p.toks[p.pos].upper == "AND" {
		p.pos++
		right, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		left = andExpr{left: left, right: right}
	}
	return left, nil
}

func (p *exprParser) parseNot() (boolExpr, error) {
	if p.pos < len(p.toks) && p.toks[p.pos].kind == tokWord && p.toks[p.pos].upper == "NOT" {
		p.pos++
		inner, err := p.parseNot()
		if err != nil {
			return nil, err
		}
		return notExpr{inner: inner}, nil
	}
	return p.parsePrimary()
}

func (p *exprParser) parsePrimary() (boolExpr, error) {
	if p.pos >= len(p.toks) {
		return nil, errors.New("localengine: unexpected end of WHERE expression")
	}
	if p.toks[p.pos].kind == tokLParen {
		p.pos++
		inner, err := p.parseOr()
		if err != nil {
			return nil, err
		}
		if p.pos >= len(p.toks) || p.toks[p.pos].kind != tokRParen {
			return nil, errors.New("localengine: missing ')' in WHERE expression")
		}
		p.pos++
		return inner, nil
	}

	col, nextPos, err := parseColumnRef(p.toks, p.pos)
	if err != nil {
		return nil, fmt.Errorf("%w: unsupported WHERE expression near %q", tracedb.ErrUnsupportedLocalSQL, p.toks[p.pos].raw)
	}
	if nextPos < len(p.toks) && p.toks[nextPos].kind == tokLParen {
		return nil, fmt.Errorf("%w: function %s() in WHERE is not supported", tracedb.ErrUnsupportedLocalSQL, col)
	}
	p.pos = nextPos
	if p.pos >= len(p.toks) {
		return cmpExpr{col: col, op: "=", rhs: true}, nil
	}

	tok := p.toks[p.pos]
	if tok.kind == tokWord && tok.upper == "IS" {
		p.pos++
		neg := false
		if p.pos < len(p.toks) && p.toks[p.pos].kind == tokWord && p.toks[p.pos].upper == "NOT" {
			neg = true
			p.pos++
		}
		if p.pos >= len(p.toks) || p.toks[p.pos].kind != tokWord || p.toks[p.pos].upper != "NULL" {
			return nil, errors.New("localengine: expected NULL after IS")
		}
		p.pos++
		if neg {
			return cmpExpr{col: col, op: "IS_NOT_NULL"}, nil
		}
		return cmpExpr{col: col, op: "IS_NULL"}, nil
	}

	neg := false
	if tok.kind == tokWord && tok.upper == "NOT" {
		neg = true
		p.pos++
		if p.pos >= len(p.toks) {
			return nil, errors.New("localengine: unexpected end after NOT")
		}
		tok = p.toks[p.pos]
	}

	if tok.kind == tokWord && (tok.upper == "LIKE" || tok.upper == "ILIKE") {
		op := tok.upper
		if neg {
			op = "NOT_" + op
		}
		p.pos++
		if p.pos >= len(p.toks) || p.toks[p.pos].kind != tokString {
			return nil, errors.New("localengine: LIKE requires string literal")
		}
		pat := p.toks[p.pos].val
		p.pos++
		return cmpExpr{col: col, op: op, rhs: pat}, nil
	}

	if tok.kind == tokWord && tok.upper == "IN" {
		op := "IN"
		if neg {
			op = "NOT_IN"
		}
		p.pos++
		if p.pos >= len(p.toks) || (p.toks[p.pos].kind != tokLParen && p.toks[p.pos].kind != tokLBracket) {
			return nil, errors.New("localengine: IN requires parenthesized or bracketed value list")
		}
		closeKind := tokRParen
		if p.toks[p.pos].kind == tokLBracket {
			closeKind = tokRBracket
		}
		p.pos++
		var vals []any
		for p.pos < len(p.toks) && p.toks[p.pos].kind != closeKind {
			vals = append(vals, parseLiteralToken(p.toks[p.pos]))
			p.pos++
			if p.pos < len(p.toks) && p.toks[p.pos].kind == tokComma {
				p.pos++
			}
		}
		if p.pos >= len(p.toks) || p.toks[p.pos].kind != closeKind {
			return nil, errors.New("localengine: unterminated IN (...)")
		}
		p.pos++
		return cmpExpr{col: col, op: op, rhs: vals}, nil
	}

	if neg {
		return nil, fmt.Errorf("localengine: unexpected NOT before %q", tok.raw)
	}

	if tok.kind == tokOperator {
		switch tok.val {
		case "=", "!=", "<>", "<", "<=", ">", ">=":
			op := tok.val
			p.pos++
			if p.pos >= len(p.toks) {
				return nil, fmt.Errorf("localengine: missing RHS after %s", op)
			}
			rhsTok := p.toks[p.pos]
			if rhsTok.kind == tokString || rhsTok.kind == tokNumber || (rhsTok.kind == tokWord && (rhsTok.upper == "TRUE" || rhsTok.upper == "FALSE" || rhsTok.upper == "NULL")) {
				val := parseLiteralToken(rhsTok)
				p.pos++
				return cmpExpr{col: col, op: op, rhs: val}, nil
			}
			rhsCol, nextPos, err := parseColumnRef(p.toks, p.pos)
			if err != nil {
				return nil, fmt.Errorf("%w: unsupported RHS near %q", tracedb.ErrUnsupportedLocalSQL, p.toks[p.pos].raw)
			}
			if nextPos < len(p.toks) && p.toks[nextPos].kind == tokLParen {
				return nil, fmt.Errorf("%w: function %s() in WHERE is not supported", tracedb.ErrUnsupportedLocalSQL, rhsCol)
			}
			p.pos = nextPos
			return cmpExpr{col: col, op: op, rhsIsCol: true, rhsCol: rhsCol}, nil
		}
	}

	if tok.kind == tokWord && (tok.upper == "AND" || tok.upper == "OR") || tok.kind == tokRParen {
		return cmpExpr{col: col, op: "=", rhs: true}, nil
	}

	return nil, fmt.Errorf("%w: unexpected token %q in WHERE condition", tracedb.ErrUnsupportedLocalSQL, tok.raw)
}

func parseLiteralToken(tok sqlToken) any {
	switch tok.kind {
	case tokString:
		return tok.val
	case tokNumber:
		if !strings.ContainsAny(tok.val, ".eE") {
			if i, err := strconv.ParseInt(tok.val, 10, 64); err == nil {
				return i
			}
			if u, err := strconv.ParseUint(tok.val, 10, 64); err == nil {
				return u
			}
		}
		if f, err := strconv.ParseFloat(tok.val, 64); err == nil {
			return f
		}
		return tok.val
	case tokWord:
		switch tok.upper {
		case "TRUE":
			return true
		case "FALSE":
			return false
		case "NULL":
			return nil
		}
	}
	return tok.val
}

// --- Value comparison & row helpers ---

func scopeRow(row map[string]any, tableName, alias string) map[string]any {
	out := make(map[string]any, len(row)*2)
	for k, v := range row {
		out[k] = v
		if tableName != "" {
			out[tableName+"."+k] = v
		}
		if alias != "" {
			out[alias+"."+k] = v
		}
	}
	return out
}

func mergeRows(a, b map[string]any) map[string]any {
	out := make(map[string]any, len(a)+len(b))
	for k, v := range a {
		out[k] = v
	}
	for k, v := range b {
		out[k] = v
	}
	return out
}

func cloneRow(r map[string]any) map[string]any {
	out := make(map[string]any, len(r))
	for k, v := range r {
		out[k] = v
	}
	return out
}

func lookupField(row map[string]any, name string) (any, bool) {
	if v, ok := row[name]; ok {
		return v, true
	}
	lower := strings.ToLower(name)
	for k, v := range row {
		if strings.ToLower(k) == lower {
			return v, true
		}
	}
	if stripped := stripTablePrefix(name); stripped != name {
		if v, ok := row[stripped]; ok {
			return v, true
		}
		sl := strings.ToLower(stripped)
		for k, v := range row {
			if strings.ToLower(k) == sl {
				return v, true
			}
		}
	}
	return nil, false
}

func stripTablePrefix(col string) string {
	if idx := strings.LastIndexByte(col, '.'); idx >= 0 {
		return col[idx+1:]
	}
	return col
}

func asInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int8:
		return int64(x), true
	case int16:
		return int64(x), true
	case int32:
		return int64(x), true
	case int64:
		return x, true
	case uint8:
		return int64(x), true
	case uint16:
		return int64(x), true
	case uint32:
		return int64(x), true
	case uint64:
		if x <= math.MaxInt64 {
			return int64(x), true
		}
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	case json.Number:
		if i, err := strconv.ParseInt(x.String(), 10, 64); err == nil {
			return i, true
		}
	}
	return 0, false
}

func asFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int8:
		return float64(x), true
	case int16:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint:
		return float64(x), true
	case uint8:
		return float64(x), true
	case uint16:
		return float64(x), true
	case uint32:
		return float64(x), true
	case uint64:
		return float64(x), true
	case json.Number:
		if f, err := strconv.ParseFloat(x.String(), 64); err == nil {
			return f, true
		}
	}
	return 0, false
}

func compareValues(a, b any) int {
	if a == nil && b == nil {
		return 0
	}
	if a == nil {
		return -1
	}
	if b == nil {
		return 1
	}
	if ai, okA := asInt64(a); okA {
		if bi, okB := asInt64(b); okB {
			switch {
			case ai < bi:
				return -1
			case ai > bi:
				return 1
			default:
				return 0
			}
		}
	}
	if af, okA := asFloat64(a); okA {
		if bf, okB := asFloat64(b); okB {
			switch {
			case af < bf:
				return -1
			case af > bf:
				return 1
			default:
				return 0
			}
		}
	}
	return strings.Compare(fmt.Sprint(a), fmt.Sprint(b))
}

func inferClickHouseType(v any) string {
	switch v.(type) {
	case int, int8, int16, int32, int64:
		return "Int64"
	case uint, uint8, uint16, uint32, uint64:
		return "UInt64"
	case float32, float64:
		return "Float64"
	case bool:
		return "Bool"
	case []string, []any:
		return "Array(String)"
	default:
		return "String"
	}
}

func sqlLikeMatch(text, pattern string, caseInsensitive bool) bool {
	if caseInsensitive {
		text = strings.ToLower(text)
		pattern = strings.ToLower(pattern)
	}
	t := []rune(text)
	p := []rune(pattern)
	ti, pi := 0, 0
	starIdx, matchIdx := -1, 0
	for ti < len(t) {
		if pi < len(p) && (p[pi] == '_' || p[pi] == t[ti]) {
			ti++
			pi++
		} else if pi < len(p) && p[pi] == '%' {
			starIdx = pi
			matchIdx = ti
			pi++
		} else if starIdx != -1 {
			pi = starIdx + 1
			matchIdx++
			ti = matchIdx
		} else {
			return false
		}
	}
	for pi < len(p) && p[pi] == '%' {
		pi++
	}
	return pi == len(p)
}

func firstWords(s string, max int) string {
	fields := strings.Fields(s)
	if len(fields) > max {
		fields = fields[:max]
	}
	return strings.Join(fields, " ")
}
