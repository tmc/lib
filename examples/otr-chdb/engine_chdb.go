//go:build chdb

package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/chdb-io/chdb-go/v2/chdb"
)

// ChDBEngine executes ClickHouse SQL through embedded libchdb via
// github.com/chdb-io/chdb-go/v2.
//
// WARNING: libchdb installs and modifies process-wide signal handlers during
// session initialization. Run -tags chdb builds ONLY in dedicated offline
// analysis processes; NEVER load libchdb inside a CUDA, SGLang, or GPU
// serving/training process.
type ChDBEngine struct {
	sess *chdb.Session
	db   string
}

func openEngine(dbPath, database string) (Engine, error) {
	return NewChDBEngine(dbPath, database)
}

// NewChDBEngine opens a chdb.Session and creates the session database and
// ClickStack OTel + telemetry-review schema.
func NewChDBEngine(dbPath, database string) (*ChDBEngine, error) {
	if database == "" {
		database = DefaultDatabase
	}
	var (
		sess *chdb.Session
		err  error
	)
	if dbPath != "" {
		sess, err = chdb.NewSession(dbPath)
	} else {
		sess, err = chdb.NewSession()
	}
	if err != nil {
		return nil, fmt.Errorf("open chdb session: %w", err)
	}
	e := &ChDBEngine{sess: sess, db: database}
	for _, ddl := range SchemaDDL(database) {
		if err := e.execRaw(ddl); err != nil {
			sess.Close()
			return nil, fmt.Errorf("init schema: %w", err)
		}
	}
	return e, nil
}

func (e *ChDBEngine) BackendName() string { return "chdb" }
func (e *ChDBEngine) Database() string    { return e.db }
func (e *ChDBEngine) Close() error {
	if e.sess != nil {
		e.sess.Close()
	}
	return nil
}

func (e *ChDBEngine) execRaw(sql string) error {
	res, err := e.sess.Query(sql)
	if err != nil {
		return err
	}
	if res != nil {
		defer res.Free()
		if rerr := res.Error(); rerr != nil {
			return rerr
		}
	}
	return nil
}

// LoadDataset inserts all ten dataset tables into chDB using JSONEachRow.
func (e *ChDBEngine) LoadDataset(_ context.Context, ds *Dataset) error {
	if ds == nil {
		return nil
	}
	if err := insertJSONEachRow(e, "otel_traces", ds.Spans); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "otel_logs", ds.Logs); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "receipts", ds.Receipts); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "attempts", ds.Attempts); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "probe_cells", ds.ProbeCells); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "hypotheses", ds.Hypotheses); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "AGENTS.ROOT", ds.AgentsRoot); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "advise_findings", ds.AdviseFindings); err != nil {
		return err
	}
	if err := insertJSONEachRow(e, "advise_outcomes", ds.AdviseOutcomes); err != nil {
		return err
	}
	return insertJSONEachRow(e, "advise_feedback", ds.AdviseFeedback)
}

func insertJSONEachRow[T any](e *ChDBEngine, table string, rows []T) error {
	if len(rows) == 0 {
		return nil
	}
	var buf bytes.Buffer
	fmt.Fprintf(&buf, "INSERT INTO %s.%s FORMAT JSONEachRow\n", quoteIdent(e.db), quoteIdent(table))
	enc := json.NewEncoder(&buf)
	for _, r := range rows {
		if err := enc.Encode(r); err != nil {
			return fmt.Errorf("encode %s row: %w", table, err)
		}
	}
	return e.execRaw(buf.String())
}

// ListDatabases returns the session database.
func (e *ChDBEngine) ListDatabases(_ context.Context) (*ListDatabasesResponse, error) {
	return &ListDatabasesResponse{Databases: []string{e.db}}, nil
}

// ListTables lists tables in the session database with filtering and pagination.
func (e *ChDBEngine) ListTables(_ context.Context, req ListTablesRequest) (*ListTablesResponse, error) {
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

	schemas := TableSchemas()
	var matched []TableEntry
	for _, ts := range schemas {
		if req.Like != "" && !sqlLikeMatch(ts.Name, req.Like) {
			continue
		}
		if req.NotLike != "" && sqlLikeMatch(ts.Name, req.NotLike) {
			continue
		}
		entry := TableEntry{
			Database: e.db,
			Name:     ts.Name,
			Engine:   ts.Engine,
			Comment:  ts.Comment,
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
	nextToken := ""
	if end < total {
		nextToken = base64.RawURLEncoding.EncodeToString([]byte(strconv.Itoa(end)))
	}
	return &ListTablesResponse{
		Database:      e.db,
		Tables:        matched[offset:end],
		NextPageToken: nextToken,
		TotalTables:   total,
	}, nil
}

type chJSONResponse struct {
	Meta []struct {
		Name string `json:"name"`
		Type string `json:"type"`
	} `json:"meta"`
	Data []map[string]any `json:"data"`
	Rows int              `json:"rows"`
}

// RunQuery validates the query against the read-only policy and executes it
// inside chDB with restricted read-only ClickHouse settings.
func (e *ChDBEngine) RunQuery(_ context.Context, req RunQueryRequest) (*RunQueryResponse, error) {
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
	if err := ValidateQuery(sqlText, e.db); err != nil {
		return nil, err
	}

	sqlText = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(sqlText), ";"))
	lim := DefaultQueryLimits()
	if req.Limit > 0 && req.Limit < lim.MaxResultRows {
		lim.MaxResultRows = req.Limit
	}
	// Run with session database selected and strict read-only ClickHouse settings.
	fullSQL := fmt.Sprintf(
		"%s SETTINGS readonly = 1, max_execution_time = %d, max_memory_usage = %d, max_result_rows = %d, allow_ddl = 0, allow_introspection_functions = 0, output_format_json_quote_64bit_integers = 1",
		sqlText, lim.MaxExecutionTimeSec, lim.MaxMemoryBytes, lim.MaxResultRows,
	)

	res, err := e.sess.Query(fullSQL, "JSON")
	if err != nil {
		return nil, fmt.Errorf("chdb query: %w", err)
	}
	if res == nil {
		return nil, fmt.Errorf("chdb returned nil result")
	}
	defer res.Free()
	if rerr := res.Error(); rerr != nil {
		return nil, fmt.Errorf("chdb query error: %w", rerr)
	}

	dec := json.NewDecoder(bytes.NewReader(res.Buf()))
	dec.UseNumber()
	var parsed chJSONResponse
	if err := dec.Decode(&parsed); err != nil {
		return nil, fmt.Errorf("decode chdb json: %w", err)
	}

	cols := make([]ColumnInfo, len(parsed.Meta))
	for i, m := range parsed.Meta {
		cols[i] = ColumnInfo{Name: m.Name, Type: m.Type}
	}
	rows := make([]map[string]any, len(parsed.Data))
	for i, row := range parsed.Data {
		norm := make(map[string]any, len(row))
		for k, v := range row {
			if num, ok := v.(json.Number); ok {
				if iv, err := num.Int64(); err == nil {
					norm[k] = NormalizeJSONValue(iv)
				} else if uv, err := strconv.ParseUint(num.String(), 10, 64); err == nil {
					norm[k] = NormalizeJSONValue(uv)
				} else if fv, err := num.Float64(); err == nil {
					norm[k] = fv
				} else {
					norm[k] = num.String()
				}
			} else {
				norm[k] = NormalizeJSONValue(v)
			}
		}
		rows[i] = norm
	}

	return &RunQueryResponse{
		Backend:   e.BackendName(),
		Database:  e.db,
		Columns:   cols,
		Rows:      rows,
		RowCount:  len(rows),
		ElapsedMs: float64(time.Since(start).Microseconds()) / 1000.0,
	}, nil
}
