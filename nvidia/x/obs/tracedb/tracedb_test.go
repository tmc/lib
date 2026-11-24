package tracedb_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

type fakeEngine struct {
	mu       sync.Mutex
	execs    []string
	queries  []string
	params   []map[string]tracedb.Param
	result   *tracedb.Result
	execErr  error
	queryErr error
	closed   bool
}

func (f *fakeEngine) Exec(_ context.Context, sql string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.execs = append(f.execs, sql)
	return f.execErr
}

func (f *fakeEngine) Query(_ context.Context, sql string, params map[string]tracedb.Param) (*tracedb.Result, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queries = append(f.queries, sql)
	f.params = append(f.params, params)
	if f.queryErr != nil {
		return nil, f.queryErr
	}
	return f.result, nil
}

func (f *fakeEngine) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	return nil
}

func TestSchemaDDL(t *testing.T) {
	ddls := tracedb.SchemaDDL()
	names := tracedb.TableNames()
	if len(ddls) != 10 {
		t.Fatalf("SchemaDDL returned %d statements, want 10", len(ddls))
	}
	if len(names) != len(ddls) {
		t.Fatalf("TableNames length %d != SchemaDDL length %d", len(names), len(ddls))
	}

	joined := strings.Join(ddls, "\n")

	wantTables := []string{
		"CREATE TABLE IF NOT EXISTS otel_traces",
		"CREATE TABLE IF NOT EXISTS otel_logs",
		"CREATE TABLE IF NOT EXISTS receipts",
		"CREATE TABLE IF NOT EXISTS attempts",
		"CREATE TABLE IF NOT EXISTS probe_cells",
		"CREATE TABLE IF NOT EXISTS hypotheses",
		"CREATE TABLE IF NOT EXISTS `AGENTS.ROOT`",
		"CREATE TABLE IF NOT EXISTS advise_findings",
		"CREATE TABLE IF NOT EXISTS advise_outcomes",
		"CREATE TABLE IF NOT EXISTS advise_feedback",
	}
	for _, want := range wantTables {
		if !strings.Contains(joined, want) {
			t.Errorf("SchemaDDL missing %q", want)
		}
	}

	// Verify all three advise tables include `model String`.
	for idx, name := range []string{"advise_findings", "advise_outcomes", "advise_feedback"} {
		if !strings.Contains(ddls[7+idx], "model String") {
			t.Errorf("%s DDL missing `model String`", name)
		}
	}

	// Verify AGENTS.ROOT catalog entries cover all 10 tables.
	rootRows := tracedb.AgentsRootCatalogRows(tracedb.DefaultDatabase)
	if len(rootRows) != 10 {
		t.Fatalf("AgentsRootCatalogRows returned %d rows, want 10", len(rootRows))
	}

	// Verify all required devloop telemetry-review fields appear in receipts DDL.
	receiptsDDL := ddls[2]
	wantReceiptFields := []string{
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
	}
	for _, field := range wantReceiptFields {
		if !strings.Contains(receiptsDDL, field) {
			t.Errorf("receipts DDL missing required field %q", field)
		}
	}

	eng := &fakeEngine{}
	if err := tracedb.ApplySchema(context.Background(), eng); err != nil {
		t.Fatalf("ApplySchema failed: %v", err)
	}
	if len(eng.execs) != 10 {
		t.Fatalf("ApplySchema executed %d statements, want 10", len(eng.execs))
	}

	if err := tracedb.ApplySchema(context.Background(), nil); err == nil {
		t.Errorf("ApplySchema(nil) succeeded, want error")
	}

	failEng := &fakeEngine{execErr: errors.New("disk full")}
	if err := tracedb.ApplySchema(context.Background(), failEng); err == nil {
		t.Errorf("ApplySchema with failing engine succeeded, want error")
	}
}

func TestValidateQueryAllowed(t *testing.T) {
	cases := []struct {
		name      string
		sql       string
		sessionDB string
	}{
		{
			name:      "simple select",
			sql:       "SELECT SpanName, Duration FROM otel_traces WHERE run_id = {run_id:String} LIMIT 10",
			sessionDB: "tracedb",
		},
		{
			name:      "select with trailing semicolon",
			sql:       "SELECT count() FROM receipts;",
			sessionDB: "tracedb",
		},
		{
			name:      "select from AGENTS.ROOT backticked",
			sql:       "SELECT run_id, summary FROM `AGENTS.ROOT` WHERE eligible = 1",
			sessionDB: "tracedb",
		},
		{
			name:      "select same session db qualified",
			sql:       "SELECT r.run_id, a.status FROM tracedb.receipts AS r JOIN tracedb.attempts a ON r.run_id = a.run_id",
			sessionDB: "tracedb",
		},
		{
			name:      "select table alias dot column",
			sql:       "SELECT t.SpanName, t.Duration FROM otel_traces t WHERE t.Duration > {min_ns:Int64}",
			sessionDB: "tracedb",
		},
		{
			name:      "describe table",
			sql:       "DESCRIBE TABLE otel_traces",
			sessionDB: "tracedb",
		},
		{
			name:      "describe short",
			sql:       "DESCRIBE `AGENTS.ROOT`",
			sessionDB: "tracedb",
		},
		{
			name:      "describe same session db",
			sql:       "DESCRIBE tracedb.otel_logs",
			sessionDB: "tracedb",
		},
		{
			name:      "explain estimate",
			sql:       "EXPLAIN ESTIMATE SELECT count() FROM otel_traces WHERE ServiceName = {svc:String}",
			sessionDB: "tracedb",
		},
		{
			name:      "forbidden words inside string literal",
			sql:       "SELECT Body FROM otel_logs WHERE Body = 'DROP TABLE file() s3() SYSTEM; INSERT'",
			sessionDB: "tracedb",
		},
		{
			name:      "comments stripped cleanly",
			sql:       "-- header comment\nSELECT /* inline */ count() FROM probe_cells WHERE warm = 1",
			sessionDB: "tracedb",
		},
		{
			name:      "column name containing keyword substring",
			sql:       "SELECT set_id, insert_time, system_name FROM receipts",
			sessionDB: "tracedb",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tracedb.ValidateQuery(tc.sql, tc.sessionDB); err != nil {
				t.Errorf("ValidateQuery(%q, %q) unexpected error: %v", tc.sql, tc.sessionDB, err)
			}
		})
	}
}

func TestValidateQueryRejected(t *testing.T) {
	cases := []struct {
		name      string
		sql       string
		sessionDB string
	}{
		{name: "empty", sql: "   ", sessionDB: "tracedb"},
		{name: "only semicolon", sql: ";", sessionDB: "tracedb"},
		{name: "file()", sql: "SELECT * FROM file('/etc/passwd', 'LineAsString')", sessionDB: "tracedb"},
		{name: "file() with comment obfuscation", sql: "SELECT * FROM file/**/('/etc/passwd')", sessionDB: "tracedb"},
		{name: "file() backticked", sql: "SELECT * FROM `file`('/etc/passwd')", sessionDB: "tracedb"},
		{name: "url()", sql: "SELECT * FROM url('http://169.254.169.254/latest/meta-data/', 'RawBLOB')", sessionDB: "tracedb"},
		{name: "s3()", sql: "SELECT * FROM s3('https://bucket.s3.amazonaws.com/k')", sessionDB: "tracedb"},
		{name: "s3Cluster()", sql: "SELECT * FROM s3Cluster('c', 'https://bucket/k')", sessionDB: "tracedb"},
		{name: "remote()", sql: "SELECT * FROM remote('127.0.0.1', default.t)", sessionDB: "tracedb"},
		{name: "remoteSecure()", sql: "SELECT * FROM remoteSecure('host', db.t)", sessionDB: "tracedb"},
		{name: "hdfs()", sql: "SELECT * FROM hdfs('hdfs://nn/path', 'Parquet')", sessionDB: "tracedb"},
		{name: "mysql()", sql: "SELECT * FROM mysql('host:3306', 'db', 't', 'u', 'p')", sessionDB: "tracedb"},
		{name: "postgresql()", sql: "SELECT * FROM postgresql('host:5432', 'db', 't', 'u', 'p')", sessionDB: "tracedb"},
		{name: "jdbc()", sql: "SELECT * FROM jdbc('ds', 'SELECT 1')", sessionDB: "tracedb"},
		{name: "odbc()", sql: "SELECT * FROM odbc('DSN=test', 't')", sessionDB: "tracedb"},
		{name: "INSERT", sql: "INSERT INTO otel_traces VALUES (1)", sessionDB: "tracedb"},
		{name: "CREATE", sql: "CREATE TABLE evil (x Int32) ENGINE = Memory", sessionDB: "tracedb"},
		{name: "DROP", sql: "DROP TABLE otel_traces", sessionDB: "tracedb"},
		{name: "ALTER", sql: "ALTER TABLE otel_traces DELETE WHERE 1 = 1", sessionDB: "tracedb"},
		{name: "SET", sql: "SET max_execution_time = 0", sessionDB: "tracedb"},
		{name: "SYSTEM", sql: "SYSTEM FLUSH LOGS", sessionDB: "tracedb"},
		{name: "ATTACH", sql: "ATTACH TABLE otel_traces", sessionDB: "tracedb"},
		{name: "DETACH", sql: "DETACH TABLE otel_traces", sessionDB: "tracedb"},
		{name: "KILL", sql: "KILL QUERY WHERE 1 = 1", sessionDB: "tracedb"},
		{name: "SHOW disallowed", sql: "SHOW DATABASES", sessionDB: "tracedb"},
		{name: "EXPLAIN PIPELINE disallowed", sql: "EXPLAIN PIPELINE SELECT 1", sessionDB: "tracedb"},
		{name: "EXPLAIN ESTIMATE non-SELECT", sql: "EXPLAIN ESTIMATE INSERT INTO otel_traces VALUES (1)", sessionDB: "tracedb"},
		{name: "INTO OUTFILE", sql: "SELECT * FROM otel_traces INTO OUTFILE '/tmp/dump'", sessionDB: "tracedb"},
		{name: "multi-statement semicolon", sql: "SELECT 1; SELECT 2", sessionDB: "tracedb"},
		{name: "multi-statement drop", sql: "SELECT 1; DROP TABLE otel_traces", sessionDB: "tracedb"},
		{name: "double trailing semicolon", sql: "SELECT 1;;", sessionDB: "tracedb"},
		{name: "cross-db system.tables", sql: "SELECT * FROM system.tables", sessionDB: "tracedb"},
		{name: "cross-db otherdb", sql: "SELECT * FROM otherdb.otel_traces", sessionDB: "tracedb"},
		{name: "cross-db quoted", sql: "SELECT * FROM `otherdb`.`otel_traces`", sessionDB: "tracedb"},
		{name: "cross-db join", sql: "SELECT * FROM otel_traces JOIN otherdb.receipts ON 1=1", sessionDB: "tracedb"},
		{name: "cross-db comma join", sql: "SELECT * FROM otel_traces, otherdb.receipts", sessionDB: "tracedb"},
		{name: "cross-db subquery", sql: "SELECT * FROM (SELECT * FROM system.processes)", sessionDB: "tracedb"},
		{name: "cross-db describe", sql: "DESCRIBE system.tables", sessionDB: "tracedb"},
		{name: "cross-db describe table", sql: "DESCRIBE TABLE otherdb.receipts", sessionDB: "tracedb"},
		{name: "cross-db with empty sessionDB", sql: "SELECT * FROM tracedb.otel_traces", sessionDB: ""},
		{name: "unterminated string", sql: "SELECT 'unterminated", sessionDB: "tracedb"},
		{name: "unterminated comment", sql: "SELECT /* unterminated", sessionDB: "tracedb"},
		{name: "invalid param placeholder", sql: "SELECT * FROM otel_traces WHERE run_id = {bad}", sessionDB: "tracedb"},
		{name: "param with semicolon", sql: "SELECT * FROM otel_traces WHERE run_id = {x:String;DROP}", sessionDB: "tracedb"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := tracedb.ValidateQuery(tc.sql, tc.sessionDB); err == nil {
				t.Errorf("ValidateQuery(%q, %q) = nil, want rejection error", tc.sql, tc.sessionDB)
			}
		})
	}
}

func TestRestrictedUserDDL(t *testing.T) {
	stmts, err := tracedb.RestrictedUserDDL("tracedb_ro", "obs_session")
	if err != nil {
		t.Fatalf("RestrictedUserDDL failed: %v", err)
	}
	joined := strings.Join(stmts, "\n")

	wantTokens := []string{
		"CREATE USER IF NOT EXISTS tracedb_ro",
		"REVOKE ALL ON *.* FROM tracedb_ro",
		"FILE", "URL", "S3", "REMOTE", "HDFS", "MYSQL", "POSTGRES", "JDBC", "ODBC",
		"CREATE TEMPORARY TABLE",
		"GRANT SELECT ON obs_session.* TO tracedb_ro",
		"readonly = 1",
		"max_execution_time = 30",
		"max_memory_usage = 2147483648",
		"max_result_rows = 10000",
		"max_result_bytes = 67108864",
	}
	for _, want := range wantTokens {
		if !strings.Contains(joined, want) {
			t.Errorf("RestrictedUserDDL missing %q\nfull DDL:\n%s", want, joined)
		}
	}

	// Custom limits override defaults.
	custom := tracedb.QueryLimits{
		ReadOnly:            1,
		MaxExecutionTimeSec: 5,
		MaxMemoryUsageBytes: 128 << 20,
		MaxResultRows:       500,
		MaxResultBytes:      1 << 20,
	}
	customStmts, err := tracedb.RestrictedUserDDL("reader", "db1", custom)
	if err != nil {
		t.Fatalf("RestrictedUserDDL custom failed: %v", err)
	}
	customJoined := strings.Join(customStmts, "\n")
	if !strings.Contains(customJoined, "max_execution_time = 5") || !strings.Contains(customJoined, "max_result_rows = 500") {
		t.Errorf("custom limits not reflected in DDL:\n%s", customJoined)
	}

	// Invalid identifiers rejected.
	if _, err := tracedb.RestrictedUserDDL("bad;user", "obs_session"); err == nil {
		t.Errorf("RestrictedUserDDL accepted invalid user")
	}
	if _, err := tracedb.RestrictedUserDDL("good_user", "bad.db"); err == nil {
		t.Errorf("RestrictedUserDDL accepted invalid db")
	}
}

func TestRunQueryResponseSafeIntJSON(t *testing.T) {
	resp := tracedb.RunQueryResponse{
		Columns: []tracedb.Column{
			{Name: "safe_pos", Type: "Int64"},
			{Name: "unsafe_pos", Type: "Int64"},
			{Name: "safe_neg", Type: "Int64"},
			{Name: "unsafe_neg", Type: "Int64"},
			{Name: "max_i64", Type: "Int64"},
			{Name: "min_i64", Type: "Int64"},
			{Name: "safe_u64", Type: "UInt64"},
			{Name: "unsafe_u64", Type: "UInt64"},
			{Name: "max_u64", Type: "UInt64"},
			{Name: "nested", Type: "Map"},
		},
		Rows: [][]any{
			{
				int64(tracedb.MaxSafeJSONInt),
				int64(tracedb.MaxSafeJSONInt + 1),
				int64(tracedb.MinSafeJSONInt),
				int64(tracedb.MinSafeJSONInt - 1),
				int64(math.MaxInt64),
				int64(math.MinInt64),
				uint64(tracedb.MaxSafeJSONInt),
				uint64(tracedb.MaxSafeJSONInt + 1),
				uint64(math.MaxUint64),
				map[string]any{
					"big":   uint64(math.MaxUint64),
					"small": int64(42),
					"arr":   []any{int64(tracedb.MaxSafeJSONInt + 5)},
				},
			},
		},
		RowCount: 1,
	}

	raw, err := json.Marshal(resp)
	if err != nil {
		t.Fatalf("json.Marshal(RunQueryResponse) failed: %v", err)
	}

	var decoded struct {
		Columns  []tracedb.Column `json:"columns"`
		Rows     [][]any          `json:"rows"`
		RowCount int              `json:"row_count"`
	}
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&decoded); err != nil {
		t.Fatalf("decode failed: %v", err)
	}
	if decoded.RowCount != 1 || len(decoded.Rows) != 1 {
		t.Fatalf("unexpected row count: %+v", decoded)
	}
	row := decoded.Rows[0]

	// Safe ints must remain JSON numbers.
	for _, idx := range []int{0, 2, 6} {
		if _, ok := row[idx].(json.Number); !ok {
			t.Errorf("col %d: got %T (%v), want json.Number", idx, row[idx], row[idx])
		}
	}

	// Unsafe ints (>2^53-1 or <-(2^53-1)) must be JSON strings with exact base-10 text.
	wantStrings := map[int]string{
		1: "9007199254740992",
		3: "-9007199254740992",
		4: "9223372036854775807",
		5: "-9223372036854775808",
		7: "9007199254740992",
		8: "18446744073709551615",
	}
	for idx, want := range wantStrings {
		got, ok := row[idx].(string)
		if !ok {
			t.Errorf("col %d: got %T (%v), want string %q", idx, row[idx], row[idx], want)
			continue
		}
		if got != want {
			t.Errorf("col %d: got %q, want %q", idx, got, want)
		}
	}

	nested, ok := row[9].(map[string]any)
	if !ok {
		t.Fatalf("col 9: got %T, want map", row[9])
	}
	if got, ok := nested["big"].(string); !ok || got != "18446744073709551615" {
		t.Errorf("nested.big = %T(%v), want string max uint64", nested["big"], nested["big"])
	}
	if _, ok := nested["small"].(json.Number); !ok {
		t.Errorf("nested.small = %T(%v), want json.Number", nested["small"], nested["small"])
	}
	arr, ok := nested["arr"].([]any)
	if !ok || len(arr) != 1 {
		t.Fatalf("nested.arr = %T(%v), want 1-element slice", nested["arr"], nested["arr"])
	}
	if got, ok := arr[0].(string); !ok || got != "9007199254740996" {
		t.Errorf("nested.arr[0] = %T(%v), want string 9007199254740996", arr[0], arr[0])
	}
}

func TestPaginateTables(t *testing.T) {
	// Build 125 tables across two databases so default page_size=50 takes 3 pages.
	var tables []tracedb.TableInfo
	for i := 0; i < 125; i++ {
		tables = append(tables, tracedb.TableInfo{
			Database: "tracedb",
			Name:     fmt.Sprintf("otel_tbl_%03d", i),
			Engine:   "MergeTree",
			Columns: []tracedb.Column{
				{Name: "id", Type: "UInt64"},
			},
		})
	}
	tables = append(tables, tracedb.TableInfo{
		Database: "otherdb",
		Name:     "otel_other",
		Engine:   "MergeTree",
	})

	// Traverse all pages with default page_size=50 and include_detailed_columns=false.
	var collected []string
	token := ""
	pages := 0
	for {
		resp, err := tracedb.PaginateTables(tables, tracedb.ListTablesRequest{
			Database:  "tracedb",
			PageToken: token,
		})
		if err != nil {
			t.Fatalf("PaginateTables page %d failed: %v", pages, err)
		}
		if resp.TotalTables != 125 {
			t.Fatalf("TotalTables = %d, want 125", resp.TotalTables)
		}
		for _, tbl := range resp.Tables {
			if len(tbl.Columns) != 0 {
				t.Fatalf("Columns included when include_detailed_columns=false")
			}
			collected = append(collected, tbl.Name)
		}
		pages++
		if resp.NextPageToken == "" {
			break
		}
		token = resp.NextPageToken
	}
	if pages != 3 {
		t.Errorf("pages = %d, want 3 (50 + 50 + 25)", pages)
	}
	if len(collected) != 125 {
		t.Errorf("collected %d tables, want 125", len(collected))
	}

	// Filter with Like, NotLike, custom PageSize, and IncludeDetailedColumns=true.
	filtered, err := tracedb.PaginateTables(tables, tracedb.ListTablesRequest{
		Database:               "tracedb",
		Like:                   "otel_tbl_00%",
		NotLike:                "%_005",
		PageSize:               4,
		IncludeDetailedColumns: true,
	})
	if err != nil {
		t.Fatalf("PaginateTables filtered failed: %v", err)
	}
	// otel_tbl_000..009 minus 005 = 9 tables.
	if filtered.TotalTables != 9 {
		t.Errorf("filtered TotalTables = %d, want 9", filtered.TotalTables)
	}
	if len(filtered.Tables) != 4 {
		t.Errorf("filtered page len = %d, want 4", len(filtered.Tables))
	}
	if filtered.NextPageToken == "" {
		t.Errorf("expected non-empty NextPageToken")
	}
	if len(filtered.Tables[0].Columns) != 1 {
		t.Errorf("expected detailed columns when IncludeDetailedColumns=true")
	}

	// Invalid page token returns error.
	if _, err := tracedb.PaginateTables(tables, tracedb.ListTablesRequest{PageToken: "%%%not-base64%%%"}); err == nil {
		t.Errorf("PaginateTables accepted invalid page_token")
	}
}

func TestRunQueryAndLoadBuilders(t *testing.T) {
	ctx := context.Background()
	eng := &fakeEngine{
		result: &tracedb.Result{
			Columns: []tracedb.Column{{Name: "cnt", Type: "UInt64"}},
			Rows:    [][]any{{uint64(42)}},
		},
	}

	// Blocked query never hits Engine.Query.
	if _, err := tracedb.RunQuery(ctx, eng, "tracedb", tracedb.RunQueryRequest{
		Query: "SELECT * FROM file('/etc/passwd')",
	}); err == nil {
		t.Fatalf("RunQuery allowed forbidden file() query")
	}
	if len(eng.queries) != 0 {
		t.Fatalf("Engine.Query called %d times for rejected query", len(eng.queries))
	}

	// Valid query executes and returns response.
	resp, err := tracedb.RunQuery(ctx, eng, "tracedb", tracedb.RunQueryRequest{
		Query:  "SELECT count() AS cnt FROM otel_traces WHERE run_id = {run:String}",
		Params: map[string]tracedb.Param{"run": {Type: "String", Value: "run-1"}},
	})
	if err != nil {
		t.Fatalf("RunQuery failed: %v", err)
	}
	if resp.RowCount != 1 {
		t.Fatalf("RowCount = %d, want 1", resp.RowCount)
	}

	// LoadTimeline with >500 spans exercises batching + escaping.
	now := time.Date(2026, 11, 24, 7, 0, 0, 123456789, time.UTC)
	spans := make([]tracedb.TraceSpan, 502)
	for i := range spans {
		spans[i] = tracedb.TraceSpan{
			Timestamp:          now.Add(time.Duration(i) * time.Microsecond),
			TraceID:            "trace-1",
			SpanID:             fmt.Sprintf("span-%d", i),
			SpanName:           "cuGraphLaunch's\\kernel",
			SpanKind:           "INTERNAL",
			ServiceName:        "sglang-tp4",
			ResourceAttributes: map[string]string{"gpu": "gb10"},
			SpanAttributes:     map[string]string{"stream": "7"},
			DurationNs:         1500,
			StatusCode:         "OK",
			RunID:              "run-1",
			GenerationID:       "gen-1",
		}
	}
	if err := tracedb.LoadTimeline(ctx, eng, spans); err != nil {
		t.Fatalf("LoadTimeline failed: %v", err)
	}
	if len(eng.execs) != 2 {
		t.Fatalf("LoadTimeline executed %d batches for 502 spans, want 2", len(eng.execs))
	}
	if !strings.Contains(eng.execs[0], `cuGraphLaunch\'s\\kernel`) {
		t.Errorf("LoadTimeline did not properly escape string literal: %s", eng.execs[0][:200])
	}

	// LoadReceipts, LoadAttempts, LoadProbeCells, LoadHypotheses.
	if err := tracedb.LoadReceipts(ctx, eng, []tracedb.ReceiptRow{{
		RunID:               "run-1",
		GenerationID:        "gen-1",
		ServingGenerationID: "sgen-1",
		EventID:             "ev-1",
		RunKind:             "steady",
		Eligible:            true,
		Warm:                true,
		ProfilerOn:          true,
		SampleCount:         100,
		BinarySHA256:        strings.Repeat("a", 64),
		ConfigSHA256:        strings.Repeat("b", 64),
		WorkloadSHA256:      strings.Repeat("c", 64),
		TraceSHA256:         strings.Repeat("d", 64),
		EnvSHA256:           strings.Repeat("e", 64),
		ArtifactSHA256:      strings.Repeat("f", 64),
		WallStartNs:         1000,
		WallEndNs:           2000,
		MonoStartNs:         100,
		MonoEndNs:           1100,
		StageTimingsMonoNs:  map[string]int64{"prefill": 400, "decode": 600},
		StageTimingsWallNs:  map[string]int64{"prefill": 405, "decode": 605},
	}}); err != nil {
		t.Fatalf("LoadReceipts failed: %v", err)
	}
	if err := tracedb.LoadAttempts(ctx, eng, []tracedb.AttemptRow{{
		RunID:        "run-1",
		AttemptIndex: 1,
		Status:       "ok",
		Metrics:      map[string]float64{"tok_per_s": 142.5},
	}}); err != nil {
		t.Fatalf("LoadAttempts failed: %v", err)
	}
	if err := tracedb.LoadProbeCells(ctx, eng, []tracedb.ProbeCellRow{{
		RunID:      "run-1",
		CellID:     "cell-1",
		ProbeName:  "batch_sweep",
		Dimensions: map[string]string{"bs": "16"},
		Value:      12.34,
		Unit:       "ms",
	}}); err != nil {
		t.Fatalf("LoadProbeCells failed: %v", err)
	}
	if err := tracedb.LoadHypotheses(ctx, eng, []tracedb.HypothesisRow{{
		RunID:            "run-1",
		HypothesisID:     "hyp-1",
		Title:            "NCCL barrier stall",
		Statement:        "Rank 3 lags by 400us",
		Status:           "supported",
		Confidence:       0.92,
		EvidenceEventIDs: []string{"ev-1", "ev-2"},
	}}); err != nil {
		t.Fatalf("LoadHypotheses failed: %v", err)
	}

	// BuildInsertSQL for AGENTS.ROOT backticks table name.
	agentsSQL, err := tracedb.BuildInsertSQL("AGENTS.ROOT", []string{"run_id", "summary"}, [][]any{{"run-1", "ok"}})
	if err != nil {
		t.Fatalf("BuildInsertSQL AGENTS.ROOT failed: %v", err)
	}
	if !strings.HasPrefix(agentsSQL, "INSERT INTO `AGENTS.ROOT` (run_id, summary) VALUES ('run-1', 'ok')") {
		t.Errorf("unexpected AGENTS.ROOT SQL: %s", agentsSQL)
	}

	// BuildInsertSQL rejects bad inputs.
	if _, err := tracedb.BuildInsertSQL("bad;table", []string{"a"}, [][]any{{1}}); err == nil {
		t.Errorf("BuildInsertSQL accepted invalid table name")
	}
	if _, err := tracedb.BuildInsertSQL("receipts", []string{"a", "b"}, [][]any{{1}}); err == nil {
		t.Errorf("BuildInsertSQL accepted mismatched row width")
	}
}

func TestValidateQueryConcurrent(t *testing.T) {
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 50; j++ {
				if err := tracedb.ValidateQuery("SELECT SpanName FROM otel_traces WHERE run_id = {r:String}", "tracedb"); err != nil {
					t.Errorf("concurrent valid query failed: %v", err)
				}
				if err := tracedb.ValidateQuery("SELECT * FROM file('/etc/passwd')", "tracedb"); err == nil {
					t.Errorf("concurrent invalid query passed")
				}
			}
		}()
	}
	wg.Wait()
}

type namedFakeEngine struct {
	fakeEngine
	name string
}

func (n *namedFakeEngine) EngineName() string { return n.name }

func TestNamedEngineReportingAndAudit(t *testing.T) {
	ctx := context.Background()
	eng := &namedFakeEngine{
		fakeEngine: fakeEngine{
			result: &tracedb.Result{
				Columns: []tracedb.Column{{Name: "n", Type: "UInt64"}},
				Rows:    [][]any{{uint64(7)}},
			},
		},
		name: tracedb.EngineChDB,
	}

	auditLog := &tracedb.InMemoryAuditLog{}
	resp, err := tracedb.RunQueryWithAudit(ctx, eng, "session_traces", "agent-1", tracedb.RunQueryRequest{
		Query: "WITH r AS (SELECT event_id FROM AGENTS.ROOT) SELECT count() AS n FROM r",
	}, auditLog)
	if err != nil {
		t.Fatalf("RunQueryWithAudit failed: %v", err)
	}
	if resp.Engine != tracedb.EngineChDB {
		t.Fatalf("resp.Engine = %q, want %q", resp.Engine, tracedb.EngineChDB)
	}
	raw, err := json.Marshal(resp)
	if err != nil {
		t.Fatalf("Marshal RunQueryResponse: %v", err)
	}
	if !strings.Contains(string(raw), `"engine":"chdb"`) {
		t.Errorf("RunQueryResponse JSON missing engine field: %s", string(raw))
	}

	// Rejected query is also audited with engine name.
	if _, err := tracedb.RunQueryWithAudit(ctx, eng, "session_traces", "agent-1", tracedb.RunQueryRequest{
		Query: "SELECT 1 SETTINGS readonly = 0",
	}, auditLog); err == nil {
		t.Fatalf("expected SETTINGS readonly=0 to be rejected")
	}

	records := auditLog.Records()
	if len(records) != 2 {
		t.Fatalf("got %d audit records, want 2", len(records))
	}
	if !records[0].Allowed || records[0].Engine != tracedb.EngineChDB || records[0].Rows != 1 {
		t.Errorf("unexpected allowed audit record: %+v", records[0])
	}
	if records[1].Allowed || records[1].Engine != tracedb.EngineChDB || records[1].RejectReason == "" {
		t.Errorf("unexpected rejected audit record: %+v", records[1])
	}
}

func TestBindParamsAndAdviseLoaders(t *testing.T) {
	bound, err := tracedb.BindParams(
		"SELECT * FROM advise_findings WHERE model = {m:String} AND generation_id = {g:Int64} AND severity IN {sevs:Array(String)}",
		map[string]tracedb.Param{
			"m":    {Type: "String", Value: "model's\\v1"},
			"g":    {Type: "Int64", Value: int64(9007199254740993)},
			"sevs": {Type: "Array(String)", Value: []string{"high", "critical"}},
		},
	)
	if err != nil {
		t.Fatalf("BindParams failed: %v", err)
	}
	if !strings.Contains(bound, `'model\'s\\v1'`) || !strings.Contains(bound, "9007199254740993") || !strings.Contains(bound, `['high', 'critical']`) {
		t.Errorf("unexpected bound SQL: %s", bound)
	}
	if _, err := tracedb.BindParams("SELECT {x:Int64}", map[string]tracedb.Param{"x": {Type: "String", Value: "1"}}); err == nil {
		t.Errorf("BindParams accepted mismatched Param.Type")
	}
	if _, err := tracedb.BindParams("SELECT {missing:String}", nil); err == nil {
		t.Errorf("BindParams accepted missing parameter")
	}

	eng := &fakeEngine{}
	ctx := context.Background()
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	if err := tracedb.LoadAdviseFindings(ctx, eng, []tracedb.AdviseFindingRow{{
		FindingID: "f-1", RuleID: "r-1", RuleVersion: "v1", Model: "m1", Device: "sm_100",
		Kernel: "attn", KernelClass: "attention", GenerationID: 1, Severity: "high", SurfacedAt: now,
	}}); err != nil {
		t.Fatalf("LoadAdviseFindings: %v", err)
	}
	if err := tracedb.LoadAdviseOutcomes(ctx, eng, []tracedb.AdviseOutcomeRow{{
		OutcomeID: "o-1", FindingID: "f-1", RuleID: "r-1", RuleVersion: "v1", Model: "m1",
		Verdict: "helped", Gain: 0.062, ParityPassed: true, RecordedAt: now,
	}}); err != nil {
		t.Fatalf("LoadAdviseOutcomes: %v", err)
	}
	if err := tracedb.LoadAdviseFeedback(ctx, eng, []tracedb.AdviseFeedbackRow{{
		FeedbackID: "fb-1", FindingID: "f-1", RuleID: "r-1", Model: "m1",
		Kind: "correction", Note: "verified", EvidenceRef: "rcpt-1", CreatedAt: now,
	}}); err != nil {
		t.Fatalf("LoadAdviseFeedback: %v", err)
	}
	if err := tracedb.LoadAgentsRoot(ctx, eng, tracedb.AgentsRootCatalogRows(tracedb.DefaultDatabase)); err != nil {
		t.Fatalf("LoadAgentsRoot: %v", err)
	}
	if len(eng.execs) != 4 {
		t.Fatalf("expected 4 execs, got %d", len(eng.execs))
	}
}

func TestValidateQueryNestedBlockComments(t *testing.T) {
	rejected := []struct {
		name string
		sql  string
	}{
		{
			name: "nested comment bypass hiding FROM system.tables",
			sql:  "SELECT 1 /* /* */ ' */ FROM system.tables -- '",
		},
		{
			name: "deeply nested comment bypass",
			sql:  "SELECT 1 /* a /* b /* c */ d */ ' */ FROM system.tables -- '",
		},
		{
			name: "nested comment hiding file() function",
			sql:  "SELECT 1 /* /* */ ' */ FROM file('/etc/passwd') -- '",
		},
		{
			name: "unterminated nested block comment depth 2",
			sql:  "SELECT 1 /* /* */",
		},
		{
			name: "unterminated nested block comment depth 3",
			sql:  "SELECT 1 /* /* /* */ */",
		},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			if err := tracedb.ValidateQuery(tc.sql, "tracedb"); err == nil {
				t.Errorf("ValidateQuery(%q) = nil, want rejection error", tc.sql)
			}
		})
	}

	// Properly balanced nested block comment in a safe query is allowed.
	if err := tracedb.ValidateQuery("SELECT /* outer /* inner */ outer */ count() FROM otel_traces", "tracedb"); err != nil {
		t.Errorf("ValidateQuery balanced nested comment failed: %v", err)
	}

	// BindParams must respect nested block comments: do not expand placeholders inside
	// nested comments and reject unterminated nested comments.
	got, err := tracedb.BindParams(
		"SELECT /* /* */ {secret:String} */ {ok:Int64} FROM otel_traces",
		map[string]tracedb.Param{"ok": {Type: "Int64", Value: int64(7)}},
	)
	if err != nil {
		t.Fatalf("BindParams with placeholder inside nested comment failed: %v", err)
	}
	if !strings.Contains(got, "{secret:String}") || !strings.Contains(got, " 7 ") {
		t.Errorf("BindParams unexpected output: %q", got)
	}
	if _, err := tracedb.BindParams("SELECT /* /* */ {ok:Int64}", map[string]tracedb.Param{"ok": {Type: "Int64", Value: int64(7)}}); err == nil {
		t.Errorf("BindParams accepted unterminated nested block comment")
	}
}

func TestValidateQueryTableRefBypassAndForbiddenFunctions(t *testing.T) {
	rejected := []struct {
		name string
		sql  string
	}{
		{name: "comma after FINAL (system.tables)", sql: "SELECT * FROM otel_traces FINAL, system.tables"},
		{name: "comma after FINAL (other db)", sql: "SELECT * FROM otel_traces FINAL, secret_db.secrets"},
		{name: "comma after SAMPLE (system.tables)", sql: "SELECT * FROM otel_traces SAMPLE 0.1, system.tables"},
		{name: "comma after SAMPLE (other db)", sql: "SELECT * FROM otel_traces SAMPLE 0.1, secret_db.secrets"},
		{name: "comma after SAMPLE fraction OFFSET FINAL (other db)", sql: "SELECT * FROM otel_traces SAMPLE 1/10 OFFSET 1/2 FINAL, secret_db.secrets"},
		{name: "comma after subquery AS alias (system.tables)", sql: "SELECT * FROM (SELECT 1) AS a, system.tables"},
		{name: "comma after subquery AS alias (other db)", sql: "SELECT * FROM (SELECT 1) AS a, secret_db.secrets"},
		{name: "comma after subquery bare alias (other db)", sql: "SELECT * FROM (SELECT 1) a, secret_db.secrets"},
		{name: "comma after table function (other db)", sql: "SELECT * FROM numbers(10) AS n, secret_db.secrets"},
		{name: "parenthesized cross-db table", sql: "SELECT * FROM (secret_db.secrets)"},
		{name: "merge()", sql: "SELECT * FROM merge('system', 'tables')"},
		{name: "mergeRegExp()", sql: "SELECT * FROM mergeRegExp('^sys', 'tables')"},
		{name: "dictGet()", sql: "SELECT dictGet('d', 'col', 1)"},
		{name: "dictGetString()", sql: "SELECT dictGetString('d', 'col', 1)"},
		{name: "dictGetOrDefault()", sql: "SELECT dictGetOrDefault('d', 'col', 1, 'fallback')"},
		{name: "dictHas()", sql: "SELECT dictHas('d', 1)"},
		{name: "iceberg()", sql: "SELECT * FROM iceberg('s3://bucket/path')"},
		{name: "icebergS3()", sql: "SELECT * FROM icebergS3('s3://bucket/path')"},
		{name: "icebergAzure()", sql: "SELECT * FROM icebergAzure('https://acct/c/p')"},
		{name: "icebergLocal()", sql: "SELECT * FROM icebergLocal('/tmp/ice')"},
		{name: "icebergHDFS()", sql: "SELECT * FROM icebergHDFS('hdfs://nn/p')"},
		{name: "icebergS3Cluster()", sql: "SELECT * FROM icebergS3Cluster('c', 's3://b/p')"},
		{name: "deltaLakeS3()", sql: "SELECT * FROM deltaLakeS3('s3://b/p')"},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			if err := tracedb.ValidateQuery(tc.sql, "tracedb"); err == nil {
				t.Errorf("ValidateQuery(%q) = nil, want rejection error", tc.sql)
			}
		})
	}

	// Legitimate FINAL and SAMPLE queries remain allowed.
	for _, sql := range []string{
		"SELECT * FROM otel_traces FINAL WHERE run_id = 'r1'",
		"SELECT * FROM otel_traces SAMPLE 0.1 WHERE Duration > 0",
		"SELECT * FROM otel_traces SAMPLE 1/10 OFFSET 1/2 FINAL LIMIT 5",
		"SELECT * FROM (SELECT run_id FROM receipts) AS sub, otel_traces WHERE sub.run_id = otel_traces.run_id",
	} {
		if err := tracedb.ValidateQuery(sql, "tracedb"); err != nil {
			t.Errorf("ValidateQuery(%q) unexpectedly failed: %v", sql, err)
		}
	}
}

func TestRestrictedUserDDLPartialLimitsApplyDefaults(t *testing.T) {
	stmts, err := tracedb.RestrictedUserDDL("tracedb_ro", "obs_session", tracedb.QueryLimits{
		MaxResultRows: 100,
	})
	if err != nil {
		t.Fatalf("RestrictedUserDDL partial limits failed: %v", err)
	}
	joined := strings.Join(stmts, "\n")
	if strings.Contains(joined, "= 0") {
		t.Errorf("RestrictedUserDDL emitted unlimited 0 cap on partial QueryLimits:\n%s", joined)
	}
	for _, want := range []string{
		"readonly = 1",
		"max_execution_time = 30",
		"max_memory_usage = 2147483648",
		"max_result_rows = 100",
		"max_result_bytes = 67108864",
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("RestrictedUserDDL partial limits missing %q\nfull DDL:\n%s", want, joined)
		}
	}
}

func TestCanonicalAdviseSchemaContract(t *testing.T) {
	ddls := tracedb.SchemaDDL()
	outcomesDDL := ddls[8] // advise_outcomes
	if !strings.Contains(outcomesDDL, "gain Float64") {
		t.Errorf("advise_outcomes DDL missing canonical `gain Float64`:\n%s", outcomesDDL)
	}
	if strings.Contains(outcomesDDL, "gain_pct") {
		t.Errorf("advise_outcomes DDL still contains deprecated `gain_pct`:\n%s", outcomesDDL)
	}

	catalog := tracedb.TableCatalog(tracedb.DefaultDatabase)
	var foundOutcomeGain bool
	for _, tbl := range catalog {
		if tbl.Name != "advise_outcomes" {
			continue
		}
		for _, col := range tbl.Columns {
			if col.Name == "gain_pct" {
				t.Errorf("TableCatalog advise_outcomes still contains deprecated column gain_pct")
			}
			if col.Name == "gain" && col.Type == "Float64" {
				foundOutcomeGain = true
			}
		}
	}
	if !foundOutcomeGain {
		t.Errorf("TableCatalog advise_outcomes missing canonical column `gain Float64`")
	}
}

func TestValidateQueryMergeTreeTableFunctionsRejected(t *testing.T) {
	rejected := []struct {
		name string
		sql  string
	}{
		{
			name: "mergeTreeIndex lowercase/camelCase",
			sql:  "SELECT * FROM mergeTreeIndex('default', 'otel_traces')",
		},
		{
			name: "MERGETREEINDEX uppercase",
			sql:  "SELECT * FROM MERGETREEINDEX('default', 'otel_traces')",
		},
		{
			name: "mergeTreeIndex quoted ident",
			sql:  "SELECT * FROM `mergeTreeIndex`('default', 'otel_traces')",
		},
		{
			name: "mergeTreeIndex comment obfuscated",
			sql:  "SELECT * FROM mergeTreeIndex/**/('default', 'otel_traces')",
		},
		{
			name: "mergeTreeAnalyzeIndexes",
			sql:  "SELECT * FROM mergeTreeAnalyzeIndexes('default', 'otel_traces')",
		},
		{
			name: "mergeTreeAnalyzeIndexesUUID",
			sql:  "SELECT * FROM mergeTreeAnalyzeIndexesUUID('00000000-0000-0000-0000-000000000000')",
		},
		{
			name: "mergeTreeProjection",
			sql:  "SELECT * FROM mergeTreeProjection('default', 'otel_traces', 'proj')",
		},
		{
			name: "mergeTreeTextIndex",
			sql:  "SELECT * FROM mergeTreeTextIndex('default', 'otel_traces', 'idx')",
		},
	}
	for _, tc := range rejected {
		t.Run(tc.name, func(t *testing.T) {
			if err := tracedb.ValidateQuery(tc.sql, "tracedb"); err == nil {
				t.Errorf("ValidateQuery(%q, %q) = nil, want rejection error", tc.sql, "tracedb")
			}
		})
	}
}
