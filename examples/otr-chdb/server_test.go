package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	otrstore "github.com/tmc/otr/store"
)

func newTestServer(t *testing.T) *Server {
	t.Helper()
	st, err := otrstore.Open("")
	if err != nil {
		t.Fatalf("open otr store: %v", err)
	}
	t.Cleanup(func() { _ = st.Close() })

	eng := NewMemoryEngine(DefaultDatabase)
	t.Cleanup(func() { _ = eng.Close() })

	srv := NewServer(st, eng)
	if err := srv.LoadDataset(context.Background(), SampleDataset()); err != nil {
		t.Fatalf("load sample dataset: %v", err)
	}
	return srv
}

func TestDualIngestionOTRAndSQL(t *testing.T) {
	srv := newTestServer(t)

	// Verify spans landed in OTR's DuckDB store via OTR's HTTP API.
	req := httptest.NewRequest(http.MethodGet, "/otr/api/traces", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /otr/api/traces: status=%d body=%s", rec.Code, rec.Body.String())
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Errorf("missing X-Content-Type-Options: nosniff header")
	}
	var traces []map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &traces); err != nil {
		t.Fatalf("decode /otr/api/traces: %v", err)
	}
	if len(traces) == 0 {
		t.Fatalf("expected at least 1 trace in otr store, got 0")
	}
	if got := traces[0]["trace_id"]; got != "4bf92f3577b34da6a3ce929d0e0e4736" {
		t.Errorf("otr trace_id = %v, want 4bf92f3577b34da6a3ce929d0e0e4736", got)
	}

	// Verify the exact same spans landed in the SQL engine.
	qBody := `{"sql":"SELECT SpanName, Duration, event_id FROM otel_traces WHERE SpanName LIKE 'nccl.%' ORDER BY Duration DESC"}`
	qReq := httptest.NewRequest(http.MethodPost, "/api/query", strings.NewReader(qBody))
	qReq.Header.Set("Content-Type", "application/json")
	qRec := httptest.NewRecorder()
	srv.ServeHTTP(qRec, qReq)
	if qRec.Code != http.StatusOK {
		t.Fatalf("POST /api/query: status=%d body=%s", qRec.Code, qRec.Body.String())
	}
	var resp RunQueryResponse
	if err := json.Unmarshal(qRec.Body.Bytes(), &resp); err != nil {
		t.Fatalf("decode /api/query: %v", err)
	}
	if resp.RowCount != 3 {
		t.Fatalf("expected 3 nccl spans, got %d", resp.RowCount)
	}
	if resp.Rows[0]["SpanName"] != "nccl.all_reduce.tp4_prefill" {
		t.Errorf("top nccl span = %v, want nccl.all_reduce.tp4_prefill", resp.Rows[0]["SpanName"])
	}
}

func TestHTTPEndpointsAndUI(t *testing.T) {
	srv := newTestServer(t)

	// 1. Landing page combines OTR iframe and SQL explorer.
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /: status=%d", rec.Code)
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" {
		t.Errorf("GET /: missing nosniff header")
	}
	body := rec.Body.String()
	for _, want := range []string{
		`iframe src="/otr/"`,
		`/api/query`,
		`OTR + chDB`,
		`Top GPU Spans`,
		`Receipts &amp; Generations`,
		`Advice That Worked`,
		`Advise Review Queue`,
	} {
		if !strings.Contains(body, want) {
			t.Errorf("GET /: expected body to contain %q", want)
		}
	}

	// 2. OTR UI root serves HTML.
	otrRec := httptest.NewRecorder()
	srv.ServeHTTP(otrRec, httptest.NewRequest(http.MethodGet, "/otr/", nil))
	if otrRec.Code != http.StatusOK {
		t.Fatalf("GET /otr/: status=%d", otrRec.Code)
	}

	// 3. /api/databases.
	dbRec := httptest.NewRecorder()
	srv.ServeHTTP(dbRec, httptest.NewRequest(http.MethodGet, "/api/databases", nil))
	if dbRec.Code != http.StatusOK {
		t.Fatalf("GET /api/databases: status=%d body=%s", dbRec.Code, dbRec.Body.String())
	}
	var dbResp ListDatabasesResponse
	if err := json.Unmarshal(dbRec.Body.Bytes(), &dbResp); err != nil {
		t.Fatalf("decode databases: %v", err)
	}
	if len(dbResp.Databases) != 1 || dbResp.Databases[0] != DefaultDatabase {
		t.Errorf("databases = %v, want [%s]", dbResp.Databases, DefaultDatabase)
	}

	// 4. /api/tables pagination, like/not_like, include_detailed_columns.
	p1Rec := httptest.NewRecorder()
	srv.ServeHTTP(p1Rec, httptest.NewRequest(http.MethodGet, "/api/tables?page_size=3&include_detailed_columns=true", nil))
	if p1Rec.Code != http.StatusOK {
		t.Fatalf("GET /api/tables page 1: status=%d body=%s", p1Rec.Code, p1Rec.Body.String())
	}
	var p1 ListTablesResponse
	if err := json.Unmarshal(p1Rec.Body.Bytes(), &p1); err != nil {
		t.Fatalf("decode page 1: %v", err)
	}
	if p1.TotalTables != 10 || len(p1.Tables) != 3 || p1.NextPageToken == "" {
		t.Fatalf("page 1 = total:%d len:%d next:%q", p1.TotalTables, len(p1.Tables), p1.NextPageToken)
	}
	if len(p1.Tables[0].Columns) == 0 {
		t.Errorf("expected detailed columns when include_detailed_columns=true")
	}

	// Verify /api/tables lists all 10 tables including the 3 closed-loop advise tables.
	allRec := httptest.NewRecorder()
	srv.ServeHTTP(allRec, httptest.NewRequest(http.MethodGet, "/api/tables?page_size=50", nil))
	if allRec.Code != http.StatusOK {
		t.Fatalf("GET /api/tables all: status=%d body=%s", allRec.Code, allRec.Body.String())
	}
	var allResp ListTablesResponse
	if err := json.Unmarshal(allRec.Body.Bytes(), &allResp); err != nil {
		t.Fatalf("decode all tables: %v", err)
	}
	if allResp.TotalTables != 10 || len(allResp.Tables) != 10 {
		t.Fatalf("all tables = total:%d len:%d, want 10", allResp.TotalTables, len(allResp.Tables))
	}
	gotTables := make(map[string]int, len(allResp.Tables))
	for _, tbl := range allResp.Tables {
		gotTables[tbl.Name] = tbl.RowCount
	}
	for _, wantTbl := range []string{
		"otel_traces", "otel_logs", "receipts", "attempts",
		"probe_cells", "hypotheses", "AGENTS.ROOT",
		"advise_findings", "advise_outcomes", "advise_feedback",
	} {
		if rc, ok := gotTables[wantTbl]; !ok || rc <= 0 {
			t.Errorf("table %q missing or empty (present=%v row_count=%d)", wantTbl, ok, rc)
		}
	}

	p2Rec := httptest.NewRecorder()
	srv.ServeHTTP(p2Rec, httptest.NewRequest(http.MethodGet, "/api/tables?page_size=3&page_token="+p1.NextPageToken, nil))
	if p2Rec.Code != http.StatusOK {
		t.Fatalf("GET /api/tables page 2: status=%d", p2Rec.Code)
	}
	var p2 ListTablesResponse
	if err := json.Unmarshal(p2Rec.Body.Bytes(), &p2); err != nil {
		t.Fatalf("decode page 2: %v", err)
	}
	if len(p2.Tables) != 3 || p2.NextPageToken == "" {
		t.Fatalf("page 2 = len:%d next:%q", len(p2.Tables), p2.NextPageToken)
	}

	likeRec := httptest.NewRecorder()
	srv.ServeHTTP(likeRec, httptest.NewRequest(http.MethodGet, "/api/tables?like=otel_%25&not_like=%25logs", nil))
	if likeRec.Code != http.StatusOK {
		t.Fatalf("GET /api/tables like: status=%d body=%s", likeRec.Code, likeRec.Body.String())
	}
	var likeResp ListTablesResponse
	if err := json.Unmarshal(likeRec.Body.Bytes(), &likeResp); err != nil {
		t.Fatalf("decode like resp: %v", err)
	}
	if likeResp.TotalTables != 1 || likeResp.Tables[0].Name != "otel_traces" {
		t.Errorf("like filter got %+v, want only otel_traces", likeResp.Tables)
	}

	// 5. DESCRIBE, EXPLAIN ESTIMATE, parameterized SELECT, and AGENTS.ROOT.
	allowedQueries := []struct {
		name   string
		req    RunQueryRequest
		minRow int
	}{
		{
			name:   "describe",
			req:    RunQueryRequest{SQL: "DESCRIBE otel_traces"},
			minRow: 10,
		},
		{
			name:   "explain_estimate",
			req:    RunQueryRequest{SQL: "EXPLAIN ESTIMATE SELECT * FROM otel_traces"},
			minRow: 1,
		},
		{
			name: "parameterized_select",
			req: RunQueryRequest{
				SQL:    "SELECT SpanName, Duration FROM otel_traces WHERE ServiceName = {svc:String}",
				Params: map[string]any{"svc": "sglang-tp4-worker"},
			},
			minRow: 1,
		},
		{
			name:   "agents_root_backtick",
			req:    RunQueryRequest{SQL: "SELECT root_id, policy FROM `AGENTS.ROOT`"},
			minRow: 1,
		},
		{
			name:   "session_db_qualified",
			req:    RunQueryRequest{SQL: "SELECT run_id, binary_sha256 FROM tracedb.receipts"},
			minRow: 1,
		},
		{
			name:   "count_aggregate",
			req:    RunQueryRequest{SQL: "SELECT COUNT(*) AS n FROM otel_traces"},
			minRow: 1,
		},
		{
			name:   "advise_findings_select",
			req:    RunQueryRequest{SQL: "SELECT finding_id, rule_id, kernel, source_loc, device, kernel_class, bound_class FROM advise_findings ORDER BY surfaced_at_ns DESC LIMIT 20"},
			minRow: 4,
		},
		{
			name:   "advise_outcomes_advice_that_worked",
			req:    RunQueryRequest{SQL: "SELECT rule_id, rule_version, device, kernel_class, outcome, verified_gain, attempt_id, receipt_id FROM advise_outcomes WHERE outcome = 'helped' ORDER BY verified_gain DESC LIMIT 20"},
			minRow: 3,
		},
		{
			name:   "advise_outcomes_grouped_wins",
			req:    RunQueryRequest{SQL: "SELECT rule_id, rule_version, device, kernel_class, COUNT(*) AS n, AVG(verified_gain) AS avg_gain FROM advise_outcomes WHERE outcome = 'helped' GROUP BY rule_id, rule_version, device, kernel_class ORDER BY avg_gain DESC LIMIT 20"},
			minRow: 2,
		},
		{
			name:   "advise_feedback_review_queue",
			req:    RunQueryRequest{SQL: "SELECT feedback_id, finding_id, rule_id, kind, note, evidence, actor FROM advise_feedback ORDER BY recorded_at_ns DESC LIMIT 20"},
			minRow: 2,
		},
		{
			name:   "advise_feedback_correction_evidence",
			req:    RunQueryRequest{SQL: "SELECT feedback_id, rule_id, evidence FROM advise_feedback WHERE kind = 'correction'"},
			minRow: 1,
		},
		{
			name:   "describe_advise_outcomes",
			req:    RunQueryRequest{SQL: "DESCRIBE advise_outcomes"},
			minRow: 11,
		},
	}
	for _, tc := range allowedQueries {
		t.Run(tc.name, func(t *testing.T) {
			raw, _ := json.Marshal(tc.req)
			qRec := httptest.NewRecorder()
			srv.ServeHTTP(qRec, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(raw)))
			if qRec.Code != http.StatusOK {
				t.Fatalf("status=%d body=%s", qRec.Code, qRec.Body.String())
			}
			var resp RunQueryResponse
			if err := json.Unmarshal(qRec.Body.Bytes(), &resp); err != nil {
				t.Fatalf("decode: %v", err)
			}
			if resp.RowCount < tc.minRow {
				t.Errorf("row_count=%d, want >= %d", resp.RowCount, tc.minRow)
			}
		})
	}
}

func TestReadOnlySQLSecurityRejections(t *testing.T) {
	srv := newTestServer(t)

	cases := []struct {
		name string
		sql  string
	}{
		{"file_fn", "SELECT * FROM file('/etc/passwd', 'RawBLOB')"},
		{"url_fn", "SELECT * FROM url('http://169.254.169.254/latest/meta-data/', 'RawBLOB')"},
		{"s3_fn", "SELECT * FROM s3('https://bucket.s3.amazonaws.com/key')"},
		{"remote_fn", "SELECT * FROM remote('127.0.0.1:9000', 'system', 'tables')"},
		{"hdfs_fn", "SELECT * FROM hdfs('hdfs://host/path')"},
		{"mysql_fn", "SELECT * FROM mysql('host:3306', 'db', 'tbl', 'u', 'p')"},
		{"postgresql_fn", "SELECT * FROM postgresql('host:5432', 'db', 'tbl', 'u', 'p')"},
		{"jdbc_fn", "SELECT * FROM jdbc('ds', 'SELECT 1')"},
		{"odbc_fn", "SELECT * FROM odbc('DSN=test', 'tbl')"},
		{"insert", "INSERT INTO otel_traces VALUES ()"},
		{"create", "CREATE TABLE evil (x Int64) ENGINE = Memory"},
		{"drop", "DROP TABLE otel_traces"},
		{"alter", "ALTER TABLE otel_traces DELETE WHERE 1=1"},
		{"set", "SET readonly = 0"},
		{"system", "SYSTEM FLUSH LOGS"},
		{"attach", "ATTACH TABLE otel_traces"},
		{"detach", "DETACH TABLE otel_traces"},
		{"kill", "KILL QUERY WHERE 1=1"},
		{"multi_stmt", "SELECT * FROM otel_traces; DROP TABLE otel_traces"},
		{"cross_db_system", "SELECT * FROM system.tables"},
		{"cross_db_other", "SELECT * FROM otherdb.otel_traces"},
		{"explain_ast", "EXPLAIN AST SELECT * FROM otel_traces"},
		{"into_outfile", "SELECT * FROM otel_traces INTO OUTFILE '/tmp/pwn'"},
		{"comment_smuggle", "/* ok */ INSERT INTO otel_traces VALUES ()"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw, _ := json.Marshal(RunQueryRequest{SQL: tc.sql})
			rec := httptest.NewRecorder()
			srv.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(raw)))
			if rec.Code != http.StatusBadRequest {
				t.Errorf("sql=%q: got status %d, want 400; body=%s", tc.sql, rec.Code, rec.Body.String())
			}
		})
	}
}

func TestLargeInt64AsJSONString(t *testing.T) {
	srv := newTestServer(t)

	// event_id (9007199254741001 > 2^53-1) and TimestampUnixNano (~1.79e18 > 2^53-1)
	// must be encoded as JSON strings, while Duration (46800000 < 2^53-1) stays a JSON number.
	raw, _ := json.Marshal(RunQueryRequest{
		SQL: "SELECT SpanName, Duration, TimestampUnixNano, event_id FROM otel_traces LIMIT 1",
	})
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(raw)))
	if rec.Code != http.StatusOK {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}

	dec := json.NewDecoder(bytes.NewReader(rec.Body.Bytes()))
	dec.UseNumber()
	var parsed struct {
		Rows []map[string]any `json:"rows"`
	}
	if err := dec.Decode(&parsed); err != nil {
		t.Fatalf("decode: %v", err)
	}
	if len(parsed.Rows) != 1 {
		t.Fatalf("expected 1 row, got %d", len(parsed.Rows))
	}
	row := parsed.Rows[0]
	if _, ok := row["event_id"].(string); !ok {
		t.Errorf("event_id = %T (%v), want JSON string for >2^53 uint64", row["event_id"], row["event_id"])
	}
	if _, ok := row["TimestampUnixNano"].(string); !ok {
		t.Errorf("TimestampUnixNano = %T (%v), want JSON string for >2^53 int64", row["TimestampUnixNano"], row["TimestampUnixNano"])
	}
	if _, ok := row["Duration"].(json.Number); !ok {
		t.Errorf("Duration = %T (%v), want JSON number for <=2^53-1 int64", row["Duration"], row["Duration"])
	}
}

func TestLoadExternalOTLPTraceFile(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "trace.json")
	otlp := `{"resourceSpans":[{"resource":{"attributes":[{"key":"service.name","value":{"stringValue":"gpu-worker"}}]},"scopeSpans":[{"spans":[{"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"cuda.matmul","startTimeUnixNano":"1760000000000000000","endTimeUnixNano":"1760000000015000000"}]}]}]}`
	if err := os.WriteFile(tracePath, []byte(otlp), 0o600); err != nil {
		t.Fatalf("write trace file: %v", err)
	}

	ds, err := LoadTraceFile(tracePath)
	if err != nil {
		t.Fatalf("LoadTraceFile: %v", err)
	}
	if len(ds.Spans) != 1 {
		t.Fatalf("expected 1 span, got %d", len(ds.Spans))
	}
	if ds.Spans[0].SpanName != "cuda.matmul" || ds.Spans[0].Duration != 15_000_000 {
		t.Errorf("parsed span = %+v", ds.Spans[0])
	}

	st, err := otrstore.Open("")
	if err != nil {
		t.Fatalf("open otr store: %v", err)
	}
	defer st.Close()
	eng := NewMemoryEngine(DefaultDatabase)
	defer eng.Close()
	srv := NewServer(st, eng)
	if err := srv.LoadDataset(context.Background(), ds); err != nil {
		t.Fatalf("LoadDataset: %v", err)
	}

	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/otr/api/traces", nil))
	if !strings.Contains(rec.Body.String(), "0af7651916cd43dd8448eb211c80319c") {
		t.Errorf("external trace missing from otr: %s", rec.Body.String())
	}
}

func TestRestrictedUserDDL(t *testing.T) {
	stmts := RestrictedUserDDL("analyst", DefaultDatabase)
	joined := strings.Join(stmts, "\n")
	for _, want := range []string{"REVOKE FILE, URL, S3, REMOTE, HDFS, MYSQL, POSTGRES, JDBC, ODBC", "GRANT SELECT ON `tracedb`.*", "readonly = 1"} {
		if !strings.Contains(joined, want) {
			t.Errorf("RestrictedUserDDL missing %q:\n%s", want, joined)
		}
	}
}

func TestAdviseClosedLoopTables(t *testing.T) {
	srv := newTestServer(t)

	// Verify SchemaDDL covers database + all 10 tables.
	ddl := SchemaDDL(DefaultDatabase)
	if len(ddl) != 11 {
		t.Fatalf("len(SchemaDDL) = %d, want 11 (1 database + 10 tables)", len(ddl))
	}
	joinedDDL := strings.Join(ddl, "\n")
	for _, tbl := range []string{"advise_findings", "advise_outcomes", "advise_feedback"} {
		if !strings.Contains(joinedDDL, tbl) {
			t.Errorf("SchemaDDL missing %q", tbl)
		}
	}

	// Verify "Advice That Worked" returns top verified helped win first.
	raw, _ := json.Marshal(RunQueryRequest{
		SQL: "SELECT rule_id, rule_version, device, kernel_class, outcome, verified_gain, attempt_id, receipt_id FROM advise_outcomes WHERE outcome = 'helped' ORDER BY verified_gain DESC LIMIT 20",
	})
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(raw)))
	if rec.Code != http.StatusOK {
		t.Fatalf("Advice That Worked: status=%d body=%s", rec.Code, rec.Body.String())
	}
	var worked RunQueryResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &worked); err != nil {
		t.Fatalf("decode worked: %v", err)
	}
	if worked.RowCount != 3 {
		t.Fatalf("Advice That Worked row_count = %d, want 3", worked.RowCount)
	}
	if worked.Rows[0]["rule_id"] != "memory.uncoalesced_load" {
		t.Errorf("top helped rule_id = %v, want memory.uncoalesced_load", worked.Rows[0]["rule_id"])
	}
	if worked.Rows[0]["kernel_class"] != "topk" {
		t.Errorf("top helped kernel_class = %v, want topk", worked.Rows[0]["kernel_class"])
	}

	// Verify advise_outcomes seeds helped, no_effect, and hurt rows.
	rawAll, _ := json.Marshal(RunQueryRequest{SQL: "SELECT outcome, verified_gain FROM advise_outcomes"})
	recAll := httptest.NewRecorder()
	srv.ServeHTTP(recAll, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(rawAll)))
	if recAll.Code != http.StatusOK {
		t.Fatalf("all outcomes: status=%d body=%s", recAll.Code, recAll.Body.String())
	}
	var allOut RunQueryResponse
	if err := json.Unmarshal(recAll.Body.Bytes(), &allOut); err != nil {
		t.Fatalf("decode all outcomes: %v", err)
	}
	seenOutcomes := map[string]bool{}
	for _, row := range allOut.Rows {
		if s, ok := row["outcome"].(string); ok {
			seenOutcomes[s] = true
		}
	}
	for _, want := range []string{"helped", "no_effect", "hurt"} {
		if !seenOutcomes[want] {
			t.Errorf("advise_outcomes missing outcome %q (got %v)", want, seenOutcomes)
		}
	}

	// Verify advise_feedback correction row carries query-hash evidence.
	rawFB, _ := json.Marshal(RunQueryRequest{
		SQL: "SELECT feedback_id, kind, evidence, recorded_at_ns FROM advise_feedback WHERE kind = 'correction'",
	})
	recFB := httptest.NewRecorder()
	srv.ServeHTTP(recFB, httptest.NewRequest(http.MethodPost, "/api/query", bytes.NewReader(rawFB)))
	if recFB.Code != http.StatusOK {
		t.Fatalf("advise_feedback correction: status=%d body=%s", recFB.Code, recFB.Body.String())
	}
	var fbResp RunQueryResponse
	if err := json.Unmarshal(recFB.Body.Bytes(), &fbResp); err != nil {
		t.Fatalf("decode feedback: %v", err)
	}
	if fbResp.RowCount < 1 {
		t.Fatalf("expected >= 1 correction feedback row, got %d", fbResp.RowCount)
	}
	ev, _ := fbResp.Rows[0]["evidence"].(string)
	if !strings.Contains(ev, "query_sha256:") {
		t.Errorf("correction evidence = %q, want query_sha256: prefix", ev)
	}
	if _, ok := fbResp.Rows[0]["recorded_at_ns"].(string); !ok {
		t.Errorf("recorded_at_ns = %T, want JSON string for >2^53 int64", fbResp.Rows[0]["recorded_at_ns"])
	}
}
