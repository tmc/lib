package localengine_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
	"github.com/tmc/lib/nvidia/x/obs/tracedb/localengine"
)

func TestLocalEngineBasicSQLAndPersistence(t *testing.T) {
	ctx := context.Background()
	sessionDir := t.TempDir()

	eng, err := localengine.New(sessionDir)
	if err != nil {
		t.Fatalf("localengine.New: %v", err)
	}
	if eng.EngineName() != tracedb.EngineLocalFallback {
		t.Fatalf("EngineName() = %q, want %q", eng.EngineName(), tracedb.EngineLocalFallback)
	}
	if err := tracedb.ApplySchema(ctx, eng); err != nil {
		t.Fatalf("ApplySchema: %v", err)
	}

	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)
	if err := tracedb.LoadReceipts(ctx, eng, []tracedb.ReceiptRow{
		{
			RunID:        "run-1",
			GenerationID: "gen-1",
			EventID:      "ev-1",
			RunKind:      "steady",
			Eligible:     true,
			SampleCount:  100,
			WallStartNs:  1000,
			WallEndNs:    2500,
			StageTimingsMonoNs: map[string]int64{
				"prefill": 500,
			},
		},
		{
			RunID:        "run-1",
			GenerationID: "gen-2",
			EventID:      "ev-2",
			RunKind:      "steady",
			Eligible:     true,
			SampleCount:  200,
			WallStartNs:  3000,
			WallEndNs:    5000,
		},
	}); err != nil {
		t.Fatalf("LoadReceipts: %v", err)
	}
	if err := tracedb.LoadAdviseFindings(ctx, eng, []tracedb.AdviseFindingRow{
		{
			FindingID:    "f-1",
			RuleID:       "rule-occ",
			RuleVersion:  "v1",
			Model:        "model-a",
			Device:       "sm_100",
			Kernel:       "gemm_k",
			KernelClass:  "gemm",
			GenerationID: 1,
			Severity:     "high",
			Summary:      "low occupancy",
			SurfacedAt:   now,
		},
	}); err != nil {
		t.Fatalf("LoadAdviseFindings: %v", err)
	}

	// AGENTS.ROOT has all 10 tables.
	rootResp, err := tracedb.RunQuery(ctx, eng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{
		Query: "SELECT event_id, root_path FROM AGENTS.ROOT ORDER BY event_id ASC",
	})
	if err != nil {
		t.Fatalf("AGENTS.ROOT query failed: %v", err)
	}
	if rootResp.Engine != tracedb.EngineLocalFallback {
		t.Fatalf("resp.Engine = %q, want %q", rootResp.Engine, tracedb.EngineLocalFallback)
	}
	if rootResp.RowCount != 10 {
		t.Fatalf("AGENTS.ROOT RowCount = %d, want 10", rootResp.RowCount)
	}

	// Parameterized query + aggregation.
	aggResp, err := tracedb.RunQuery(ctx, eng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{
		Query:  "SELECT run_kind, count() AS n, sum(sample_count) AS total FROM receipts WHERE run_id = {run:String} GROUP BY run_kind",
		Params: map[string]tracedb.Param{"run": {Type: "String", Value: "run-1"}},
	})
	if err != nil {
		t.Fatalf("aggregate query failed: %v", err)
	}
	if aggResp.RowCount != 1 || aggResp.Rows[0][1] != uint64(2) || aggResp.Rows[0][2] != float64(300) {
		t.Fatalf("unexpected aggregate result: %+v", aggResp)
	}

	// DESCRIBE TABLE and EXPLAIN ESTIMATE.
	descResp, err := tracedb.RunQuery(ctx, eng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{
		Query: "DESCRIBE TABLE advise_findings",
	})
	if err != nil || descResp.RowCount < 10 {
		t.Fatalf("DESCRIBE TABLE advise_findings failed: resp=%+v err=%v", descResp, err)
	}
	expResp, err := tracedb.RunQuery(ctx, eng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{
		Query: "EXPLAIN ESTIMATE SELECT run_id FROM receipts",
	})
	if err != nil || expResp.RowCount != 1 {
		t.Fatalf("EXPLAIN ESTIMATE failed: resp=%+v err=%v", expResp, err)
	}

	if err := eng.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// Re-open from JSONL persistence and verify rows survived.
	eng2, err := localengine.New(sessionDir)
	if err != nil {
		t.Fatalf("reopen localengine: %v", err)
	}
	defer eng2.Close()

	reResp, err := tracedb.RunQuery(ctx, eng2, tracedb.DefaultDatabase, tracedb.RunQueryRequest{
		Query: "SELECT finding_id, model FROM advise_findings WHERE model = 'model-a'",
	})
	if err != nil {
		t.Fatalf("reopened query failed: %v", err)
	}
	if reResp.RowCount != 1 || reResp.Rows[0][0] != "f-1" || reResp.Rows[0][1] != "model-a" {
		t.Fatalf("unexpected reopened rows: %+v", reResp)
	}
}

func TestLocalEngineFailClosedUnsupportedSQL(t *testing.T) {
	ctx := context.Background()
	eng, err := localengine.New("")
	if err != nil {
		t.Fatalf("localengine.New: %v", err)
	}
	defer eng.Close()

	unsupported := []string{
		"SELECT quantile(0.5)(sample_count) AS p50 FROM receipts",
		"SELECT event_id, row_number() OVER (ORDER BY sample_count ASC) AS rn FROM receipts",
		"WITH r AS (SELECT run_kind, sample_count FROM receipts) SELECT run_kind, sum(sample_count) AS total FROM r GROUP BY run_kind HAVING total > 10",
		"SELECT DISTINCT run_kind FROM receipts",
		"SELECT event_id FROM receipts UNION SELECT event_id FROM receipts",
		"SELECT CASE WHEN eligible = 1 THEN 'ok' ELSE 'no' END FROM receipts",
		"SELECT sample_count + 1 FROM receipts",
		"SELECT sample_count::String FROM receipts",
		"SELECT * FROM (SELECT event_id FROM receipts)",
		"SELECT event_id FROM receipts WHERE lower(run_kind) = 'steady'",
		"SELECT r.event_id FROM receipts r LEFT JOIN attempts a ON r.run_id = a.run_id AND r.event_id = a.event_id",
	}
	for _, q := range unsupported {
		_, err := tracedb.RunQuery(ctx, eng, tracedb.DefaultDatabase, tracedb.RunQueryRequest{Query: q})
		if !errors.Is(err, tracedb.ErrUnsupportedLocalSQL) {
			t.Errorf("RunQuery(%q) err = %v, want ErrUnsupportedLocalSQL", q, err)
		}
	}
}

func TestLocalEngineRejectsTablePathTraversal(t *testing.T) {
	ctx := context.Background()
	sessionDir := t.TempDir()
	eng, err := localengine.New(sessionDir)
	if err != nil {
		t.Fatalf("localengine.New: %v", err)
	}
	defer eng.Close()

	badTables := []string{
		"../../escape",
		"../escape",
		"sub/dir",
		`sub\\dir`,
		"bad\x00name",
		"a..b",
	}
	for _, tbl := range badTables {
		createSQL := "CREATE TABLE `" + tbl + "` (x Int32) ENGINE = MergeTree() ORDER BY x"
		if err := eng.Exec(ctx, createSQL); err == nil {
			t.Errorf("Exec(%q) = nil, want path traversal rejection error", createSQL)
		}
		insertSQL := "INSERT INTO `" + tbl + "` (x) VALUES (1)"
		if err := eng.Exec(ctx, insertSQL); err == nil {
			t.Errorf("Exec(%q) = nil, want rejection error", insertSQL)
		}
		selectSQL := "SELECT * FROM `" + tbl + "`"
		if _, err := eng.Query(ctx, selectSQL, nil); err == nil {
			t.Errorf("Query(%q) = nil, want rejection error", selectSQL)
		}
	}
}

func TestLocalEngineNestedBlockComments(t *testing.T) {
	ctx := context.Background()
	eng, err := localengine.New("")
	if err != nil {
		t.Fatalf("localengine.New: %v", err)
	}
	defer eng.Close()

	for _, sql := range []string{
		"SELECT 1 /* /* */ ' */ FROM system.tables -- '",
		"SELECT 1 /* /* */",
	} {
		if _, err := eng.Query(ctx, sql, nil); err == nil {
			t.Errorf("Query(%q) = nil, want rejection error", sql)
		}
	}
}
