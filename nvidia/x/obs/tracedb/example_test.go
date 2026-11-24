package tracedb_test

import (
	"encoding/json"
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

func ExampleValidateQuery() {
	fmt.Println(tracedb.ValidateQuery("SELECT SpanName FROM otel_traces WHERE run_id = {run:String}", "tracedb"))
	fmt.Println(tracedb.ValidateQuery("SELECT * FROM file('/etc/passwd')", "tracedb") != nil)
	// Output:
	// <nil>
	// true
}

func ExampleRestrictedUserDDL() {
	stmts, err := tracedb.RestrictedUserDDL("tracedb_ro", "tracedb")
	if err != nil {
		panic(err)
	}
	fmt.Println(len(stmts))
	fmt.Println(stmts[3])
	// Output:
	// 5
	// GRANT SELECT ON tracedb.* TO tracedb_ro
}

func ExampleRunQueryResponse_MarshalJSON() {
	resp := tracedb.RunQueryResponse{
		Columns:  []tracedb.Column{{Name: "id", Type: "UInt64"}},
		Rows:     [][]any{{uint64(18446744073709551615)}},
		RowCount: 1,
	}
	b, err := json.Marshal(resp)
	if err != nil {
		panic(err)
	}
	fmt.Println(string(b))
	// Output:
	// {"columns":[{"name":"id","type":"UInt64"}],"rows":[["18446744073709551615"]],"row_count":1}
}

func ExamplePaginateTables() {
	tables := []tracedb.TableInfo{
		{Database: "tracedb", Name: "otel_traces"},
		{Database: "tracedb", Name: "otel_logs"},
		{Database: "tracedb", Name: "receipts"},
	}
	resp, err := tracedb.PaginateTables(tables, tracedb.ListTablesRequest{
		Database: "tracedb",
		Like:     "otel_%",
		PageSize: 1,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(resp.TotalTables, resp.Tables[0].Name, resp.NextPageToken != "")
	// Output:
	// 2 otel_traces true
}
