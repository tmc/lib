package telemetry_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
	"strings"
)

// metadataFixture is a synthetic read-only database boundary. A real adapter
// belongs outside this package and must verify its stable database identity,
// bind process/cancellation/output limits, and project exact SQLite columns.
type metadataFixture struct{}

func (metadataFixture) ReadTable(ctx context.Context, name string, limit int) (telemetry.Table, error) {
	if name != "META_DATA_EXPORT" {
		return telemetry.Table{}, telemetry.ErrUnavailable
	}
	return telemetry.Table{DatabaseSHA256: strings.Repeat("b", 64), Columns: []telemetry.Column{{Name: "name", Type: "TEXT"}, {Name: "value", Type: "TEXT", Nullable: true}}, Rows: []json.RawMessage{json.RawMessage(`{"name":"EXPORT_SCHEMA_VERSION","value":"3.11.0"}`)}}, nil
}

func Example_nsys() {
	source := telemetry.NSysSource{ToolVersion: "2024.2", ToolBuild: "2024.2-fixture", ReportPath: "synthetic.nsys-rep", ReportSHA256: strings.Repeat("a", 64), DatabaseSHA256: strings.Repeat("b", 64), Clock: "unestablished"}
	r, err := telemetry.ImportNSys(context.Background(), metadataFixture{}, source, telemetry.NSysLimits{})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(r.SchemaVersion, r.Basis, len(r.Events))
	// Output: 3.11.0 external:nsys 0
}

func ExampleImportNSys() {
	Example_nsys()
	// Output: 3.11.0 external:nsys 0
}
func ExampleNSysReader() {
	var r telemetry.NSysReader = metadataFixture{}
	_, err := r.ReadTable(context.Background(), "OSRT_API", 1)
	fmt.Println(errors.Is(err, telemetry.ErrUnavailable))
	// Output: true
}
func ExampleErrUnavailable() {
	fmt.Println(telemetry.ErrUnavailable)
	// Output: nsys: table unavailable
}
func ExampleColumn() {
	c := telemetry.Column{Name: "end", Type: "INTEGER", Nullable: true}
	fmt.Println(c.Name, c.Nullable)
	// Output: end true
}
func ExampleTable() {
	t := telemetry.Table{Rows: []json.RawMessage{json.RawMessage(`{"start":1}`)}}
	fmt.Println(len(t.Rows))
	// Output: 1
}
func ExampleNSysSource() {
	s := telemetry.NSysSource{Clock: "unestablished", ShiftNS: 17}
	fmt.Println(s.Clock, s.ShiftNS)
	// Output: unestablished 17
}
func ExampleNSysLimits() {
	l := telemetry.NSysLimits{Bytes: 1 << 20, Rows: 100}
	fmt.Println(l.Rows)
	// Output: 100
}
func ExampleProvider() {
	p := telemetry.Provider{Table: "OSRT_API", Reason: "table absent from export"}
	fmt.Println(p.Available, p.Reason)
	// Output: false table absent from export
}
func ExampleEvent() {
	e := telemetry.Event{StartNS: 100}
	fmt.Println(e.StartNS, e.EndNS == nil)
	// Output: 100 true
}
func ExampleJoin() {
	j := telemetry.Join{Event: 0, API: 3}
	fmt.Println(j.Event, j.API)
	// Output: 0 3
}
func ExampleUnjoined() {
	u := telemetry.Unjoined{Event: 1, Reason: "ambiguous API correlation"}
	fmt.Println(u.Reason)
	// Output: ambiguous API correlation
}
func ExampleNSysReport() {
	r := telemetry.NSysReport{Basis: "external:nsys"}
	fmt.Println(r.Basis)
	// Output: external:nsys
}

func ExampleAnalyzeLaunchGaps() {
	step := []telemetry.Span{
		{Name: "rmsnorm", StartNS: 0, EndNS: 4000},
		{Name: "gemv", StartNS: 6000, EndNS: 20000},
		{Name: "argmax", StartNS: 23000, EndNS: 24000},
	}
	g := telemetry.AnalyzeLaunchGaps(step)
	fmt.Println(g.Launches, g.IdleNS, g.GapPerLaunchNS())
	fmt.Println(g.Project(2000))
	// Output:
	// 3 5000 2500
	// 7000
}
