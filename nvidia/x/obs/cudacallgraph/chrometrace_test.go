package cudacallgraph

import (
	"strings"
	"testing"
)

func TestChromeTraceCorrelation(t *testing.T) {
	const trace = `{"traceEvents":[
 {"ph":"X","cat":"cpu_op","name":"attention","pid":7,"tid":8,"ts":1,"dur":9,"args":{"External id":20}},
 {"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":7,"tid":8,"ts":2,"dur":1,"args":{"correlation":30,"External id":20}},
 {"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":7,"tid":8,"ts":3,"dur":1,"args":{"correlation":31}},
 {"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":9,"tid":8,"ts":3,"dur":1,"args":{"correlation":31}},
 {"ph":"X","cat":"kernel","name":"linked","pid":0,"ts":5,"dur":1,"args":{"correlation":30}},
 {"ph":"X","cat":"kernel","name":"ambiguous","pid":0,"ts":6,"dur":1,"args":{"correlation":31}}
 ]}`
	g, err := ReadChromeTrace("capture.trace.json", strings.NewReader(trace))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Launches) != 2 || g.Launches[0].Caller != "attention" || g.Launches[1].Caller != "" || len(g.Unknowns) != 1 {
		t.Fatalf("unexpected graph: %+v", g)
	}
	rows := g.Coverage([]string{"9"})
	if len(rows) != 3 || rows[2].Observed || rows[1].AttributedSamples != 1 {
		t.Fatalf("unexpected coverage: %+v", rows)
	}
}
