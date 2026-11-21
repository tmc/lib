package cudacallgraph

import (
	"bytes"
	"compress/gzip"
	"strconv"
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

func TestChromeTraceTypedIDs(t *testing.T) {
	const trace = `{"traceEvents":[
  {"ph":"M","pid":"Spans","tid":"PyTorch Profiler","args":{"name":"metadata"}},
  {"ph":"X","cat":"Trace","pid":"Spans","tid":"PyTorch Profiler","args":false},
  {"ph":"X","cat":"cpu_op","name":"wrong pid type","pid":7,"tid":"thread","ts":1,"dur":9,"args":{"External id":"20"}},
  {"ph":"X","cat":"cpu_op","name":"wrong external ID type","pid":"7","tid":"thread","ts":1,"dur":9,"args":{"External id":20}},
  {"ph":"X","cat":"cpu_op","name":"operator","pid":"7","tid":"thread","ts":0,"dur":12,"args":{"External id":"20"}},
  {"ph":"X","cat":"cuda_runtime","name":"string API","pid":"7","tid":"thread","ts":2,"dur":1,"args":{"correlation":"30","External id":"20"}},
  {"ph":"X","cat":"cuda_runtime","name":"numeric API","pid":7,"tid":8,"ts":3,"dur":1,"args":{"correlation":30}},
  {"ph":"X","cat":"kernel","name":"first","args":{"correlation":"30"}},
  {"ph":"X","cat":"kernel","name":"second","args":{"correlation":30}}
 ]}` + "\n"
	var b bytes.Buffer
	z := gzip.NewWriter(&b)
	if _, err := z.Write([]byte(trace)); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	g, err := readChromeTrace("trace.json.gz", bytes.NewReader(b.Bytes()), int64(len(trace)))
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Launches) != 2 || g.Launches[0].Caller != "operator" || g.Launches[1].Caller != "numeric API" || len(g.Unknowns) != 0 {
		t.Fatalf("unexpected attribution: %+v", g)
	}
	sum := digest([]byte(trace))
	if got, want := g.Launches[0].ID, sum+":7"; got != want {
		t.Errorf("launch identity = %q, want %q", got, want)
	}
	if got := g.Inputs[0].SHA256; got != sum {
		t.Errorf("input digest = %q, want %q", got, sum)
	}
	limit := int64(len(trace) - 1)
	if _, err := readChromeTrace("trace.json.gz", bytes.NewReader(b.Bytes()), limit); err == nil || !strings.Contains(err.Error(), "exceeds "+strconv.FormatInt(limit, 10)+" bytes") {
		t.Errorf("oversized gzip: got %v", err)
	}
	data := b.Bytes()
	data[len(data)-8] ^= 1
	if _, err := ReadChromeTrace("trace.json.gz", bytes.NewReader(data)); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Errorf("corrupt gzip trailer: got %v", err)
	}
}

func TestChromeTraceRejectMalformed(t *testing.T) {
	const kernel = `{"ph":"X","cat":"kernel","name":"k"}`
	for _, trace := range []string{
		`{"traceEvents":[` + kernel,
		`{"traceEvents":null}`,
		`{"traceEvents":[` + kernel + `],"traceEvents":[]}`,
		`{"traceEvents":[` + kernel + `]} {}`,
	} {
		if _, err := ReadChromeTrace("trace.json", strings.NewReader(trace)); err == nil {
			t.Errorf("accepted malformed trace %s", trace)
		}
	}
}
