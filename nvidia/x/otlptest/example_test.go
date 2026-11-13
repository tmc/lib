package otlptest_test

import (
	"fmt"
	"net/http"
	"strings"

	"github.com/tmc/lib/nvidia/x/otlptest"
)

// A sink that is down for two requests and then accepts.
func Example() {
	s := otlptest.NewSink(otlptest.Fail(503), otlptest.Fail(503))
	defer s.Close()

	for range 3 {
		resp, err := s.Client().Post(s.URL+"/v1/metrics", "application/json", strings.NewReader(`{"resourceMetrics":[]}`))
		if err != nil {
			fmt.Println(err)
			return
		}
		resp.Body.Close()
	}
	for _, r := range s.Requests() {
		fmt.Println(r.Seq, r.Path, r.Status)
	}
	// Output:
	// 0 /v1/metrics 503
	// 1 /v1/metrics 503
	// 2 /v1/metrics 200
}

func ExampleRequest_JSON() {
	s := otlptest.NewSink()
	defer s.Close()
	resp, err := http.Post(s.URL+"/v1/logs", "application/json", strings.NewReader(`{"resourceLogs":[{"scopeLogs":[]}]}`))
	if err != nil {
		fmt.Println(err)
		return
	}
	resp.Body.Close()

	v, err := s.Requests()[0].JSON()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(v["resourceLogs"].([]any)))
	// Output:
	// 1
}

func ExampleReadTraces() {
	const trace = `{"resourceSpans":[{"scopeSpans":[{"spans":[` +
		`{"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"b7ad6b7169203331","name":"load","startTimeUnixNano":"1000","endTimeUnixNano":"5000"},` +
		`{"traceId":"0af7651916cd43dd8448eb211c80319c","spanId":"00f067aa0ba902b7","parentSpanId":"b7ad6b7169203331","name":"shard","startTimeUnixNano":"1000","endTimeUnixNano":"3000",` +
		`"attributes":[{"key":"bytes","value":{"intValue":"4096"}}]}]}]}]}`
	spans, err := otlptest.ReadTraces(strings.NewReader(trace))
	if err != nil {
		fmt.Println(err)
		return
	}
	if err := otlptest.Check(spans); err != nil {
		fmt.Println(err)
		return
	}
	for _, s := range otlptest.Find(spans, "shard") {
		fmt.Println(s.Name, s.End-s.Start, s.Attrs["bytes"])
	}
	// Output:
	// shard 2000 4096
}
