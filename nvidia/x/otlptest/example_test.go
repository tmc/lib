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
