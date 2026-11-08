package ncclinspector_test

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/ncclinspector"
)

func ExampleDecodeOTLPMetrics() {
	body, err := os.ReadFile("testdata/otlp/verbose.json")
	if err != nil {
		fmt.Println(err)
		return
	}
	points, err := ncclinspector.DecodeOTLPMetrics(body)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, p := range points {
		if p.Metric == "nccl_collective_exec_time_microseconds" {
			fmt.Printf("%s comm %s %s #%d: %gus\n", p.GPU, p.CommID, p.Collective, p.Sequence, p.Value)
		}
	}
	// Output:
	// GPU0 comm 0x1234abcd5678ef AllReduce #1: 100us
	// GPU0 comm 0x1234abcd5678ef AllReduce #2: 101us
	// GPU0 comm 0x1234abcd5678ef AllReduce #3: 102us
	// GPU1 comm 0x1234abcd5678ef AllReduce #1: 110us
	// GPU1 comm 0x1234abcd5678ef AllReduce #2: 111us
	// GPU1 comm 0x1234abcd5678ef AllReduce #3: 112us
}

func ExampleOTLPHandler() {
	h := &ncclinspector.OTLPHandler{
		Deliver: func(_ context.Context, points []ncclinspector.OTLPPoint) error {
			fmt.Println("received", len(points), "points")
			return nil
		},
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	// Point the Inspector at the server:
	//	NCCL_INSPECTOR_OTEL_EXPORT=1
	//	OTEL_EXPORTER_OTLP_METRICS_ENDPOINT=<srv.URL>/v1/metrics

	body := `{"resourceMetrics":[{"scopeMetrics":[{"metrics":[{"name":"nccl_bus_bandwidth_gbs",` +
		`"gauge":{"dataPoints":[{"timeUnixNano":"1","asDouble":12.5}]}}]}]}]}`
	resp, err := http.Post(srv.URL+"/v1/metrics", "application/json", strings.NewReader(body))
	if err != nil {
		fmt.Println(err)
		return
	}
	resp.Body.Close()
	fmt.Println(resp.Status)

	resp, err = http.Post(srv.URL+"/v1/metrics", "application/x-protobuf", strings.NewReader(body))
	if err != nil {
		fmt.Println(err)
		return
	}
	resp.Body.Close()
	fmt.Println(resp.Status, "rejected", h.Rejected())
	// Output:
	// received 1 points
	// 200 OK
	// 415 Unsupported Media Type rejected 1
}
