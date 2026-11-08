package ncclinspector

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
)

func readOTLPFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/otlp/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// count returns the number of points matching f.
func count(points []OTLPPoint, f func(*OTLPPoint) bool) int {
	n := 0
	for i := range points {
		if f(&points[i]) {
			n++
		}
	}
	return n
}

func TestDecodeOTLPMetricsVerbose(t *testing.T) {
	points, err := DecodeOTLPMetrics(readOTLPFixture(t, "verbose.json"))
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 24 {
		t.Fatalf("got %d points, want 24", len(points))
	}
	wantResource := []OTLPAttribute{{"cluster", "fixture"}, {"team", "lib"}, {"service.name", "nccl-inspector"}}
	for i := range points {
		p := &points[i]
		if !equalAttrs(p.Resource, wantResource) {
			t.Fatalf("point %d resource = %v, want %v", i, p.Resource, wantResource)
		}
		if p.Scope != "nccl-inspector" || p.Version != "v5.2" || p.Node != "fixture-node" ||
			p.CommName != "DP \"0\"\tfixture" || p.CommID != "0x1234abcd5678ef" ||
			p.Ranks != 2 || p.Nodes != 1 || !p.PerOperation {
			t.Fatalf("point %d common fields = %+v", i, *p)
		}
	}

	tests := []struct {
		name   string
		metric string
		gpu    string
		seq    uint64
		want   OTLPPoint
	}{
		{
			name: "collective exec time", metric: "nccl_collective_exec_time_microseconds", gpu: "GPU0", seq: 1,
			want: OTLPPoint{Unit: "us", Description: "NCCL collective execution time", Value: 100,
				TimeUnixNano: 1762399999000000000, Collective: "AllReduce", AlgoProto: "RING_LL128", Bytes: 1048576},
		},
		{
			name: "collective bus bandwidth rank 1", metric: "nccl_bus_bandwidth_gbs", gpu: "GPU1", seq: 3,
			want: OTLPPoint{Unit: "GB/s", Description: "NCCL bus bandwidth for collective operations", Value: 11.25,
				TimeUnixNano: 1762399999000021000, Collective: "AllReduce", AlgoProto: "RING_LL128", Bytes: 1048576},
		},
		{
			name: "collective algorithm bandwidth", metric: "nccl_collective_algobw_gbs", gpu: "GPU0", seq: 2,
			want: OTLPPoint{Unit: "GB/s", Description: "NCCL algorithm bandwidth for collective operations", Value: 11.5,
				TimeUnixNano: 1762399999000010000, Collective: "AllReduce", AlgoProto: "RING_LL128", Bytes: 1048576},
		},
		{
			name: "send", metric: "nccl_p2p_exec_time_microseconds", gpu: "GPU0", seq: 1,
			want: OTLPPoint{Unit: "us", Description: "NCCL P2P execution time", Value: 40,
				TimeUnixNano: 1762399999000100000, PointToPoint: "Send", Peer: 1, Bytes: 65536},
		},
		{
			name: "recv bandwidth", metric: "nccl_p2p_bus_bandwidth_gbs", gpu: "GPU1", seq: 1,
			want: OTLPPoint{Unit: "GB/s", Description: "NCCL bus bandwidth for P2P operations", Value: 1.5,
				TimeUnixNano: 1762399999000101000, PointToPoint: "Recv", Peer: 0, Bytes: 65536},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var got *OTLPPoint
			for i := range points {
				p := &points[i]
				if p.Metric == tt.metric && p.GPU == tt.gpu && p.Sequence == tt.seq {
					if got != nil {
						t.Fatal("ambiguous point")
					}
					got = p
				}
			}
			if got == nil {
				t.Fatal("point not found")
			}
			w := tt.want
			if got.Unit != w.Unit || got.Description != w.Description || got.Value != w.Value ||
				got.TimeUnixNano != w.TimeUnixNano || got.Collective != w.Collective ||
				got.AlgoProto != w.AlgoProto || got.PointToPoint != w.PointToPoint ||
				got.Peer != w.Peer || got.Bytes != w.Bytes {
				t.Errorf("got %+v\nwant %+v", *got, w)
			}
		})
	}

	// One exec-time point per completed collective: 3 per rank.
	for _, gpu := range []string{"GPU0", "GPU1"} {
		n := count(points, func(p *OTLPPoint) bool {
			return p.Metric == "nccl_collective_exec_time_microseconds" && p.Collective == "AllReduce" && p.GPU == gpu
		})
		if n != 3 {
			t.Errorf("%s: %d AllReduce exec points, want 3", gpu, n)
		}
	}
	p := points[0]
	if v, ok := p.Attr("coll_sn"); !ok || v != "1" {
		t.Errorf("Attr(coll_sn) = %q, %v", v, ok)
	}
	if _, ok := p.Attr("message_size"); ok {
		t.Error("per-operation point has message_size")
	}
}

func TestDecodeOTLPMetricsAggregated(t *testing.T) {
	points, err := DecodeOTLPMetrics(readOTLPFixture(t, "aggregated.json"))
	if err != nil {
		t.Fatal(err)
	}
	geo := func(xs ...float64) float64 {
		s := 0.0
		for _, x := range xs {
			s += math.Log(x)
		}
		return math.Exp(s / float64(len(xs)))
	}
	tests := []struct {
		metric string
		gpu    string
		value  float64
		time   uint64
	}{
		{"nccl_collective_exec_time_microseconds", "GPU0", 101, 1762399999000020000},
		{"nccl_collective_exec_time_microseconds", "GPU1", 111, 1762399999000021000},
		{"nccl_bus_bandwidth_gbs", "GPU0", geo(10.5, 11.5, 12.5), 1762399999000020000},
		{"nccl_bus_bandwidth_gbs", "GPU1", geo(9.25, 10.25, 11.25), 1762399999000021000},
		{"nccl_p2p_exec_time_microseconds", "GPU0", 40, 1762399999000100000},
		{"nccl_p2p_bus_bandwidth_gbs", "GPU1", 1.5, 1762399999000101000},
	}
	if len(points) != 8 {
		t.Fatalf("got %d points, want 8", len(points))
	}
	for _, tt := range tests {
		t.Run(tt.metric+"/"+tt.gpu, func(t *testing.T) {
			for i := range points {
				p := &points[i]
				if p.Metric != tt.metric || p.GPU != tt.gpu {
					continue
				}
				if math.Abs(p.Value-tt.value) > 1e-12*tt.value || p.TimeUnixNano != tt.time {
					t.Errorf("value, time = %v, %d; want %v, %d", p.Value, p.TimeUnixNano, tt.value, tt.time)
				}
				if p.PerOperation || p.CommID != "" || p.Version != "v5.1" || p.MessageSize == "" {
					t.Errorf("aggregated fields = %+v", *p)
				}
				return
			}
			t.Fatal("point not found")
		})
	}
	if n := count(points, func(p *OTLPPoint) bool { return p.MessageSize == "1-2MB" }); n != 4 {
		t.Errorf("%d points in 1-2MB bucket, want 4", n)
	}
}

func equalAttrs(a, b []OTLPAttribute) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

const minimalPoint = `{"attributes":[%s],"timeUnixNano":"1","asDouble":1}`

func payload(metric, point string) string {
	return `{"resourceMetrics":[{"resource":{"attributes":[]},"scopeMetrics":[{"scope":{"name":"s"},"metrics":[` +
		`{"name":"` + metric + `","description":"","unit":"","gauge":{"dataPoints":[` + point + `]}}]}]}]}`
}

func TestDecodeOTLPMetricsUnknownKept(t *testing.T) {
	body := payload("future_metric", `{"attributes":[{"key":"new_key","value":{"stringValue":"x"}}],"timeUnixNano":"5","asDouble":2.5}`)
	points, err := DecodeOTLPMetrics([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	if len(points) != 1 || points[0].Metric != "future_metric" || points[0].Value != 2.5 || points[0].TimeUnixNano != 5 {
		t.Fatalf("points = %+v", points)
	}
	if v, ok := points[0].Attr("new_key"); !ok || v != "x" {
		t.Fatalf("Attr(new_key) = %q, %v", v, ok)
	}
	for _, body := range []string{`{}`, `{"resourceMetrics":[]}`} {
		points, err := DecodeOTLPMetrics([]byte(body))
		if err != nil || len(points) != 0 {
			t.Errorf("%s: %v, %v", body, points, err)
		}
	}
}

func TestDecodeOTLPMetricsMalformed(t *testing.T) {
	str := func(k, v string) string { return `{"key":"` + k + `","value":{"stringValue":"` + v + `"}}` }
	tests := []struct {
		name string
		body string
	}{
		{"empty", ``},
		{"not json", `resourceMetrics`},
		{"truncated", `{"resourceMetrics":[`},
		{"trailing data", `{} {}`},
		{"protobuf bytes", "\x0a\x02\x0a\x00"},
		{"unknown field", `{"resourceMetrics":[],"extra":1}`},
		{"sum metric", `{"resourceMetrics":[{"scopeMetrics":[{"metrics":[{"name":"m","sum":{"dataPoints":[]}}]}]}]}`},
		{"no gauge", `{"resourceMetrics":[{"scopeMetrics":[{"metrics":[{"name":"m"}]}]}]}`},
		{"no name", payload("", `{"timeUnixNano":"1","asDouble":1}`)},
		{"no value", payload("m", `{"timeUnixNano":"1"}`)},
		{"int value", payload("m", `{"timeUnixNano":"1","asInt":"1"}`)},
		{"string double", payload("m", `{"timeUnixNano":"1","asDouble":"NaN"}`)},
		{"no time", payload("m", `{"asDouble":1}`)},
		{"zero time", payload("m", `{"timeUnixNano":"0","asDouble":1}`)},
		{"numeric time", payload("m", `{"timeUnixNano":1,"asDouble":1}`)},
		{"bad time", payload("m", `{"timeUnixNano":"-1","asDouble":1}`)},
		{"int attribute", payload("m", `{"attributes":[{"key":"k","value":{"intValue":"1"}}],"timeUnixNano":"1","asDouble":1}`)},
		{"no attribute value", payload("m", `{"attributes":[{"key":"k"}],"timeUnixNano":"1","asDouble":1}`)},
		{"bad nranks", payload("m", strings.Replace(minimalPoint, "%s", str("nranks", "two"), 1))},
		{"bad coll_sn", payload("m", strings.Replace(minimalPoint, "%s", str("coll_sn", "-1"), 1))},
		{"bad peer", payload("m", strings.Replace(minimalPoint, "%s", str("p2p_peer", ""), 1))},
		{"repeated comm_id", payload("m", strings.Replace(minimalPoint, "%s", str("comm_id", "a")+","+str("comm_id", "b"), 1))},
		{"bad resource attribute", `{"resourceMetrics":[{"resource":{"attributes":[{"key":"k","value":{"boolValue":true}}]}}]}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			points, err := DecodeOTLPMetrics([]byte(tt.body))
			if err == nil {
				t.Fatalf("got %d points, want error", len(points))
			}
			if !strings.HasPrefix(err.Error(), "decode metrics: ") {
				t.Errorf("error %q lacks prefix", err)
			}
		})
	}
}

// TestDecodeOTLPMetricsFixtureMutation renames, in the producer's bytes, each
// wire key the decoder depends on. Every rename must be detected, either as
// an error or as a changed record, so a decoder that read the wrong key
// could not pass the fixture tests.
func TestDecodeOTLPMetricsFixtureMutation(t *testing.T) {
	orig := readOTLPFixture(t, "verbose.json")
	base, err := DecodeOTLPMetrics(orig)
	if err != nil {
		t.Fatal(err)
	}
	keys := []string{
		`"resourceMetrics"`, `"scopeMetrics"`, `"metrics"`, `"gauge"`, `"dataPoints"`,
		`"attributes"`, `"stringValue"`, `"timeUnixNano"`, `"asDouble"`, `"name"`, `"unit"`,
		`"coll_sn"`, `"p2p_sn"`, `"comm_id"`, `"collective"`, `"p2p_peer"`, `"nranks"`,
		`"coll_msg_size_bytes"`, `"gpu"`,
	}
	for _, k := range keys {
		t.Run(k, func(t *testing.T) {
			mut := bytes.ReplaceAll(orig, []byte(k), []byte(k[:len(k)-1]+`X"`))
			if bytes.Equal(mut, orig) {
				t.Fatalf("key %s not in fixture", k)
			}
			got, err := DecodeOTLPMetrics(mut)
			if err != nil {
				return
			}
			if len(got) == len(base) && samePoints(got, base) {
				t.Fatalf("renaming %s went undetected", k)
			}
		})
	}
}

func samePoints(a, b []OTLPPoint) bool {
	return len(a) == len(b) && reflect.DeepEqual(a, b)
}

// replay sends the exact request the Inspector sent (fixture headers with
// the port rewritten, then the body) to srv and returns the response.
func replay(t *testing.T, srv *httptest.Server, headers, body []byte) *http.Response {
	t.Helper()
	conn, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	h := bytes.Replace(headers, []byte("127.0.0.1:PORT"), []byte(srv.Listener.Addr().String()), 1)
	if _, err := conn.Write(append(append(h, "\r\n"...), body...)); err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(resp.Body)
	resp.Body = io.NopCloser(bytes.NewReader(b))
	return resp
}

func TestOTLPHandlerInspectorRequest(t *testing.T) {
	for _, name := range []string{"verbose", "aggregated"} {
		t.Run(name, func(t *testing.T) {
			headers := readOTLPFixture(t, name+".headers")
			body := readOTLPFixture(t, name+".json")
			if !bytes.HasPrefix(headers, []byte("POST /v1/metrics HTTP/1.1\r\n")) ||
				!bytes.Contains(headers, []byte("\r\nContent-Type: application/json\r\n")) {
				t.Fatalf("fixture request line or content type changed:\n%s", headers)
			}
			want, err := DecodeOTLPMetrics(body)
			if err != nil {
				t.Fatal(err)
			}
			var got []OTLPPoint
			h := &OTLPHandler{Deliver: func(_ context.Context, p []OTLPPoint) error {
				got = append(got, p...)
				return nil
			}}
			srv := httptest.NewServer(h)
			defer srv.Close()
			resp := replay(t, srv, headers, body)
			b, _ := io.ReadAll(resp.Body)
			if resp.StatusCode != 200 || string(b) != "{}" || resp.Header.Get("Content-Type") != "application/json" {
				t.Fatalf("response %d %q %q", resp.StatusCode, resp.Header.Get("Content-Type"), b)
			}
			if len(got) != len(want) || !samePoints(got, want) || h.Rejected() != 0 {
				t.Fatalf("delivered %d points, want %d; rejected %d", len(got), len(want), h.Rejected())
			}
		})
	}
}

func TestOTLPHandlerRejects(t *testing.T) {
	good := string(readOTLPFixture(t, "aggregated.json"))
	tests := []struct {
		name    string
		method  string
		path    string
		ctype   string
		enc     string
		body    string
		max     int64
		deliver error
		status  int
	}{
		{"path", "POST", "/v1/traces", "application/json", "", good, 0, nil, 404},
		{"method", "GET", "/v1/metrics", "application/json", "", "", 0, nil, 405},
		{"protobuf", "POST", "/v1/metrics", "application/x-protobuf", "", good, 0, nil, 415},
		{"no content type", "POST", "/v1/metrics", "", "", good, 0, nil, 415},
		{"gzip", "POST", "/v1/metrics", "application/json", "gzip", good, 0, nil, 415},
		{"too large", "POST", "/v1/metrics", "application/json", "", good, 100, nil, 413},
		{"malformed", "POST", "/v1/metrics", "application/json", "", `{"resourceMetrics":`, 0, nil, 400},
		{"sink", "POST", "/v1/metrics", "application/json", "", good, 0, errors.New("full"), 503},
		{"charset ok", "POST", "/v1/metrics", "application/json; charset=utf-8", "", good, 0, nil, 200},
	}
	h := &OTLPHandler{}
	srv := httptest.NewServer(h)
	defer srv.Close()
	rejected := uint64(0)
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h.MaxBytes = tt.max
			h.Deliver = func(context.Context, []OTLPPoint) error { return tt.deliver }
			req, _ := http.NewRequest(tt.method, srv.URL+tt.path, strings.NewReader(tt.body))
			if tt.ctype != "" {
				req.Header.Set("Content-Type", tt.ctype)
			}
			if tt.enc != "" {
				req.Header.Set("Content-Encoding", tt.enc)
			}
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			b, _ := io.ReadAll(resp.Body)
			resp.Body.Close()
			if resp.StatusCode != tt.status {
				t.Fatalf("status %d, want %d: %s", resp.StatusCode, tt.status, b)
			}
			if tt.status != 200 {
				rejected++
				if !bytes.Contains(b, []byte(`"message":`)) {
					t.Errorf("body %s is not a status", b)
				}
			}
			if h.Rejected() != rejected {
				t.Errorf("Rejected() = %d, want %d", h.Rejected(), rejected)
			}
		})
	}
	// Streaming body without Content-Length still hits the limit.
	h.MaxBytes = 100
	req, _ := http.NewRequest("POST", srv.URL+"/v1/metrics", io.MultiReader(strings.NewReader(good)))
	req.ContentLength = -1
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 413 {
		t.Errorf("chunked oversize: status %d, want 413", resp.StatusCode)
	}
	h.Deliver = nil
	h.MaxBytes = 0
	req, _ = http.NewRequest("POST", srv.URL+"/v1/metrics", strings.NewReader(good))
	req.Header.Set("Content-Type", "application/json")
	if resp, err = http.DefaultClient.Do(req); err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != 503 {
		t.Errorf("nil Deliver: status %d, want 503", resp.StatusCode)
	}
}
