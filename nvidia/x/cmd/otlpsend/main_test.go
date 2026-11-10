package main

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/otlptest"
)

func TestOTLPSendMockServer(t *testing.T) {
	const fakeSecret = "SUPER_SECRET_TEST_KEY_DO_NOT_LEAK"
	t.Setenv("HONEYCOMB_API_KEY", fakeSecret)

	srv := otlptest.NewSink(protobufOK)
	defer srv.Close()

	spans := []cudaotlp.Span{
		{
			TraceID: "4bf92f3577b34da6a3ce929d0e0e4736",
			SpanID:  "00f067aa0ba902b7",
			Name:    "llama_infer.session",
			Start:   1_700_000_000_000_000_000,
			End:     1_700_000_000_001_000_000,
			Attrs: map[string]any{
				"span_kind": cudaotlp.SpanKindCapture,
				"engine":    "llama-infer",
			},
		},
	}
	var inBuf bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&inBuf, spans); err != nil {
		t.Fatal(err)
	}

	var outBuf, errBuf bytes.Buffer
	err := run(
		context.Background(),
		[]string{
			"-endpoint", srv.URL,
			"-service", "llama-infer",
			"-env", "lib-nvidia",
			"-dataset", "llama-infer-traces",
		},
		&inBuf,
		&outBuf,
		&errBuf,
	)
	if err != nil {
		t.Fatalf("run failed: %v (stderr=%s)", err, errBuf.String())
	}
	reqs := srv.Requests()
	if len(reqs) != 1 {
		t.Fatalf("%d requests posted, want 1", len(reqs))
	}
	if got := reqs[0].Header.Get("x-honeycomb-team"); got != fakeSecret {
		t.Fatalf("x-honeycomb-team = %q, want test key", got)
	}
	if got := reqs[0].Header.Get("x-honeycomb-dataset"); got != "llama-infer-traces" {
		t.Fatalf("x-honeycomb-dataset = %q, want llama-infer-traces", got)
	}
	if len(reqs[0].Body) == 0 {
		t.Fatal("empty protobuf body posted")
	}
	if strings.Contains(outBuf.String(), fakeSecret) || strings.Contains(errBuf.String(), fakeSecret) {
		t.Fatal("secret leaked in stdout or stderr")
	}

	var sum sendSummary
	if err := json.Unmarshal(outBuf.Bytes(), &sum); err != nil {
		t.Fatalf("unmarshal summary: %v", err)
	}
	if sum.SpansSent != 1 || sum.SpansAccepted != 1 || sum.SpansRejected != 0 || sum.StatusCode != 200 {
		t.Fatalf("unexpected summary: %+v", sum)
	}
}
