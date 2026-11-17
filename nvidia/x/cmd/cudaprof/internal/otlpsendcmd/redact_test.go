package otlpsendcmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/otlp"
	"github.com/tmc/lib/nvidia/x/host/sys"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// body returns every body s received, joined.
func body(s *otlp.Sink) []byte {
	var b []byte
	for _, r := range s.Requests() {
		b = append(b, r.Body...)
	}
	return b
}

func spansWith(t *testing.T, attrs map[string]any) *bytes.Buffer {
	t.Helper()
	a := map[string]any{"span_kind": cudaprof.SpanKindCapture}
	for k, v := range attrs {
		a[k] = v
	}
	var buf bytes.Buffer
	err := cudaprof.WriteSpansJSONL(&buf, []cudaprof.Span{{
		TraceID: "4bf92f3577b34da6a3ce929d0e0e4736",
		SpanID:  "00f067aa0ba902b7",
		Name:    "capture",
		Start:   1,
		End:     2,
		Attrs:   a,
	}})
	if err != nil {
		t.Fatal(err)
	}
	return &buf
}

var ipv4Token = regexp.MustCompile(`\[ipv4-[0-9a-f]{8}\]`)

func TestSendRedacts(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-ingest-key-0123456789")
	host, err := os.Hostname()
	if err != nil {
		t.Fatal(err)
	}
	host, _, _ = strings.Cut(host, ".")
	rcv, url := newReceiver(t)
	in := spansWith(t, map[string]any{
		"peer":       "10.20.30.40",
		"note":       "ran on " + host,
		"gpu.uuid":   "GPU-00000000-0000-4000-8000-000000000001",
		"checkpoint": "/home/alice/ckpt",
		"host":       "gpu-node-17",
	})
	var out, errb bytes.Buffer
	if err := run(t.Context(), []string{"-endpoint", url}, in, &out, &errb); err != nil {
		t.Fatalf("run: %v (stderr %s)", err, errb.String())
	}
	body := body(rcv)
	for _, v := range []string{"10.20.30.40", "4000-8000", "alice", "gpu-node-17", host} {
		if len(v) >= 3 && bytes.Contains(body, []byte(v)) {
			t.Errorf("posted body holds %q", v)
		}
	}
	if !ipv4Token.Match(body) {
		t.Error("posted body has no ipv4 token")
	}
	var sum sendSummary
	if err := json.Unmarshal(out.Bytes(), &sum); err != nil {
		t.Fatal(err)
	}
	for _, class := range []string{"ipv4", "uuid", "path"} {
		if sum.Redacted[class] != 1 {
			t.Errorf("summary redacted %v, want one %s", sum.Redacted, class)
		}
	}
	if sum.SpansSent != 1 {
		t.Errorf("sent %d spans, want 1", sum.SpansSent)
	}
}

func TestSendRefuses(t *testing.T) {
	const ingestKey = "test-ingest-key-0123456789"
	t.Setenv("HONEYCOMB_API_KEY", ingestKey)
	deny := filepath.Join(t.TempDir(), "deny")
	if err := os.WriteFile(deny, []byte("ProjectRedwood\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name  string
		value string
		class string
	}{
		{"private key", "-----BEGIN RSA PRIVATE KEY-----", "secret"},
		{"ingest key", "header " + ingestKey, "deny"},
		{"deny term", "codename projectredwood", "deny"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rcv, url := newReceiver(t)
			var out, errb bytes.Buffer
			err := run(t.Context(), []string{"-endpoint", url, "-deny", deny}, spansWith(t, map[string]any{"note": tt.value}), &out, &errb)
			if err == nil || !strings.Contains(err.Error(), tt.class) {
				t.Fatalf("run: %v, want a %s refusal", err, tt.class)
			}
			if strings.Contains(err.Error(), tt.value) || strings.Contains(errb.String(), tt.value) {
				t.Errorf("refusal repeats the value: %v", err)
			}
			if b := body(rcv); len(b) != 0 {
				t.Errorf("posted %d bytes after a refusal", len(b))
			}
		})
	}
}

func TestSendNoRedact(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-ingest-key-0123456789")
	rcv, url := newReceiver(t)
	var out, errb bytes.Buffer
	if err := run(t.Context(), []string{"-endpoint", url, "-no-redact"}, spansWith(t, map[string]any{"peer": "10.20.30.40"}), &out, &errb); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(body(rcv), []byte("10.20.30.40")) {
		t.Error("-no-redact changed the span")
	}
}

func TestSendRedactKeyFile(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-ingest-key-0123456789")
	key := filepath.Join(t.TempDir(), "redact-key")
	token := func() string {
		rcv, url := newReceiver(t)
		var out, errb bytes.Buffer
		if err := run(t.Context(), []string{"-endpoint", url, "-redact-key", key}, spansWith(t, map[string]any{"peer": "10.20.30.40"}), &out, &errb); err != nil {
			t.Fatal(err)
		}
		return string(ipv4Token.Find(body(rcv)))
	}
	if a, b := token(), token(); a == "" || a != b {
		t.Errorf("tokens %q and %q from one key file differ", a, b)
	}
}

func TestSendProtoRefusesIdentifiers(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-ingest-key-0123456789")
	spans, err := cudaprof.ReadSpansJSONL(spansWith(t, map[string]any{"peer": "10.20.30.40"}))
	if err != nil {
		t.Fatal(err)
	}
	payload, err := cudaprof.MarshalTraces(spans, nil)
	if err != nil {
		t.Fatal(err)
	}
	rcv, url := newReceiver(t)
	var out, errb bytes.Buffer
	err = run(t.Context(), []string{"-endpoint", url, "-format", "proto"}, bytes.NewReader(payload), &out, &errb)
	if err == nil || !strings.Contains(err.Error(), "ipv4") {
		t.Fatalf("run: %v, want an ipv4 refusal", err)
	}
	if len(body(rcv)) != 0 {
		t.Error("posted a refused protobuf request")
	}
	if err := run(t.Context(), []string{"-endpoint", url, "-format", "proto", "-no-redact"}, bytes.NewReader(payload), &out, &errb); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(body(rcv), payload) {
		t.Error("-no-redact changed the protobuf request")
	}
}

// TestProtoText checks that an address followed by the tag byte of the
// next field, 'J', is still found: scanning the raw message would miss it.
func TestProtoText(t *testing.T) {
	spans, err := cudaprof.ReadSpansJSONL(spansWith(t, map[string]any{"peer": "10.20.30.40"}))
	if err != nil {
		t.Fatal(err)
	}
	payload, err := cudaprof.MarshalTraces(spans, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(payload, []byte("10.20.30.40J")) {
		t.Fatal("payload no longer puts a tag byte after the address; the test needs another input")
	}
	r := sys.NewRedactor([]byte("0123456789abcdef"), nil, nil)
	if r.Scan(payload)["ipv4"] != 0 {
		t.Fatal("the raw payload's address is found; the test needs another input")
	}
	if r.Scan(protoText(payload))["ipv4"] == 0 {
		t.Error("Scan(protoText) found no ipv4")
	}
	if bad := []byte("\x0a\xff"); !bytes.Equal(protoText(bad), bad) {
		t.Error("protoText of a malformed message is not the message")
	}
}
