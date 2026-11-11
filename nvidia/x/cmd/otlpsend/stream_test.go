package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/otlptest"
)

// protobufOK is a collector's full success for an OTLP/protobuf export.
var protobufOK = otlptest.Response{Header: http.Header{"Content-Type": {contentTypeProtobuf}}}

// newReceiver starts an in-process OTLP endpoint that accepts every POST.
func newReceiver(t *testing.T) (*otlptest.Sink, string) {
	t.Helper()
	s := otlptest.NewSink()
	s.SetDefault(protobufOK)
	t.Cleanup(s.Close)
	return s, s.URL
}

// seen reports whether some posted body contains name.
func seen(s *otlptest.Sink, name string) bool {
	for _, r := range s.Requests() {
		if bytes.Contains(r.Body, []byte(name)) {
			return true
		}
	}
	return false
}

// waitSeen waits until a posted body contains name.
func waitSeen(t *testing.T, s *otlptest.Sink, name string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	if _, err := s.AwaitMatch(ctx, func(r otlptest.Request) bool { return bytes.Contains(r.Body, []byte(name)) }); err != nil {
		t.Fatalf("no batch containing %q was posted", name)
	}
}

// stepJSONL returns one sampled step as llama-infer writes it: a step span
// and n-1 kernel spans, all under trace 1.
func stepJSONL(t *testing.T, step, n int) []byte {
	t.Helper()
	base := uint64(1_700_000_000_000_000_000 + step*1_000_000)
	stepID := fmt.Sprintf("%016x", step+1)
	spans := []cudaotlp.Span{{
		TraceID: "4bf92f3577b34da6a3ce929d0e0e4736",
		SpanID:  stepID,
		Name:    fmt.Sprintf("step-%d", step),
		Start:   base,
		End:     base + 900_000,
		Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindStep},
	}}
	for i := 1; i < n; i++ {
		spans = append(spans, cudaotlp.Span{
			TraceID:  "4bf92f3577b34da6a3ce929d0e0e4736",
			SpanID:   fmt.Sprintf("%08x%08x", step+1, i),
			ParentID: stepID,
			Name:     fmt.Sprintf("kernel-%d-%d", step, i),
			Start:    base + uint64(i)*1000,
			End:      base + uint64(i)*1000 + 500,
			Attrs:    map[string]any{"span_kind": cudaotlp.SpanKindKernel},
		})
	}
	var b bytes.Buffer
	if err := cudaotlp.WriteSpansJSONL(&b, spans); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func decodeSummary(t *testing.T, b []byte) sendSummary {
	t.Helper()
	var sum sendSummary
	if err := json.Unmarshal(b, &sum); err != nil {
		t.Fatalf("unmarshal summary %q: %v", b, err)
	}
	return sum
}

type runResult struct {
	err    error
	stdout []byte
	stderr string
}

func startRun(ctx context.Context, args []string, stdin io.Reader) <-chan runResult {
	c := make(chan runResult, 1)
	go func() {
		var out, errb bytes.Buffer
		err := run(ctx, args, stdin, &out, &errb)
		c <- runResult{err, out.Bytes(), errb.String()}
	}()
	return c
}

func waitRun(t *testing.T, c <-chan runResult) runResult {
	t.Helper()
	ctx := testdeadline.Context(t)
	select {
	case r := <-c:
		if r.err != nil {
			t.Fatalf("run: %v (stderr=%s)", r.err, r.stderr)
		}
		return r
	case <-ctx.Done():
		t.Fatalf("run did not return: %v", context.Cause(ctx))
	}
	panic("unreachable")
}

// TestStreamPostsBeforeEOF checks that -stream posts a step while its input
// is still open.
func TestStreamPostsBeforeEOF(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	rc, url := newReceiver(t)
	pr, pw := io.Pipe()
	done := startRun(context.Background(), []string{"-endpoint", url, "-stream", "-flush-interval", "20ms"}, pr)

	if _, err := pw.Write(stepJSONL(t, 0, 3)); err != nil {
		t.Fatal(err)
	}
	waitSeen(t, rc, "step-0")
	if _, err := pw.Write(stepJSONL(t, 1, 3)); err != nil {
		t.Fatal(err)
	}
	pw.Close()

	sum := decodeSummary(t, waitRun(t, done).stdout)
	if sum.Steps != 2 || sum.SpansSent != 6 || sum.SpansAccepted != 6 || sum.Batches < 2 {
		t.Fatalf("summary = %+v, want 2 steps, 6 spans in >=2 batches", sum)
	}
	if !seen(rc, "step-1") {
		t.Fatal("step-1 was not posted")
	}
}

// TestStreamBatchSize checks that -stream cuts batches at -batch-size.
func TestStreamBatchSize(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	tests := []struct {
		name      string
		batchSize int
		spans     int
		want      int
	}{
		{"exact", 5, 5, 1},
		{"split", 2, 5, 3},
		{"one", 1, 3, 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rc, url := newReceiver(t)
			args := []string{"-endpoint", url, "-stream", "-flush-interval", "1h", "-batch-size", fmt.Sprint(tt.batchSize)}
			r := waitRun(t, startRun(context.Background(), args, bytes.NewReader(stepJSONL(t, 0, tt.spans))))
			sum := decodeSummary(t, r.stdout)
			if sum.Batches != tt.want || len(rc.Requests()) != tt.want || sum.SpansSent != tt.spans {
				t.Fatalf("batches = %d (posts %d), spans %d; want %d batches, %d spans", sum.Batches, len(rc.Requests()), sum.SpansSent, tt.want, tt.spans)
			}
		})
	}
}

// TestStreamBadLine checks that a malformed line stops the stream with its
// line number.
func TestStreamBadLine(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	_, url := newReceiver(t)
	in := append(stepJSONL(t, 0, 2), "{not json\n"...)
	var out, errb bytes.Buffer
	err := run(context.Background(), []string{"-endpoint", url, "-stream"}, bytes.NewReader(in), &out, &errb)
	if err == nil || !strings.Contains(err.Error(), "line 3") {
		t.Fatalf("run = %v, want error naming line 3", err)
	}
}

// TestFollowFIFO mimics llama-infer writing one sampled step per open and
// close of -serve-iket-otlp-out pointed at a FIFO.
func TestFollowFIFO(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	rc, url := newReceiver(t)
	fifo := filepath.Join(t.TempDir(), "iket.fifo")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Skipf("mkfifo: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := startRun(ctx, []string{"-endpoint", url, "-follow", "-in", fifo, "-flush-interval", "20ms"}, nil)

	const steps = 4
	for i := range steps {
		f := openFIFOWriter(t, fifo)
		if _, err := f.Write(stepJSONL(t, i, 5)); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		waitSeen(t, rc, fmt.Sprintf("step-%d", i))
	}
	cancel()
	sum := decodeSummary(t, waitRun(t, done).stdout)
	if sum.Steps != steps || sum.SpansSent != steps*5 || sum.SpansRejected != 0 {
		t.Fatalf("summary = %+v, want %d steps, %d spans", sum, steps, steps*5)
	}
}

// openFIFOWriter opens fifo for writing as llama-infer does, failing the
// test if no reader opens it before the test's deadline.
func openFIFOWriter(t *testing.T, fifo string) *os.File {
	t.Helper()
	type result struct {
		f   *os.File
		err error
	}
	c := make(chan result, 1)
	go func() {
		f, err := os.OpenFile(fifo, os.O_WRONLY|os.O_APPEND, 0)
		c <- result{f, err}
	}()
	ctx := testdeadline.Context(t)
	select {
	case r := <-c:
		if r.err != nil {
			t.Fatal(r.err)
		}
		return r.f
	case <-ctx.Done():
		// Unblock the pending open so the goroutine exits.
		if r, err := os.OpenFile(fifo, os.O_RDONLY|syscall.O_NONBLOCK, 0); err == nil {
			defer r.Close()
			if res := <-c; res.f != nil {
				res.f.Close()
			}
		}
		t.Fatalf("no reader opened the FIFO: %v", context.Cause(ctx))
	}
	panic("unreachable")
}

// TestFollowFileGrowth checks that -follow on a regular file waits at EOF,
// including in the middle of a line.
func TestFollowFileGrowth(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	rc, url := newReceiver(t)
	path := filepath.Join(t.TempDir(), "iket.jsonl")
	if err := os.WriteFile(path, stepJSONL(t, 0, 2), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := startRun(ctx, []string{"-endpoint", url, "-follow", "-in", path, "-flush-interval", "20ms"}, nil)
	waitSeen(t, rc, "step-0")

	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	next := stepJSONL(t, 1, 2)
	half := len(next) / 3
	if _, err := f.Write(next[:half]); err != nil {
		t.Fatal(err)
	}
	time.Sleep(300 * time.Millisecond) // several polls see a partial line
	if _, err := f.Write(next[half:]); err != nil {
		t.Fatal(err)
	}
	waitSeen(t, rc, "step-1")
	cancel()
	sum := decodeSummary(t, waitRun(t, done).stdout)
	if sum.Steps != 2 || sum.SpansSent != 4 {
		t.Fatalf("summary = %+v, want 2 steps, 4 spans", sum)
	}
}

// TestFollowNeedsPath checks that -follow refuses stdin.
func TestFollowNeedsPath(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	var out, errb bytes.Buffer
	err := run(context.Background(), []string{"-endpoint", "http://127.0.0.1:1", "-follow"}, strings.NewReader(""), &out, &errb)
	if err == nil || !strings.Contains(err.Error(), "-follow needs -in") {
		t.Fatalf("run = %v, want -follow needs -in", err)
	}
}

// TestFollowTruncateAndRotate checks that -follow on a regular file starts
// over when the file is truncated and moves to the new file when the path is
// rotated.
func TestFollowTruncateAndRotate(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	tests := []struct {
		name  string
		reset func(t *testing.T, path string)
	}{
		{"truncate", func(t *testing.T, path string) {
			if err := os.Truncate(path, 0); err != nil {
				t.Fatal(err)
			}
		}},
		{"rotate", func(t *testing.T, path string) {
			if err := os.Rename(path, path+".1"); err != nil {
				t.Fatal(err)
			}
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rc, url := newReceiver(t)
			path := filepath.Join(t.TempDir(), "iket.jsonl")
			// The first step is longer than the second, so after a
			// truncation the file is shorter than the read offset.
			if err := os.WriteFile(path, stepJSONL(t, 0, 6), 0o644); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			done := startRun(ctx, []string{"-endpoint", url, "-follow", "-in", path, "-flush-interval", "20ms"}, nil)
			waitSeen(t, rc, "step-0")

			tt.reset(t, path)
			f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := f.Write(stepJSONL(t, 1, 1)); err != nil {
				t.Fatal(err)
			}
			f.Close()
			waitSeen(t, rc, "step-1")
			cancel()
			sum := decodeSummary(t, waitRun(t, done).stdout)
			if sum.Steps != 2 || sum.SpansSent != 7 {
				t.Fatalf("summary = %+v, want 2 steps, 7 spans", sum)
			}
		})
	}
}

// TestStreamInterruptFlushes checks that an interrupt posts the spans
// already read before returning.
func TestStreamInterruptFlushes(t *testing.T) {
	t.Setenv("HONEYCOMB_API_KEY", "test-key")
	rc, url := newReceiver(t)
	pr, pw := io.Pipe()
	defer pw.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := startRun(ctx, []string{"-endpoint", url, "-stream", "-flush-interval", "1h"}, pr)
	if _, err := pw.Write(stepJSONL(t, 0, 3)); err != nil {
		t.Fatal(err)
	}
	time.Sleep(200 * time.Millisecond) // let the reader decode the step
	if seen(rc, "step-0") {
		t.Fatal("step-0 posted before the interval or the interrupt")
	}
	cancel()
	sum := decodeSummary(t, waitRun(t, done).stdout)
	if sum.SpansSent != 3 || !seen(rc, "step-0") {
		t.Fatalf("summary = %+v, want the 3 pending spans posted on interrupt", sum)
	}
}
