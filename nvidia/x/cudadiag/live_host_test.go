package cudadiag

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

func ExampleCollectHostEvidence() {
	_, err := CollectHostEvidence(context.Background(), cudatracehost.Config{}, 0, 0, io.Discard, nil)
	fmt.Println(err != nil)
	// Output: true
}

func TestHostEvidenceAdmission(t *testing.T) {
	cfg := cudatracehost.Config{Symbols: []string{"cuLaunchKernel"}}
	if _, err := CollectHostEvidence(context.Background(), cfg, 1, 10, io.Discard, nil); err == nil {
		t.Fatal("unbounded capture accepted")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := CollectHostEvidence(ctx, cfg, 1, 10, io.Discard, nil); err == nil {
		t.Fatal("cancellation accepted")
	}
	var raw bytes.Buffer
	w := hostRawWriter{writer: &raw, written: 64 << 20}
	if _, err := w.Write([]byte("x")); err == nil {
		t.Fatal("byte cap bypassed")
	}
	w = hostRawWriter{writer: shortHostWriter{}}
	if _, err := w.Write([]byte("x")); !errors.Is(err, io.ErrShortWrite) {
		t.Fatalf("short write: %v", err)
	}
}

type shortHostWriter struct{}

func (shortHostWriter) Write(p []byte) (int, error) { return 0, nil }
