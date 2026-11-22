package cudalsp

import (
	"context"
	"errors"
	"net"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
)

func TestClientCancellation(t *testing.T) {
	wire, peer := net.Pipe()
	defer peer.Close()
	started := make(chan struct{})
	cancelled := make(chan struct{})
	server := NewServer(nil, ServerConfig{
		CorrectnessRunner: func(ctx context.Context, _ *Snapshot, _ CorrectnessParams) (cudakorrect.Verdict, error) {
			close(started)
			<-ctx.Done()
			close(cancelled)
			return cudakorrect.Verdict{}, ctx.Err()
		},
	})
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	go server.ServeStream(ctx, peer, peer)
	client := NewClient(wire)
	defer client.Close()
	if _, err := client.Initialize(ctx, InitializeParams{}); err != nil {
		t.Fatal(err)
	}
	const uri = "file:///kernel.cu"
	if err := client.DidOpen(TextDocumentItem{URI: uri, Version: 1, Text: "__global__ void k() {}"}); err != nil {
		t.Fatal(err)
	}
	reqCtx, stop := context.WithCancel(ctx)
	defer stop()
	errCh := make(chan error, 1)
	go func() {
		_, err := client.RunCorrectness(reqCtx, CorrectnessParams{URI: uri})
		errCh <- err
	}()
	select {
	case <-started:
		stop()
	case <-ctx.Done():
		t.Fatal("correctness request never started")
	}
	if err := <-errCh; !errors.Is(err, context.Canceled) {
		t.Fatalf("request error = %v", err)
	}
	select {
	case <-cancelled:
	case <-ctx.Done():
		t.Fatal("server did not cancel the request")
	}
	report, err := client.Diagnostics(ctx, uri)
	if err != nil || report.Kind != "full" {
		t.Fatalf("diagnostics after cancellation = %+v, %v", report, err)
	}
	if err := client.Shutdown(ctx); err != nil {
		t.Fatal(err)
	}
}
