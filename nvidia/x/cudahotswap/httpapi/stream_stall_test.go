package httpapi

import (
	"context"
	"fmt"
	"net"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudahotswap"
)

// floodWatchService emits large results until the transport refuses one.
type floodWatchService struct {
	fakeService
	started chan struct{}
	done    chan error
	emitted atomic.Int64
}

func (s *floodWatchService) Watch(ctx context.Context, _ cudahotswap.WatchConfig, emit func(string, *cudahotswap.PushResult, error) error) error {
	close(s.started)
	big := &cudahotswap.PushResult{Report: cudahotswap.Report{Outcome: cudahotswap.OutcomeOK, Reason: strings.Repeat("x", 1<<20)}}
	for {
		s.emitted.Add(1)
		if err := emit("kernel", big, nil); err != nil {
			s.done <- err
			return err
		}
	}
}

// stalledWatch starts a watch stream from a client that never reads.
func stalledWatch(t *testing.T, h *Handler) {
	t.Helper()
	server := httptest.NewServer(h)
	t.Cleanup(server.Close)
	conn, err := net.Dial("tcp", server.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { conn.Close() })
	body := `{"label":"stalled"}`
	fmt.Fprintf(conn, "POST /v1/watch HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", len(body), body)
}

func TestStalledStreamTimesOut(t *testing.T) {
	defer func(d time.Duration) { streamWriteTimeout = d }(streamWriteTimeout)
	streamWriteTimeout = 200 * time.Millisecond
	service := &floodWatchService{started: make(chan struct{}), done: make(chan error, 1)}
	h, err := New(service, Resources{})
	if err != nil {
		t.Fatal(err)
	}
	stalledWatch(t, h)
	wait := testdeadline.Context(t)
	select {
	case <-service.done:
	case <-wait.Done():
		t.Fatalf("stalled client held the watch stream past the write timeout: %v", context.Cause(wait))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := h.Close(ctx); err != nil {
		t.Fatal(err)
	}
}

func TestCloseUnblocksStalledStream(t *testing.T) {
	service := &floodWatchService{started: make(chan struct{}), done: make(chan error, 1)}
	h, err := New(service, Resources{})
	if err != nil {
		t.Fatal(err)
	}
	stalledWatch(t, h)
	// Wait until a write is stuck on the full connection. Otherwise the
	// next frame would observe cancellation without any deadline.
	<-service.started
	for n := int64(-1); n != service.emitted.Load(); {
		n = service.emitted.Load()
		time.Sleep(300 * time.Millisecond)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := h.Close(ctx); err != nil {
		t.Fatalf("Close with stalled stream: %v", err)
	}
	select {
	case <-service.done:
	default:
		t.Fatal("watch still running after Close")
	}
}
