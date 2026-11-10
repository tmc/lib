package nvtelemetry

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func spooledFiles(t *testing.T, dir string) int {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), "spool-") {
			n++
		}
	}
	return n
}

// outageSink answers 503 until recovered is set, then 200.
func outageSink(recovered *atomic.Bool, delivered *atomic.Int32) *httptest.Server {
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.ReadAll(r.Body)
		if !recovered.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		delivered.Add(1)
		_, _ = io.WriteString(w, `{}`)
	}))
}

// An outage longer than MaxAttempts covers keeps the batch on disk, and
// it is delivered once the sink recovers.
func TestDurableDeliveryOutlivesAttempts(t *testing.T) {
	var recovered atomic.Bool
	var delivered atomic.Int32
	s := outageSink(&recovered, &delivered)
	defer s.Close()
	dir := filepath.Join(t.TempDir(), "spool")
	cfg := durableDeliveryTestConfig(s, dir)
	cfg.Delivery.MaxAttempts = 3
	d, err := NewDurableDelivery(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close(context.Background())
	if err := d.Enqueue(t.Context(), []byte(deliveryFixture)); err != nil {
		t.Fatal(err)
	}

	time.Sleep(2 * time.Second)
	if st := d.Stats(); st.OutageResponses <= uint64(cfg.Delivery.MaxAttempts) || st.FailedBatches != 0 || st.PendingSpool != 1 {
		t.Fatalf("during outage: %+v, want more than %d outage responses, the batch still spooled", st, cfg.Delivery.MaxAttempts)
	}
	if n := spooledFiles(t, dir); n != 1 {
		t.Fatalf("during outage: %d spooled files, want 1", n)
	}

	recovered.Store(true)
	deadline := time.Now().Add(5 * time.Second)
	for d.Stats().SucceededBatches != 1 {
		if time.Now().After(deadline) {
			t.Fatalf("batch not delivered after the sink recovered: %+v", d.Stats())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err := d.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	if st := d.Stats(); delivered.Load() != 1 || st.FailedBatches != 0 || st.EvictedBatches != 0 || spooledFiles(t, dir) != 0 {
		t.Fatalf("after recovery: delivered %d, %+v, %d spooled files", delivered.Load(), st, spooledFiles(t, dir))
	}
}

// A batch undeliverable for longer than MaxSpoolAge is evicted and counted.
func TestDurableDeliveryEvictsByAge(t *testing.T) {
	var recovered atomic.Bool
	var delivered atomic.Int32
	s := outageSink(&recovered, &delivered)
	defer s.Close()
	dir := filepath.Join(t.TempDir(), "spool")
	cfg := durableDeliveryTestConfig(s, dir)
	cfg.MaxSpoolAge = 300 * time.Millisecond
	d, err := NewDurableDelivery(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Close(context.Background())
	if err := d.Enqueue(t.Context(), []byte(deliveryFixture)); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for d.Stats().EvictedBatches != 1 {
		if time.Now().After(deadline) {
			t.Fatalf("batch not evicted: %+v", d.Stats())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if st := d.Stats(); st.FailedBatches != 0 || st.PendingSpool != 0 || spooledFiles(t, dir) != 0 {
		t.Fatalf("after eviction: %+v, %d spooled files", st, spooledFiles(t, dir))
	}
}

// Close during an outage leaves the batch on disk for the next start.
func TestDurableDeliveryCloseDuringOutageKeepsBatch(t *testing.T) {
	var recovered atomic.Bool
	var delivered atomic.Int32
	s := outageSink(&recovered, &delivered)
	defer s.Close()
	dir := filepath.Join(t.TempDir(), "spool")
	cfg := durableDeliveryTestConfig(s, dir)
	cfg.Delivery.ShutdownTimeout = 500 * time.Millisecond
	d, err := NewDurableDelivery(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.Enqueue(t.Context(), []byte(deliveryFixture)); err != nil {
		t.Fatal(err)
	}
	if err := d.Close(context.Background()); err == nil {
		t.Fatal("Close during an outage reported complete delivery")
	}
	<-d.Done()
	if st := d.Stats(); st.FailedBatches != 0 || st.PendingSpool != 1 || spooledFiles(t, dir) != 1 {
		t.Fatalf("after Close: %+v, %d spooled files", d.Stats(), spooledFiles(t, dir))
	}
}
