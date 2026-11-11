package nvtelemetry

import (
	"bytes"
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/otlptest"
)

// TestSuppliedLogEventDelivery waits for the sink to receive the batch
// before Close, so Close only finishes the in-flight response. Its
// timeouts and the context deadline are hang guards.
func TestSuppliedLogEventDelivery(t *testing.T) {
	var payload bytes.Buffer
	if err := WriteOTLPLogs(&payload, []Reading{logEventFixture("ecc_error_event"), logEventFixture("device_reset_event")}, ExportOptions{}); err != nil {
		t.Fatal(err)
	}
	s := otlptest.NewSink()
	defer s.Close()
	d, err := NewLogsDelivery(DeliveryConfig{Endpoint: s.URL, Client: s.Client(), MaxQueuedBatches: 1, MaxQueuedBytes: 1 << 20, MaxBatchBytes: 1 << 20, MaxBatchDataPoints: 2, MaxResponseBytes: 4096, MaxAttempts: 1, InitialBackoff: time.Millisecond, MaxBackoff: time.Millisecond, BatchTimeout: time.Minute, RequestTimeout: time.Minute, ShutdownTimeout: time.Minute})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	if err := d.Enqueue(ctx, payload.Bytes()); err != nil {
		t.Fatal(err)
	}
	reqs, err := s.Await(ctx, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(reqs[0].Body, payload.Bytes()) {
		t.Fatal("delivery changed event encoding")
	}
	if err := d.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if reqs := s.Requests(); len(reqs) != 1 {
		t.Fatalf("sink received %d requests, want 1", len(reqs))
	}
	if st := d.Stats(); st.SucceededBatches != 1 || st.RejectedLogRecords != 0 || st.PendingBatches != 0 {
		t.Fatal(st)
	}
}
