package main

import (
	"context"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// slowCancelTransport holds each request until it is cancelled, and then
// takes a while longer to return, as a request stuck in the network does.
type slowCancelTransport struct{}

func (slowCancelTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	<-r.Context().Done()
	time.Sleep(200 * time.Millisecond)
	return nil, r.Context().Err()
}

// When the shutdown window expires during a send, Close returns before
// the cancelled worker exits. closeDurable must not return until each
// worker has released its spool lease.
func TestCloseDurableReleasesLeases(t *testing.T) {
	var deliveries []*nvtelemetry.DurableDelivery
	var dirs []string
	for _, name := range []string{"metrics", "logs"} {
		dir := filepath.Join(t.TempDir(), name)
		d, err := nvtelemetry.NewDurableDelivery(nvtelemetry.DurableDeliveryConfig{
			Delivery:        nvtelemetry.DeliveryConfig{Endpoint: "http://sink.invalid/v1/metrics", Client: &http.Client{Transport: slowCancelTransport{}}, MaxQueuedBatches: 4, MaxQueuedBytes: 4096, MaxBatchBytes: 2048, MaxBatchDataPoints: 10, MaxResponseBytes: 1024, MaxAttempts: 1, BatchTimeout: 10 * time.Second, RequestTimeout: 10 * time.Second, ShutdownTimeout: 50 * time.Millisecond},
			SpoolDir:        dir,
			Owner:           "close-test",
			MaxSpoolBatches: 4,
			MaxSpoolBytes:   1 << 20,
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := d.Enqueue(t.Context(), []byte(reloadPayload)); err != nil {
			t.Fatal(err)
		}
		deliveries = append(deliveries, d)
		dirs = append(dirs, dir)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	err := closeDurable(ctx, 5*time.Second, deliveries[0], nil, deliveries[1], nil)
	if !errors.Is(err, nvtelemetry.ErrDeliveryIncomplete) {
		t.Errorf("closeDurable = %v, want ErrDeliveryIncomplete", err)
	}
	for _, dir := range dirs {
		if _, err := os.Lstat(filepath.Join(dir, "lease")); !os.IsNotExist(err) {
			t.Errorf("closeDurable returned still holding the %s lease", filepath.Base(dir))
		}
	}
}
