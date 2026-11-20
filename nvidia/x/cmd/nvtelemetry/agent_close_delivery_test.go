package main

import (
	"context"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

const closeDeliveryPayload = `{"resourceMetrics":[{"resource":{},"scopeMetrics":[{"scope":{"name":"nvtelemetry"},"metrics":[{"name":"nvtelemetry.power","unit":"W","gauge":{"dataPoints":[{"timeUnixNano":"10","asDouble":46}]}}]}]}]}`

// cancelTransport blocks each request until its context is canceled.
type cancelTransport struct{}

func (cancelTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	<-r.Context().Done()
	return nil, r.Context().Err()
}

// A worker that Close cancels exits at once, in the same instant, so
// closeDelivery must report it done: whether a reload retires or retains
// the old target must not depend on goroutine scheduling.
func TestCloseDeliveryWaitsForCanceledWorker(t *testing.T) {
	for range 50 {
		synctest.Test(t, func(t *testing.T) {
			d, err := telemetry.NewDelivery(telemetry.DeliveryConfig{
				Endpoint:           "http://close.invalid/v1/metrics",
				Client:             &http.Client{Transport: cancelTransport{}},
				MaxQueuedBatches:   2,
				MaxQueuedBytes:     1 << 16,
				MaxBatchBytes:      1 << 15,
				MaxBatchDataPoints: 64,
				MaxResponseBytes:   1 << 10,
				MaxAttempts:        1,
				InitialBackoff:     1,
				MaxBackoff:         1,
				BatchTimeout:       time.Hour,
				RequestTimeout:     time.Hour,
				ShutdownTimeout:    time.Hour,
			})
			if err != nil {
				t.Fatal(err)
			}
			defer d.Close(context.Background())
			if err := d.Enqueue(context.Background(), []byte(closeDeliveryPayload)); err != nil {
				t.Fatal(err)
			}
			synctest.Wait()
			ctx, cancel := context.WithTimeout(context.Background(), time.Second)
			defer cancel()
			done, err := closeDelivery(ctx, d)
			if !done {
				t.Fatalf("closeDelivery = false, %v: worker canceled by Close reported still running", err)
			}
		})
	}
}
