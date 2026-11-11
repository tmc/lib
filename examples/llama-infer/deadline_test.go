package main

import (
	"context"
	"testing"
	"time"
)

// testDeadlineContext returns a context derived from t.Context that ends
// shortly before the test binary's deadline: a tenth of the time remaining,
// at most 10s. A fixed timeout around a slow host emulation fails on a
// loaded host, and fails as "signal: killed"; this one gives the work all
// the time the run allows, and still ends before go test -timeout panics so
// the test can say it timed out. With no deadline (go test -timeout 0) it
// does not time out.
func testDeadlineContext(t *testing.T) context.Context {
	t.Helper()
	dl, ok := t.Deadline()
	if !ok {
		return t.Context()
	}
	margin := min(time.Until(dl)/10, 10*time.Second)
	ctx, cancel := context.WithDeadline(t.Context(), dl.Add(-margin))
	t.Cleanup(cancel)
	return ctx
}
