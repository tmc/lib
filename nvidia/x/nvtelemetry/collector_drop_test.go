package nvtelemetry_test

import (
	"bytes"
	"context"
	"io"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nvtelemetry"
)

// TestCollectorDroppedIsNotLost checks that a sample a full buffer does not
// retain is still delivered and counted as dropped, not lost, while a sample
// whose write fails is counted as lost.
func TestCollectorDroppedIsNotLost(t *testing.T) {
	const steps = 4
	tests := []struct {
		name     string
		out      func(*bytes.Buffer) io.Writer
		cfg      nvtelemetry.CollectorConfig
		written  int
		dropped  uint64
		lost     uint64
		complete bool
	}{
		{"drop-on-full", func(b *bytes.Buffer) io.Writer { return b }, nvtelemetry.CollectorConfig{MaxBufferedRecords: 1, DropOnFull: true}, steps, steps - 1, 0, true},
		{"drop-policy", func(b *bytes.Buffer) io.Writer { return b }, nvtelemetry.CollectorConfig{MaxBufferedRecords: 2, BudgetPolicy: nvtelemetry.BudgetExceededDrop}, steps, steps - 2, 0, true},
		{"unbounded", func(b *bytes.Buffer) io.Writer { return b }, nvtelemetry.CollectorConfig{}, steps, 0, 0, true},
		{"failing-writer", func(b *bytes.Buffer) io.Writer { return &failAfter{w: b, n: 2} }, nvtelemetry.CollectorConfig{MaxBufferedRecords: 1, DropOnFull: true}, 1, 1, 1, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sampler := nvtelemetry.NewFakeSampler(nvtelemetry.DeviceMetadata{UUID: "GPU-drop"})
			clock := nvtelemetry.NewFakeClock(1_000_000_000, 1_700_000_000_000_000_000)
			tt.cfg.IntervalNanos = int64(time.Second)
			var b bytes.Buffer
			c := nvtelemetry.NewCollector("drop", sampler, clock, tt.cfg, nvtelemetry.NewWriter(tt.out(&b), nvtelemetry.CollectorConfig{}))
			var hooked int
			c.SetSampleHook(func(nvtelemetry.Sample) { hooked++ })
			if err := c.InitStream(); err != nil {
				t.Fatal(err)
			}
			for range steps {
				if err := c.Step(context.Background()); err != nil {
					break // a failed write ends collection
				}
				clock.Advance(time.Second)
			}
			m := c.Manifest()
			if m.DroppedSamples != tt.dropped || m.LostRecords != tt.lost {
				t.Errorf("dropped, lost = %d, %d; want %d, %d", m.DroppedSamples, m.LostRecords, tt.dropped, tt.lost)
			}
			if hooked != tt.written {
				t.Errorf("hooked %d samples, want %d", hooked, tt.written)
			}
			if tt.complete {
				m, err := c.Stop()
				if err != nil {
					t.Fatal(err)
				}
				if !m.IsComplete {
					t.Errorf("run with only dropped samples incomplete: %s", m.IncompleteReason)
				}
				_, _, written, err := nvtelemetry.ReadStream(&b, 0)
				if err != nil {
					t.Fatalf("read stream: %v", err)
				}
				if len(written) != tt.written {
					t.Errorf("wrote %d samples, want %d", len(written), tt.written)
				}
			}
		})
	}
}

// failAfter passes n writes to w and fails the rest.
type failAfter struct {
	w io.Writer
	n int
}

func (f *failAfter) Write(p []byte) (int, error) {
	if f.n == 0 {
		return 0, io.ErrClosedPipe
	}
	f.n--
	return f.w.Write(p)
}
