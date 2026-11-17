package cuda_test

import (
	"io"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestCloseNilAndRepeatIdempotent(t *testing.T) {
	closers := []struct {
		name   string
		closer io.Closer
	}{
		{"nil Device", (*cuda.Device)(nil)},
		{"zero Device", &cuda.Device{}},
		{"nil Context", (*cuda.Context)(nil)},
		{"zero Context", &cuda.Context{}},
		{"nil Stream", (*cuda.Stream)(nil)},
		{"zero Stream", &cuda.Stream{}},
		{"nil Event", (*cuda.Event)(nil)},
		{"zero Event", &cuda.Event{}},
		{"nil EventTimer", (*cuda.EventTimer)(nil)},
		{"zero EventTimer", &cuda.EventTimer{}},
		{"nil Module", (*cuda.Module)(nil)},
		{"zero Module", &cuda.Module{}},
		{"nil Completion", (*cuda.Completion)(nil)},
		{"zero Completion", &cuda.Completion{}},
		{"nil Pool", (*cuda.Pool)(nil)},
		{"zero Pool", &cuda.Pool{}},
		{"nil Arena", (*cuda.Arena)(nil)},
		{"zero Arena", &cuda.Arena{}},
		{"zero Slice", cuda.Slice[float32]{}},
		{"zero HostAllocation", cuda.HostAllocation[byte]{}},
		{"zero MappedAllocation", cuda.MappedAllocation[uint32]{}},
		{"nil MappedStreamBridge", (*cuda.MappedStreamBridge)(nil)},
		{"zero MappedStreamBridge", &cuda.MappedStreamBridge{}},
	}

	for _, tc := range closers {
		t.Run(tc.name, func(t *testing.T) {
			for attempt := 1; attempt <= 3; attempt++ {
				if err := tc.closer.Close(); err != nil {
					t.Fatalf("attempt %d: Close() = %v, want nil", attempt, err)
				}
			}
		})
	}

	sim, err := cuda.NewSimulatedMapped[uint32](8)
	if err != nil {
		t.Fatalf("NewSimulatedMapped: %v", err)
	}
	if err := sim.Close(); err != nil {
		t.Fatalf("first sim.Close(): %v", err)
	}
	if err := sim.Close(); err != nil {
		t.Fatalf("repeat sim.Close(): %v", err)
	}
}
