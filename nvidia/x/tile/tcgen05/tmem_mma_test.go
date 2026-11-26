package tcgen05

import (
	"math"
	"testing"
	"time"
)

func TestAllocColumns(t *testing.T) {
	tests := []struct {
		name string
		cols int
		want uint32
	}{
		{"negative", -1, 32},
		{"zero", 0, 32},
		{"one", 1, 32},
		{"min", 32, 32},
		{"round_up", 33, 64},
		{"mid", 200, 256},
		{"max", MaxTMEMColumnsPerSM, MaxTMEMColumnsPerSM},
		{"above_max", MaxTMEMColumnsPerSM + 1, 0},
		{"pow2_above_max", 1024, 0},
		{"above_2_31", 1<<31 + 1, 0},
		{"max_int", math.MaxInt, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			done := make(chan uint32, 1)
			go func() { done <- allocColumns(tt.cols) }()
			select {
			case got := <-done:
				if got != tt.want {
					t.Errorf("allocColumns(%d) = %d, want %d", tt.cols, got, tt.want)
				}
			case <-time.After(10 * time.Second):
				t.Fatalf("allocColumns(%d) did not return", tt.cols)
			}
		})
	}
}
