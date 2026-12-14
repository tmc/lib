package nvl72

import (
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// TestChooseTraysOnRackemu scores trays by fan-out measured on the
// emulated rack, with a 100 us hop-1 delay planted on one tray, and
// checks that the chosen placement moves off that tray, at 8 and at 72
// emulated ranks.
//
// Use virtual clocks so host scheduling cannot obscure the planted delay.
// TestEmuFanoutTable measures real-time fan-out separately.
func TestChooseTraysOnRackemu(t *testing.T) {
	const delay = 100 * time.Microsecond
	tests := []struct {
		ranks, slow int
		p           Placement
	}{
		{ranks: 8, slow: 0, p: Placement{TP: 4, EP: 1, DP: 1}},
		{ranks: 72, slow: 5, p: Placement{TP: 4, EP: 16, DP: 1}},
	}
	for _, tt := range tests {
		t.Run(fmt.Sprint(tt.ranks), func(t *testing.T) {
			if testing.Short() && tt.ranks > 8 {
				t.Skip("short")
			}
			rack := Topology{Trays: tt.ranks / 4, GPUsPerTray: 4}
			c := EmuConfig{
				Ranks:        tt.ranks,
				Topology:     rack,
				Steps:        200,
				Period:       time.Millisecond,
				Deadline:     900 * time.Microsecond,
				Epoch:        1,
				VirtualClock: true,
				Hop1: func(tray, step int) time.Duration {
					if tray == tt.slow {
						return delay
					}
					return 0
				},
			}
			r, err := RunEmuFanout(t.Context(), c)
			if errors.Is(err, hostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			var cost []time.Duration
			for tray, s := range r.PerTray(nil) {
				want := c.Steps * rack.GPUsPerTray
				if s.N != want || s.Missed != 0 || s.Min != s.Max {
					t.Fatalf("tray %d: want %d reads at a fixed latency, got %v", tray, want, s)
				}
				cost = append(cost, s.Min)
			}
			t.Logf("tray min latency: %v", cost)
			for tray, d := range cost {
				if tray != tt.slow && cost[tt.slow]-d != delay {
					t.Fatalf("tray %d: latency %v, want %v less than tray %d", tray, d, delay, tt.slow)
				}
			}
			trays, err := ChooseTrays(tt.p, rack, cost)
			if err != nil {
				t.Fatal(err)
			}
			if slices.Contains(trays, tt.slow) {
				t.Errorf("%v placed on trays %v, which include slow tray %d", tt.p, trays, tt.slow)
			}
			if len(trays) != tt.p.GPUs()/rack.GPUsPerTray {
				t.Errorf("%v placed on %d trays, want %d", tt.p, len(trays), tt.p.GPUs()/rack.GPUsPerTray)
			}
		})
	}
}
