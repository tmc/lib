package nvl72

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/rackemu"
	"github.com/tmc/lib/nvidia/x/racktopology"
)

// TestChooseTraysOnRackemu scores trays by fan-out measured on the
// emulated rack, with a 100 us hop-1 delay planted on one tray, and
// checks that the chosen placement moves off that tray, at 8 and at 72
// emulated ranks.
//
// The cost is each tray's minimum latency. A loaded host can push any
// percentile of any tray past 100 us, but no rank of the slow tray reads
// a step sooner than 100 us after the planner's write, and over 200
// steps every other tray reads sooner at least once, so the minimum
// separates them whatever the load.
func TestChooseTraysOnRackemu(t *testing.T) {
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
			rack := racktopology.Topology{Trays: tt.ranks / 4, GPUsPerTray: 4}
			c := rackemu.Config{
				Ranks:    tt.ranks,
				Topology: rack,
				Steps:    200,
				Period:   time.Millisecond,
				Deadline: 900 * time.Microsecond,
				Epoch:    1,
				Hop1: func(tray, step int) time.Duration {
					if tray == tt.slow {
						return 100 * time.Microsecond
					}
					return 0
				},
			}
			r, err := rackemu.Run(context.Background(), c)
			if errors.Is(err, cudahostemu.ErrNoCompiler) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			var cost []time.Duration
			for _, s := range r.PerTray(nil) {
				cost = append(cost, s.Min)
			}
			t.Logf("tray min latency: %v", cost)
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
