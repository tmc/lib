package egvariantscmd

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// TestRefineDeviceSMs checks that -ptxas-refine takes the SM count from the
// rank device and leaves it zero without one, rather than assuming 132.
func TestRefineDeviceSMs(t *testing.T) {
	for _, tt := range []struct {
		device string
		want   int
	}{{"", 0}, {"NVIDIA GB10", 48}, {"NVIDIA H200", 132}} {
		sum, _, err := refineSpecFromPTXAS(spec{}, ptx.Report{}, "ptxas.log", tt.device)
		if err != nil {
			t.Fatal(err)
		}
		if sum.DeviceSMs != tt.want {
			t.Errorf("device %q: DeviceSMs = %d, want %d", tt.device, sum.DeviceSMs, tt.want)
		}
	}
}
