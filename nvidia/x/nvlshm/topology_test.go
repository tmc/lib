//go:build !windows

package nvlshm

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// TestNVL72MatchesTopology checks the rack constants against the one
// GB200 NVL72 topology value.
func TestNVL72MatchesTopology(t *testing.T) {
	rack := racktopology.GB200NVL72
	if NVL72Trays != rack.Trays || NVL72GPUsPerTray != rack.GPUsPerTray || NVL72TotalGPUs != rack.GPUs() {
		t.Errorf("NVL72 constants: %d trays of %d, %d GPUs; racktopology.GB200NVL72 is %+v, %d GPUs",
			NVL72Trays, NVL72GPUsPerTray, NVL72TotalGPUs, rack, rack.GPUs())
	}
}
