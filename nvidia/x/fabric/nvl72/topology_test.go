//go:build !windows

package nvl72

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/fabric/nvlshm"
)

// TestNVL72MatchesTopology checks the rack constants against the one
// GB200 NVL72 topology value.
func TestNVL72MatchesTopology(t *testing.T) {
	rack := GB200NVL72
	if NVL72NumTrays != rack.Trays || NVL72GPUsPerTray != rack.GPUsPerTray || NVL72MaxRanks != rack.GPUs() {
		t.Errorf("NVL72 constants: %d trays of %d, %d ranks; GB200NVL72 is %+v, %d GPUs",
			NVL72NumTrays, NVL72GPUsPerTray, NVL72MaxRanks, rack, rack.GPUs())
	}
	if nvlshm.NVL72Trays != rack.Trays || nvlshm.NVL72GPUsPerTray != rack.GPUsPerTray || nvlshm.NVL72TotalGPUs != rack.GPUs() {
		t.Errorf("nvlshm NVL72 constants: %d trays of %d, %d GPUs; GB200NVL72 is %+v, %d GPUs",
			nvlshm.NVL72Trays, nvlshm.NVL72GPUsPerTray, nvlshm.NVL72TotalGPUs, rack, rack.GPUs())
	}
}
