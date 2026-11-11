package nvl72

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// TestNVL72MatchesTopology checks the rack constants against the one
// GB200 NVL72 topology value.
func TestNVL72MatchesTopology(t *testing.T) {
	rack := racktopology.GB200NVL72
	if NVL72NumTrays != rack.Trays || NVL72GPUsPerTray != rack.GPUsPerTray || NVL72MaxRanks != rack.GPUs() {
		t.Errorf("NVL72 constants: %d trays of %d, %d ranks; racktopology.GB200NVL72 is %+v, %d GPUs",
			NVL72NumTrays, NVL72GPUsPerTray, NVL72MaxRanks, rack, rack.GPUs())
	}
}
