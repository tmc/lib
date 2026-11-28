package rank

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that the tcgen05.ld of the ABFT row check
// takes its address from the caller's warp-uniform taddr, as PTX ISA 9.5
// requires, and not from the lane id.
func TestTMEMAddressUniform(t *testing.T) {
	ptx, err := EmitABFTAndWatchdogPTX(ABFTConfig{TileM: 4, TileN: 64, TileK: 32, WatchdogTimeoutNs: 5000}, "qs")
	if err != nil {
		t.Fatal(err)
	}
	n, bad := tmemaddr.CheckPTX(ptx)
	if n == 0 {
		t.Fatal("PTX has no tcgen05.ld")
	}
	for _, s := range bad {
		t.Errorf("lane-dependent tensor memory address: %v", s)
	}
}
