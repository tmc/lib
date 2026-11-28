package nvl72

import (
	"testing"

	"github.com/tmc/lib/nvidia/internal/tmemaddr"
)

// TestTMEMAddressUniform checks that every tcgen05.ld and tcgen05.st in
// the PTX listings here takes its address from a warp-uniform register, as
// PTX ISA 9.5 requires, and not from the lane id.
func TestTMEMAddressUniform(t *testing.T) {
	ring, err := ContextParallelSchedule{Target: "sm_100a", Mode: CPStripedRing, SeqLen: 1 << 20, HeadDim: 128, NumQHeads: 8, NumKVHeads: 8, RingDeg: 16}.RingPTX("cp_ring")
	if err != nil {
		t.Fatal(err)
	}
	moe, err := EmitSwitchMoEBackwardEpiloguePTX(MoEBackwardCombineConfig{Target: "sm_100a", NumRanks: 72, NumExperts: 256, TopK: 8, HiddenDim: 7168, UseSwitchRed: true}, "moe_bwd_epi")
	if err != nil {
		t.Fatal(err)
	}
	for name, ptx := range map[string]string{"ring": ring, "moe backward": moe} {
		n, bad := tmemaddr.CheckPTX(ptx)
		if n == 0 {
			t.Errorf("%s: PTX has no tcgen05.ld or tcgen05.st", name)
		}
		for _, s := range bad {
			t.Errorf("%s: lane-dependent tensor memory address: %v", name, s)
		}
	}
}
