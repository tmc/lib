package tcgen05

import "testing"

// TestUMMABF16LagLane runs both shapes of TestUMMABF16ExactHostEmu with
// EG_EMU_LAG_LANE=1, which holds lane 1 of each warp at every mbarrier
// parity wait until the rest of the block is blocked. Both shapes have
// more K tiles than stages, so the MMA warp's lane 0 releases each stage
// for refill while lane 1 may not yet have waited on it. The kernel
// reconverges the warp with __syncwarp before lane 0 commits to empty[s],
// so lane 1's wait precedes the refill and the run completes bit-exact.
// If the commit preceded the __syncwarp, lane 1 would wait on a phase of
// full[s] that never completes and the emulator would report a deadlock
// in mbarrier wait.
func TestUMMABF16LagLane(t *testing.T) {
	testUMMABF16Exact(t, []string{"-DEG_EMU_LAG_LANE=1"})
}
