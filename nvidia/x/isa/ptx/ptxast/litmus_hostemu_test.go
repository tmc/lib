package ptxast_test

import (
	"encoding/binary"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// This host translation follows litmusCLC's one cancellation per resident
// CTA. The all-resident case exercises the failed-cancel path. The other
// case starts half the physical grid and exercises successful cancellation.
func TestLitmusReplayCLCEmulation(t *testing.T) {
	const src = `
__global__ void clc_litmus(uint32_t* out) {
    __shared__ uint4 resp;
    __shared__ uint64_t bar;
    atomicAdd(&out[blockIdx.x], 1u);
    eg_emu_clc_record_tile(blockIdx.x);
    eg_emu_mbar_init(&bar, 1);
    eg_emu_mbar_arrive_expect_tx(&bar, 16);
    eg_emu_clc_try_cancel_async(&resp, &bar);
    eg_emu_clc_wait(&bar, 0);
    if (eg_emu_clc_query_is_canceled(resp)) {
        const unsigned tile = eg_emu_clc_query_first_ctaid_x(resp);
        atomicAdd(&out[tile], 1u);
        eg_emu_clc_record_tile(tile);
    }
}`
	replay, err := ptxast.BuildLitmusReplay(2|(5<<16), "")
	if err != nil {
		t.Fatal(err)
	}
	grid := int(replay.LaunchShape.Grid)
	for _, tc := range []struct {
		name   string
		active int
	}{
		{"all resident", grid},
		{"cancellation", (grid + 1) / 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := make([]byte, 4*grid)
			err := hostemu.RunWithCLC(testdeadline.Context(t), src, tc.active, grid,
				hostemu.Dim3{X: int(replay.LaunchShape.Block)}, 0, hostemu.BufferArg("out", "uint32_t", b))
			if err != nil {
				t.Fatal(err)
			}
			got := make([]uint32, grid)
			for i := range got {
				got[i] = binary.LittleEndian.Uint32(b[4*i:])
			}
			if err := replay.CheckOutput(got); err != nil {
				t.Fatal(err)
			}
		})
	}
}
