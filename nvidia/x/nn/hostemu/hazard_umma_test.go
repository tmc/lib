package hostemu

import (
	"fmt"
	"testing"
)

// ummaSrc stands for a tcgen05 pipeline through the hooks umma.h is to
// call: thread 0 lands a stage with a bulk copy on full, and thread 32
// "issues an MMA" that reads it (eg_emu_hazard_umma_read) and commits to
// empty (eg_emu_hazard_umma_commit and the commit's arrival). Thread 0
// then waits on empty and refills the stage. MUT 1 drops the full wait;
// MUT 2 drops the commit's release, leaving the bare arrival.
const ummaSrc = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    unsigned char* const smem = eg_emu_dynamic_smem();
    uint64_t* const full = reinterpret_cast<uint64_t*>(smem);
    uint64_t* const empty = full + 1;
    unsigned char* const stage = smem + 128;
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(full, 1);
        eg_emu_mbar_init(empty, 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_arrive_expect_tx(full, 128);
        eg_emu_cp_async_bulk(stage, in, 128, full);
        eg_emu_mbar_wait(empty, 0);
        eg_emu_mbar_arrive_expect_tx(full, 128);
        eg_emu_cp_async_bulk(stage, in + 32, 128, full);
    }
    if (t == 32) {
#if MUT != 1
        eg_emu_mbar_wait(full, 0);
#endif
        eg_emu_hazard_umma_read(stage, 128);
#if MUT != 2
        eg_emu_hazard_umma_commit(empty);
#endif
        eg_emu_mbar_arrive_effect(empty, [] {});
        eg_emu_mbar_wait(full, 1);
    }
}`

// TestHazardUMMAHooks checks the hooks umma.h is to call, by calling them
// directly: the MMA's read races with a copy it does not wait for, and a
// refill after the commit is ordered only by the commit's release.
func TestHazardUMMAHooks(t *testing.T) {
	tests := []struct {
		name string
		mut  int
		want bool
	}{
		{"waits for the stage, commits", 0, false},
		{"reads the stage before it lands", 1, true},
		{"commit without release", 2, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			rep := checkHazards(t, ummaSrc, Launch{
				Kernel:      "k",
				Grid:        Dim3{X: 1},
				Block:       Dim3{X: 64},
				SharedBytes: 1024,
				Flags:       []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
			}, BufferArg("in", "uint32_t", make([]byte, 4*64)), ZeroBufferArg("out", "uint32_t", 64))
			if got := rep.Has(HazardSharedRace); got != tt.want {
				t.Fatalf("Has(%q) = %v, want %v (hazards: %+v)", HazardSharedRace, got, tt.want, rep.Hazards)
			}
			if !tt.want && len(rep.Hazards) != 0 {
				t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
			}
		})
	}
}
