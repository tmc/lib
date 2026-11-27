package hostemu

import (
	"fmt"
	"strings"
	"testing"
)

// ummaSrc stands for a tcgen05 pipeline through the hooks umma.h is to
// call: thread 0 lands a stage with a bulk copy on full, and thread 32
// "issues an MMA" that reads it (eg_emu_hazard_umma_read) and commits to
// empty (eg_emu_hazard_umma_commit and the commit's arrival). Thread 0
// then waits on empty and refills the stage. MUT 1 drops the full wait;
// MUT 2 drops the commit's release, leaving the bare arrival. MUT 3
// releases the stage with a plain arrive on empty right after the issue
// and commits to done instead, so the refill can land while the tensor
// core still reads the operand. MUT 4 has the issuer overwrite its own
// operand before its commit's phase completes; MUT 5 waits for that phase
// first. MUT 4 and 5 leave out the refill.
const ummaSrc = `
__global__ void k(const uint32_t* in, uint32_t* out) {
    unsigned char* const smem = eg_emu_dynamic_smem();
    uint64_t* const full = reinterpret_cast<uint64_t*>(smem);
    uint64_t* const empty = full + 1;
    uint64_t* const done = full + 2;
    unsigned char* const stage = smem + 128;
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(full, 1);
        eg_emu_mbar_init(empty, 1);
        eg_emu_mbar_init(done, 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_arrive_expect_tx(full, 128);
        eg_emu_cp_async_bulk(stage, in, 128, full);
#if MUT < 4
        eg_emu_mbar_wait(empty, 0);
        eg_emu_mbar_arrive_expect_tx(full, 128);
        eg_emu_cp_async_bulk(stage, in + 32, 128, full);
#endif
    }
    if (t == 32) {
#if MUT != 1
        eg_emu_mbar_wait(full, 0);
#endif
        eg_emu_hazard_umma_read(stage, 128);
#if MUT == 3
        eg_emu_mbar_arrive(empty);
        eg_emu_hazard_umma_commit(done);
        eg_emu_mbar_arrive_effect(done, [] {});
#else
#if MUT != 2
        eg_emu_hazard_umma_commit(empty);
#endif
        eg_emu_mbar_arrive_effect(empty, [] {});
#endif
#if MUT == 5
        eg_emu_mbar_wait(empty, 0);
#endif
#if MUT >= 4
        eg_emu_smem_write(stage, 4);
#else
        eg_emu_mbar_wait(full, 1);
#endif
    }
}`

// TestHazardUMMAHooks checks the hooks umma.h is to call, by calling them
// directly: the MMA's read races with a copy it does not wait for, and a
// write to an operand races with the MMA's read unless the writer
// observed the completion of a commit that covers the MMA.
func TestHazardUMMAHooks(t *testing.T) {
	tests := []struct {
		name string
		mut  int
		want string // a substring of the race's detail, or "" for no hazard
		copy bool   // whether the race involves a copy's write
	}{
		{"waits for the stage, commits", 0, "", false},
		{"reads the stage before it lands", 1, "bulk copy", true},
		{"commit without release", 2, "bulk copy", true},
		{"releases the stage before the commit", 3, "tcgen05.mma operand read", true},
		{"issuer overwrites its operand before the commit completes", 4, "tcgen05.mma operand read", false},
		{"issuer overwrites its operand after the commit completes", 5, "", false},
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
			if tt.want == "" {
				if len(rep.Hazards) != 0 {
					t.Fatalf("got unexpected hazards: %+v", rep.Hazards)
				}
				return
			}
			races := rep.Races()
			found := false
			for _, r := range races {
				if strings.Contains(r.Detail, tt.want) {
					found = true
					if r.Copy != tt.copy {
						t.Errorf("race %+v: Copy = %v, want %v", r, r.Copy, tt.copy)
					}
				}
			}
			if !found {
				t.Fatalf("no race naming %q (hazards: %+v)", tt.want, rep.Hazards)
			}
		})
	}
}
