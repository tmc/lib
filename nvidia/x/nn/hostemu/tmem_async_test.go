package hostemu

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// tmemAsyncSrc computes a 128x32 accumulator of 16s (ones times ones,
// K=16), and each thread loads four columns of its lane with
// eg_emu_tcgen05_ld_f32. MUT selects where the load is waited on:
//
//	0  waits, then stores the registers and deallocates
//	1  deallocates the columns before the wait
//	2  stores the registers before the wait
//	3  issues an MMA into the columns before the wait
//	4  waits, then issues the MMA of 3
//
// __syncthreads orders each misuse after every thread's load.
const tmemAsyncSrc = `
__global__ void k(float* out) {
    __shared__ uint16_t sa[128 * 16];
    __shared__ uint16_t sb[32 * 16];
    __shared__ uint32_t tmem_d;
    const int tid = threadIdx.x;
    for (int i = tid; i < 128 * 16; i += 128) sa[i] = 0x3f80u; // 1.0 in bf16
    for (int i = tid; i < 32 * 16; i += 128) sb[i] = 0x3f80u;
    if (tid == 0) eg_emu_tmem_alloc(&tmem_d, 32);
    __syncthreads();
    if (tid == 0) {
        eg_emu_tcgen05_mma_bf16(tmem_d, sa, sb, 128, 32, 16, 0);
        eg_emu_tcgen05_commit();
    }
    __syncthreads();
    eg_emu_tcgen05_wait();
    __syncthreads();
    float vals[4];
    eg_emu_tcgen05_ld_f32(vals, tmem_d, tid, 0, 4);
#if MUT == 2
    for (int j = 0; j < 4; ++j) out[tid * 4 + j] = vals[j];
#endif
#if MUT == 0 || MUT == 4
    eg_emu_tcgen05_wait_ld();
#endif
    __syncthreads();
#if MUT == 1
    if (tid == 0) eg_emu_tmem_dealloc(tmem_d, 32);
#endif
#if MUT == 3 || MUT == 4
    if (tid == 0) {
        eg_emu_tcgen05_mma_bf16(tmem_d, sa, sb, 128, 32, 16, 1);
        eg_emu_tcgen05_commit();
    }
#endif
    __syncthreads();
#if MUT != 0 && MUT != 4
    eg_emu_tcgen05_wait_ld();
#endif
#if MUT != 2
    for (int j = 0; j < 4; ++j) out[tid * 4 + j] = vals[j];
#endif
    __syncthreads();
#if MUT != 1
    if (tid == 0) eg_emu_tmem_dealloc(tmem_d, 32);
#endif
}
`

// TestTMEMAsyncLoad checks that tcgen05.ld completes only at
// tcgen05.wait::ld: a dealloc, a register read or an MMA into the
// columns before the wait is an error, and the fixed kernels load the
// accumulator.
func TestTMEMAsyncLoad(t *testing.T) {
	ctx := testdeadline.Context(t)
	cxx, err := Compiler()
	if errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	fam, err := CompilerFamily(cxx)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		mut     int
		wantErr string // a substring of the error, or "" for none
	}{
		{"waits before use and dealloc", 0, ""},
		{"dealloc before wait", 1, "eg_emu_tmem_dealloc frees TMEM columns [0, 4) while thread"},
		{"register read before wait", 2, "before eg_emu_tcgen05_wait_ld()"},
		{"mma before wait", 3, "eg_emu_tcgen05_mma_bf16 overwrites TMEM columns [0, 4) while thread"},
		{"waits before mma", 4, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			out := Poison(4 * 128 * 4)
			err := RunWithTMEM(ctx, tmemAsyncSrc, Launch{
				Grid:  Dim3{X: 1},
				Block: Dim3{X: 128},
				Flags: []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
			}, BufferArg("out", "float", out))
			got := unpackF32Slice(out)
			if tt.mut == 2 {
				// The registers hold NaN until the wait. Without
				// raw-pointer tracking that is all there is to see.
				for i, v := range got {
					if !math.IsNaN(float64(v)) {
						t.Fatalf("out[%d] = %g, want NaN for a read before the wait", i, v)
					}
				}
				if fam != "clang" {
					if err != nil {
						t.Fatalf("RunWithTMEM: %v", err)
					}
					return
				}
			}
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("RunWithTMEM error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("RunWithTMEM: %v", err)
			}
			for i, v := range got {
				if v != 16 {
					t.Fatalf("out[%d] = %g, want 16", i, v)
				}
			}
		})
	}
}
