package hostemu

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// tmemTaddrSrc computes a 128x32 accumulator of 16s, as tmemAsyncSrc does,
// and loads four columns of it into each thread with
// eg_emu_tcgen05_ld_32x32b. MUT selects the address:
//
//	0  the warp's base, 32 * warp in the lane field: thread t of warp w
//	   reads TMEM lane 32w + t
//	1  the thread's own row, 32 * warp + lane, which PTX makes undefined
//	2  lane field 0 in every warp, outside the quadrant of warps 1 to 3
//	3  the warp's base, but a column that differs between odd and even lanes
const tmemTaddrSrc = `
__global__ void k(float* out) {
    __shared__ uint16_t sa[128 * 16];
    __shared__ uint16_t sb[32 * 16];
    __shared__ uint32_t tmem_d;
    const int tid = threadIdx.x, warp = tid / 32;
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
#if MUT == 0
    const uint32_t taddr = (uint32_t)(32 * warp) << 16 | tmem_d;
#elif MUT == 1
    const uint32_t taddr = (uint32_t)tid << 16 | tmem_d;
#elif MUT == 2
    const uint32_t taddr = tmem_d;
#else
    const uint32_t taddr = (uint32_t)(32 * warp) << 16 | (tmem_d + (uint32_t)(tid & 1));
#endif
    float vals[4];
    eg_emu_tcgen05_ld_32x32b(vals, taddr, 4);
    eg_emu_tcgen05_wait_ld();
    for (int j = 0; j < 4; ++j) out[tid * 4 + j] = vals[j];
    __syncthreads();
    if (tid == 0) eg_emu_tmem_dealloc(tmem_d, 32);
}
`

// TestTMEMLoadTaddr checks that the emulated tcgen05.ld takes the lane
// from the thread's lane id and requires the same taddr, the warp's base
// in its own quadrant, in every lane.
func TestTMEMLoadTaddr(t *testing.T) {
	ctx := testdeadline.Context(t)
	if _, err := Compiler(); errors.Is(err, ErrNoCompiler) {
		t.Skip(err)
	} else if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name    string
		mut     int
		wantErr string // a substring of the error, or "" for none
	}{
		{"warp base", 0, ""},
		// Whichever lane of a warp loads first, another lane's taddr
		// differs from it, or the first is outside the warp's quadrant.
		{"per-lane row", 1, "taddr|quadrant"},
		{"other quadrant", 2, "addresses lanes from 0, not its quadrant [32, 64)"},
		{"per-lane column", 3, "all lanes must issue the same instruction with the same taddr"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			out := Poison(4 * 128 * 4)
			err := RunWithTMEM(ctx, tmemTaddrSrc, Launch{
				Grid:  Dim3{X: 1},
				Block: Dim3{X: 128},
				Flags: []string{fmt.Sprintf("-DMUT=%d", tt.mut)},
			}, BufferArg("out", "float", out))
			if tt.wantErr != "" {
				if err == nil || !containsAny(err.Error(), tt.wantErr) {
					t.Fatalf("RunWithTMEM error = %v, want one containing %q", err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("RunWithTMEM: %v", err)
			}
			for i, v := range unpackF32Slice(out) {
				if v != 16 {
					t.Fatalf("out[%d] = %g, want 16", i, v)
				}
			}
		})
	}
}

// ummaTaddrKernel loads 16 freshly allocated columns with eg_emu_umma_ld,
// with a taddr chosen by mut as tmemTaddrSrc's MUT chooses it.
const ummaTaddrKernel = `
#include "umma.h"

__global__ void ld_probe(int mut, uint32_t* out) {
    __shared__ uint32_t slot;
    const int tid = threadIdx.x, warp = tid / 32;
    if (tid == 0) {
        eg_emu_umma_alloc(&slot, 32);
        eg_emu_umma_relinquish();
    }
    __syncthreads();
    const uint32_t base = mut == 1 ? (uint32_t)tid : mut == 2 ? 0u : (uint32_t)(32 * warp);
    const uint32_t col = slot + (mut == 3 ? (uint32_t)(tid & 1) : 0u);
    uint32_t r[16];
    eg_emu_umma_ld(r, base << 16 | col, 16);
    for (int j = 0; j < 16; ++j) out[tid * 16 + j] = r[j];
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(slot, 32);
}
`

// TestUMMALoadTaddr checks that eg_emu_umma_ld requires the same taddr in
// every lane of the warp, as tcgen05.ld does.
func TestUMMALoadTaddr(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	for _, tt := range []struct {
		name    string
		mut     int
		wantErr string
	}{
		{"warp base", 0, ""},
		{"per-lane row", 1, "taddr|quadrant"},
		{"other quadrant", 2, "outside its quadrant"},
		{"per-lane column", 3, "all lanes must issue the same instruction with the same taddr"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			_, err := Run(context.Background(), t.TempDir(), Program{
				Source:  ummaTaddrKernel,
				Launch:  fmt.Sprintf("eg_emu_launch(dim3(1), dim3(128), 0, ld_probe, %d, out)", tt.mut),
				Buffers: []Buffer{{Name: "out", CType: "uint32_t", Data: Poison(4 * 128 * 16)}},
			})
			if tt.wantErr == "" {
				if err != nil {
					t.Fatal(err)
				}
				return
			}
			if err == nil || !containsAny(err.Error(), tt.wantErr) {
				t.Fatalf("Run = %v, want an error containing %q", err, tt.wantErr)
			}
		})
	}
}

// containsAny reports whether s contains any of the |-separated substrings
// of subs.
func containsAny(s, subs string) bool {
	for _, sub := range strings.Split(subs, "|") {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
