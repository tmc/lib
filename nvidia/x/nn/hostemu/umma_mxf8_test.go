package hostemu

import (
	"context"
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

// ummaMXF8Kernel issues two tcgen05.mma.kind::mxf8f6f4 K steps through
// umma.h: D = A0·B0ᵀ·scales(id 0) + A1·B1ᵀ·scales(id 1). The operands sit
// in shared memory in the no-swizzle K-major layout (8-row by 16-byte core
// matrices, K-adjacent ones 128 bytes apart, 8-row groups 512 bytes apart,
// rows of 64 bytes), so K step s starts 256 bytes in. The scales are
// CUTLASS's 512-byte chunks, one for A and one or two for B.
const ummaMXF8Kernel = `
#include "umma.h"

__global__ void mxf8_probe(const uint8_t* a, const uint8_t* b, const uint8_t* sfa, const uint8_t* sfb,
                           uint32_t idesc, int n, int copy_sfb, uint32_t* out) {
    unsigned char* smem = eg_emu_dynamic_smem();
    unsigned char* sa = smem;               // 128 rows x 64 bytes
    unsigned char* sb = smem + 8192;        // n rows x 64 bytes
    unsigned char* ssa = smem + 8192 + 16384; // 512 bytes
    unsigned char* ssb = ssa + 512;         // 1024 bytes
    uint64_t* bar = (uint64_t*)(ssb + 1024);
    uint32_t* slot = (uint32_t*)(bar + 1);
    const int tid = threadIdx.x, warp = tid / 32;
    auto core = [](int r, int k) { return (r / 8) * 512 + (k / 16) * 128 + (r % 8) * 16 + k % 16; };
    for (int i = tid; i < 128 * 64; i += 128) sa[core(i / 64, i % 64)] = a[i];
    for (int i = tid; i < n * 64; i += 128) sb[core(i / 64, i % 64)] = b[i];
    for (int i = tid; i < 512; i += 128) ssa[i] = sfa[i];
    for (int i = tid; i < 1024; i += 128) ssb[i] = sfb[i];
    if (tid == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_umma_alloc(slot, 512);
        eg_emu_umma_relinquish();
    }
    __syncthreads();
    const uint32_t tm = *slot, sfa_col = tm + 256, sfb_col = tm + 260;
    auto desc = [](const unsigned char* p, uint32_t lbo, uint32_t sbo) {
        const uint32_t s = (uint32_t)(p - eg_emu_dynamic_smem());
        return (uint64_t)(s >> 4) | (uint64_t)(lbo >> 4) << 16 | (uint64_t)(sbo >> 4) << 32 | 1ull << 46;
    };
    if (tid == 0) {
        eg_emu_umma_cp_32x128b_warpx4(sfa_col, desc(ssa, 128, 128));
        if (copy_sfb) {
            eg_emu_umma_cp_32x128b_warpx4(sfb_col, desc(ssb, 128, 128));
            if (n > 128) eg_emu_umma_cp_32x128b_warpx4(sfb_col + 4, desc(ssb + 512, 128, 128));
        }
        for (int s = 0; s < 2; ++s) {
            const uint32_t id = (uint32_t)s;
            eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, tm, desc(sa + 256 * s, 128, 512), desc(sb + 256 * s, 128, 512),
                            idesc | id << 29 | id << 4, s, sfa_col, sfb_col);
        }
        eg_emu_umma_commit(bar);
    }
    eg_emu_mbar_wait(bar, 0);
    for (int c = 0; c < n; c += 16) {
        uint32_t r[16];
        eg_emu_umma_ld(r, (uint32_t)(32 * warp) << 16 | (tm + (uint32_t)c), 16);
        for (int j = 0; j < 16; ++j) out[(32 * warp + eg_emu_lane) * n + c + j] = r[j];
    }
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(tm, 512);
}
`

// ummaMXF8IDesc is the instruction descriptor of kind::mxf8f6f4 with E4M3 A
// and B, UE8M0 scales, M = 128 and N = n, scale-factor ids zero.
func ummaMXF8IDesc(n int) uint32 { return 1<<23 | uint32(n>>3)<<17 | 8<<24 }

func TestUMMAMXF8F6F4(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	e4m3 := func(r *rand.Rand) byte {
		for {
			if b := byte(r.IntN(256)); b&0x7f != 0x7f {
				return b
			}
		}
	}
	// atom places row i's four scale bytes (ids 0..3) in its chunk.
	atom := func(img []byte, i int, s [4]byte) {
		o := 512*(i/128) + 16*(i%32) + 4*(i%128/32)
		copy(img[o:o+4], s[:])
	}
	tests := []struct {
		name     string
		n        int
		idesc    uint32
		copySFB  bool
		wantFail string
	}{
		{"n16", 16, ummaMXF8IDesc(16), true, ""},
		{"n256 two scale chunks", 256, ummaMXF8IDesc(256), true, ""},
		{"negate a", 32, ummaMXF8IDesc(32) | 1<<13, true, ""},
		{"e5m2 a", 16, ummaMXF8IDesc(16) | 1<<7, true, "must be E4M3"},
		{"ue4m3 scales", 16, ummaMXF8IDesc(16) &^ (1 << 23), true, "must be UE8M0"},
		{"n8", 8, ummaMXF8IDesc(8), true, "N 8 is not modeled"},
		{"k size", 16, ummaMXF8IDesc(16) | 1<<31, true, "K size bit"},
		{"b scales not copied", 16, ummaMXF8IDesc(16), false, "not written by tcgen05.cp"},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r := rand.New(rand.NewPCG(uint64(i), 7))
			n := tt.n
			a, b := make([]byte, 128*64), make([]byte, max(n, 16)*64)
			for j := range a {
				a[j] = e4m3(r)
			}
			for j := range b {
				b[j] = e4m3(r)
			}
			sfa, sfb := make([]byte, 512), make([]byte, 1024)
			var sa, sb [][4]byte
			for range 128 {
				sa = append(sa, [4]byte{byte(118 + r.IntN(18)), byte(118 + r.IntN(18))})
			}
			for range max(n, 16) {
				sb = append(sb, [4]byte{byte(118 + r.IntN(18)), byte(118 + r.IntN(18))})
			}
			for j, s := range sa {
				atom(sfa, j, s)
			}
			for j, s := range sb {
				atom(sfb, j, s)
			}
			copyFlag := 0
			if tt.copySFB {
				copyFlag = 1
			}
			res, err := Run(context.Background(), t.TempDir(), Program{
				Source: ummaMXF8Kernel,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(1), dim3(128), 8192 + 16384 + 512 + 1024 + 64, mxf8_probe, a, b, sfa, sfb, %#xu, %d, %d, out)",
					tt.idesc, n, copyFlag),
				Buffers: []Buffer{
					{Name: "a", CType: "uint8_t", Data: a},
					{Name: "b", CType: "uint8_t", Data: b},
					{Name: "sfa", CType: "uint8_t", Data: sfa},
					{Name: "sfb", CType: "uint8_t", Data: sfb},
					{Name: "out", CType: "uint32_t", Data: Poison(4 * 128 * max(n, 16))},
				},
			})
			if tt.wantFail != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantFail) {
					t.Fatalf("Run = %v, want an error containing %q", err, tt.wantFail)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			outBytes := res["out"]
			negA := tt.idesc>>13&1 != 0
			// Bit-exact verification against the Go reference mmaarith.MXF8Dot
			// (Blackwell B200 25-bit raw-exponent window + RZ) across both K steps.
			for m := range 128 {
				for j := range n {
					var acc uint32
					for s := range 2 {
						var aStep, bStep [32]byte
						copy(aStep[:], a[m*64+32*s:m*64+32*s+32])
						copy(bStep[:], b[j*64+32*s:j*64+32*s+32])
						if negA {
							for k := range aStep {
								aStep[k] ^= 0x80
							}
						}
						acc = mmaarith.MXF8Dot(&aStep, &bStep, sa[m][s], sb[j][s], acc)
					}
					off := 4 * (m*n + j)
					gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
					if gotBits != acc {
						t.Fatalf("D[%d][%d] = 0x%08x, want 0x%08x", m, j, gotBits, acc)
					}
				}
			}
		})
	}
}
