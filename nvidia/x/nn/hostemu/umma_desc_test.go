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

// NOTE: All M=64 (PTX ISA 9.7.18.10.5 Layout F: rows 0..15 -> lanes 0..15,
// 16..31 -> 32..47, 32..47 -> 64..79, 48..63 -> 96..111) and b_major=1
// (MN-major B under SWIZZLE_NONE and SWIZZLE_128B) tests in this file test the
// hostemu model matching frozen PL20 FA4 decode (IDESC_QK=0x04100490u,
// IDESC_PV=0x04110490u). They are UNVERIFIED on sm_103a hardware until Lane 6's
// hardware descriptor probe confirms both layouts byte-for-byte.

const (
	// Frozen PL20 FA4 decode instruction descriptors (pl20_tcgen05_cuda.cu:929-930):
	// kind::f16, D=F32 (c_format=1), A=BF16 (1), B=BF16 (1), M=64, N=64, K=16.
	ummaFA4IDescQK uint32 = 0x04100490 // a_major=0 (K-major), b_major=0 (K-major)
	ummaFA4IDescPV uint32 = 0x04110490 // a_major=0 (K-major), b_major=1 (MN-major)
)

// ummaF16IDesc builds a kind::f16 instruction descriptor with D=F32.
func ummaF16IDesc(m, n int, bf16, aMajor, bMajor bool) uint32 {
	var fmtBits uint32
	if bf16 {
		fmtBits = 1<<7 | 1<<10
	}
	w := uint32(1)<<4 | fmtBits | uint32(n>>3)<<17 | uint32(m>>4)<<24
	if aMajor {
		w |= 1 << 15
	}
	if bMajor {
		w |= 1 << 16
	}
	return w
}

// ummaDescKernel exercises kind::f16 tcgen05.mma descriptor shapes in umma.h:
//   - K-major A (SWIZZLE_128B or SWIZZLE_NONE)
//   - K-major or MN-major B (SWIZZLE_128B or SWIZZLE_NONE, including FA4's
//     exact V[64, 64] SWIZZLE_128B layout with ks*128 descriptor stepping and
//     multi-tile N=128 LBO stepping)
//   - M=64 (Layout F: reads all 128 TMEM lanes so the test verifies both the
//     64 active lanes and the 64 untouched NaN lanes) and M=128 (Layout D).
//   - Optional layout override bits (layout_a, layout_b) for negative swizzle
//     rejection tests (e.g. layout=4 SWIZZLE_64B, layout=6 SWIZZLE_32B), plus
//     optional b_start_bias for 128B-swizzle misalignment rejection.
const ummaDescKernel = `
#include "umma.h"

static inline uint32_t sw128(uint32_t a) { return a ^ (((a >> 7) & 7u) << 4); }

static inline uint64_t make_sdesc(uint32_t start, uint32_t lbo, uint32_t sbo, uint32_t layout) {
    return (uint64_t)((start >> 4) & 0x3fffu) |
           ((uint64_t)((lbo >> 4) & 0x3fffu) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3fffu) << 32) |
           (1ull << 46) |
           ((uint64_t)(layout & 7u) << 61);
}

// Exact FA4 eg_tcgen05_sdesc_128b (pl20_tcgen05_cuda.cu:317-320):
// lbo=16 (1<<16), sbo=1024, version=1, layout=2 (SWIZZLE_128B).
static inline uint64_t fa4_sdesc_128b(uint32_t smem_addr) {
    uint64_t addr = (uint64_t)((smem_addr >> 4) & 0x3fffu);
    return addr | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) | (2ull << 61);
}

__global__ void f16_desc_probe(
    const uint16_t* a_in,  // [m, k_total]
    const uint16_t* b_in,  // K-major: [n, k_total]; MN-major: [k_total, n]
    uint32_t idesc,
    int m, int n, int k_steps,
    int swizzle_a, int swizzle_b,
    int b_mn_major,
    int layout_override_a, int layout_override_b,
    int b_start_bias,
    int mxf8_mode,
    uint32_t* out_lanes // [128, n] raw TMEM lane bits 0..127 after commit
) {
    unsigned char* smem = eg_emu_dynamic_smem();
    const uint32_t a_off = 0;          // 1024B aligned
    const uint32_t b_off = 16384;      // 1024B aligned (enough for 128 x 64 x 2 = 16384B)
    const uint32_t bar_off = 49152;
    uint64_t* bar = reinterpret_cast<uint64_t*>(smem + bar_off);
    uint32_t* slot = reinterpret_cast<uint32_t*>(bar + 1);
    const int tid = threadIdx.x, warp = tid / 32;
    const int k_total = k_steps * 16;

    // Populate A [m, k_total] K-major into smem + a_off.
    // SWIZZLE_128B: 64 BF16/F16 (128B) per row, sbo=1024, 1024B aligned.
    // SWIZZLE_NONE: core matrices 8 rows x 16B (8 elems), lbo=128, sbo=k_steps*256.
    const uint32_t a_sbo_none = (uint32_t)(k_steps * 2 * 128);
    for (int idx = tid; idx < m * k_total; idx += 128) {
        const int r = idx / k_total, k = idx % k_total;
        uint32_t dst;
        if (swizzle_a) {
            dst = a_off + sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
        } else {
            const int b = 2 * k;
            dst = a_off + (uint32_t)(r / 8) * a_sbo_none + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
        }
        std::memcpy(smem + dst, &a_in[idx], 2);
    }

    // Populate B into smem + b_off.
    const uint32_t b_sbo_none_k = (uint32_t)(k_steps * 2 * 128);
    const uint32_t n_tiles_128 = (uint32_t)((n * 2 + 127) / 128);
    const uint32_t b_lbo_128_mn = (uint32_t)(k_total * 128); // strip stride per 64-elem N tile
    const uint32_t b_sbo_none_mn = (uint32_t)((n * 2 / 16) * 128); // 8 K-rows of n*2 bytes
    if (!b_mn_major) {
        for (int idx = tid; idx < n * k_total; idx += 128) {
            const int r = idx / k_total, k = idx % k_total;
            uint32_t dst;
            if (swizzle_b) {
                dst = b_off + sw128((uint32_t)(r / 8) * 1024u + (uint32_t)(r % 8) * 128u + (uint32_t)(2 * k));
            } else {
                const int b = 2 * k;
                dst = b_off + (uint32_t)(r / 8) * b_sbo_none_k + (uint32_t)(b / 16) * 128u + (uint32_t)(r % 8) * 16u + (uint32_t)(b % 16);
            }
            std::memcpy(smem + dst, &b_in[idx], 2);
        }
    } else {
        // b_in is [k_total, n] row-major (token/K outer, N inner, matching FA4 V).
        for (int idx = tid; idx < k_total * n; idx += 128) {
            const int k = idx / n, col = idx % n;
            const uint32_t mn_b = (uint32_t)(2 * col);
            uint32_t dst;
            if (swizzle_b) {
                const uint32_t strip = mn_b / 128u;
                const uint32_t in_strip = mn_b % 128u;
                dst = b_off + strip * b_lbo_128_mn + sw128((uint32_t)(k / 8) * 1024u + (uint32_t)(k % 8) * 128u + in_strip);
            } else {
                dst = b_off + (uint32_t)(k / 8) * b_sbo_none_mn + (mn_b / 16u) * 128u + (uint32_t)(k % 8) * 16u + (mn_b % 16u);
            }
            std::memcpy(smem + dst, &b_in[idx], 2);
        }
    }

    if (tid == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_umma_alloc(slot, 256);
        eg_emu_umma_relinquish();
    }
    __syncthreads();

    const uint32_t tm = *slot;
    if (tid == 0) {
        const uint32_t lay_a = layout_override_a >= 0 ? (uint32_t)layout_override_a : (swizzle_a ? 2u : 0u);
        const uint32_t lay_b = layout_override_b >= 0 ? (uint32_t)layout_override_b : (swizzle_b ? 2u : 0u);

        if (mxf8_mode) {
            uint64_t da = make_sdesc(a_off, 128u, 512u, lay_a);
            uint64_t db = make_sdesc(b_off, 128u, 512u, lay_b);
            eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, tm, da, db, idesc, 0, tm + 128u, tm + 132u);
        } else {
            uint64_t da_base = (swizzle_a && layout_override_a < 0)
                                   ? fa4_sdesc_128b(a_off)
                                   : make_sdesc(a_off, swizzle_a ? 16u : 128u, swizzle_a ? 1024u : a_sbo_none, lay_a);
            uint64_t db_base;
            if (!b_mn_major) {
                db_base = (swizzle_b && layout_override_b < 0 && b_start_bias == 0)
                              ? fa4_sdesc_128b(b_off)
                              : make_sdesc(b_off + (uint32_t)b_start_bias, swizzle_b ? 16u : 128u, swizzle_b ? 1024u : b_sbo_none_k, lay_b);
            } else if (swizzle_b && n_tiles_128 == 1 && layout_override_b < 0 && b_start_bias == 0) {
                // Exact FA4 PV descriptor (eg_tcgen05_sdesc_128b + ks*128).
                db_base = fa4_sdesc_128b(b_off);
            } else {
                const uint32_t lbo_b = swizzle_b ? b_lbo_128_mn : 128u;
                const uint32_t sbo_b = swizzle_b ? 1024u : b_sbo_none_mn;
                db_base = make_sdesc(b_off + (uint32_t)b_start_bias, lbo_b, sbo_b, lay_b);
            }

            for (int ks = 0; ks < k_steps; ++ks) {
                uint64_t da = swizzle_a ? (da_base + (uint64_t)(ks * 2))
                                        : make_sdesc(a_off + (uint32_t)(ks * 256), 128u, a_sbo_none, lay_a);
                uint64_t db;
                if (!b_mn_major) {
                    db = swizzle_b ? (db_base + (uint64_t)(ks * 2))
                                   : make_sdesc(b_off + (uint32_t)b_start_bias + (uint32_t)(ks * 256), 128u, b_sbo_none_k, lay_b);
                } else if (swizzle_b) {
                    // Exact FA4 PV stepping: +ks*128 (in 16B units = +ks*2048B = 16 K-rows of 128B).
                    db = db_base + (uint64_t)(ks * 128);
                } else {
                    // SWIZZLE_NONE MN-major: 16 K-rows = 2 groups of 8 K-rows = 2 * b_sbo_none_mn.
                    db = make_sdesc(b_off + (uint32_t)b_start_bias + (uint32_t)(ks * 2) * b_sbo_none_mn, 128u, b_sbo_none_mn, lay_b);
                }
                eg_emu_umma_mma(eg_umma_kind_f16, tm, da, db, idesc, ks > 0 ? 1 : 0, 0, 0);
            }
        }
        eg_emu_umma_commit(bar);
    }
    eg_emu_mbar_wait(bar, 0);

    // Read all 128 TMEM lanes across all 4 warps.
    for (int c = 0; c < n; c += 16) {
        uint32_t r[16];
        eg_emu_umma_ld(r, (uint32_t)(32 * warp) << 16 | (tm + (uint32_t)c), 16);
        for (int j = 0; j < 16; ++j) {
            out_lanes[(32 * warp + eg_emu_lane) * n + c + j] = r[j];
        }
    }
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(tm, 256);
}
`

func encodeU16LE(vals []uint16) []byte {
	b := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(b[2*i:], v)
	}
	return b
}

// TestUMMADescriptorShapes verifies Narrowed Lane 5 (emitted FA4 tcgen05
// descriptor shapes: M=64 Layout F and b_major=1 MN-major B under SWIZZLE_NONE
// and SWIZZLE_128B) and confirms unmodeled descriptors still fail loudly.
//
// NOTE: M=64 (Layout F) and b_major=1 results are UNVERIFIED on sm_103a until
// Lane 6's hardware descriptor probe confirms them byte-for-byte.
func TestUMMADescriptorShapes(t *testing.T) {
	if _, err := Compiler(); err != nil {
		t.Skip(err)
	}
	// Sanity-check our frozen FA4 descriptor hex literals against ummaF16IDesc.
	if got := ummaF16IDesc(64, 64, true, false, false); got != ummaFA4IDescQK {
		t.Fatalf("ummaF16IDesc(64,64,bf16,K,K) = %#08x, want %#08x", got, ummaFA4IDescQK)
	}
	if got := ummaF16IDesc(64, 64, true, false, true); got != ummaFA4IDescPV {
		t.Fatalf("ummaF16IDesc(64,64,bf16,K,MN) = %#08x, want %#08x", got, ummaFA4IDescPV)
	}

	type testCase struct {
		name            string
		idesc           uint32
		m, n, kSteps    int
		bf16            bool
		swizzleA        bool
		swizzleB        bool
		bMNMajor        bool
		layoutOverrideA int
		layoutOverrideB int
		bStartBias      int
		mxf8Mode        bool
		wantFail        string
	}

	tests := []testCase{
		// --- Positive tests (M=64 Layout F & b_major=1; UNVERIFIED on sm_103a until Lane 6) ---
		{
			name:            "f16_bf16_m64_n64_qk_kmajor_swizzle128b",
			idesc:           ummaFA4IDescQK,
			m:               64,
			n:               64,
			kSteps:          4, // K=64 (4 steps of 16, exact FA4 QK strip)
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        false,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_bf16_m64_n64_qk_kmajor_swizzlenone",
			idesc:           ummaFA4IDescQK,
			m:               64,
			n:               64,
			kSteps:          2, // K=32
			bf16:            true,
			swizzleA:        false,
			swizzleB:        false,
			bMNMajor:        false,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_bf16_m64_n64_pv_bmajor1_swizzle128b_fa4_v_layout",
			idesc:           ummaFA4IDescPV,
			m:               64,
			n:               64,
			kSteps:          4, // K=64 (exact FA4 V[64,64] tile with ks*128 stepping)
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_bf16_m128_n64_pv_bmajor1_swizzle128b",
			idesc:           ummaF16IDesc(128, 64, true, false, true),
			m:               128,
			n:               64,
			kSteps:          4, // K=64 with ks*128 stepping
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_bf16_m64_n64_pv_bmajor1_swizzlenone",
			idesc:           ummaFA4IDescPV,
			m:               64,
			n:               64,
			kSteps:          2, // K=32
			bf16:            true,
			swizzleA:        false,
			swizzleB:        false,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_bf16_m128_n128_bmajor1_swizzle128b_multitile_lbo",
			idesc:           ummaF16IDesc(128, 128, true, false, true),
			m:               128,
			n:               128,
			kSteps:          2, // K=32, two 128B-wide N strips stepped by LBO=4096
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},
		{
			name:            "f16_half_m64_n64_bmajor1_swizzle128b",
			idesc:           ummaF16IDesc(64, 64, false, false, true),
			m:               64,
			n:               64,
			kSteps:          2,
			bf16:            false,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
		},

		// --- Negative tests: unmodeled swizzles, a_major=1, invalid M must fail loudly ---
		{
			name:            "reject_swizzle32b_layout6_on_b",
			idesc:           ummaFA4IDescQK,
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			layoutOverrideA: -1,
			layoutOverrideB: 6,
			wantFail:        "shared descriptor layout type 6 is not modeled",
		},
		{
			name:            "reject_swizzle64b_layout4_on_a",
			idesc:           ummaFA4IDescQK,
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			layoutOverrideA: 4,
			layoutOverrideB: -1,
			wantFail:        "shared descriptor layout type 4 is not modeled",
		},
		{
			name:            "reject_swizzle64b_layout4_on_bmajor1",
			idesc:           ummaFA4IDescPV,
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: 4,
			wantFail:        "shared descriptor layout type 4 is not modeled",
		},
		{
			name:            "reject_a_major1_f16",
			idesc:           ummaF16IDesc(64, 64, true, true, false),
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			wantFail:        "MN-major A operand is not modeled",
		},
		{
			name:            "reject_m32_f16",
			idesc:           ummaF16IDesc(32, 64, true, false, false),
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			wantFail:        "M 32 is not modeled",
		},
		{
			name:            "reject_m96_f16",
			idesc:           ummaF16IDesc(96, 64, true, false, false),
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			wantFail:        "M 96 is not modeled",
		},
		{
			name:            "reject_m64_mxf8f6f4",
			idesc:           1<<23 | uint32(64>>3)<<17 | 4<<24,
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			mxf8Mode:        true,
			wantFail:        "M 64 is not modeled (want 128)",
		},
		{
			name:            "reject_b_major1_mxf8f6f4",
			idesc:           ummaMXF8IDesc(64) | 1<<16,
			m:               128,
			n:               64,
			kSteps:          1,
			bf16:            true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			mxf8Mode:        true,
			wantFail:        "MN-major B operand is not modeled",
		},
		{
			name:            "reject_misaligned_bmajor1_swizzle128b",
			idesc:           ummaFA4IDescPV,
			m:               64,
			n:               64,
			kSteps:          1,
			bf16:            true,
			swizzleA:        true,
			swizzleB:        true,
			bMNMajor:        true,
			layoutOverrideA: -1,
			layoutOverrideB: -1,
			bStartBias:      16,
			wantFail:        "128B-swizzled MN tile crosses its 128-byte row",
		},
	}

	b2i := func(v bool) int {
		if v {
			return 1
		}
		return 0
	}

	for idx, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			r := rand.New(rand.NewPCG(uint64(idx+101), 0xfa4))
			kTotal := tt.kSteps * 16
			aVals := make([]uint16, tt.m*kTotal)
			bVals := make([]uint16, tt.n*kTotal)
			for i := range aVals {
				v := float32(r.IntN(17)-8) * 0.25
				if tt.bf16 {
					aVals[i] = f32ToBF16Bits(v)
				} else {
					aVals[i] = toF16(v)
				}
			}
			for i := range bVals {
				v := float32(r.IntN(17)-8) * 0.25
				if tt.bf16 {
					bVals[i] = f32ToBF16Bits(v)
				} else {
					bVals[i] = toF16(v)
				}
			}

			launch := fmt.Sprintf(
				"eg_emu_launch(dim3(1), dim3(128), 65536, f16_desc_probe, a, b, %#xu, %d, %d, %d, %d, %d, %d, %d, %d, %d, %d, out)",
				tt.idesc, tt.m, tt.n, tt.kSteps,
				b2i(tt.swizzleA), b2i(tt.swizzleB), b2i(tt.bMNMajor),
				tt.layoutOverrideA, tt.layoutOverrideB, tt.bStartBias, b2i(tt.mxf8Mode),
			)
			res, err := Run(context.Background(), t.TempDir(), Program{
				Source: ummaDescKernel,
				Launch: launch,
				Buffers: []Buffer{
					{Name: "a", CType: "uint16_t", Data: encodeU16LE(aVals)},
					{Name: "b", CType: "uint16_t", Data: encodeU16LE(bVals)},
					{Name: "out", CType: "uint32_t", Data: Poison(4 * 128 * tt.n)},
				},
			})
			if tt.wantFail != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantFail) {
					t.Fatalf("Run = %v, want error containing %q", err, tt.wantFail)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}

			outBytes := res["out"]
			aNeg := (tt.idesc>>13)&1 != 0
			bNeg := (tt.idesc>>14)&1 != 0

			// Track which TMEM lanes are active under Layout F (M=64) vs Layout D (M=128).
			activeLane := make([]bool, 128)
			for row := 0; row < tt.m; row++ {
				tmemLane := row
				if tt.m == 64 {
					// PTX ISA 9.7.18.10.5 Layout F (4x1 half-utilized, align 0):
					// rows 0..15->0..15, 16..31->32..47, 32..47->64..79, 48..63->96..111.
					tmemLane = (row/16)*32 + (row % 16)
				}
				activeLane[tmemLane] = true
				for col := 0; col < tt.n; col++ {
					var acc uint32
					for ks := 0; ks < tt.kSteps; ks++ {
						var aStep, bStep [16]uint16
						for k := 0; k < 16; k++ {
							kIdx := ks*16 + k
							aStep[k] = aVals[row*kTotal+kIdx]
							if tt.bMNMajor {
								// bVals is [kTotal, n] row-major (e.g. FA4 V[k, n]).
								bStep[k] = bVals[kIdx*tt.n+col]
							} else {
								// bVals is [n, kTotal] row-major (e.g. FA4 K[n, k]).
								bStep[k] = bVals[col*kTotal+kIdx]
							}
							if aNeg {
								aStep[k] ^= 0x8000
							}
							if bNeg {
								bStep[k] ^= 0x8000
							}
						}
						if tt.bf16 {
							acc = mmaarith.BF16Dot(&aStep, &bStep, acc)
						} else {
							acc = mmaarith.F16Dot(&aStep, &bStep, acc)
						}
					}
					off := 4 * (tmemLane*tt.n + col)
					gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
					if gotBits != acc {
						t.Fatalf("row=%d (tmem_lane=%d) col=%d: got %#08x, want %#08x",
							row, tmemLane, col, gotBits, acc)
					}
				}
			}

			// For M=64 (Layout F), verify the 64 unused TMEM lanes stayed NaN (0x7fc00000, unwritten).
			for lane := 0; lane < 128; lane++ {
				if activeLane[lane] {
					continue
				}
				for col := 0; col < tt.n; col++ {
					off := 4 * (lane*tt.n + col)
					gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
					if gotBits != 0x7fc00000 {
						t.Fatalf("unused Layout F lane=%d col=%d = %#08x, want 0x7fc00000 (NaN)", lane, col, gotBits)
					}
				}
			}
		})
	}
}
