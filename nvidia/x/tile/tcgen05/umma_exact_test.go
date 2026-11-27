package tcgen05

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
	"github.com/tmc/lib/nvidia/x/nn/hostemu"
	"github.com/tmc/lib/nvidia/x/nn/moe/mxfp8gemm"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05/mmaarith"
)

// randFiniteE4M3 returns a random non-NaN E4M3 byte across the full signed
// finite range (positive, negative, subnormal, normal, and ±0).
func randFiniteE4M3(rng *rand.Rand) byte {
	for {
		if b := byte(rng.IntN(256)); b&0x7f != 0x7f {
			return b
		}
	}
}

// randFiniteBF16 returns a random finite BF16 pattern across negative,
// positive, normal, and subnormal magnitudes within a controlled exponent band
// so multi-step accumulations exercise rounding, cancellation, and truncation
// without saturating every element to Inf.
func randFiniteBF16(rng *rand.Rand) uint16 {
	sign := uint16(rng.IntN(2)) << 15
	mant := uint16(rng.IntN(128))
	switch rng.IntN(10) {
	case 0:
		// Subnormal or signed zero
		return sign | mant
	case 1:
		// Wide small exponent to exercise 25-bit window truncation
		exp := uint16(96 + rng.IntN(20))
		return sign | (exp << 7) | mant
	default:
		// Normal band around 2^-10 .. 2^10
		exp := uint16(117 + rng.IntN(21))
		return sign | (exp << 7) | mant
	}
}

// TestUMMAMXF8ExactHostEmu runs the real emitted tcgen05 MXFP8 UMMA GEMM kernel
// (mxfp8gemm.GroupedGEMM, emitting tcgen05.mma.cta_group::1.kind::mxf8f6f4
// .block_scale.scale_vec::1X) through hostemu on non-trivial random E4M3 +
// UE8M0 inputs (including negative values, extreme scales, multiple K-tiles
// with ring wrap, multi-block N, and multi-chunk B scales) and asserts 100%
// bit-exact uint32 equality (0 ULP, zero tolerance) against
// mmaarith.MXF8GEMMSchedule.
func TestUMMAMXF8ExactHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}

	type scaleGen func(rng *rand.Rand, row, kb int) (sa, sb byte)
	uniformScales := func(lo, hi int) scaleGen {
		return func(rng *rand.Rand, _, _ int) (byte, byte) {
			return byte(lo + rng.IntN(hi-lo+1)), byte(lo + rng.IntN(hi-lo+1))
		}
	}
	extremeScales := func(rng *rand.Rand, row, kb int) (byte, byte) {
		switch (row + kb) % 6 {
		case 0:
			return 0x00, 0xfe // 2^-127 * 2^+127 = 1.0 (extreme scale cancellation)
		case 1:
			return 0xfe, 0x00 // 2^+127 * 2^-127 = 1.0
		case 2:
			return 0x00, 0x00 // extreme underflow to +0
		case 3:
			return 0xfe, 0xfe // extreme overflow to ±Inf
		case 4:
			return byte(40 + rng.IntN(170)), byte(40 + rng.IntN(170))
		default:
			return byte(110 + rng.IntN(35)), byte(110 + rng.IntN(35))
		}
	}

	cases := []struct {
		name    string
		g       mxfp8gemm.GroupedGEMM
		xRows   int
		offsets []int32
		scales  scaleGen
	}{
		{
			name:    "multi_block_n256_k256_ring_wrap",
			g:       mxfp8gemm.GroupedGEMM{Name: "mxg_exact_n256_k256", N: 256, K: 256, Tile: 32, Stages: 2, Out: mxfp8gemm.F32},
			xRows:   70,
			offsets: []int32{0, 29, 29, 66},
			scales:  uniformScales(105, 145),
		},
		{
			name:    "extreme_scales_and_wide_range_k384",
			g:       mxfp8gemm.GroupedGEMM{Name: "mxg_exact_extreme_k384", N: 256, K: 384, Tile: 64, Stages: 2, Out: mxfp8gemm.F32},
			xRows:   68,
			offsets: []int32{0, 17, 64},
			scales:  extremeScales,
		},
		{
			name:    "two_b_scale_chunks_tile256_k256",
			g:       mxfp8gemm.GroupedGEMM{Name: "mxg_exact_tile256_k256", N: 128, K: 256, Tile: 256, Stages: 2, Out: mxfp8gemm.F32},
			xRows:   272,
			offsets: []int32{0, 260, 270},
			scales:  uniformScales(70, 175),
		},
	}

	for ci, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(uint64(1000+ci), 0x5eed))
			groups := len(tc.offsets) - 1
			n, k := tc.g.N, tc.g.K
			kBlocks := k / 32

			xData := make([]byte, tc.xRows*k)
			xScales := make([]byte, tc.xRows*kBlocks)
			wData := make([]byte, groups*n*k)
			wScales := make([]byte, groups*n*kBlocks)
			for i := range xData {
				xData[i] = randFiniteE4M3(rng)
			}
			for i := range wData {
				wData[i] = randFiniteE4M3(rng)
			}
			for r := range tc.xRows {
				for kb := range kBlocks {
					sa, _ := tc.scales(rng, r, kb)
					xScales[r*kBlocks+kb] = sa
				}
			}
			for r := range groups * n {
				for kb := range kBlocks {
					_, sb := tc.scales(rng, r, kb)
					wScales[r*kBlocks+kb] = sb
				}
			}

			src, err := tc.g.Source()
			if err != nil {
				t.Fatalf("Source: %v", err)
			}
			launcher, err := tc.g.Launcher()
			if err != nil {
				t.Fatalf("Launcher: %v", err)
			}
			offs := make([]byte, 0, 4*len(tc.offsets))
			for _, o := range tc.offsets {
				offs = binary.LittleEndian.AppendUint32(offs, uint32(o))
			}
			launch := fmt.Sprintf(`if (cudaError_t e = %s_launch(%d, %d, w, w_sf, x, x_sf, offsets, out, 0); e != cudaSuccess) {
				std::fprintf(stderr, "launch failed: %%d\n", (int)e);
				return 1;
			}`, tc.g.Name, tc.xRows, groups)

			res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: src + launcher,
				Launch: launch,
				Buffers: []hostemu.Buffer{
					{Name: "w", CType: "uint8_t", Data: wData},
					{Name: "w_sf", CType: "uint8_t", Data: wScales},
					{Name: "x", CType: "uint8_t", Data: xData},
					{Name: "x_sf", CType: "uint8_t", Data: xScales},
					{Name: "offsets", CType: "int", Data: offs},
					{Name: "out", CType: "float", Data: hostemu.Poison(4 * tc.xRows * n)},
				},
			})
			if err != nil {
				t.Fatalf("hostemu.Run: %v", err)
			}
			outBytes := res["out"]

			// Verify every in-group output word is 100% bit-exact against mmaarith.MXF8GEMMSchedule.
			totalChecked := 0
			for gIdx := range groups {
				r0, r1 := int(tc.offsets[gIdx]), int(tc.offsets[gIdx+1])
				rows := r1 - r0
				if rows == 0 {
					continue
				}
				want := mmaarith.MXF8GEMMSchedule(
					xData[r0*k:r1*k],
					wData[gIdx*n*k:(gIdx+1)*n*k],
					xScales[r0*kBlocks:r1*kBlocks],
					wScales[gIdx*n*kBlocks:(gIdx+1)*n*kBlocks],
					rows, n, k, 1,
				)
				for r := range rows {
					for col := range n {
						off := 4 * ((r0+r)*n + col)
						gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
						wantBits := want[r*n+col]
						if gotBits != wantBits {
							t.Fatalf("group %d out[%d,%d] = 0x%08x, want 0x%08x (0 ULP required)",
								gIdx, r0+r, col, gotBits, wantBits)
						}
						totalChecked++
					}
				}
			}

			// Tail rows outside every group must remain untouched (poisoned).
			usedRows := int(tc.offsets[groups])
			if tail := outBytes[4*usedRows*n:]; !bytes.Equal(tail, hostemu.Poison(len(tail))) {
				t.Fatalf("out-of-group tail rows [%d..%d) were unexpectedly modified", usedRows, tc.xRows)
			}
			t.Logf("EMULATED MXFP8 100%% bit-exact: %d/%d uint32 elements matched (0 ULP)", totalChecked, totalChecked)
		})
	}
}

// ummaMXF8SplitKKernel exercises deterministic last-CTA Split-K reduction
// (matching fdb119fdd's %W FP32 workspace + %S self-resetting semaphore
// schedule) over real umma.h tcgen05.mma.kind::mxf8f6f4 K=32 steps.
const ummaMXF8SplitKKernel = `
#include "umma.h"

__global__ void mxf8_splitk_exact(
    const uint8_t* a, const uint8_t* b,
    const uint8_t* sfa, const uint8_t* sfb,
    float* ws, int* sem, uint32_t* out,
    int n, int k, int split_k) {
    const int k_blocks = k / 32;
    const int k_tiles_per_split = (k_blocks + split_k - 1) / split_k;
    const int k_lo = (int)blockIdx.z * k_tiles_per_split * 32;
    int k_hi = k_lo + k_tiles_per_split * 32;
    if (k_hi > k) k_hi = k;

    unsigned char* smem = eg_emu_dynamic_smem();
    unsigned char* sa = smem;               // 128 x 32 bytes (one K=32 step)
    unsigned char* sb = smem + 4096;        // n x 32 bytes
    unsigned char* ssa = sb + 4096;         // 512 bytes (1 scale chunk)
    unsigned char* ssb = ssa + 512;         // 512 bytes (1 scale chunk)
    uint64_t* bar = (uint64_t*)(ssb + 512);
    uint32_t* slot = (uint32_t*)(bar + 1);
    const int tid = threadIdx.x, warp = tid / 32;
    auto core32 = [](int r, int kk) { return (r / 8) * 256 + (kk / 16) * 128 + (r % 8) * 16 + kk % 16; };
    auto desc = [](const unsigned char* p, uint32_t lbo, uint32_t sbo) {
        const uint32_t s = (uint32_t)(p - eg_emu_dynamic_smem());
        return (uint64_t)(s >> 4) | (uint64_t)(lbo >> 4) << 16 | (uint64_t)(sbo >> 4) << 32 | 1ull << 46;
    };

    if (tid == 0) {
        eg_emu_mbar_init(bar, 1);
        eg_emu_umma_alloc(slot, 256);
        eg_emu_umma_relinquish();
    }
    __syncthreads();
    const uint32_t tm = *slot, sfa_col = tm + 128, sfb_col = tm + 132;
    const uint32_t idesc = (1u << 23) | ((uint32_t)(n >> 3) << 17) | (8u << 24);

    int phase = 0;
    bool has_acc = false;
    for (int kk = k_lo; kk < k_hi; kk += 32) {
        for (int i = tid; i < 128 * 32; i += 128) {
            const int r = i / 32, c = i % 32;
            sa[core32(r, c)] = a[r * k + kk + c];
        }
        for (int i = tid; i < n * 32; i += 128) {
            const int r = i / 32, c = i % 32;
            sb[core32(r, c)] = b[r * k + kk + c];
        }
        for (int i = tid; i < 512; i += 128) {
            ssa[i] = 0;
            ssb[i] = 0;
        }
        __syncthreads();
        const int kb = kk / 32;
        ssa[16 * (tid % 32) + 4 * (tid / 32)] = sfa[tid * k_blocks + kb];
        if (tid < n) {
            ssb[16 * (tid % 32) + 4 * (tid / 32)] = sfb[tid * k_blocks + kb];
        }
        __syncthreads();
        if (tid == 0) {
            eg_emu_umma_cp_32x128b_warpx4(sfa_col, desc(ssa, 128, 128));
            eg_emu_umma_cp_32x128b_warpx4(sfb_col, desc(ssb, 128, 128));
            eg_emu_umma_mma(eg_umma_kind_mxf8f6f4, tm, desc(sa, 128, 256), desc(sb, 128, 256),
                            idesc, has_acc ? 1 : 0, sfa_col, sfb_col);
            eg_emu_umma_commit(bar);
        }
        eg_emu_mbar_wait(bar, phase & 1);
        phase++;
        has_acc = true;
        __syncthreads();
    }

    // Store partial FP32 tile to workspace W[blockIdx.z, 128, n].
    const int row = 32 * warp + eg_emu_lane;
    const size_t slice_off = (size_t)blockIdx.z * 128 * (size_t)n;
    for (int c = 0; c < n; c += 16) {
        uint32_t r[16];
        if (has_acc) {
            eg_emu_umma_ld(r, ((uint32_t)(32 * warp) << 16) | (tm + (uint32_t)c), 16);
        } else {
            for (int j = 0; j < 16; ++j) r[j] = 0u;
        }
        for (int j = 0; j < 16; ++j) {
            ws[slice_off + (size_t)row * n + c + j] = __uint_as_float(r[j]);
        }
    }
    __threadfence();
    __syncthreads();

    // Deterministic last-CTA reduction in fixed slice order 0..split_k-1,
    // resetting semaphore to 0 for zero-memset replay (matching fdb119fdd).
    __shared__ int is_last;
    if (tid == 0) {
        is_last = (atomicAdd(&sem[0], 1) == split_k - 1) ? 1 : 0;
    }
    __syncthreads();
    if (is_last) {
        __threadfence();
        if (tid == 0) sem[0] = 0;
        for (int c = 0; c < n; ++c) {
            float acc = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                acc += ws[(size_t)s * 128 * n + (size_t)row * n + c];
            }
            out[(size_t)row * n + c] = __float_as_uint(acc);
        }
    }
    __syncthreads();
    if (tid == 0) eg_emu_umma_dealloc(tm, 256);
}
`

// TestUMMAMXF8SplitKExactHostEmu verifies deterministic last-CTA Split-K
// reduction (fdb119fdd schedule) over real umma.h kind::mxf8f6f4 steps against
// mmaarith.MXF8GEMMSchedule at 100% bit-exact uint32 equality.
func TestUMMAMXF8SplitKExactHostEmu(t *testing.T) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}
	const m, n, k = 128, 32, 128
	const kBlocks = k / 32

	for _, splitK := range []int{2, 3, 4} {
		t.Run(fmt.Sprintf("splitK_%d", splitK), func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(uint64(2000+splitK), 17))
			a := make([]byte, m*k)
			b := make([]byte, n*k)
			sa := make([]byte, m*kBlocks)
			sb := make([]byte, n*kBlocks)
			for i := range a {
				a[i] = randFiniteE4M3(rng)
			}
			for i := range b {
				b[i] = randFiniteE4M3(rng)
			}
			for i := range sa {
				sa[i] = byte(112 + rng.IntN(30))
			}
			for i := range sb {
				sb[i] = byte(112 + rng.IntN(30))
			}

			res, err := hostemu.Run(t.Context(), t.TempDir(), hostemu.Program{
				Source: ummaMXF8SplitKKernel,
				Launch: fmt.Sprintf("eg_emu_launch(dim3(1, 1, %d), dim3(128), 4096 + 4096 + 512 + 512 + 64, mxf8_splitk_exact, a, b, sfa, sfb, ws, sem, out, %d, %d, %d)",
					splitK, n, k, splitK),
				Buffers: []hostemu.Buffer{
					{Name: "a", CType: "uint8_t", Data: a},
					{Name: "b", CType: "uint8_t", Data: b},
					{Name: "sfa", CType: "uint8_t", Data: sa},
					{Name: "sfb", CType: "uint8_t", Data: sb},
					{Name: "ws", CType: "float", Data: hostemu.Poison(4 * splitK * m * n)},
					{Name: "sem", CType: "int", Data: make([]byte, 4)},
					{Name: "out", CType: "uint32_t", Data: hostemu.Poison(4 * m * n)},
				},
			})
			if err != nil {
				t.Fatalf("hostemu.Run: %v", err)
			}

			// Verify semaphore self-reset to 0.
			if gotSem := binary.LittleEndian.Uint32(res["sem"]); gotSem != 0 {
				t.Fatalf("semaphore after launch = %d, want 0", gotSem)
			}

			want := mmaarith.MXF8GEMMSchedule(a, b, sa, sb, m, n, k, splitK)
			outBytes := res["out"]
			for i := range m {
				for j := range n {
					off := 4 * (i*n + j)
					gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
					if gotBits != want[i*n+j] {
						t.Fatalf("splitK=%d out[%d,%d] = 0x%08x, want 0x%08x", splitK, i, j, gotBits, want[i*n+j])
					}
				}
			}
			t.Logf("EMULATED MXFP8 SplitK=%d 100%% bit-exact: %d/%d uint32 elements matched (0 ULP)", splitK, m*n, m*n)
		})
	}
}

// TestUMMABF16ExactHostEmu runs the real emitted CUDALowerUMMAGEMMOpts BF16
// kind::f16 UMMA kernel (from cudalower_umma.go) in both prefill (multi-block M
// and N, multi-K-tiles) and decode (SwapAB, multi-block N, ring wrap) forms
// through hostemu and asserts 100% bit-exact uint32 equality (0 ULP, zero
// tolerance) against mmaarith.BF16GEMMSchedule.
func TestUMMABF16ExactHostEmu(t *testing.T) {
	testUMMABF16Exact(t, nil)
}

// testUMMABF16Exact is TestUMMABF16ExactHostEmu with flags added to the
// emulator's compiler flags.
func testUMMABF16Exact(t *testing.T, flags []string) {
	if _, err := hostemu.Compiler(); err != nil {
		t.Skip(err)
	}

	cases := []struct {
		name string
		opts CUDALowerUMMAGEMMOpts
		m    int
	}{
		{
			name: "prefill_m130_n256_k192_ring_wrap",
			opts: CUDALowerUMMAGEMMOpts{
				Name:         "umma_bf16_exact_prefill",
				N:            256,
				K:            192,
				Weight:       clWeightBF16,
				Out:          clF32,
				EpilogueCUDA: func(args ...string) (string, error) { return args[0], nil },
				BN:           128,
				Stages:       2,
				Params:       []string{"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b", "float* __restrict__ out"},
			},
			m: 130,
		},
		{
			name: "decode_m13_n256_k256_ring_wrap",
			opts: CUDALowerUMMAGEMMOpts{
				Name:         "umma_bf16_exact_decode",
				N:            256,
				K:            256,
				Weight:       clWeightBF16,
				Out:          clF32,
				EpilogueCUDA: func(args ...string) (string, error) { return args[0], nil },
				MaxM:         16,
				Stages:       2,
				Params:       []string{"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b", "float* __restrict__ out"},
			},
			m: 13,
		},
	}

	for ci, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			rng := rand.New(rand.NewPCG(uint64(3000+ci), 0xbf16))
			m, n, k := tc.m, tc.opts.N, tc.opts.K
			x := make([]uint16, m*k)
			w := make([]uint16, n*k)
			for i := range x {
				x[i] = randFiniteBF16(rng)
			}
			for i := range w {
				w[i] = randFiniteBF16(rng)
			}

			src, err := tc.opts.CUDA()
			if err != nil {
				t.Fatalf("CUDALowerUMMAGEMMOpts.CUDA: %v", err)
			}
			smem := 2048 + tc.opts.Stages*tc.opts.stageBytes()
			var launch string
			if tc.opts.MaxM > 0 {
				nq := tc.opts.nq()
				launch = fmt.Sprintf(`
					eg_tmap ta, tb;
					if (eg_umma_tmap_2d(&ta, w, 2, %[2]d, %[3]d, %[2]d * 2, 64, 128, true) != cudaSuccess) return 1;
					if (eg_umma_tmap_2d(&tb, x, 2, %[2]d, %[4]d, %[2]d * 2, 64, %[5]d, true) != cudaSuccess) return 1;
					eg_emu_launch(dim3(%[3]d / 128, 1), dim3(128), %[6]d, %[1]s, %[4]d, ta, tb, out);`,
					tc.opts.Name, k, n, m, nq, smem)
			} else {
				launch = fmt.Sprintf(`
					eg_tmap ta, tb;
					if (eg_umma_tmap_2d(&ta, x, 2, %[2]d, %[4]d, %[2]d * 2, 64, 128, true) != cudaSuccess) return 1;
					if (eg_umma_tmap_2d(&tb, w, 2, %[2]d, %[3]d, %[2]d * 2, 64, %[5]d, true) != cudaSuccess) return 1;
					eg_emu_launch(dim3(%[3]d / %[5]d, (%[4]d + 127) / 128), dim3(128), %[6]d, %[1]s, %[4]d, ta, tb, out);`,
					tc.opts.Name, k, n, m, tc.opts.BN, smem)
			}

			res := runEmuFlags(t, flags, src, launch,
				emuBuf{"x", "uint16_t", u16Bytes(x)},
				emuBuf{"w", "uint16_t", u16Bytes(w)},
				emuBuf{"out", "float", poison(4 * m * n)},
			)
			outBytes := res["out"]
			want := mmaarith.BF16GEMMSchedule(x, w, m, n, k, 1)
			for i := range m {
				for j := range n {
					off := 4 * (i*n + j)
					gotBits := binary.LittleEndian.Uint32(outBytes[off : off+4])
					if gotBits != want[i*n+j] {
						t.Fatalf("out[%d,%d] = 0x%08x, want 0x%08x (0 ULP required)", i, j, gotBits, want[i*n+j])
					}
				}
			}
			t.Logf("EMULATED BF16 100%% bit-exact: %d/%d uint32 elements matched (0 ULP)", m*n, m*n)
		})
	}
}

const nativeMXF8ExactHarness = `
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>

#define EXACT_CHECK(call)                                                      \
    do {                                                                       \
        const cudaError_t e_ = (call);                                         \
        if (e_ != cudaSuccess) {                                               \
            std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e_));   \
            return 3;                                                          \
        }                                                                      \
    } while (0)

static bool read_all(const std::string& path, std::vector<uint8_t>& out, size_t n) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    out.resize(n);
    const size_t got = std::fread(out.data(), 1, n, f);
    std::fclose(f);
    return got == n;
}

static bool write_all(const std::string& path, const void* data, size_t n) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string dir = argv[1];
    cudaDeviceProp prop;
    EXACT_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("DEVICE name=\"%s\" cc=%d.%d\n", prop.name, prop.major, prop.minor);
    if (prop.major != 10) {
        std::fprintf(stderr, "skip: cc %d.%d lacks tcgen05 (need sm_100/sm_103)\n", prop.major, prop.minor);
        return 4;
    }

    constexpr int M = 64, N = 256, K = 256, K_BLOCKS = K / 32;
    std::vector<uint8_t> hx, hxsf, hw, hwsf;
    if (!read_all(dir + "/x.bin", hx, (size_t)M * K)) return 2;
    if (!read_all(dir + "/x_sf.bin", hxsf, (size_t)M * K_BLOCKS)) return 2;
    if (!read_all(dir + "/w.bin", hw, (size_t)N * K)) return 2;
    if (!read_all(dir + "/w_sf.bin", hwsf, (size_t)N * K_BLOCKS)) return 2;
    int hoffs[2] = {0, M};

    uint8_t *dx, *dxsf, *dw, *dwsf;
    int* doffs;
    float* dout;
    EXACT_CHECK(cudaMalloc(&dx, hx.size()));
    EXACT_CHECK(cudaMalloc(&dxsf, hxsf.size()));
    EXACT_CHECK(cudaMalloc(&dw, hw.size()));
    EXACT_CHECK(cudaMalloc(&dwsf, hwsf.size()));
    EXACT_CHECK(cudaMalloc(&doffs, sizeof(hoffs)));
    EXACT_CHECK(cudaMalloc(&dout, (size_t)M * N * sizeof(float)));

    EXACT_CHECK(cudaMemcpy(dx, hx.data(), hx.size(), cudaMemcpyHostToDevice));
    EXACT_CHECK(cudaMemcpy(dxsf, hxsf.data(), hxsf.size(), cudaMemcpyHostToDevice));
    EXACT_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    EXACT_CHECK(cudaMemcpy(dwsf, hwsf.data(), hwsf.size(), cudaMemcpyHostToDevice));
    EXACT_CHECK(cudaMemcpy(doffs, hoffs, sizeof(hoffs), cudaMemcpyHostToDevice));
    EXACT_CHECK(cudaMemset(dout, 0xff, (size_t)M * N * sizeof(float)));

    EXACT_CHECK(mxg_exact_native_launch(M, 1, dw, dwsf, dx, dxsf, doffs, dout, 0));
    EXACT_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> hout((size_t)M * N);
    EXACT_CHECK(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (!write_all(dir + "/out.bin", hout.data(), hout.size() * sizeof(uint32_t))) return 5;
    return 0;
}
`

// TestUMMAMXF8ExactNative compiles and runs the real emitted mxfp8gemm
// tcgen05.mma.kind::mxf8f6f4 kernel on sm_100a/sm_103a (GB300) hardware and
// asserts 100% bit-exact uint32 equality (0 ULP) against
// mmaarith.MXF8GEMMSchedule. Skips cleanly on CPU hosts without a Blackwell
// sm_100/sm_103 GPU.
func TestUMMAMXF8ExactNative(t *testing.T) {
	if os.Getenv(tcgen05NativeEnv) != "1" && os.Getenv("CUDATEST_NATIVE") != "1" {
		t.Skip("native sm_100/sm_103 test disabled: set CUDA_TCGEN05_NATIVE=1 or CUDATEST_NATIVE=1")
	}
	if _, err := cudatest.Inherited(os.Getenv); err != nil {
		if os.Getenv(tcgen05NativeEnv) == "1" {
			t.Fatalf("CUDA_TCGEN05_NATIVE=1 set without inherited GPU lock: %v", err)
		}
		h, lockErr := lock.Acquire(t.Context(), lock.WithLabel("tcgen05-umma-mxf8-exact"))
		if lockErr != nil {
			t.Fatalf("acquire gpu lock: %v", lockErr)
		}
		t.Cleanup(func() { _ = h.Release() })
	}

	nvcc, cudaVer := cudatest.NVCC(t)
	arch := strings.TrimSpace(os.Getenv("TCGEN05_EXACT_ARCH"))
	if arch == "" {
		switch {
		case nvccSupportsTarget(t, nvcc, "sm_103a"):
			arch = "sm_103a"
		case nvccSupportsTarget(t, nvcc, "sm_100a"):
			arch = "sm_100a"
		default:
			t.Skipf("nvcc (CUDA %s) does not support sm_103a or sm_100a", cudaVer)
		}
	}

	g := mxfp8gemm.GroupedGEMM{
		Name:   "mxg_exact_native",
		N:      256,
		K:      256,
		Tile:   64,
		Stages: 2,
		Out:    mxfp8gemm.F32,
	}
	src, err := g.Source()
	if err != nil {
		t.Fatalf("Source: %v", err)
	}
	launcher, err := g.Launcher()
	if err != nil {
		t.Fatalf("Launcher: %v", err)
	}

	dir := t.TempDir()
	cuPath := filepath.Join(dir, "mxf8_exact_native.cu")
	binPath := filepath.Join(dir, "mxf8_exact_native")
	if err := os.WriteFile(cuPath, []byte(src+launcher+nativeMXF8ExactHarness), 0o600); err != nil {
		t.Fatalf("write %s: %v", cuPath, err)
	}

	compileCtx := testdeadline.Context(t)
	if out, err := testdeadline.Command(compileCtx, nvcc, "-std=c++17", "-O3", "-arch="+arch, cuPath, "-o", binPath).CombinedOutput(); err != nil {
		t.Fatalf("nvcc -arch=%s failed: %v\n%s", arch, testdeadline.Err(compileCtx, err), out)
	}

	const m, n, k = 64, 256, 256
	const kBlocks = k / 32
	rng := rand.New(rand.NewPCG(0x6b300, 0x103a))
	xData := make([]byte, m*k)
	xScales := make([]byte, m*kBlocks)
	wData := make([]byte, n*k)
	wScales := make([]byte, n*kBlocks)
	for i := range xData {
		xData[i] = randFiniteE4M3(rng)
	}
	for i := range wData {
		wData[i] = randFiniteE4M3(rng)
	}
	for i := range xScales {
		xScales[i] = byte(80 + rng.IntN(90))
	}
	for i := range wScales {
		wScales[i] = byte(80 + rng.IntN(90))
	}
	// Inject extreme scale-cancellation pairs on row 0 to stress exponent windowing on hardware.
	for kb := range kBlocks {
		if kb%2 == 0 {
			xScales[kb] = 0x00
			wScales[kb] = 0xfe
		} else {
			xScales[kb] = 0xfe
			wScales[kb] = 0x00
		}
	}

	for name, data := range map[string][]byte{
		"x.bin":    xData,
		"x_sf.bin": xScales,
		"w.bin":    wData,
		"w_sf.bin": wScales,
	} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o600); err != nil {
			t.Fatalf("write %s: %v", name, err)
		}
	}

	runCtx := testdeadline.Context(t)
	out, err := testdeadline.Command(runCtx, binPath, dir).CombinedOutput()
	if err != nil {
		var exitErr interface{ ExitCode() int }
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 4 {
			t.Skipf("non-sm_100/sm_103 GPU: %s", strings.TrimSpace(string(out)))
		}
		t.Fatalf("native binary failed: %v\n%s", testdeadline.Err(runCtx, err), out)
	}

	gotBytes, err := os.ReadFile(filepath.Join(dir, "out.bin"))
	if err != nil {
		t.Fatalf("read out.bin: %v", err)
	}
	if len(gotBytes) != 4*m*n {
		t.Fatalf("out.bin size = %d, want %d", len(gotBytes), 4*m*n)
	}

	want := mmaarith.MXF8GEMMSchedule(xData, wData, xScales, wScales, m, n, k, 1)
	for i := range m {
		for j := range n {
			off := 4 * (i*n + j)
			gotBits := binary.LittleEndian.Uint32(gotBytes[off : off+4])
			if gotBits != want[i*n+j] {
				t.Fatalf("NATIVE %s out[%d,%d] = 0x%08x, want 0x%08x (0 ULP required)", arch, i, j, gotBits, want[i*n+j])
			}
		}
	}
	t.Logf("NATIVE %s MXFP8 100%% bit-exact: %d/%d uint32 elements matched (0 ULP)\n%s",
		arch, m*n, m*n, strings.TrimSpace(string(out)))
}

// Keep unused context import check clean across build tags.
var _ = context.Background
