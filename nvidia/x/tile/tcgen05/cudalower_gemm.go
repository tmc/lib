package tcgen05

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

// CUDALowerSkinnyGEMMOpts configures [CUDALowerSkinnyGEMMOpts.CUDA].
type CUDALowerSkinnyGEMMOpts struct {
	Name                             string
	N, K, MaxM                       int
	Weight                           CUDALowerWeight
	Out, X                           CUDALowerDType
	Epilogue                         string
	EpilogueCUDA                     func(...string) (string, error)
	Extras                           []CUDALowerOperand
	GLU                              bool
	HasTail                          bool
	TailName, TailIn, TailCUDA       string
	TailParams                       []string
	TailThreads                      int
	RowsPerBlock, SMs, Warps, SplitK int
	Unroll, Prefetch                 int
	BlackwellFP4                     bool
	Store                            CUDALowerStore
	FaultSkip                        bool
	Params                           []string
}

// kMain returns the length of the prefix of K that g's 16-byte steps
// cover. The rest, the K remainder, is read one value per thread: for
// WeightBF16 without split K, K need not be a multiple of 256, and if it is
// not a multiple of 8 the rows of W and x are not 16-byte aligned, so the
// steps cover nothing and the whole of K is the remainder.
func (g CUDALowerSkinnyGEMMOpts) kMain() int {
	if per := 32 * g.Weight.chunk() * g.SplitK; g.K%per == 0 {
		return g.K
	}
	if g.K%g.Weight.chunk() != 0 {
		return 0
	}
	return g.K - g.K%(32*g.Weight.chunk())
}

// CUDA returns the kernel source (without [Prelude]). The kernel is
// template <int M> __global__ void Name(params...).
func (g CUDALowerSkinnyGEMMOpts) CUDA() (string, error) {
	R, W, E := g.RowsPerBlock, g.Warps, g.Weight.chunk()
	kMain := g.kMain()
	steps := kMain / (32 * E)
	u := g.Unroll
	fullPrefetch := false
	if g.Prefetch > 0 {
		u = g.Prefetch
		if maxSteps := (steps/g.SplitK + W - 1) / W; maxSteps <= g.Prefetch {
			u = max(maxSteps, 1)
			fullPrefetch = true
		}
	}
	var b strings.Builder
	if g.FaultSkip {
		b.WriteString(kernel.FaultSource)
	}
	if g.BlackwellFP4 {
		b.WriteString(BlackwellFP4Helpers)
	}
	if g.HasTail {
		b.WriteString(g.TailCUDA)
	}
	if g.Store == clStoreMultimemReduceAdd {
		b.WriteString("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900 && !defined(EG_EMU) && !defined(EG_HOST_EMU)\n#error \"multimem.red needs sm_90 or later\"\n#endif\n")
	}
	// ldx loads the 8 x values at p as packed BF16 pairs.
	ldx := "eg_ldg16"
	if g.X == clF32 {
		b.WriteString(ldgF32BF16x8)
		ldx = "eg_ldg_f32_bf16x8"
	}
	// wrow is weight row r of the block.
	wrow := "(n0 + r)"
	if g.GLU {
		wrow = "(r < R / 2 ? h0 + r : N / 2 + h0 + r - R / 2)"
	}
	fmt.Fprintf(&b, "// %s: out[m,n] = %s over x[M,%d] bf16 · W[%d,%d] %s, M <= %d.\n", g.Name, g.Epilogue, g.K, g.N, g.K, g.Weight, g.MaxM)
	fmt.Fprintf(&b, "template <int M>\n__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", 32*W, g.Name, strings.Join(g.Params, ",\n    "))
	fmt.Fprintf(&b, "    constexpr int N = %d, K = %d, R = %d, WARPS = %d, U = %d, SPLIT = %d, MAXM = %d;\n", g.N, g.K, R, W, u, g.SplitK, g.MaxM)
	b.WriteString("    static_assert(M >= 1 && M <= MAXM, \"M out of range\");\n")
	if g.FaultSkip {
		b.WriteString("    if (cudakernel_faulted(fault)) return;\n")
	}
	fmt.Fprintf(&b, "    constexpr int STEPS = %d;  // 32-lane steps of %d values along K\n", steps, E)
	b.WriteString(`    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = blockIdx.x * R;
    const int first = blockIdx.y * (STEPS / SPLIT), last = first + STEPS / SPLIT;
`)
	if g.GLU {
		b.WriteString("    const int h0 = blockIdx.x * (R / 2); // first column of each half\n")
	}
	if g.Weight == clWeightNVFP4 {
		b.WriteString("    const float gs = w_gs[0]; // read before the reduction's barriers\n")
	}
	b.WriteString(`    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
`)
	if fullPrefetch {
		b.WriteString("    {\n        const int base = first + warp;\n")
	} else {
		b.WriteString("    for (int base = first + warp; base < last; base += WARPS * U) {\n")
	}
	switch g.Weight {
	case clWeightBF16, clWeightBF16HiLo:
		planes := []string{"w"}
		if g.Weight == clWeightBF16HiLo {
			planes = []string{"w_hi", "w_lo"}
		}
		fmt.Fprintf(&b, "        eg_u32x4 wv[U][R][%d];\n", len(planes))
		b.WriteString(`#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
#pragma unroll
            for (int r = 0; r < R; ++r) {
`)
		for i, p := range planes {
			fmt.Fprintf(&b, "                wv[u][r][%d] = s < last ? eg_ldg_stream(%s + (size_t)%s * K + s * 256 + lane * 8) : eg_u32x4{0, 0, 0, 0};\n", i, p, wrow)
		}
		b.WriteString(`            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
            if (s >= last) break;
#pragma unroll
            for (int m = 0; m < M; ++m) {
`)
		fmt.Fprintf(&b, "                const eg_u32x4 xv = %s(x + (size_t)m * K + s * 256 + lane * 8);\n", ldx)
		b.WriteString(`                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float a = acc[r][m];
`)
		for i := range planes {
			fmt.Fprintf(&b, "                    {\n                        const uint32_t ww[4] = {wv[u][r][%d].x, wv[u][r][%d].y, wv[u][r][%d].z, wv[u][r][%d].w};\n", i, i, i, i)
			b.WriteString(`#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a += eg_bf16_to_f32(xw[j]) * eg_bf16_to_f32(ww[j]);
                            a += eg_bf16_hi_to_f32(xw[j]) * eg_bf16_hi_to_f32(ww[j]);
                        }
                    }
`)
		}
		b.WriteString(`                    acc[r][m] = a;
                }
            }
        }
    }
`)
	case clWeightNVFP4:
		b.WriteString(`        eg_u32x4 wv[U][R];
        uint32_t sv[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // 16 bytes hold 32 codes, k = s*1024 + lane*32 + [0, 32); two block scales.
`)
		fmt.Fprintf(&b, "                wv[u][r] = s < last ? eg_ldg_stream(w + (size_t)%s * (K / 2) + s * 512 + lane * 16) : eg_u32x4{0, 0, 0, 0};\n", wrow)
		fmt.Fprintf(&b, "                sv[u][r] = s < last ? *reinterpret_cast<const uint16_t*>(w_sf + (size_t)%s * (K / 16) + s * 64 + lane * 2) : 0u;\n", wrow)
		b.WriteString(`            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
            if (s >= last) break;
            float wf[R][32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t q[4] = {wv[u][r].x, wv[u][r].y, wv[u][r].z, wv[u][r].w};
`)
		if g.BlackwellFP4 {
			b.WriteString(`#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t h[4];
                    eg_e2m1x8_to_bf16(q[w], h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wf[r][8 * w + 2 * i] = eg_bf16_to_f32(h[i]);
                        wf[r][8 * w + 2 * i + 1] = eg_bf16_hi_to_f32(h[i]);
                    }
                }
            }
`)
		} else {
			b.WriteString(`#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t h[2];
                    eg_e2m1x4_to_bf16x4(q[j / 2] >> (16 * (j % 2)), h);
                    wf[r][4 * j] = eg_bf16_to_f32(h[0]);
                    wf[r][4 * j + 1] = eg_bf16_hi_to_f32(h[0]);
                    wf[r][4 * j + 2] = eg_bf16_to_f32(h[1]);
                    wf[r][4 * j + 3] = eg_bf16_hi_to_f32(h[1]);
                }
            }
`)
		}
		b.WriteString(`#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[32];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
`)
		fmt.Fprintf(&b, "                    const eg_u32x4 xv = %s(x + (size_t)m * K + s * 1024 + lane * 32 + c * 8);\n", ldx)
		b.WriteString(`                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        xf[8 * c + 2 * j] = eg_bf16_to_f32(xw[j]);
                        xf[8 * c + 2 * j + 1] = eg_bf16_hi_to_f32(xw[j]);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float lo = 0.0f, hi = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        lo += xf[i] * wf[r][i];
                        hi += xf[16 + i] * wf[r][16 + i];
                    }
                    acc[r][m] += lo * eg_e4m3_to_f32(sv[u][r] & 0xffu) + hi * eg_e4m3_to_f32(sv[u][r] >> 8);
                }
            }
        }
    }
`)
	}
	if kMain < g.K {
		xv := "eg_bf16_to_f32(x[(size_t)m * K + k])"
		if g.X == clF32 {
			xv = "eg_bf16_to_f32(eg_f32_to_bf16(x[(size_t)m * K + k]))"
		}
		fmt.Fprintf(&b, `    // K remainder: values [%d, K), which the 16-byte steps do not cover.
    for (int k = %d + (int)threadIdx.x; k < K; k += WARPS * 32) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float xv = %s;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][m] += xv * eg_bf16_to_f32(w[(size_t)%s * K + k]);
        }
    }
`, kMain, kMain, xv, wrow)
	}
	// Cross-lane, then cross-warp reduction.
	b.WriteString(`#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum(acc[r][m]);
    __shared__ float red[WARPS][R][M];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) red[warp][r][m] = acc[r][m];
    }
    __syncthreads();
    const int t = threadIdx.x;
    float v = 0.0f;
    if (t < R * M) {
        for (int i = 0; i < WARPS; ++i) v += red[i][t / M][t % M];
    }
`)
	if g.SplitK > 1 {
		b.WriteString(`    // Split-K: publish this block's partial; the last block of the column group reduces.
    int* counters = reinterpret_cast<int*>(ws + (size_t)SPLIT * MAXM * N);
    __shared__ int is_last;
    if (t < R * M) ws[((size_t)blockIdx.y * M + t % M) * N + n0 + t / M] = v;
    __threadfence();
    __syncthreads();
    if (t == 0) is_last = atomicAdd(&counters[blockIdx.x], 1) == SPLIT - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (t < R * M) {
        v = 0.0f;
        for (int s = 0; s < SPLIT; ++s) v += eg_ld_cg(&ws[((size_t)s * M + t % M) * N + n0 + t / M]);
    }
    if (t == 0) counters[blockIdx.x] = 0;
`)
	}
	// cols is out's row length.
	cols := "N"
	args := []string{"v"}
	if g.GLU {
		// Pair each first-half accumulator with its second-half one.
		cols = "(N / 2)"
		args = append(args, "up")
		b.WriteString("    __shared__ float glu[R][M];\n    if (t < R * M) {\n")
		if g.Weight == clWeightNVFP4 {
			b.WriteString("        v *= gs;\n")
		}
		b.WriteString(`        glu[t / M][t % M] = v;
    }
    __syncthreads();
    if (t < R / 2 * M) {
        const int n = h0 + t / M, m = t % M;
        v = glu[t / M][m];
        const float up = glu[R / 2 + t / M][m];
`)
	} else {
		b.WriteString("    if (t < R * M) {\n        const int n = n0 + t / M, m = t % M;\n")
		if g.Weight == clWeightNVFP4 {
			b.WriteString("        v *= gs;\n")
		}
	}
	for _, e := range g.Extras {
		args = append(args, e.load("m", "n", cols))
	}
	expr, err := g.EpilogueCUDA(args...)
	if err != nil {
		return "", err
	}
	switch {
	case g.Store == clStoreReduceAdd:
		fmt.Fprintf(&b, "        atomicAdd(&out[(size_t)m * %s + n], %s);\n", cols, expr)
	case g.Store == clStoreMultimemReduceAdd:
		fmt.Fprintf(&b, `        const float red = %[1]s;
#if defined(EG_EMU) || defined(EG_HOST_EMU)
        atomicAdd(&out[(size_t)m * %[2]s + n], red);
#else
        asm volatile("multimem.red.relaxed.sys.global.add.f32 [%%0], %%1;" :: "l"(out + (size_t)m * %[2]s + n), "f"(red) : "memory");
#endif
`, expr, cols)
	case g.Out == clBF16:
		fmt.Fprintf(&b, "        out[(size_t)m * %s + n] = eg_f32_to_bf16(%s);\n", cols, expr)
	default:
		fmt.Fprintf(&b, "        out[(size_t)m * %s + n] = %s;\n", cols, expr)
	}
	b.WriteString("    }\n")
	if g.HasTail {
		// One block per column group reaches the epilogue, split-K or not.
		// No block reads out before the tail, so no SM holds a stale copy.
		var args []string
		for _, p := range g.TailParams[1:] {
			if name := clParamName(p); name == g.TailIn {
				args = append(args, "out")
			} else {
				args = append(args, name)
			}
		}
		blocks := "M"
		if g.TailThreads == 32 {
			blocks = "(M + 7) / 8"
		}
		fmt.Fprintf(&b, `    // Tail: the last block to write out runs %[1]s over its rows.
    __shared__ int tail_last;
    __threadfence();
    __syncthreads();
    if (t == 0) tail_last = atomicAdd(tail_count, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!tail_last) return;
    __threadfence();
    for (unsigned b = 0; b < %[2]s; ++b) %[1]s(b, M, %[3]s);
    if (t == 0) *tail_count = 0;
`, g.TailName, blocks, strings.Join(args, ", "))
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// ldgF32BF16x8 loads 8 FP32 values and rounds them to packed BF16 pairs,
// as eg_store does when a row kernel writes BF16.
const ldgF32BF16x8 = `#ifndef EG_LDG_F32_BF16X8
#define EG_LDG_F32_BF16X8
EG_DEV eg_u32x4 eg_ldg_f32_bf16x8(const float* p) {
    const eg_u32x4 a = eg_ldg16(p), b = eg_ldg16(p + 4);
    return eg_u32x4{eg_pack_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y)), eg_pack_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w)),
                    eg_pack_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y)), eg_pack_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w))};
}
#endif
`
