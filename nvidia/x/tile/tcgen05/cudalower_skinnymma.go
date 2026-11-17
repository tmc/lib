package tcgen05

import (
	"fmt"
	"strings"
)

// CUDALowerSkinnyMMAOpts configures [CUDALowerSkinnyMMAOpts.CUDA].
type CUDALowerSkinnyMMAOpts struct {
	Name                        string
	N, K, MaxM                  int
	Out                         CUDALowerDType
	Epilogue                    string
	EpilogueCUDA                func(...string) (string, error)
	Extras                      []CUDALowerOperand
	GLU                         bool
	Warps, Tiles, Chunks, Steps int
	KChunk                      int
	StageWeights                bool
	SplitK, SMs                 int
	Params                      []string
}

func (g CUDALowerSkinnyMMAOpts) paddedRows() int { return (g.MaxM + 15) / 16 * 16 }

// CUDA returns the kernel source (without [Prelude]):
//
//	__global__ void Name(int m_total, x, w, extras..., out[, ws])
//
// launched over m_total ≤ MaxM rows with [SkinnyMMA.SharedBytes] of
// dynamic shared memory.
func (g CUDALowerSkinnyMMAOpts) CUDA() (string, error) {
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: out = %s over x[M, %d] · W[%d, %d]ᵀ (bf16), M <= %d; %d warps of %d 8-row tiles, %d-way split K.\n",
		g.Name, g.Epilogue, g.K, g.N, g.K, g.MaxM, g.Warps, g.Tiles, g.SplitK)
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", 32*g.Warps, g.Name, strings.Join(g.Params, ",\n    "))
	nout := "N"
	if g.GLU {
		nout = "N / 2"
	}
	fmt.Fprintf(&b, "    constexpr int N = %d, K = %d, NOUT = %s, MP = %d, MT = MP / 16;\n", g.N, g.K, nout, g.paddedRows())
	fmt.Fprintf(&b, "    constexpr int WARPS = %d, NT = %d, C = %d, U = %d, SPLIT = %d, KS = K / SPLIT, KC = %d;\n",
		g.Warps, g.Tiles, g.Chunks, g.Steps, g.SplitK, g.KChunk)
	b.WriteString(`    constexpr int SS = 32 * C;    // columns per step: lane q holds 8 at 8·(4c + q), c < C
    constexpr int LDX = KC + 32;  // x row stride in shared memory
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    EG_DYNAMIC_SMEM(uint16_t, xs); // [MP][LDX]
    // Tile nt of this warp is W rows wrow[nt] .. wrow[nt] + 7.
    int wrow[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
`)
	if g.GLU {
		b.WriteString(`        // Tiles nt and nt + NT/2 are the gate and up rows of the same 8 columns.
        const int c = ((blockIdx.x * WARPS + warp) * (NT / 2) + nt % (NT / 2)) * 8;
        wrow[nt] = nt < NT / 2 ? c : NOUT + c;
`)
	} else {
		b.WriteString("        wrow[nt] = ((blockIdx.x * WARPS + warp) * NT + nt) * 8;\n")
	}
	b.WriteString(`    }
    const int k0 = blockIdx.y * KS;
    float acc[MT][NT][4] = {};
    for (int kc = k0; kc < k0 + KS; kc += KC) {
`)
	if g.StageWeights {
		b.WriteString(`        uint16_t* const wshared = xs + MP * LDX; // [WARPS][NT][8][LDX]
        __syncthreads(); // finish the preceding chunk before reusing shared memory
        for (int i = tid; i < MP * (KC / 8); i += WARPS * 32) {
            const int r = i / (KC / 8), ch = i % (KC / 8);
            eg_u32x4 v = {0, 0, 0, 0};
            if (r < m_total) v = eg_ldg16(x + (size_t)r * K + kc + ch * 8);
            *reinterpret_cast<eg_u32x4*>(&xs[r * LDX + ch * 8]) = v;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int col = lane * 8;
                if (col < KC) {
                    const eg_u32x4 v = eg_ldg_stream(w + (size_t)(wrow[nt] + r) * K + kc + col);
                    *reinterpret_cast<eg_u32x4*>(&wshared[((warp * NT + nt) * 8 + r) * LDX + col]) = v;
                }
            }
        __syncthreads(); // publish x and weight tiles to all fragment readers
`)
	}
	b.WriteString(`        for (int s = 0; s < KC; s += U * SS) {
            eg_u32x4 wv[U][NT][C];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int c = 0; c < C; ++c)
`)
	if g.StageWeights {
		b.WriteString(`                        wv[u][nt][c] = *reinterpret_cast<const eg_u32x4*>(&wshared[((warp * NT + nt) * 8 + g) * LDX + s + u * SS + (4 * c + q) * 8]);
`)
	} else {
		b.WriteString(`                        wv[u][nt][c] = eg_ldg_stream(w + (size_t)(wrow[nt] + g) * K + kc + s + u * SS + (4 * c + q) * 8);
            if (s == 0) {
                // Stage x's next KC columns while the weight loads are in flight.
                __syncthreads();
                for (int i = tid; i < MP * (KC / 8); i += WARPS * 32) {
                    const int r = i / (KC / 8), ch = i % (KC / 8);
                    eg_u32x4 v = {0, 0, 0, 0};
                    if (r < m_total) v = eg_ldg16(x + (size_t)r * K + kc + ch * 8);
                    *reinterpret_cast<eg_u32x4*>(&xs[r * LDX + ch * 8]) = v;
                }
                __syncthreads();
            }
`)
	}
	b.WriteString(`#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    const int col = s + u * SS + (4 * c + q) * 8;
                    eg_u32x4 xa[MT][2]; // rows 16mt + g and 16mt + g + 8
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            xa[mt][h] = *reinterpret_cast<const eg_u32x4*>(&xs[(mt * 16 + g + 8 * h) * LDX + col]);
                    // A lane's 8 columns are two k16 steps of 4: mma k 2q, 2q+1
                    // take the first pair, k 2q+8, 2q+9 the second.
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const uint32_t a0[4] = {xa[mt][0].x, xa[mt][1].x, xa[mt][0].y, xa[mt][1].y};
                        const uint32_t a1[4] = {xa[mt][0].z, xa[mt][1].z, xa[mt][0].w, xa[mt][1].w};
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const uint32_t b0[2] = {wv[u][nt][c].x, wv[u][nt][c].y};
                            const uint32_t b1[2] = {wv[u][nt][c].z, wv[u][nt][c].w};
                            eg_mma_bf16(acc[mt][nt], a0, b0, acc[mt][nt]);
                            eg_mma_bf16(acc[mt][nt], a1, b1, acc[mt][nt]);
                        }
                    }
                }
        }
    }
`)
	if g.SplitK > 1 {
		fmt.Fprintf(&b, "    constexpr int MAXM = %d;\n", g.MaxM)
		b.WriteString(`    // Split K: publish this block's partial; the last block of the column group reduces.
    int* const counters = reinterpret_cast<int*>(ws + (size_t)SPLIT * MAXM * N);
    __shared__ int is_last;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = mt * 16 + g + 8 * h;
                if (m < m_total)
                    *reinterpret_cast<float2*>(&ws[((size_t)blockIdx.y * MAXM + m) * N + wrow[nt] + 2 * q]) =
                        float2{acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]};
            }
    __threadfence();
    __syncthreads();
    if (tid == 0) is_last = atomicAdd(&counters[blockIdx.x], 1) == SPLIT - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = mt * 16 + g + 8 * h;
                if (m >= m_total) continue;
                float2 v = {0.0f, 0.0f};
                for (int sp = 0; sp < SPLIT; ++sp) {
                    const float2 p = eg_ld_cg2(&ws[((size_t)sp * MAXM + m) * N + wrow[nt] + 2 * q]);
                    v.x += p.x;
                    v.y += p.y;
                }
                acc[mt][nt][2 * h] = v.x;
                acc[mt][nt][2 * h + 1] = v.y;
            }
    if (tid == 0) counters[blockIdx.x] = 0;
`)
	}
	nts := "NT"
	if g.GLU {
		nts = "NT / 2"
	}
	fmt.Fprintf(&b, `#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < %s; ++nt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int m = mt * 16 + g + 8 * h;
                if (m >= m_total) continue;
                float yv[2]; // a row's two adjacent columns, stored together
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float v = acc[mt][nt][2 * h + j];
`, nts)
	args := []string{"v"}
	if g.GLU {
		b.WriteString("                    const float u = acc[mt][nt + NT / 2][2 * h + j];\n")
		args = append(args, "u")
	}
	for _, e := range g.Extras {
		args = append(args, e.load("m", "(wrow[nt] + 2 * q + j)", "NOUT"))
	}
	expr, err := g.EpilogueCUDA(args...)
	if err != nil {
		return "", err
	}
	fmt.Fprintf(&b, "                    yv[j] = %s;\n", expr)
	b.WriteString(`                }
                eg_store<2>(out + (size_t)m * NOUT + wrow[nt] + 2 * q, yv);
            }
}
`)
	return b.String(), nil
}
