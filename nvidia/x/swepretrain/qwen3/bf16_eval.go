package qwen3

import (
	"context"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

const bf16EvalCCESmemBytes = 100864 // 64KB sH + 32KB sW_k + 2KB sRed/sRed2 + 512B sTgt/sTgtLogit (<= 101376 smemOptin)

// bf16EvalKernelSource contains forward-only fused evaluation kernels for
// [BF16Trainer.WindowBits] and [BF16Trainer.MaxLogitDiff]:
//  1. qwen3_bf16_cce_fwd_bits: 1-GEMM fused LM head + online-softmax NLL in bits
//     (D == 512) with zero logit DRAM materialization and non-finite detection.
//  2. qwen3_bf16_max_abs_diff_u16: fast BF16 hidden-state max-abs-diff check
//     for CausalCheck fast-path.
const bf16EvalKernelSource = `
extern "C" {

// Forward-only fused LM head + online-softmax NLL in bits (D == 512).
// Grid: ((M + 63) / 64), Block: 256 (8 warps: 2 in M x 4 in N). Dynamic smem: 100,864 B.
__global__ void __launch_bounds__(256, 1) qwen3_bf16_cce_fwd_bits(
    double* __restrict__ bits_out,
    int* __restrict__ nonfinite_flag,
    const unsigned short* __restrict__ h,
    const unsigned short* __restrict__ W,
    const int* __restrict__ targets,
    int M, int V)
{
    int m_block = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;
    int wm = warp >> 2; // 0..1 (32 rows each -> 64 rows)
    int wd = warp & 3;  // 0..3 (16 N-cols each -> 64 cols)

    extern __shared__ unsigned char smem_raw[];
    unsigned short (*sH)[512] = (unsigned short (*)[512])smem_raw;                     // 64 KB (0..65535)
    unsigned short (*sW_k)[64][128] = (unsigned short (*)[64][128])(smem_raw + 65536); // 32 KB (65536..98303)
    float (*sRed)[4]  = (float (*)[4])(smem_raw + 98304);                              // 1 KB  (98304..99327)
    float (*sRed2)[4] = (float (*)[4])(smem_raw + 99328);                              // 1 KB  (99328..100351)
    int* sTgt         = (int*)(smem_raw + 100352);                                     // 256 B (100352..100607)
    float* sTgtLogit  = (float*)(smem_raw + 100608);                                   // 256 B (100608..100863)

    if (tid < 64) {
        int g = m_block + tid;
        sTgt[tid] = (g < M) ? targets[g] : -1;
        sTgtLogit[tid] = 0.0f;
    }

    // Load H[m_block:+64, 0:512] into XOR-swizzled sH once.
    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        int chunk = tid + iter * 256;
        int row = chunk >> 6;
        int col = (chunk & 63) << 3;
        int col_sw = col ^ ((row & 7) << 3);
        int g_row = m_block + row;
        if (g_row < M) cp_async_16(&sH[row][col_sw], h + (size_t)g_row * 512 + col);
        else *(uint4*)(&sH[row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f};
    float l0[2] = {0.0f, 0.0f},     l1[2] = {0.0f, 0.0f};
    int bad = 0;

    int m_base = wm * 32;

    auto load_wk = [&](int stg, int v_s, int k_b) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 4;
            int col = (chunk & 15) << 3;
            int col_sw = col ^ ((row & 7) << 3);
            int g_v = v_s + row;
            if (g_v < V) cp_async_16(&sW_k[stg][row][col_sw], W + (size_t)g_v * 512 + k_b + col);
            else *(uint4*)(&sW_k[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    for (int v_start = 0; v_start < V; v_start += 64) {
        float s_acc[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            s_acc[mi][0][0] = 0.0f; s_acc[mi][0][1] = 0.0f; s_acc[mi][0][2] = 0.0f; s_acc[mi][0][3] = 0.0f;
            s_acc[mi][1][0] = 0.0f; s_acc[mi][1][1] = 0.0f; s_acc[mi][1][2] = 0.0f; s_acc[mi][1][3] = 0.0f;
        }

        load_wk(0, v_start, 0);
        cp_async_wait_all();
        __syncthreads();
        int stg = 0;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            if (ki + 1 < 4) load_wk(stg ^ 1, v_start, (ki + 1) * 128);
            int k_base = ki * 128;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int wrow = wd * 16 + (((lane & 16) >> 1) + (lane & 7));
                int wcol = (ks * 16 + (lane & 8)) ^ ((wrow & 7) << 3);
                unsigned int b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, &sW_k[stg][wrow][wcol]);

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int hrow = m_base + mi * 16 + (lane & 15);
                    int hcol = (k_base + ks * 16 + ((lane >> 4) << 3)) ^ ((hrow & 7) << 3);
                    unsigned int a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sH[hrow][hcol]);
                    mma_m16n8k16_bf16(s_acc[mi][0][0], s_acc[mi][0][1], s_acc[mi][0][2], s_acc[mi][0][3], a0, a1, a2, a3, b00, b01, s_acc[mi][0][0], s_acc[mi][0][1], s_acc[mi][0][2], s_acc[mi][0][3]);
                    mma_m16n8k16_bf16(s_acc[mi][1][0], s_acc[mi][1][1], s_acc[mi][1][2], s_acc[mi][1][3], a0, a1, a2, a3, b10, b11, s_acc[mi][1][0], s_acc[mi][1][1], s_acc[mi][1][2], s_acc[mi][1][3]);
                }
            }
            cp_async_wait_all();
            __syncthreads();
            stg ^= 1;
        }

        int v_rem = V - v_start;
        int c_lo = wd * 16 + 2 * tin;
        int c_hi = c_lo + 8;

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            bool ok0 = (m_block + r0) < M;
            bool ok1 = (m_block + r1) < M;

            float x00 = s_acc[mi][0][0], x01 = s_acc[mi][0][1];
            float x10 = s_acc[mi][0][2], x11 = s_acc[mi][0][3];
            float x02 = s_acc[mi][1][0], x03 = s_acc[mi][1][1];
            float x12 = s_acc[mi][1][2], x13 = s_acc[mi][1][3];

            if (ok0) {
                if ((c_lo < v_rem && (isnan(x00) || isinf(x00))) ||
                    (c_lo + 1 < v_rem && (isnan(x01) || isinf(x01))) ||
                    (c_hi < v_rem && (isnan(x02) || isinf(x02))) ||
                    (c_hi + 1 < v_rem && (isnan(x03) || isinf(x03)))) bad = 1;
                int t0 = sTgt[r0];
                if (t0 >= v_start && t0 < v_start + 64) {
                    if (v_start + c_lo == t0)     sTgtLogit[r0] = x00;
                    if (v_start + c_lo + 1 == t0) sTgtLogit[r0] = x01;
                    if (v_start + c_hi == t0)     sTgtLogit[r0] = x02;
                    if (v_start + c_hi + 1 == t0) sTgtLogit[r0] = x03;
                }
            }
            if (ok1) {
                if ((c_lo < v_rem && (isnan(x10) || isinf(x10))) ||
                    (c_lo + 1 < v_rem && (isnan(x11) || isinf(x11))) ||
                    (c_hi < v_rem && (isnan(x12) || isinf(x12))) ||
                    (c_hi + 1 < v_rem && (isnan(x13) || isinf(x13)))) bad = 1;
                int t1 = sTgt[r1];
                if (t1 >= v_start && t1 < v_start + 64) {
                    if (v_start + c_lo == t1)     sTgtLogit[r1] = x10;
                    if (v_start + c_lo + 1 == t1) sTgtLogit[r1] = x11;
                    if (v_start + c_hi == t1)     sTgtLogit[r1] = x12;
                    if (v_start + c_hi + 1 == t1) sTgtLogit[r1] = x13;
                }
            }

            float s00 = (c_lo < v_rem)     ? (x00 * QWEN3_LOG2E) : -1e30f;
            float s01 = (c_lo + 1 < v_rem) ? (x01 * QWEN3_LOG2E) : -1e30f;
            float s10 = (c_lo < v_rem)     ? (x10 * QWEN3_LOG2E) : -1e30f;
            float s11 = (c_lo + 1 < v_rem) ? (x11 * QWEN3_LOG2E) : -1e30f;
            float s02 = (c_hi < v_rem)     ? (x02 * QWEN3_LOG2E) : -1e30f;
            float s03 = (c_hi + 1 < v_rem) ? (x03 * QWEN3_LOG2E) : -1e30f;
            float s12 = (c_hi < v_rem)     ? (x12 * QWEN3_LOG2E) : -1e30f;
            float s13 = (c_hi + 1 < v_rem) ? (x13 * QWEN3_LOG2E) : -1e30f;

            float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
            float rm1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tin == 0) { sRed[r0][wd] = rm0; sRed[r1][wd] = rm1; }
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            float gm0 = fmaxf(fmaxf(sRed[r0][0], sRed[r0][1]), fmaxf(sRed[r0][2], sRed[r0][3]));
            float gm1 = fmaxf(fmaxf(sRed[r1][0], sRed[r1][1]), fmaxf(sRed[r1][2], sRed[r1][3]));
            float m0_new = fmaxf(m0[mi], gm0);
            float m1_new = fmaxf(m1[mi], gm1);
            l0[mi] *= fast_exp2f(m0[mi] - m0_new);
            l1[mi] *= fast_exp2f(m1[mi] - m1_new);
            m0[mi] = m0_new;
            m1[mi] = m1_new;

            float p00 = (c_lo < v_rem)     ? fast_exp2f(s_acc[mi][0][0] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p01 = (c_lo + 1 < v_rem) ? fast_exp2f(s_acc[mi][0][1] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p10 = (c_lo < v_rem)     ? fast_exp2f(s_acc[mi][0][2] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p11 = (c_lo + 1 < v_rem) ? fast_exp2f(s_acc[mi][0][3] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p02 = (c_hi < v_rem)     ? fast_exp2f(s_acc[mi][1][0] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p03 = (c_hi + 1 < v_rem) ? fast_exp2f(s_acc[mi][1][1] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p12 = (c_hi < v_rem)     ? fast_exp2f(s_acc[mi][1][2] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p13 = (c_hi + 1 < v_rem) ? fast_exp2f(s_acc[mi][1][3] * QWEN3_LOG2E - m1_new) : 0.0f;

            float ps0 = (p00 + p01) + (p02 + p03);
            float ps1 = (p10 + p11) + (p12 + p13);
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
            if (tin == 0) { sRed2[r0][wd] = ps0; sRed2[r1][wd] = ps1; }
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            l0[mi] += (sRed2[r0][0] + sRed2[r0][1]) + (sRed2[r0][2] + sRed2[r0][3]);
            l1[mi] += (sRed2[r1][0] + sRed2[r1][1]) + (sRed2[r1][2] + sRed2[r1][3]);
        }
    }

    if (bad) atomicExch(nonfinite_flag, 1);

    if (wd == 0 && tin == 0) {
        const double kLog2E = 1.4426950408889634074;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            int g0 = m_block + r0;
            int g1 = m_block + r1;
            if (g0 < M) {
                bits_out[g0] = ((double)m0[mi] + log2((double)l0[mi])) - (double)sTgtLogit[r0] * kLog2E;
            }
            if (g1 < M) {
                bits_out[g1] = ((double)m1[mi] + log2((double)l1[mi])) - (double)sTgtLogit[r1] * kLog2E;
            }
        }
    }
}

// Fast BF16 hidden-state max-abs-diff check for CausalCheck fast-path.
__global__ void qwen3_bf16_max_abs_diff_u16(
    unsigned int* __restrict__ max_bits_out,
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    int n)
{
    __shared__ float smem[256];
    float mx = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        unsigned short av = a[i];
        unsigned short bv = b[i];
        if (av != bv) {
            float d = fabsf(bf16_to_f32(av) - bf16_to_f32(bv));
            if (isnan(d)) d = 1e38f;
            if (d > mx) mx = d;
        }
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st && smem[threadIdx.x + st] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(max_bits_out, __float_as_uint(smem[0]));
    }
}

} // extern "C"
`

// bf16EvalBufs holds persistent high-water-mark GPU buffers for WindowBits and
// MaxLogitDiff so variable-length evaluation windows incur zero steady-state
// cudaMalloc/cudaFree calls.
type bf16EvalBufs struct {
	capN       int
	dTargets   cuda.Slice[int32]
	dBits      cuda.Slice[float64]
	dBad       cuda.Slice[int32]
	dMaxBits   cuda.Slice[uint32]
	h1Cache    cuda.Slice[uint16]
	h1CacheIDs []int32
}

func (t *BF16Trainer) freeEvalBufs() {
	eb := t.evalBufs
	if eb == nil {
		return
	}
	if eb.dTargets.Len() > 0 {
		t.allocatedBytes -= int64(eb.dTargets.Len()) * 4
		_ = eb.dTargets.Close()
	}
	if eb.dBits.Len() > 0 {
		t.allocatedBytes -= int64(eb.dBits.Len()) * 8
		_ = eb.dBits.Close()
	}
	if eb.dBad.Len() > 0 {
		t.allocatedBytes -= int64(eb.dBad.Len()) * 4
		_ = eb.dBad.Close()
	}
	if eb.dMaxBits.Len() > 0 {
		t.allocatedBytes -= int64(eb.dMaxBits.Len()) * 4
		_ = eb.dMaxBits.Close()
	}
	if eb.h1Cache.Len() > 0 {
		t.allocatedBytes -= int64(eb.h1Cache.Len()) * 2
		_ = eb.h1Cache.Close()
	}
	t.evalBufs = nil
}

func (t *BF16Trainer) ensureEvalBufs(needN int) error {
	if t.evalBufs != nil && t.evalBufs.capN >= needN {
		return nil
	}
	capN := max(needN, t.cfg.SeqLen)
	t.freeEvalBufs()

	D := t.cfg.Hidden
	needBytes := int64(capN)*4 + int64(capN)*8 + 8 + int64(capN*D)*2
	if err := t.checkVRAMBudget(needBytes); err != nil {
		return err
	}

	var err error
	eb := &bf16EvalBufs{capN: capN}
	eb.dTargets, err = cuda.Alloc[int32](t.dev, capN)
	if err != nil {
		return fmt.Errorf("qwen3: alloc eval dTargets: %w", err)
	}
	t.allocatedBytes += int64(capN) * 4

	eb.dBits, err = cuda.Alloc[float64](t.dev, capN)
	if err != nil {
		t.evalBufs = eb
		t.freeEvalBufs()
		return fmt.Errorf("qwen3: alloc eval dBits: %w", err)
	}
	t.allocatedBytes += int64(capN) * 8

	eb.dBad, err = cuda.Alloc[int32](t.dev, 1)
	if err != nil {
		t.evalBufs = eb
		t.freeEvalBufs()
		return fmt.Errorf("qwen3: alloc eval dBad: %w", err)
	}
	t.allocatedBytes += 4

	eb.dMaxBits, err = cuda.Alloc[uint32](t.dev, 1)
	if err != nil {
		t.evalBufs = eb
		t.freeEvalBufs()
		return fmt.Errorf("qwen3: alloc eval dMaxBits: %w", err)
	}
	t.allocatedBytes += 4

	eb.h1Cache, err = cuda.Alloc[uint16](t.dev, capN*D)
	if err != nil {
		t.evalBufs = eb
		t.freeEvalBufs()
		return fmt.Errorf("qwen3: alloc eval h1Cache: %w", err)
	}
	t.allocatedBytes += int64(capN*D) * 2

	t.evalBufs = eb
	return nil
}

// ensureEvalScratch guarantees t.scratch has capacity for at least T tokens
// using high-water-mark growth (defaulting to cfg.SeqLen) so variable-length
// evaluation windows never reallocate scratch buffers.
func (t *BF16Trainer) ensureEvalScratch(T int) error {
	if t.scratch != nil && t.allocMB*t.allocT >= T {
		return nil
	}
	capT := max(T, t.cfg.SeqLen)
	return t.ensureScratch(1, capT)
}

func (t *BF16Trainer) evalCacheMatches(x1 []int32) bool {
	return t.evalBufs != nil && len(t.evalBufs.h1CacheIDs) == len(x1) && slices.Equal(t.evalBufs.h1CacheIDs, x1)
}

func (t *BF16Trainer) setEvalCache(x1 []int32) {
	if t.evalBufs != nil {
		t.evalBufs.h1CacheIDs = slices.Clone(x1)
	}
}

func (t *BF16Trainer) invalidateEvalCache() {
	if t.evalBufs != nil {
		t.evalBufs.h1CacheIDs = nil
	}
}

// windowBitsMaterialized computes per-target NLL in bits by materializing
// [chunk, V] FP32 logits. Used as the D != 512 fallback and as a reference
// parity check for the fused qwen3_bf16_cce_fwd_bits kernel.
func (t *BF16Trainer) windowBitsMaterialized(posStart int, targets []int32) ([]float64, error) {
	D := t.cfg.Hidden
	V := t.cfg.Vocab
	sc := t.scratch
	eb := t.evalBufs
	wHead16 := t.paramsBF16["lm_head.weight"]
	chunk := min(t.opt.CEChunk, len(targets))

	dLogitsF32, err := cuda.Alloc[float32](t.dev, chunk*V)
	if err != nil {
		return nil, err
	}
	defer dLogitsF32.Close()

	bits := make([]float64, len(targets))
	for i := 0; i < len(targets); i += chunk {
		end := min(i+chunk, len(targets))
		m := end - i
		if err := eb.dTargets.Slice(0, m).CopyFromHost(targets[i:end]); err != nil {
			return nil, err
		}
		hSlice := sc.hFinal.Slice((posStart+i)*D, (posStart+end)*D)
		lgSlice := dLogitsF32.Slice(0, m*V)
		if err := t.gemmNT_BF16_F32(lgSlice.Ptr(), hSlice.Ptr(), wHead16.Ptr(), m, V, D, 1.0, 0.0); err != nil {
			return nil, err
		}
		if err := t.launch1D("qwen3_bf16_row_bits_f32", uint32(m), 256,
			eb.dBits.Ptr(), eb.dBad.Ptr(), lgSlice.Ptr(), eb.dTargets.Ptr(), int32(m), int32(V)); err != nil {
			return nil, err
		}
		if err := t.stream.Synchronize(context.Background()); err != nil {
			return nil, err
		}
		if err := eb.dBits.Slice(0, m).CopyToHost(bits[i:end]); err != nil {
			return nil, err
		}
	}
	return bits, nil
}
