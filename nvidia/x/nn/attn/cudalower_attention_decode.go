package attn

import (
	"fmt"
	"strings"
)

// CUDALowerDecodeAttnOpts configures [CUDALowerDecodeAttnOpts.CUDA].
type CUDALowerDecodeAttnOpts struct {
	Name                                 string
	NumHeads, KVHeads, HeadDim, PageSize int
	Scale                                float32
	Variants                             AttentionFeatures
}

func (a CUDALowerDecodeAttnOpts) stepKeys() int { return 4096 / a.HeadDim }
func (a CUDALowerDecodeAttnOpts) keyLanes() int { return 128 / (a.HeadDim / 8) }
func (a CUDALowerDecodeAttnOpts) ringBytes() int {
	ring := 2 * 2 * a.stepKeys() * a.HeadDim * 2
	red := a.keyLanes() * a.NumHeads / a.KVHeads * (a.HeadDim + 2) * 4
	return max(ring, red)
}

// CUDA returns the kernel source, which needs [Prelude].
func (a CUDALowerDecodeAttnOpts) CUDA() (string, error) {
	g := a.NumHeads / a.KVHeads
	param, lo, logit := "", "0", "acc"
	sink := func(indent, scale string) string { return "" }
	// Left to choose, ptxas gives a block of 128 threads up to 255
	// registers. From a group of 8 it takes 252 to 254 on sm_90a, though
	// the kernel fits in 200 without spilling (and spills at 168); cap it
	// at decodeAttnMaxRegs so the census sees how close it is to spilling.
	bounds := "__launch_bounds__(128)"
	if g >= 8 {
		bounds = fmt.Sprintf("__maxnreg__(%d)", decodeAttnMaxRegs)
	}
	var b strings.Builder
	if a.Variants != 0 {
		b.WriteString(AttentionVariantCDecl)
		param = "    const eg_attn_variant av,\n"
	}
	if a.Variants&AttnWindow != 0 {
		lo = "av.window > 0 ? max(0, len - av.window) : 0"
	}
	if a.Variants&AttnSoftcap != 0 {
		// Logits are in log2 units; so is the cap.
		logit = "av.softcap > 0 ? av.softcap * 1.4426950408889634f * tanhf(acc / (av.softcap * 1.4426950408889634f)) : acc"
	}
	if a.Variants&AttnSinks != 0 {
		// The head's sink logit joins the denominator.
		sink = func(indent, scale string) string {
			return indent + "if (av.sinks) {\n" +
				indent + "    const float sl = av.sinks[kvh * G + h] * 1.4426950408889634f, nm = fmaxf(mx, sl), cr = exp2f(mx - nm);\n" +
				indent + "    sum = sum * cr + exp2f(sl - nm);\n" +
				indent + "    " + scale + "\n" +
				indent + "}\n"
		}
	}
	fmt.Fprintf(&b, `// %[1]s: paged BF16 decode attention, %[2]d query heads over %[3]d KV heads of %[4]d, split-KV.
__global__ void %[15]s %[1]s(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    int max_pages,
    const int32_t* __restrict__ seqlens,
    int chunk,
%[10]s    uint16_t* __restrict__ out,
    unsigned char* __restrict__ ws) {
    constexpr int HQ = %[2]d, HKV = %[3]d, G = %[5]d, D = %[4]d, PAGE = %[6]d;
    constexpr int DC = D / 8, KL = 128 / DC, BK = %[7]d;
    constexpr float SCALE_LOG2 = %[8]v * 1.4426950408889634f;
    const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, c = tid %% DC, kl = tid / DC;
    // Keys lo .. len-1, chunk per split.
    const int len = seqlens[b], lo = %[11]s, nsplit = (len - lo + chunk - 1) / chunk;
    if (split >= nsplit) return;
    const int k0 = lo + split * chunk, k1 = min(len, k0 + chunk), nsteps = (k1 - k0 + BK - 1) / BK;
    alignas(16) __shared__ unsigned char smem[%[9]d];
    __shared__ int last;
    uint16_t* const sk = reinterpret_cast<uint16_t*>(smem);
    uint16_t* const sv = sk + 2 * BK * D;
    const int32_t* const table = block_table + (size_t)b * max_pages;

    // Query heads kvh·G .. kvh·G+G-1, this thread's 8 dimensions, in log2 units.
    float qf[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const eg_u32x4 w = eg_ldg16(q + ((size_t)b * HQ + kvh * G + h) * D + c * 8);
        const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            qf[h][2 * e] = eg_bf16_to_f32(u[e]) * SCALE_LOG2;
            qf[h][2 * e + 1] = eg_bf16_hi_to_f32(u[e]) * SCALE_LOG2;
        }
    }

    auto issue = [&](int stage, int step) {
        for (int i = tid; i < BK * DC; i += 128) {
            const int r = i / DC, cc = i %% DC, key = k0 + step * BK + r;
            if (key >= k1) continue;
            const size_t off = ((size_t)(table[key / PAGE] * PAGE + key %% PAGE) * HKV + kvh) * D + cc * 8;
            eg_cp_async16(&sk[(stage * BK + r) * D + cc * 8], k_cache + off);
            eg_cp_async16(&sv[(stage * BK + r) * D + cc * 8], v_cache + off);
        }
        eg_cp_async_commit();
    };

    const float NEG_INF = -__uint_as_float(0x7f800000u);
    float m[G], l[G], o[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        m[h] = NEG_INF, l[h] = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[h][e] = 0.0f;
    }
    issue(0, 0);
    for (int it = 0; it < nsteps; ++it) {
        const int stage = it & 1;
        if (it + 1 < nsteps) issue(stage ^ 1, it + 1);
        else eg_cp_async_commit();
        eg_cp_async_wait<1>();
        __syncthreads();
#pragma unroll 1
        for (int r = kl; r < BK; r += KL) {
            const int key = k0 + it * BK + r;
            // Every thread shuffles; rows past k1 hold stale bytes, unused.
            const eg_u32x4 kw = *reinterpret_cast<const eg_u32x4*>(&sk[(stage * BK + r) * D + c * 8]);
            const uint32_t ku[4] = {kw.x, kw.y, kw.z, kw.w};
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) kf[2 * e] = eg_bf16_to_f32(ku[e]), kf[2 * e + 1] = eg_bf16_hi_to_f32(ku[e]);
            float s[G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) acc += qf[h][e] * kf[e];
#pragma unroll
                for (int x = 1; x < DC; x <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, x);
                s[h] = %[12]s;
            }
            if (key >= k1) continue;
            const eg_u32x4 vw = *reinterpret_cast<const eg_u32x4*>(&sv[(stage * BK + r) * D + c * 8]);
            const uint32_t vu[4] = {vw.x, vw.y, vw.z, vw.w};
            float vf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) vf[2 * e] = eg_bf16_to_f32(vu[e]), vf[2 * e + 1] = eg_bf16_hi_to_f32(vu[e]);
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float mn = fmaxf(m[h], s[h]), cr = exp2f(m[h] - mn), p = exp2f(s[h] - mn);
                m[h] = mn;
                l[h] = l[h] * cr + p;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[h][e] = o[h][e] * cr + p * vf[e];
            }
        }
        __syncthreads();
    }
    eg_cp_async_wait<0>();

    // Merge the KL key lanes: red_o [KL][G][D], red_ml [KL][G][2].
    float* const red_o = reinterpret_cast<float*>(smem);
    float* const red_ml = red_o + KL * G * D;
#pragma unroll
    for (int h = 0; h < G; ++h) {
#pragma unroll
        for (int e = 0; e < 8; ++e) red_o[(kl * G + h) * D + c * 8 + e] = o[h][e];
        if (c == 0) red_ml[(kl * G + h) * 2] = m[h], red_ml[(kl * G + h) * 2 + 1] = l[h];
    }
    __syncthreads();
    float* const all = reinterpret_cast<float*>(ws + (4 * (size_t)gridDim.z * HKV + 15) / 16 * 16) + ((size_t)b * HKV + kvh) * gridDim.x * G * (2 + D);
    for (int i = tid; i < G * D; i += 128) {
        const int h = i / D, d = i %% D;
        float mx = NEG_INF;
        for (int k = 0; k < KL; ++k) mx = fmaxf(mx, red_ml[(k * G + h) * 2]);
        const float base = mx == NEG_INF ? 0.0f : mx;
        float sum = 0.0f, acc = 0.0f;
        for (int k = 0; k < KL; ++k) {
            const float w = exp2f(red_ml[(k * G + h) * 2] - base);
            sum += w * red_ml[(k * G + h) * 2 + 1];
            acc += w * red_o[(k * G + h) * D + d];
        }
        if (nsplit == 1) {
%[13]s            out[((size_t)b * HQ + kvh * G + h) * D + d] = eg_pack_bf16x2(acc / sum, 0.0f) & 0xffffu;
        } else {
            float* const p = all + ((size_t)split * G + h) * (2 + D);
            p[2 + d] = acc;
            if (d == 0) p[0] = mx, p[1] = sum;
        }
    }
    if (nsplit == 1) return;

    // The last split of the request to finish merges the partials.
    int* const cnt = reinterpret_cast<int*>(ws) + (size_t)b * HKV + kvh;
    __threadfence();
    __syncthreads();
    if (tid == 0) last = atomicAdd(cnt, 1) == nsplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (tid == 0) *cnt = 0;
    for (int i = tid; i < G * D / 2; i += 128) {
        const int h = i / (D / 2), d = 2 * (i %% (D / 2));
        float mx = NEG_INF;
        for (int s = 0; s < nsplit; ++s) mx = fmaxf(mx, eg_ld_cg2(all + ((size_t)s * G + h) * (2 + D)).x);
        const float base = mx == NEG_INF ? 0.0f : mx;
        float sum = 0.0f;
        float2 acc = {0.0f, 0.0f};
        for (int s = 0; s < nsplit; ++s) {
            const float* const p = all + ((size_t)s * G + h) * (2 + D);
            const float2 ml = eg_ld_cg2(p), v = eg_ld_cg2(p + 2 + d);
            const float w = exp2f(ml.x - base);
            sum += w * ml.y;
            acc.x += w * v.x;
            acc.y += w * v.y;
        }
%[14]s        *reinterpret_cast<uint32_t*>(out + ((size_t)b * HQ + kvh * G + h) * D + d) = eg_pack_bf16x2(acc.x / sum, acc.y / sum);
    }
}
`, a.Name, a.NumHeads, a.KVHeads, a.HeadDim, g, a.PageSize, a.stepKeys(), a.Scale, a.ringBytes(),
		param, lo, logit, sink("            ", "acc *= cr;"), sink("        ", "acc.x *= cr, acc.y *= cr;"), bounds)
	return b.String(), nil
}

// decodeAttnMaxRegs is the register cap of the decode attention kernel
// for groups of 8 or more query heads per KV head.
const decodeAttnMaxRegs = 224
