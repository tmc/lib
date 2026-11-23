// Kernels for the bfloat16 serving step (serve_cuda.go).
//
// The step keeps the residual stream in float32 and stores everything a
// matrix multiply reads (normalized activations, attention output, the
// SwiGLU product, and the KV cache) in bfloat16. Every accumulation is
// float32. cuBLASLt does the projections; these kernels do the rest.
//
// A batch is a list of rows. Row r is token tokens[r] at position pos[r] of
// the sequence in KV slot slots[r]. A row whose slot is negative is padding:
// it is computed by the projections but stores nothing and attends nothing.
//
// The KV cache holds, for each slot and layer, max_seq positions of
// kv_heads*head_dim values: element (slot, layer, p, h, d) is at
// ((slot*layers + layer)*max_seq + p)*kv_dim + h*head_dim + d.
//
// NVRTC compiles this file without an include path, so bfloat16 is handled
// as raw bits, as in forward.cu.

#if !defined(LLAMA_SERVE_IKET) && !defined(CUDAPROFILE_DISABLE)
#define CUDAPROFILE_DISABLE 1
#endif
#if defined(CUDAPROFILE_DISABLE)
#define SERVE_IKET_BEGIN(id)
#define SERVE_IKET_END()
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_IKET_SUB_PAYLOAD(id, val)
#else
typedef unsigned long long iket_u64;
typedef unsigned int       iket_u32;
typedef unsigned short     iket_u16;
typedef unsigned char      iket_u8;

#define IKET_MAGIC            0x54454b49u
#define IKET_VERSION          1u
#define IKET_EVENT_SEAL_MASK  0x4c414500u
#define IKET_EVENT_POP        31u
#define IKET_POS_NONE         0u
#define IKET_POS_START        1u
#define IKET_POS_END          2u
#define IKET_RANGE_INVALID    0u
#define IKET_RANGE_PUSH_POP   2u
#define IKET_PAYLOAD_NONE     0u
#define IKET_PAYLOAD_I32      5u
#define IKET_PAYLOAD_I64      7u
#define IKET_PAYLOAD_CYCLES   8u
#define IKET_PAYLOAD_FP32     13u
#define IKET_FLAG_SUBSTAGES   (1u << 0)
#define IKET_FLAG_RING_WRAP   (1u << 1)

struct iket_buffer_header {
    iket_u32 magic;
    iket_u32 version;
    iket_u32 num_segments;
    iket_u32 max_ts_per_warp;
    iket_u32 grid_x;
    iket_u32 grid_y;
    iket_u32 grid_z;
    iket_u32 warps_per_block;
    iket_u32 filter_enabled;
    iket_u32 target_cluster_x;
    iket_u32 target_cluster_y;
    iket_u32 target_cluster_z;
    iket_u32 cluster_dim_x;
    iket_u32 cluster_dim_y;
    iket_u32 cluster_dim_z;
    iket_u32 flags;
};

struct iket_warp_segment {
    iket_u32 used;
    iket_u32 overflow;
    iket_u32 sm_id;
    iket_u32 tpc_id;
    iket_u32 gpc_id;
    iket_u32 cta_x;
    iket_u32 cta_y;
    iket_u32 cta_z;
    iket_u32 cluster_x;
    iket_u32 cluster_y;
    iket_u32 cluster_z;
    iket_u32 warp_id;
    iket_u64 grid_id;
    iket_u64 warp_start_ts;
    iket_u64 warp_end_ts;
};

struct iket_raw_event {
    iket_u64 ts;
    iket_u16 event_id;
    iket_u8  pos;
    iket_u8  payload_type;
    iket_u32 reserved;
    iket_u64 payload;
};

extern "C" __device__ void* serve_iket_prof = nullptr;

#define SERVE_IKET_EMBED_LOOKUP                 1u
#define SERVE_IKET_RMSNORM                      2u
#define SERVE_IKET_ROPE_KV_STORE                3u
#define SERVE_IKET_DECODE_ATTENTION             4u
#define SERVE_IKET_PREFILL_ATTENTION            5u
#define SERVE_IKET_SWIGLU                       6u
#define SERVE_IKET_ARGMAX_REDUCE                7u
#define SERVE_IKET_DECODE_ATTN_COMBINE          8u
#define SERVE_IKET_QUANT_BF16_TO_FP8            9u
#define SERVE_IKET_SCALE_LOGITS_FP8             10u
#define SERVE_IKET_RMSNORM_LOAD_SUM_SQ          11u
#define SERVE_IKET_RMSNORM_BLOCK_REDUCE         12u
#define SERVE_IKET_RMSNORM_SCALE_PACK_STORE     13u
#define SERVE_IKET_ROPE_QK_ROTATE_STORE         14u
#define SERVE_IKET_ROPE_V_CACHE_STORE           15u
#define SERVE_IKET_DECODE_ATTN_Q_SETUP          16u
#define SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX  17u
#define SERVE_IKET_DECODE_ATTN_MERGE_WRITE      18u
#define SERVE_IKET_PREFILL_ATTN_Q_FRAG_SETUP    19u
#define SERVE_IKET_PREFILL_ATTN_KV_CP_ASYNC_MMA 20u
#define SERVE_IKET_PREFILL_ATTN_EPILOGUE_STORE  21u
#define SERVE_IKET_QUANT_FP8_AMAX_REDUCE        22u
#define SERVE_IKET_QUANT_FP8_PACK_STORE         23u
#define SERVE_IKET_SWIGLU_SILU_COMPUTE          24u
#define SERVE_IKET_SWIGLU_PACK_STORE            25u
#define SERVE_IKET_ARGMAX_VOCAB_SCAN            26u
#define SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE     27u

__device__ __forceinline__ iket_u64 iket_now() {
    iket_u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ iket_u64 iket_clock64() {
    iket_u64 c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c));
    return c;
}

__device__ __forceinline__ iket_u32 iket_smid() {
    iket_u32 s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ iket_u64 iket_gridid() {
    iket_u64 g;
    asm volatile("mov.u64 %0, %%gridid;" : "=l"(g));
    return g;
}

__device__ __forceinline__ iket_u32 iket_ldg_u32(const iket_u32* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void* serve_iket_active_prof() {
    void* p = serve_iket_prof;
    if (p == nullptr) return nullptr;
    const iket_buffer_header* h = (const iket_buffer_header*)p;
    if (iket_ldg_u32(&h->filter_enabled) != 0u) {
        if (blockIdx.x != iket_ldg_u32(&h->target_cluster_x) ||
            blockIdx.y != iket_ldg_u32(&h->target_cluster_y) ||
            blockIdx.z != iket_ldg_u32(&h->target_cluster_z)) {
            return nullptr;
        }
    }
    const iket_u32 gx = iket_ldg_u32(&h->grid_x);
    const iket_u32 gy = iket_ldg_u32(&h->grid_y);
    const iket_u32 gz = iket_ldg_u32(&h->grid_z);
    if ((gx != 0u && blockIdx.x >= gx) ||
        (gy != 0u && blockIdx.y >= gy) ||
        (gz != 0u && blockIdx.z >= gz)) {
        return nullptr;
    }
    return p;
}

__device__ __forceinline__ iket_warp_segment* iket_locate_segment(
    iket_buffer_header* h,
    iket_u32* out_warp_id,
    iket_u32* out_seg_idx
) {
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 warp_id = t >> 5;
    const iket_u32 block_threads = blockDim.x * blockDim.y * blockDim.z;
    const iket_u32 hdr_wpb = iket_ldg_u32(&h->warps_per_block);
    const iket_u32 wpb = hdr_wpb != 0u ? hdr_wpb : ((block_threads + 31u) >> 5);
    if (warp_id >= wpb) return nullptr;
    const iket_u32 hdr_gx = iket_ldg_u32(&h->grid_x);
    const iket_u32 gx = hdr_gx != 0u ? hdr_gx : gridDim.x;
    const iket_u32 hdr_gy = iket_ldg_u32(&h->grid_y);
    const iket_u32 gy = hdr_gy != 0u ? hdr_gy : gridDim.y;
    const iket_u32 block_linear = (blockIdx.z * gy + blockIdx.y) * gx + blockIdx.x;
    const iket_u32 seg_idx = block_linear * wpb + warp_id;
    if (out_warp_id != nullptr) *out_warp_id = warp_id;
    if (out_seg_idx != nullptr) *out_seg_idx = seg_idx;
    if (seg_idx >= iket_ldg_u32(&h->num_segments)) return nullptr;
    iket_warp_segment* segs = (iket_warp_segment*)(h + 1);
    return &segs[seg_idx];
}

__device__ __forceinline__ void iket_init_segment_meta(iket_warp_segment* seg, iket_u32 warp_id) {
    if (seg->sm_id != 0u) return;
    seg->sm_id = iket_smid() + 1u;
    seg->tpc_id = 0u;
    seg->gpc_id = 0u;
    seg->cta_x = blockIdx.x;
    seg->cta_y = blockIdx.y;
    seg->cta_z = blockIdx.z;
    seg->cluster_x = blockIdx.x;
    seg->cluster_y = blockIdx.y;
    seg->cluster_z = blockIdx.z;
    seg->warp_id = warp_id;
    seg->grid_id = iket_gridid();
}

__device__ __forceinline__ void iket_emit_raw(
    void* prof,
    iket_u16 event_id,
    iket_u8 pos,
    iket_u8 range_type,
    iket_u8 payload_type,
    iket_u64 ts,
    iket_u64 payload_bits
) {
    iket_buffer_header* h = (iket_buffer_header*)prof;
    iket_u32 warp_id = 0u, seg_idx = 0u;
    iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
    if (seg == nullptr) return;
    const iket_u32 slot = seg->used;
    seg->used = slot + 1u;
    if (slot == 0u && seg->sm_id == 0u) {
        iket_init_segment_meta(seg, warp_id);
    }
    const iket_u32 max_ts = iket_ldg_u32(&h->max_ts_per_warp);
    if (slot >= max_ts) {
        seg->overflow += 1u;
        return;
    }
    const iket_u32 num_segs = iket_ldg_u32(&h->num_segments);
    iket_warp_segment* segs = (iket_warp_segment*)(h + 1);
    iket_raw_event* events_base = (iket_raw_event*)(segs + num_segs);
    iket_u64 chosen_payload = payload_bits;
    if (pos == IKET_POS_END && range_type == IKET_RANGE_PUSH_POP && payload_type == IKET_PAYLOAD_CYCLES) {
        const iket_u64 end_clk = chosen_payload;
        chosen_payload = 0ull;
        iket_raw_event* warp_evs = events_base + (iket_u64)seg_idx * max_ts;
        iket_u32 depth = 0u;
        for (iket_u32 idx = slot; idx > 0u; --idx) {
            iket_raw_event* prev = &warp_evs[idx - 1u];
            if (prev->pos == IKET_POS_END) {
                depth += 1u;
            } else if (prev->pos == IKET_POS_START) {
                if (depth == 0u) {
                    const iket_u64 start_clk = prev->payload;
                    chosen_payload = end_clk >= start_clk ? (end_clk - start_clk) : 0ull;
                    prev->payload = iket_gridid();
                    break;
                }
                depth -= 1u;
            }
        }
    }
    iket_raw_event* ev = events_base + (iket_u64)seg_idx * max_ts + slot;
    const iket_u32 sealed = IKET_EVENT_SEAL_MASK | (iket_u32)range_type;
    const iket_u32 meta_lo = (iket_u32)event_id | ((iket_u32)pos << 16) | ((iket_u32)payload_type << 24);
    const iket_u64 word1 = (iket_u64)meta_lo | ((iket_u64)sealed << 32);
    ev->ts = ts;
    *((iket_u64*)ev + 1) = word1;
    ev->payload = chosen_payload;
}

__device__ __forceinline__ void serve_iket_begin(iket_u16 id) {
    void* p = serve_iket_active_prof();
    if (p == nullptr) return;
    const iket_u32 mask = __activemask();
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
    const int first_lane = __ffs((int)mask) - 1;
    if (lane == (iket_u32)first_lane) {
        const iket_u64 ts = iket_now();
        const iket_u64 clk = iket_clock64();
        const iket_u64 gid = iket_gridid();
        iket_buffer_header* h = (iket_buffer_header*)p;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            iket_init_segment_meta(seg, warp_id);
            seg->grid_id = gid;
            if (seg->warp_start_ts == 0ull || ts < seg->warp_start_ts) {
                seg->warp_start_ts = ts;
            }
            iket_emit_raw(p, id, IKET_POS_START, IKET_RANGE_PUSH_POP, IKET_PAYLOAD_I64, ts, clk);
        }
    }
}

__device__ __forceinline__ void serve_iket_end() {
    void* p = serve_iket_active_prof();
    if (p == nullptr) return;
    const iket_u32 mask = __activemask();
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
    const int first_lane = __ffs((int)mask) - 1;
    if (lane == (iket_u32)first_lane) {
        const iket_u64 clk = iket_clock64();
        const iket_u64 ts = iket_now();
        iket_emit_raw(p, IKET_EVENT_POP, IKET_POS_END, IKET_RANGE_PUSH_POP, IKET_PAYLOAD_CYCLES, ts, clk);
        iket_buffer_header* h = (iket_buffer_header*)p;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            seg->warp_end_ts = ts;
        }
    }
}

__device__ __forceinline__ void serve_iket_sub_begin(iket_u16 id) {
    void* p = serve_iket_active_prof();
    if (p == nullptr) return;
    const iket_buffer_header* h = (const iket_buffer_header*)p;
    if ((iket_ldg_u32(&h->flags) & IKET_FLAG_SUBSTAGES) == 0u) return;
    serve_iket_begin(id);
}

__device__ __forceinline__ void serve_iket_sub_end() {
    void* p = serve_iket_active_prof();
    if (p == nullptr) return;
    const iket_buffer_header* h = (const iket_buffer_header*)p;
    if ((iket_ldg_u32(&h->flags) & IKET_FLAG_SUBSTAGES) == 0u) return;
    serve_iket_end();
}

// serve_iket_sub_mark records the first active lane's payload as a marker
// on sub-stage id, which must be open on the warp. The marker shares the
// stage's event ID, so it decodes as an event of that stage.
__device__ __forceinline__ void serve_iket_sub_mark(iket_u16 id, iket_u8 type, iket_u64 bits) {
    void* p = serve_iket_active_prof();
    if (p == nullptr) return;
    const iket_buffer_header* h = (const iket_buffer_header*)p;
    if ((iket_ldg_u32(&h->flags) & IKET_FLAG_SUBSTAGES) == 0u) return;
    const iket_u32 mask = __activemask();
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    if ((t & 31u) == (iket_u32)(__ffs((int)mask) - 1)) {
        iket_emit_raw(p, id, IKET_POS_NONE, IKET_RANGE_INVALID, type, iket_now(), bits);
    }
}

// serve_iket_sub_payload records v on sub-stage id. iket.Decode rejects a
// non-finite float payload, so a NaN or infinite v is not recorded.
__device__ __forceinline__ void serve_iket_sub_payload(iket_u16 id, float v) {
    const iket_u32 bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) serve_iket_sub_mark(id, IKET_PAYLOAD_FP32, (iket_u64)bits);
}

__device__ __forceinline__ void serve_iket_sub_payload(iket_u16 id, int v) {
    serve_iket_sub_mark(id, IKET_PAYLOAD_I32, (iket_u64)(iket_u32)v);
}

#define SERVE_IKET_BEGIN(id) serve_iket_begin(id);
#define SERVE_IKET_END() serve_iket_end();
#if defined(SERVE_IKET_NO_SUBSTAGES)
#define SERVE_IKET_SUB_BEGIN(id)
#define SERVE_IKET_SUB_END()
#define SERVE_IKET_SUB_PAYLOAD(id, val)
#else
#define SERVE_IKET_SUB_BEGIN(id) serve_iket_sub_begin(id);
#define SERVE_IKET_SUB_END() serve_iket_sub_end();
// SERVE_IKET_SUB_PAYLOAD records the register value val (float or int) on
// the open sub-stage id as a typed IKET marker payload.
#define SERVE_IKET_SUB_PAYLOAD(id, val) serve_iket_sub_payload(id, val);
#endif
#endif

// Programmatic dependent launch. With SERVE_ENABLE_PDL on sm_90 and later,
// the host may launch a kernel with programmatic stream serialization, and
// the kernel may then start while the kernel before it is still running.
// Such a kernel executes SERVE_PDL_WAIT() on every path, before its first
// global store and before it reads anything an earlier kernel of the step
// writes; before the wait it reads only the step's host-written io metadata
// and prefetches weights with SERVE_PDL_PREFETCH(), so their loads after the
// wait hit L1. Executing the wait on every path, early returns included,
// keeps completion transitive: a kernel that completed has waited for its
// predecessor's completion. SERVE_PDL_LAUNCH_DEPENDENTS() follows a
// block's last global store and lets the next kernel launch early; it
// affects timing only, as the next kernel's wait still waits for this
// kernel to complete. servePDLKernels in serve_pdl.go lists the kernels
// written this way; serve_pdl_test.go checks them.
//
// A kernel that starts early runs while its predecessor still writes the
// buffers it reads, so no such buffer is read-only for the kernel's
// lifetime, which is what const SERVE_RESTRICT pointers and SERVE_LDG
// loads promise the compiler. With that promise the compiler may load
// through the non-coherent path (ld.global.nc), whose loads it does not
// order against the wait's memory clobber. The PDL build drops the promise:
// SERVE_RESTRICT expands to nothing and SERVE_LDG to a plain load.
//
// Without SERVE_ENABLE_PDL the macros expand to nothing, __restrict__ and
// __ldg, leaving the default kernels unchanged.
#if defined(SERVE_ENABLE_PDL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define SERVE_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory");
#define SERVE_PDL_LAUNCH_DEPENDENTS() asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#define SERVE_PDL_PREFETCH(p) asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
#define SERVE_RESTRICT
#define SERVE_LDG(p) (*(p))
#else
#define SERVE_PDL_WAIT()
#define SERVE_PDL_LAUNCH_DEPENDENTS()
#define SERVE_PDL_PREFETCH(p)
#define SERVE_RESTRICT __restrict__
#define SERVE_LDG(p) __ldg(p)
#endif
#line 19
#define WARP 32
#define FULL 0xffffffffu

typedef unsigned short bf16;

__device__ __forceinline__ float bf(bf16 b) { return __uint_as_float(((unsigned)b) << 16); }

// tobf rounds to nearest even, as the hardware conversion does.
__device__ __forceinline__ bf16 tobf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}

// pack_bf2 rounds a and b to bfloat16 and packs them, a in the low half.
__device__ __forceinline__ unsigned pack_bf2(float a, float b) {
    return (unsigned)tobf(a) | (unsigned)tobf(b) << 16;
}

// rope_turns returns pos*inv_freq/2π, the RoPE angle in turns, reduced to
// [-0.5, 0.5]. The products keep their rounding error (1/2π and pos*f as
// hi+lo), so the result is within about 2^-24 turns for pos below 2^24,
// where rounding the angle to float first loses 2^-8 radians at 131072.
// It matches eg_rope_turns in nvidia/x/tcgen05.
__device__ __forceinline__ float rope_turns(float pos, float inv_freq) {
    const float inv_2pi_hi = 0.159154937f;    // float(1/2π)
    const float inv_2pi_lo = 6.42063824e-09f; // 1/2π - inv_2pi_hi
    const float f_hi = __fmul_rn(inv_freq, inv_2pi_hi);
    const float f_lo = fmaf(inv_freq, inv_2pi_lo, fmaf(inv_freq, inv_2pi_hi, -f_hi));
    const float t_hi = __fmul_rn(pos, f_hi);
    const float t_lo = fmaf(pos, f_lo, fmaf(pos, f_hi, -t_hi));
    return __fadd_rn(t_hi - rintf(t_hi), t_lo);
}

// sincos_2pi sets *s and *c to sin and cos of turns*2π, for turns in
// [-1, 1]. CUDA 13.5 issues PTX 9.5 sin/cos.approx.2pi.ftz.f32 (two MUFU
// ops, 2^-20 max error); older toolkits use sincospif.
__device__ __forceinline__ void sincos_2pi(float turns, float* s, float* c) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(*s) : "f"(turns));
    asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(*c) : "f"(turns));
#else
    sincospif(2.0f * turns, s, c);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

// block_sum returns the sum of v over the block to every thread. red must
// hold one float per warp.
__device__ __forceinline__ float block_sum(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.0f;
    return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v, float* red) {
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : -3.402823466e+38f;
    return warp_max(v);
}

// ServeEmbed writes the embedding of tokens[r] to row r of x.
// Grid: rows. Block: any.
extern "C" __global__ void ServeEmbed(const bf16* SERVE_RESTRICT table, const int* SERVE_RESTRICT tokens,
    float* SERVE_RESTRICT x, int hidden) { SERVE_IKET_BEGIN(SERVE_IKET_EMBED_LOOKUP)
    int r = blockIdx.x;
    const bf16* e = table + (long long)tokens[r] * hidden;
    float* out = x + (long long)r * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) out[i] = bf(e[i]); SERVE_IKET_END()
}

// ServeRMSNorm writes rmsnorm(x[i]) * w to out[r] in bfloat16, where i is
// rows[r], or r when rows is null. Each thread holds eight values of the row
// and their weights in registers, all loaded before the reduction so that
// the weights' latency overlaps the row's.
// Grid: output rows. Block: hidden/8, a multiple of 32, at most 1024.
extern "C" __global__ void ServeRMSNorm(const float* SERVE_RESTRICT x, const int* SERVE_RESTRICT rows,
    const bf16* SERVE_RESTRICT w, bf16* SERVE_RESTRICT out, int hidden, float eps) { SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM)
    __shared__ float red[WARP];
    int r = blockIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x + (long long)(rows ? rows[r] : r) * hidden);
    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    uint2* o4 = reinterpret_cast<uint2*>(out + (long long)r * hidden);
    float4 v[2];
    uint2 wv[2];
    float ss = 0.0f; SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_LOAD_SUM_SQ) SERVE_PDL_PREFETCH(w4 + threadIdx.x) SERVE_PDL_PREFETCH(w4 + threadIdx.x + blockDim.x) SERVE_PDL_WAIT()
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int i = threadIdx.x + k * blockDim.x;
        v[k] = x4[i];
        wv[k] = w4[i];
        ss += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
    } SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_BLOCK_REDUCE)
    float scale = rsqrtf(block_sum(ss, red) / hidden + eps); SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        uint2 o;
        o.x = pack_bf2(v[k].x * scale * __uint_as_float(wv[k].x << 16), v[k].y * scale * __uint_as_float(wv[k].x & 0xffff0000u));
        o.y = pack_bf2(v[k].z * scale * __uint_as_float(wv[k].y << 16), v[k].w * scale * __uint_as_float(wv[k].y & 0xffff0000u));
        o4[threadIdx.x + k * blockDim.x] = o;
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// ServeRoPEStore rotates the query and key of every row in place, in the
// half-split (rotate_half) convention, and stores the row's key and value
// into its slot's cache at its position. When q_norm and k_norm are non-null,
// each query head and key head is RMS-normalized by its head_dim weights
// before RoPE rotation. qkv row r holds q_heads query heads then kv_heads key
// heads then kv_heads value heads.
// Grid: rows. Block: a multiple of WARP.
extern "C" __global__ void ServeRoPEStore(float* SERVE_RESTRICT qkv, const float* SERVE_RESTRICT inv_freq,
    const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos,
    const float* SERVE_RESTRICT x_scale, const float* SERVE_RESTRICT w_scale,
    const bf16* SERVE_RESTRICT q_norm, const bf16* SERVE_RESTRICT k_norm, const bf16* SERVE_RESTRICT qkv_bias, float eps,
    bf16* SERVE_RESTRICT k_cache, bf16* SERVE_RESTRICT v_cache,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers) {
    int r = blockIdx.x;
    int slot = slots[r]; SERVE_PDL_WAIT()
    if (slot < 0) return; SERVE_IKET_BEGIN(SERVE_IKET_ROPE_KV_STORE)
    int p = pos[r], half = head_dim / 2, kv_dim = kv_heads * head_dim;
    float* row = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim;
    float sx = x_scale ? x_scale[r] : 1.0f;
    long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
    int pairs = (q_heads + kv_heads) * half; SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_QK_ROTATE_STORE)
    if (q_norm && k_norm) {
        int wid = threadIdx.x / WARP, lane = threadIdx.x % WARP, nw = blockDim.x / WARP;
        for (int h = wid; h < q_heads + kv_heads; h += nw) {
            float* v = row + h * head_dim;
            const bf16* nw_ptr = h < q_heads ? q_norm : k_norm;
            const bf16* hb = qkv_bias ? qkv_bias + h * head_dim : nullptr;
            float ss = 0.0f;
            for (int d = lane; d < head_dim; d += WARP) {
                float x = v[d];
                if (w_scale) x *= sx * w_scale[h * head_dim + d];
                if (hb) x += bf(hb[d]);
                ss += x * x;
            }
            float rms = rsqrtf(warp_sum(ss) / head_dim + eps);
            for (int i = lane; i < half; i += WARP) {
                float s, c;
                sincos_2pi(rope_turns((float)p, inv_freq[i]), &s, &c);
                float a = v[i], b = v[i + half];
                if (w_scale) {
                    a *= sx * w_scale[h * head_dim + i];
                    b *= sx * w_scale[h * head_dim + i + half];
                }
                if (hb) {
                    a += bf(hb[i]);
                    b += bf(hb[i + half]);
                }
                a *= rms * bf(nw_ptr[i]);
                b *= rms * bf(nw_ptr[i + half]);
                float ra = a * c - b * s, rb = b * c + a * s;
                if (h < q_heads) {
                    v[i] = ra;
                    v[i + half] = rb;
                } else {
                    int kh = h - q_heads;
                    k_cache[base + kh * head_dim + i] = tobf(ra);
                    k_cache[base + kh * head_dim + i + half] = tobf(rb);
                }
            }
        }
    } else {
        for (int t = threadIdx.x; t < pairs; t += blockDim.x) {
            int h = t / half, i = t % half;
            float s, c;
            sincos_2pi(rope_turns((float)p, inv_freq[i]), &s, &c);
            float* v = row + h * head_dim;
            float a = v[i], b = v[i + half];
            if (w_scale) {
                a *= sx * w_scale[h * head_dim + i];
                b *= sx * w_scale[h * head_dim + i + half];
            }
            if (qkv_bias) {
                const bf16* hb = qkv_bias + h * head_dim;
                a += bf(hb[i]);
                b += bf(hb[i + half]);
            }
            float ra = a * c - b * s, rb = b * c + a * s;
            if (h < q_heads) {
                v[i] = ra;
                v[i + half] = rb;
            } else {
                int kh = h - q_heads;
                k_cache[base + kh * head_dim + i] = tobf(ra);
                k_cache[base + kh * head_dim + i + half] = tobf(rb);
            }
        }
    } SERVE_IKET_SUB_END()
    const float* vrow = row + (q_heads + kv_heads) * head_dim;
    const float* vw = w_scale ? w_scale + (q_heads + kv_heads) * head_dim : nullptr;
    const bf16* vbias = qkv_bias ? qkv_bias + (q_heads + kv_heads) * head_dim : nullptr; SERVE_IKET_SUB_BEGIN(SERVE_IKET_ROPE_V_CACHE_STORE)
    for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) {
        float vt = vrow[t];
        if (vw) vt *= sx * vw[t];
        if (vbias) vt += bf(vbias[t]);
        v_cache[base + t] = tobf(vt);
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// serve_attention computes causal attention for the rows listed in rows:
// row r's query heads attend positions 0..pos[r] of its slot. One block
// handles one listed row and one key/value head, and the group of query
// heads that share it. A negative entry is padding and attends nothing.
//
// The block's threads form workers of head_dim/8 lanes, each lane holding
// eight dimensions. A worker reads a position's key and value rows whole,
// so each read is one contiguous row, and keeps a running softmax for
// every query head of the group in registers. The block then merges its
// workers' results.
//
// With more than one split, gridDim.z, each block attends one split of the
// positions and writes its unnormalized result to partial for
// ServeAttentionCombine: per listed row, key/value head and split, the group's
// head_dim sums of weighted values, then the group's sums of weights, then
// the shift of the exponentials, one for the group. Narrow steps split so
// that the blocks fill the GPU.
//
// Grid: (kv_heads, entries of rows, splits). Block: serveAttentionThreads (128).
// group is at most G and head_dim at most 128, a power of two of at least 8.
template <int G>
__device__ __forceinline__ void serve_attention(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT rows, const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos, bf16* SERVE_RESTRICT out,
    float* SERVE_RESTRICT partial,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    // A worker is at least one lane, and workers*head_dim is 8*blockDim.x.
    __shared__ float s_m[128][G], s_l[128][G];
    __shared__ float s_acc[G * 8 * 128];
    int kh = blockIdx.x, r = rows[blockIdx.y]; SERVE_PDL_WAIT()
    if (r < 0) return; SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTENTION) SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_Q_SETUP)
    int slot = slots[r];
    int group = q_heads / kv_heads, kv_dim = kv_heads * head_dim;
    int lanes = head_dim / 8, workers = blockDim.x / lanes;
    int sub = threadIdx.x % lanes, w = threadIdx.x / lanes;
    int len = pos[r] + 1, splits = gridDim.z, chunk = (len + splits - 1) / splits;
    int lo = blockIdx.z * chunk, n = max(0, min(len, lo + chunk) - lo);

    const float* q = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim + kh * group * head_dim + sub * 8;
    float qr[G][8], acc[G][8], m[G], l[G];
    #pragma unroll
    for (int g = 0; g < G; g++) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            qr[g][j] = g < group ? q[g * head_dim + j] * scale : 0.0f;
            acc[g][j] = 0.0f;
        }
        m[g] = -3.402823466e+38f;
        l[g] = 0.0f;
    }
    long long base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * head_dim + sub * 8;
    const bf16* kb = k_cache + base + (long long)lo * kv_dim;
    const bf16* vb = v_cache + base + (long long)lo * kv_dim;
    const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
        ? (block_table + (long long)slot * max_blocks)
        : nullptr; SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_Q_SETUP, len) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX)

    // Every lane runs every iteration, so the shuffles see whole workers;
    // a position past n scores -inf and adds nothing.
    for (int p0 = 0; p0 < n; p0 += workers) {
        int p = p0 + w;
        bool ok = p < n;
        uint4 ku = make_uint4(0, 0, 0, 0), vu = ku;
        if (ok) {
            const bf16* kp = kb + (long long)p * kv_dim;
            const bf16* vp = vb + (long long)p * kv_dim;
            if (slot_bt != nullptr) {
                int pos_t = lo + p;
                int pool_blk = slot_bt[pos_t >> 4];
                if (pool_blk >= 0) {
                    long long poff = (((long long)pool_blk * layers + layer) * 16 + (pos_t & 15)) * kv_dim + kh * head_dim + sub * 8;
                    kp = k_pool + poff;
                    vp = v_pool + poff;
                }
            }
            ku = SERVE_LDG(reinterpret_cast<const uint4*>(kp));
            vu = SERVE_LDG(reinterpret_cast<const uint4*>(vp));
        }
        float k[8] = {
            __uint_as_float(ku.x << 16), __uint_as_float(ku.x & 0xffff0000u),
            __uint_as_float(ku.y << 16), __uint_as_float(ku.y & 0xffff0000u),
            __uint_as_float(ku.z << 16), __uint_as_float(ku.z & 0xffff0000u),
            __uint_as_float(ku.w << 16), __uint_as_float(ku.w & 0xffff0000u),
        };
        float v[8] = {
            __uint_as_float(vu.x << 16), __uint_as_float(vu.x & 0xffff0000u),
            __uint_as_float(vu.y << 16), __uint_as_float(vu.y & 0xffff0000u),
            __uint_as_float(vu.z << 16), __uint_as_float(vu.z & 0xffff0000u),
            __uint_as_float(vu.w << 16), __uint_as_float(vu.w & 0xffff0000u),
        };
        #pragma unroll
        for (int g = 0; g < G; g++) {
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) d += qr[g][j] * k[j];
            for (int o = lanes / 2; o > 0; o >>= 1) d += __shfl_xor_sync(FULL, d, o);
            if (ok) {
                float mn = fmaxf(m[g], d);
                float c = __expf(m[g] - mn), e = __expf(d - mn);
                l[g] = l[g] * c + e;
                m[g] = mn;
                #pragma unroll
                for (int j = 0; j < 8; j++) acc[g][j] = acc[g][j] * c + e * v[j];
            }
        }
    } SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_DECODE_ATTN_KV_LOOP_SOFTMAX, m[0]) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_DECODE_ATTN_MERGE_WRITE)

    if (splits == 1) {
        #pragma unroll
        for (int g = 0; g < G; g++) {
            if (sub == 0) {
                s_m[w][g] = m[g];
                s_l[w][g] = l[g];
            }
            #pragma unroll
            for (int j = 0; j < 8; j++) s_acc[(w * G + g) * head_dim + sub * 8 + j] = acc[g][j];
        }
        __syncthreads();
        bf16* o = out + (long long)r * q_heads * head_dim + kh * group * head_dim;
        for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
            int g = t / head_dim, d = t % head_dim;
            float mg = s_m[0][g];
            for (int i = 1; i < workers; i++) mg = fmaxf(mg, s_m[i][g]);
            float a = 0.0f, sum = 0.0f;
            for (int i = 0; i < workers; i++) {
                if (s_l[i][g] > 0.0f) {
                    float c = __expf(s_m[i][g] - mg);
                    a += s_acc[(i * G + g) * head_dim + d] * c;
                    sum += s_l[i][g] * c;
                }
            }
            o[t] = tobf(a / sum);
        } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
        return;
    }

    // Merge the workers under a per-head shift so query heads with large
    // score differences (e.g. Qwen2 QKV biases) cannot underflow one another.
    #pragma unroll
    for (int g = 0; g < G; g++) {
        if (sub == 0) {
            s_m[w][g] = m[g];
            s_l[w][g] = l[g];
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) s_acc[(w * G + g) * head_dim + sub * 8 + j] = acc[g][j];
    }
    __syncthreads();
    float* pp = partial + ((long long)(blockIdx.y * kv_heads + kh) * splits + blockIdx.z) * (group * head_dim + 2 * group);
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
        int g = t / head_dim, d = t % head_dim;
        float mg = s_m[0][g];
        for (int i = 1; i < workers; i++) mg = fmaxf(mg, s_m[i][g]);
        float a = 0.0f, sum = 0.0f;
        for (int i = 0; i < workers; i++) {
            if (s_l[i][g] > 0.0f) {
                float c = __expf(s_m[i][g] - mg);
                a += s_acc[(i * G + g) * head_dim + d] * c;
                sum += s_l[i][g] * c;
            }
        }
        pp[t] = a;
        if (d == 0) {
            pp[group * head_dim + g] = sum;
            pp[group * head_dim + group + g] = mg;
        }
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// ServeAttention4 and ServeAttention8 serve groups of up to 4 and up to 8
// query heads.
extern "C" __global__ void __launch_bounds__(128) ServeAttention4(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT rows, const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos, bf16* SERVE_RESTRICT out,
    float* SERVE_RESTRICT partial,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    serve_attention<4>(qkv, k_cache, v_cache, rows, slots, pos, out, partial, q_heads, kv_heads, head_dim, max_seq, layer, layers, scale, k_pool, v_pool, block_table, max_blocks);
}

extern "C" __global__ void __launch_bounds__(128) ServeAttention8(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT rows, const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos, bf16* SERVE_RESTRICT out,
    float* SERVE_RESTRICT partial,
    int q_heads, int kv_heads, int head_dim, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    serve_attention<8>(qkv, k_cache, v_cache, rows, slots, pos, out, partial, q_heads, kv_heads, head_dim, max_seq, layer, layers, scale, k_pool, v_pool, block_table, max_blocks);
}

// ServeAttentionCombine joins the splits ServeAttention4 or ServeAttention8
// left in partial.
// A split with no positions has a shift of -FLT_MAX and contributes nothing.
//
// Grid: (kv_heads, entries of rows). Block: any.
extern "C" __global__ void ServeAttentionCombine(const float* SERVE_RESTRICT partial,
    const int* SERVE_RESTRICT rows, bf16* SERVE_RESTRICT out,
    int q_heads, int kv_heads, int head_dim, int splits) {
    int kh = blockIdx.x, r = rows[blockIdx.y]; SERVE_PDL_WAIT()
    if (r < 0) return; SERVE_IKET_BEGIN(SERVE_IKET_DECODE_ATTN_COMBINE)
    int group = q_heads / kv_heads, stride = group * head_dim + 2 * group;
    const float* pp = partial + (long long)(blockIdx.y * kv_heads + kh) * splits * stride;
    bf16* o = out + (long long)r * q_heads * head_dim + kh * group * head_dim;
    for (int t = threadIdx.x; t < group * head_dim; t += blockDim.x) {
        int g = t / head_dim;
        float shift = -3.402823466e+38f;
        for (int z = 0; z < splits; z++) shift = fmaxf(shift, pp[z * stride + group * head_dim + group + g]);
        float a = 0.0f, l = 0.0f;
        for (int z = 0; z < splits; z++) {
            const float* p = pp + z * stride;
            float l_z = p[group * head_dim + g];
            if (l_z > 0.0f) {
                float w = __expf(p[group * head_dim + group + g] - shift);
                a += w * p[t];
                l += w * l_z;
            }
        }
        o[t] = tobf(l > 0.0f ? (a / l) : 0.0f);
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_END()
}

// ServeSwiGLU writes silu(gate)*up in bfloat16. gu row r holds the gate
// projection then the up projection, inter values each; inter is a
// multiple of 4.
// Grid: (ceil(inter/4/blockDim), rows). Block: any.
extern "C" __global__ void ServeSwiGLU(const float* SERVE_RESTRICT gu, bf16* SERVE_RESTRICT out, int inter) {
    int r = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x; SERVE_PDL_WAIT()
    if (i >= inter / 4) return; SERVE_IKET_BEGIN(SERVE_IKET_SWIGLU) SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_SILU_COMPUTE)
    const float4* row = reinterpret_cast<const float4*>(gu + (long long)r * 2 * inter);
    float4 g = row[i], u = row[inter / 4 + i];
    uint2 o;
    o.x = pack_bf2(g.x / (1.0f + __expf(-g.x)) * u.x, g.y / (1.0f + __expf(-g.y)) * u.y);
    o.y = pack_bf2(g.z / (1.0f + __expf(-g.z)) * u.z, g.w / (1.0f + __expf(-g.w)) * u.w); SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_PACK_STORE)
    reinterpret_cast<uint2*>(out + (long long)r * inter)[i] = o; SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// ServeArgmax writes the index of the largest logit of each row, the lowest
// index on ties. When w_scale is non-null, column i is scaled by w_scale[i].
// Vector loads require both the logit row and scales to be 16-byte aligned;
// sub-slices such as headScale may require the scalar path. Vocabularies
// not divisible by four always use the scalar path.
// Grid: rows. Block: 1024.
extern "C" __global__ void ServeArgmax(const float* SERVE_RESTRICT logits, const float* SERVE_RESTRICT w_scale, int* SERVE_RESTRICT tokens, int vocab) { SERVE_IKET_BEGIN(SERVE_IKET_ARGMAX_REDUCE)
    __shared__ float vals[WARP];
    __shared__ int idxs[WARP];
    int r = blockIdx.x;
    const float* row = logits + (long long)r * vocab;
    float best = -3.402823466e+38f;
    int index = 0x7fffffff; SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_VOCAB_SCAN) SERVE_PDL_WAIT()
    // Check actual addresses: an aligned allocation may have an unaligned
    // sub-slice, even when vocab is a multiple of four.
    if (vocab % 4 == 0 && ((unsigned long long)row & 15u) == 0 &&
        (!w_scale || ((unsigned long long)w_scale & 15u) == 0)) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const float4* ws4 = reinterpret_cast<const float4*>(w_scale);
        for (int i = threadIdx.x; i < vocab / 4; i += blockDim.x) {
            float4 v = row4[i];
            if (w_scale) {
                float4 w = ws4[i];
                v.x *= w.x; v.y *= w.y; v.z *= w.z; v.w *= w.w;
            }
            float values[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                int c = 4 * i + j;
                if (values[j] > best || (values[j] == best && c < index)) {
                    best = values[j];
                    index = c;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
            float v = row[i];
            if (w_scale) v *= w_scale[i];
            if (v > best || (v == best && i < index)) {
                best = v;
                index = i;
            }
        }
    } SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE)
    #pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(FULL, best, o);
        int oi = __shfl_xor_sync(FULL, index, o);
        if (ov > best || (ov == best && oi < index)) {
            best = ov;
            index = oi;
        }
    }
    int lane = threadIdx.x % WARP, wid = threadIdx.x / WARP, nw = blockDim.x / WARP;
    if (lane == 0) {
        vals[wid] = best;
        idxs[wid] = index;
    }
    __syncthreads();
    if (wid == 0) {
        best = lane < nw ? vals[lane] : -3.402823466e+38f;
        index = lane < nw ? idxs[lane] : 0x7fffffff;
        #pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(FULL, best, o);
            int oi = __shfl_xor_sync(FULL, index, o);
            if (ov > best || (ov == best && oi < index)) {
                best = ov;
                index = oi;
            }
        }
        if (lane == 0) tokens[r] = index == 0x7fffffff ? 0 : index;
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_ARGMAX_WARP_BLOCK_REDUCE, index) SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// smem_addr converts a generic pointer to shared memory to a shared address.
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// cp_async16 copies 16 bytes from global to shared memory asynchronously,
// or zeroes them when !valid.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }

// ldsm4 loads four 8x8 bfloat16 matrices from shared memory as mma
// fragments; lane i gives the address of row i%8 of matrix i/8. ldsm4t
// loads them transposed.
__device__ __forceinline__ void ldsm4(unsigned r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldsm4t(unsigned r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}

// mma16816 accumulates the 16x8 product of a 16x16 and a 16x8 bfloat16
// fragment into c.
__device__ __forceinline__ void mma16816(float c[4], const unsigned a[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// cvt_bf2 rounds a and b to bfloat16 and packs them, a in the low half.
__device__ __forceinline__ unsigned cvt_bf2(float a, float b) {
    unsigned r;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(b), "f"(a));
    return r;
}

// serve_prefill_attention computes causal attention for tiles of rows: tile t
// is rows first..first+len-1 of one slot at consecutive positions, where
// tiles[t] is first | len<<16 and len*group is at most 64. A row attends
// positions 0..pos[r] of its slot: the rows of earlier steps and the
// tile's own. One block handles one tile and one key/value head, so its
// len*group queries share every key and value load.
//
// It is FlashAttention-2 on tensor cores. Query q of the tile is row
// q/group and head q%group; each of the four warps holds 16 queries as
// bfloat16 mma fragments in registers and keeps their online softmax.
// Keys and values stream through shared memory in chunks of PC positions,
// the next chunk loading with cp.async while the warps work on this one.
// A warp skips the chunks past its last query's position and masks only
// the chunks that pass its first.
//
// head_dim is PD, and keys stream PC at a time: ServePrefillAttention is
// PD 64, PC 64, and ServePrefillAttention128 PD 128, PC 32, which keeps
// its two-stage K and V ring within 48 KiB of static shared memory.
// servePrefillTiles in serve_shape.go is the table of them.
//
// Grid: (kv_heads, at least ntiles[0]). Block: 128.
#define NEG_INF __int_as_float(0xff800000)

// prefill_load starts the copy of the keys and values at positions
// c0..c0+PC-1 into ks and vs, zeroing those past last. A row of PD
// values is PD+8 long, so that ldmatrix rows miss each other's banks.
template <int PD, int PC>
__device__ __forceinline__ void prefill_load(bf16 (*ks)[PD + 8], bf16 (*vs)[PD + 8],
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT slot_bt, int layer, int layers, int kh_off,
    long long base, int kv_dim, int c0, int last) {
    for (int i = threadIdx.x; i < PC * PD / 8; i += blockDim.x) {
        int p = i / (PD / 8), d = i % (PD / 8) * 8;
        int pos_t = c0 + p;
        bool ok = pos_t <= last;
        const bf16* kp = k_cache + base + (long long)(ok ? pos_t : 0) * kv_dim + d;
        const bf16* vp = v_cache + base + (long long)(ok ? pos_t : 0) * kv_dim + d;
        if (ok && slot_bt != nullptr) {
            int pool_blk = slot_bt[pos_t >> 4];
            if (pool_blk >= 0) {
                long long poff = (((long long)pool_blk * layers + layer) * 16 + (pos_t & 15)) * kv_dim + kh_off + d;
                kp = k_pool + poff;
                vp = v_pool + poff;
            }
        }
        cp_async16(&ks[p][d], kp, ok);
        cp_async16(&vs[p][d], vp, ok);
    }
    cp_async_commit();
}

template <int PD, int PC>
__device__ __forceinline__ void serve_prefill_attention(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos,
    const int* SERVE_RESTRICT tiles, const int* SERVE_RESTRICT ntiles, bf16* SERVE_RESTRICT out,
    int q_heads, int kv_heads, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    static constexpr int PS = PD + 8; // shared row stride, so that ldmatrix rows miss each other's banks
    __shared__ __align__(16) bf16 ks[2][PC][PS];
    __shared__ __align__(16) bf16 vs[2][PC][PS];
    // Later tiles attend more positions, so they start first.
    int kh = blockIdx.x, t = ntiles[0] - 1 - blockIdx.y; SERVE_PDL_WAIT()
    if (t < 0) return; SERVE_IKET_BEGIN(SERVE_IKET_PREFILL_ATTENTION) SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_Q_FRAG_SETUP)
    int first = tiles[t] & 0xffff, len = tiles[t] >> 16;
    int group = q_heads / kv_heads, kv_dim = kv_heads * PD;
    int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    // A thread holds fragment rows lane/4 and lane/4+8 of its warp's 16
    // queries, and columns 2*(lane%4) and 2*(lane%4)+1 of each 8.
    int fr = lane / 4, fc = lane % 4 * 2;
    int p0 = pos[first], last = p0 + len - 1;
    int slot = slots[first];

    // The thread's two queries, a and b. Queries past the tile's rows
    // repeat its last row and store nothing.
    int qa = warp * 16 + fr, qb = qa + 8;
    int ra = min(qa / group, len - 1), rb = min(qb / group, len - 1);
    int pa = p0 + ra, pb = p0 + rb;
    int lo = p0 + min(warp * 16 / group, len - 1), hi = p0 + min((warp * 16 + 15) / group, len - 1);

    long long stride = (long long)(q_heads + 2 * kv_heads) * PD;
    const float* qpa = qkv + (first + ra) * stride + (kh * group + qa % group) * PD + fc;
    const float* qpb = qkv + (first + rb) * stride + (kh * group + qb % group) * PD + fc;
    unsigned qf[PD / 16][4];
    #pragma unroll
    for (int k = 0; k < PD / 16; k++) {
        float2 x0 = *reinterpret_cast<const float2*>(qpa + k * 16);
        float2 x1 = *reinterpret_cast<const float2*>(qpb + k * 16);
        float2 x2 = *reinterpret_cast<const float2*>(qpa + k * 16 + 8);
        float2 x3 = *reinterpret_cast<const float2*>(qpb + k * 16 + 8);
        qf[k][0] = cvt_bf2(x0.x * scale, x0.y * scale);
        qf[k][1] = cvt_bf2(x1.x * scale, x1.y * scale);
        qf[k][2] = cvt_bf2(x2.x * scale, x2.y * scale);
        qf[k][3] = cvt_bf2(x3.x * scale, x3.y * scale);
    }
    float o[PD / 8][4];
    #pragma unroll
    for (int n = 0; n < PD / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    // Running maxima and this thread's share of the running sums. Chunk 0
    // holds position 0, which every query attends, so the maxima are finite
    // from then on.
    float ma = NEG_INF, mb = NEG_INF, la = 0.0f, lb = 0.0f; SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_KV_CP_ASYNC_MMA)

    long long base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * PD;
    const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
        ? (block_table + (long long)slot * max_blocks)
        : nullptr;
    int kh_off = kh * PD;
    int chunks = last / PC + 1;
    prefill_load<PD, PC>(ks[0], vs[0], k_cache, v_cache, k_pool, v_pool, slot_bt, layer, layers, kh_off, base, kv_dim, 0, last);
    for (int c = 0; c < chunks; c++) {
        int c0 = c * PC, buf = c & 1;
        if (c + 1 < chunks) {
            prefill_load<PD, PC>(ks[buf ^ 1], vs[buf ^ 1], k_cache, v_cache, k_pool, v_pool, slot_bt, layer, layers, kh_off, base, kv_dim, c0 + PC, last);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (c0 <= hi) {
            // Scores: s[j] is positions c0+8j..c0+8j+7.
            float s[PC / 8][4];
            #pragma unroll
            for (int j = 0; j < PC / 8; j++) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
                #pragma unroll
                for (int h = 0; h < PD / 32; h++) {
                    unsigned b[4];
                    ldsm4(b, &ks[buf][8 * j + lane % 8][32 * h + lane / 8 * 8]);
                    mma16816(s[j], qf[2 * h], b[0], b[1]);
                    mma16816(s[j], qf[2 * h + 1], b[2], b[3]);
                }
            }
            if (c0 + PC - 1 > lo) {
                #pragma unroll
                for (int j = 0; j < PC / 8; j++) {
                    int p = c0 + 8 * j + fc;
                    if (p > pa) s[j][0] = NEG_INF;
                    if (p + 1 > pa) s[j][1] = NEG_INF;
                    if (p > pb) s[j][2] = NEG_INF;
                    if (p + 1 > pb) s[j][3] = NEG_INF;
                }
            }
            float xa = ma, xb = mb;
            #pragma unroll
            for (int j = 0; j < PC / 8; j++) {
                xa = fmaxf(xa, fmaxf(s[j][0], s[j][1]));
                xb = fmaxf(xb, fmaxf(s[j][2], s[j][3]));
            }
            xa = fmaxf(xa, __shfl_xor_sync(FULL, xa, 1));
            xa = fmaxf(xa, __shfl_xor_sync(FULL, xa, 2));
            xb = fmaxf(xb, __shfl_xor_sync(FULL, xb, 1));
            xb = fmaxf(xb, __shfl_xor_sync(FULL, xb, 2));
            float ca = __expf(ma - xa), cb = __expf(mb - xb);
            ma = xa;
            mb = xb;
            la *= ca;
            lb *= cb;
            #pragma unroll
            for (int n = 0; n < PD / 8; n++) {
                o[n][0] *= ca;
                o[n][1] *= ca;
                o[n][2] *= cb;
                o[n][3] *= cb;
            }
            // Weights, rounded to bfloat16 as the A fragments of P*V: the
            // C fragments of two adjacent score tiles are one A fragment.
            unsigned pf[PC / 16][4];
            #pragma unroll
            for (int j = 0; j < PC / 8; j++) {
                float e0 = __expf(s[j][0] - ma), e1 = __expf(s[j][1] - ma);
                float e2 = __expf(s[j][2] - mb), e3 = __expf(s[j][3] - mb);
                la += e0 + e1;
                lb += e2 + e3;
                pf[j / 2][j % 2 * 2] = cvt_bf2(e0, e1);
                pf[j / 2][j % 2 * 2 + 1] = cvt_bf2(e2, e3);
            }
            #pragma unroll
            for (int k = 0; k < PC / 32; k++) {
                #pragma unroll
                for (int n = 0; n < PD / 8; n++) {
                    unsigned b[4];
                    ldsm4t(b, &vs[buf][32 * k + lane][8 * n]);
                    mma16816(o[n], pf[2 * k], b[0], b[1]);
                    mma16816(o[n], pf[2 * k + 1], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    } SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_PREFILL_ATTN_EPILOGUE_STORE)
    la += __shfl_xor_sync(FULL, la, 1);
    la += __shfl_xor_sync(FULL, la, 2);
    lb += __shfl_xor_sync(FULL, lb, 1);
    lb += __shfl_xor_sync(FULL, lb, 2);
    float ia = 1.0f / la, ib = 1.0f / lb;
    bf16* oa = out + (long long)(first + ra) * q_heads * PD + (kh * group + qa % group) * PD + fc;
    bf16* ob = out + (long long)(first + rb) * q_heads * PD + (kh * group + qb % group) * PD + fc;
    #pragma unroll
    for (int n = 0; n < PD / 8; n++) {
        if (qa / group < len) *reinterpret_cast<unsigned*>(oa + 8 * n) = cvt_bf2(o[n][0] * ia, o[n][1] * ia);
        if (qb / group < len) *reinterpret_cast<unsigned*>(ob + 8 * n) = cvt_bf2(o[n][2] * ib, o[n][3] * ib);
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

extern "C" __global__ void __launch_bounds__(128) ServePrefillAttention(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos,
    const int* SERVE_RESTRICT tiles, const int* SERVE_RESTRICT ntiles, bf16* SERVE_RESTRICT out,
    int q_heads, int kv_heads, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    serve_prefill_attention<64, 64>(qkv, k_cache, v_cache, slots, pos, tiles, ntiles, out, q_heads, kv_heads, max_seq, layer, layers, scale, k_pool, v_pool, block_table, max_blocks);
}

extern "C" __global__ void __launch_bounds__(128, 1) ServePrefillAttention128(const float* SERVE_RESTRICT qkv,
    const bf16* SERVE_RESTRICT k_cache, const bf16* SERVE_RESTRICT v_cache,
    const int* SERVE_RESTRICT slots, const int* SERVE_RESTRICT pos,
    const int* SERVE_RESTRICT tiles, const int* SERVE_RESTRICT ntiles, bf16* SERVE_RESTRICT out,
    int q_heads, int kv_heads, int max_seq, int layer, int layers, float scale,
    const bf16* SERVE_RESTRICT k_pool, const bf16* SERVE_RESTRICT v_pool,
    const int* SERVE_RESTRICT block_table, int max_blocks) {
    serve_prefill_attention<128, 32>(qkv, k_cache, v_cache, slots, pos, tiles, ntiles, out, q_heads, kv_heads, max_seq, layer, layers, scale, k_pool, v_pool, block_table, max_blocks);
}

typedef unsigned char fp8;

// tofp8 rounds f to float8_e4m3fn, nearest even, saturating finite overflow to ±448.
__device__ __forceinline__ fp8 tofp8(float f) {
    unsigned int b = __float_as_uint(f);
    fp8 sign = (fp8)((b >> 24) & 0x80u);
    b &= 0x7fffffffu;
    if (b > 0x7f800000u) return sign | 0x7fu;
    if (b >= 0x43e00000u) return sign | 0x7eu;
    unsigned int exp = b >> 23, mant = b & 0x7fffffu;
    if (exp >= 121u) {
        unsigned int code = ((exp - 120u) << 3) | (mant >> 20);
        unsigned int rem = mant & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
        return sign | (fp8)code;
    }
    unsigned int shift = 141u - exp;
    if (shift >= 25u) return sign;
    unsigned int full = mant | 0x800000u;
    unsigned int m = full >> shift;
    unsigned int rem = full & ((1u << shift) - 1u);
    unsigned int half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m & 1u))) m++;
    return sign | (fp8)m;
}

// pack_fp8x2 rounds a and b to float8_e4m3fn and packs them, a in the low byte.
__device__ __forceinline__ unsigned short pack_fp8x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a));
    return r;
#else
    return (unsigned short)tofp8(a) | ((unsigned short)tofp8(b) << 8);
#endif
}

__device__ __forceinline__ unsigned pack_fp8x4(float a, float b, float c, float d) {
    return (unsigned)pack_fp8x2(a, b) | ((unsigned)pack_fp8x2(c, d) << 16);
}

// smooth_w and smooth_x migrate RMSNorm channel gains above 0.25 into the
// following projection's columns so per-channel weight scales absorb them,
// while preserving small (< 0.25) gains in RMSNorm so residual-stream outlier
// channels remain suppressed before per-row activation quantization.
__device__ __forceinline__ float smooth_w(bf16 b, float min_w) {
    return min_w > 0.0f ? fmaxf(fabsf(bf(b)), min_w) : 1.0f;
}

__device__ __forceinline__ float smooth_x(bf16 b, float min_w) {
    float w = bf(b);
    return min_w > 0.0f ? w / fmaxf(fabsf(w), min_w) : w;
}

// ServeQuantRowsBF16ToFP8 quantizes each row of in[rows, cols] to float8_e4m3fn
// and writes the row's dequantization scale (multiplied by scale_mult) to
// scale_out[r]. When col_norm is non-null, column c is scaled by
// smooth_w(col_norm[c], min_w). cols is a multiple of 4.
// Grid: rows. Block: a multiple of 32, at most 1024.
extern "C" __global__ void ServeQuantRowsBF16ToFP8(const bf16* SERVE_RESTRICT in,
    const int* SERVE_RESTRICT slots, const bf16* SERVE_RESTRICT col_norm, float min_w,
    fp8* SERVE_RESTRICT out, float* SERVE_RESTRICT scale_out, int cols, float scale_mult) {
    __shared__ float red[WARP];
    int r = blockIdx.x, n4 = cols / 4;
    unsigned* out4 = reinterpret_cast<unsigned*>(out + (long long)r * cols); SERVE_PDL_WAIT()
    if (slots && slots[r] < 0) {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) out4[i] = 0u;
        if (threadIdx.x == 0) scale_out[r] = 0.0f;
        return;
    } SERVE_IKET_BEGIN(SERVE_IKET_QUANT_BF16_TO_FP8) SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_AMAX_REDUCE)
    const uint2* in4 = reinterpret_cast<const uint2*>(in + (long long)r * cols);
    const uint2* cn4 = reinterpret_cast<const uint2*>(col_norm);
    float amax = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint2 u = in4[i];
        float a = __uint_as_float(u.x << 16);
        float b = __uint_as_float(u.x & 0xffff0000u);
        float c = __uint_as_float(u.y << 16);
        float d = __uint_as_float(u.y & 0xffff0000u);
        if (cn4) {
            uint2 cn = cn4[i];
            a *= smooth_w((bf16)cn.x, min_w);
            b *= smooth_w((bf16)(cn.x >> 16), min_w);
            c *= smooth_w((bf16)cn.y, min_w);
            d *= smooth_w((bf16)(cn.y >> 16), min_w);
        }
        amax = fmaxf(amax, fabsf(a));
        amax = fmaxf(amax, fabsf(b));
        amax = fmaxf(amax, fabsf(c));
        amax = fmaxf(amax, fabsf(d));
    }
    float max_v = fmaxf(block_max(amax, red), 1e-12f);
    if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 448.0f) * scale_mult;
    float inv = 448.0f / max_v; SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_QUANT_FP8_AMAX_REDUCE, max_v) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_QUANT_FP8_PACK_STORE)
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint2 u = in4[i];
        float a = __uint_as_float(u.x << 16);
        float b = __uint_as_float(u.x & 0xffff0000u);
        float c = __uint_as_float(u.y << 16);
        float d = __uint_as_float(u.y & 0xffff0000u);
        if (cn4) {
            uint2 cn = cn4[i];
            a *= smooth_w((bf16)cn.x, min_w);
            b *= smooth_w((bf16)(cn.x >> 16), min_w);
            c *= smooth_w((bf16)cn.y, min_w);
            d *= smooth_w((bf16)(cn.y >> 16), min_w);
        }
        out4[i] = pack_fp8x4(a * inv, b * inv, c * inv, d * inv);
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// ServeRMSNormFP8 optionally adds res[src]*res_x_scale[src]*res_w_scale to
// x[src] (storing the updated residual back to x[src] when rows is null),
// then quantizes rmsnorm(x[src])*w to out_fp8[r] and writes the row's
// dequantization scale to scale_out[r], where src is rows[r] or r.
// Grid: output rows. Block: hidden/8, a multiple of 32, at most 1024.
extern "C" __global__ void ServeRMSNormFP8(float* SERVE_RESTRICT x, const int* SERVE_RESTRICT rows,
    const int* SERVE_RESTRICT slots, const float* SERVE_RESTRICT res,
    const float* SERVE_RESTRICT res_x_scale, const float* SERVE_RESTRICT res_w_scale,
    const bf16* SERVE_RESTRICT w, float min_w,
    fp8* SERVE_RESTRICT out_fp8, float* SERVE_RESTRICT scale_out, int hidden, float eps) {
    __shared__ float red[WARP];
    int r = blockIdx.x, src = rows ? rows[r] : r, n4 = hidden / 4;
    unsigned* o4 = reinterpret_cast<unsigned*>(out_fp8 + (long long)r * hidden); SERVE_PDL_PREFETCH(reinterpret_cast<const uint2*>(w) + threadIdx.x) SERVE_PDL_PREFETCH(reinterpret_cast<const uint2*>(w) + threadIdx.x + blockDim.x) SERVE_PDL_WAIT()
    if (!rows && slots && slots[r] < 0) {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) o4[i] = 0u;
        if (threadIdx.x == 0) scale_out[r] = 0.0f;
        return;
    } SERVE_IKET_BEGIN(SERVE_IKET_RMSNORM) SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_LOAD_SUM_SQ)
    float4* x4 = reinterpret_cast<float4*>(x + (long long)src * hidden);
    const float4* r4 = res ? reinterpret_cast<const float4*>(res + (long long)src * hidden) : nullptr;
    const float4* rw4 = res ? reinterpret_cast<const float4*>(res_w_scale) : nullptr;
    float rx = res ? res_x_scale[src] : 0.0f;
    const uint2* w4 = reinterpret_cast<const uint2*>(w);
    float4 v[2];
    uint2 wv[2];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        int i = threadIdx.x + k * blockDim.x;
        float4 xv = x4[i];
        wv[k] = w4[i];
        if (r4) {
            float4 rv = r4[i], rw = rw4[i];
            xv.x += rv.x * rx * rw.x;
            xv.y += rv.y * rx * rw.y;
            xv.z += rv.z * rx * rw.z;
            xv.w += rv.w * rx * rw.w;
            if (!rows) x4[i] = xv;
        }
        v[k] = xv;
        ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    } SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_BLOCK_REDUCE)
    float scale = rsqrtf(block_sum(ss, red) / hidden + eps);
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        v[k].x *= scale * smooth_x((bf16)wv[k].x, min_w);
        v[k].y *= scale * smooth_x((bf16)(wv[k].x >> 16), min_w);
        v[k].z *= scale * smooth_x((bf16)wv[k].y, min_w);
        v[k].w *= scale * smooth_x((bf16)(wv[k].y >> 16), min_w);
        amax = fmaxf(amax, fabsf(v[k].x));
        amax = fmaxf(amax, fabsf(v[k].y));
        amax = fmaxf(amax, fabsf(v[k].z));
        amax = fmaxf(amax, fabsf(v[k].w));
    }
    float max_v = fmaxf(block_max(amax, red), 1e-12f);
    if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 448.0f);
    float inv = 448.0f / max_v; SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_BLOCK_REDUCE, scale) SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_RMSNORM_SCALE_PACK_STORE)
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        o4[threadIdx.x + k * blockDim.x] = pack_fp8x4(v[k].x * inv, v[k].y * inv, v[k].z * inv, v[k].w * inv);
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_RMSNORM_SCALE_PACK_STORE, inv) SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// swiglu_fp8_4 returns silu(g)*u for four gate and up values after scaling
// each by the row's activation scale sx and its column's weight scale.
__device__ __forceinline__ float4 swiglu_fp8_4(float4 g, float4 u, float sx, float4 gw, float4 uw) {
    g.x *= sx * gw.x; g.y *= sx * gw.y; g.z *= sx * gw.z; g.w *= sx * gw.w;
    u.x *= sx * uw.x; u.y *= sx * uw.y; u.z *= sx * uw.z; u.w *= sx * uw.w;
    float4 v;
    v.x = (g.x / (1.0f + expf(-g.x))) * u.x;
    v.y = (g.y / (1.0f + expf(-g.y))) * u.y;
    v.z = (g.z / (1.0f + expf(-g.z))) * u.z;
    v.w = (g.w / (1.0f + expf(-g.w))) * u.w;
    return v;
}

// swiglu_fp8_wide is ServeSwiGLUFP8 for a row wider than the 16 values per
// thread it holds in registers. It computes the row twice, once for its
// largest magnitude and once to store it, rather than holding it, so any
// width fits. The two passes compute each value by the same expression as
// the register path, so the stored bytes are the same.
__device__ __forceinline__ void swiglu_fp8_wide(const float4* SERVE_RESTRICT row,
    const float4* SERVE_RESTRICT gw4, float sx, unsigned* SERVE_RESTRICT o4,
    float* SERVE_RESTRICT scale_out, int r, int n4, float* red) {
    const float4* uw4 = gw4 + n4;
    float amax = 0.0f;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = swiglu_fp8_4(row[i], row[n4 + i], sx, gw4[i], uw4[i]);
        amax = fmaxf(amax, fabsf(v.x));
        amax = fmaxf(amax, fabsf(v.y));
        amax = fmaxf(amax, fabsf(v.z));
        amax = fmaxf(amax, fabsf(v.w));
    }
    float max_v = fmaxf(block_max(amax, red), 1e-12f);
    if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 448.0f);
    float inv = 448.0f / max_v;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 v = swiglu_fp8_4(row[i], row[n4 + i], sx, gw4[i], uw4[i]);
        o4[i] = pack_fp8x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
}

// ServeSwiGLUFP8 writes silu(gate)*up for each row in float8_e4m3fn and
// writes the row's dequantization scale to scale_out[r]. inter is a multiple
// of 4. A row of at most 16*blockDim values is held in registers; a wider
// one, such as the 28672 of a 70B model, is computed twice instead.
// Grid: rows. Block: a multiple of 32, at most 1024.
extern "C" __global__ void ServeSwiGLUFP8(const float* SERVE_RESTRICT gu,
    const int* SERVE_RESTRICT slots, const float* SERVE_RESTRICT x_scale,
    const float* SERVE_RESTRICT w_scale, fp8* SERVE_RESTRICT out_fp8,
    float* SERVE_RESTRICT scale_out, int inter) {
    __shared__ float red[WARP];
    int r = blockIdx.x, n4 = inter / 4;
    unsigned* o4 = reinterpret_cast<unsigned*>(out_fp8 + (long long)r * inter); SERVE_PDL_PREFETCH(reinterpret_cast<const float4*>(w_scale) + min((int)threadIdx.x, n4 - 1)) SERVE_PDL_PREFETCH(reinterpret_cast<const float4*>(w_scale) + n4 + min((int)threadIdx.x, n4 - 1)) SERVE_PDL_WAIT()
    if (slots && slots[r] < 0) {
        for (int i = threadIdx.x; i < n4; i += blockDim.x) o4[i] = 0u;
        if (threadIdx.x == 0) scale_out[r] = 0.0f;
        return;
    } SERVE_IKET_BEGIN(SERVE_IKET_SWIGLU) SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_SILU_COMPUTE)
    if (n4 > 4 * (int)blockDim.x) {
        swiglu_fp8_wide(reinterpret_cast<const float4*>(gu + (long long)r * 2 * inter),
            reinterpret_cast<const float4*>(w_scale), x_scale[r], o4, scale_out, r, n4, red);
        SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_END() SERVE_IKET_END()
        return;
    }
    const float4* row = reinterpret_cast<const float4*>(gu + (long long)r * 2 * inter);
    const float4* gw4 = reinterpret_cast<const float4*>(w_scale);
    const float4* uw4 = gw4 + n4;
    float sx = x_scale[r];
    float4 v[4];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n4) {
            float4 g = row[i], u = row[n4 + i];
            float4 gw = gw4[i], uw = uw4[i];
            g.x *= sx * gw.x; g.y *= sx * gw.y; g.z *= sx * gw.z; g.w *= sx * gw.w;
            u.x *= sx * uw.x; u.y *= sx * uw.y; u.z *= sx * uw.z; u.w *= sx * uw.w;
            v[k].x = (g.x / (1.0f + expf(-g.x))) * u.x;
            v[k].y = (g.y / (1.0f + expf(-g.y))) * u.y;
            v[k].z = (g.z / (1.0f + expf(-g.z))) * u.z;
            v[k].w = (g.w / (1.0f + expf(-g.w))) * u.w;
            amax = fmaxf(amax, fabsf(v[k].x));
            amax = fmaxf(amax, fabsf(v[k].y));
            amax = fmaxf(amax, fabsf(v[k].z));
            amax = fmaxf(amax, fabsf(v[k].w));
        }
    }
    float max_v = fmaxf(block_max(amax, red), 1e-12f);
    if (threadIdx.x == 0) scale_out[r] = max_v * (1.0f / 448.0f);
    float inv = 448.0f / max_v; SERVE_IKET_SUB_END() SERVE_IKET_SUB_BEGIN(SERVE_IKET_SWIGLU_PACK_STORE)
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int i = threadIdx.x + k * blockDim.x;
        if (i < n4) {
            o4[i] = pack_fp8x4(v[k].x * inv, v[k].y * inv, v[k].z * inv, v[k].w * inv);
        }
    } SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_SUB_PAYLOAD(SERVE_IKET_SWIGLU_PACK_STORE, inv) SERVE_IKET_SUB_END() SERVE_IKET_END()
}

// ServeScaleLogitsFP8 scales each element logits[r, c] by x_scale[r]*w_scale[c].
// vocab is a multiple of 4.
// Grid: (ceil(vocab/4/blockDim), rows). Block: any.
extern "C" __global__ void ServeScaleLogitsFP8(float* SERVE_RESTRICT logits,
    const float* SERVE_RESTRICT x_scale, const float* SERVE_RESTRICT w_scale, int vocab) {
    int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, n4 = vocab / 4; SERVE_PDL_PREFETCH(reinterpret_cast<const float4*>(w_scale) + min(i, n4 - 1)) SERVE_PDL_WAIT()
    if (i >= n4) return; SERVE_IKET_BEGIN(SERVE_IKET_SCALE_LOGITS_FP8)
    float sx = x_scale[r];
    float4* row = reinterpret_cast<float4*>(logits + (long long)r * vocab);
    const float4* w4 = reinterpret_cast<const float4*>(w_scale);
    float4 v = row[i], w = w4[i];
    v.x *= sx * w.x;
    v.y *= sx * w.y;
    v.z *= sx * w.z;
    v.w *= sx * w.w;
    row[i] = v; SERVE_PDL_LAUNCH_DEPENDENTS() SERVE_IKET_END()
}
