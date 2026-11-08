// Device-initiated NVLink P2P & NVLS Fabric Multicast (multimem.*) EP=4
// token dispatch, on-the-fly OCP MXFP8 link-compressed dispatch, weighted
// expert combine, and NVLS multimem all-reduce kernels for AFMoE.
//
// All kernels are zero-host-wait and CUDA-graph-capturable: routing decisions,
// peer buffer slot allocation, activation transfer, and expert combine happen
// entirely on device via NVLink P2P / NVLS mapped symmetric arenas. Every
// kernel honors fail-stop semantics on *d_fault != 0.

#include <cuda_bf16.h>
#include <stdint.h>

#ifndef AFMOE_EP4_RANKS
#define AFMOE_EP4_RANKS 4
#endif

#ifndef AFMOE_EP4_EXPERTS_PER_RANK
#define AFMOE_EP4_EXPERTS_PER_RANK 32
#endif

#ifndef AFMOE_MXFP8_BLOCK_SIZE
#define AFMOE_MXFP8_BLOCK_SIZE 32
#endif

// AfmoeEP4DispatchMeta is the 16-byte (int4-aligned) metadata packet written
// alongside each dispatched token activation into the destination peer's
// receive metadata ring.
struct __align__(16) AfmoeEP4DispatchMeta {
    int src_token;     // (src_rank << 24) | token_idx_on_src_rank
    int slot;          // top-k slot index in [0, top_k)
    int local_expert;  // destination rank local expert index in [0, 32)
    float weight;      // post-routing expert weight
};

__device__ __forceinline__ float afmoe_nvlink_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short afmoe_nvlink_f32_to_bf16_bits(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) {
            u |= 0x00400000u;
        }
        return (unsigned short)(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float afmoe_nvlink_round_bf16(float x) {
    return afmoe_nvlink_bf16_to_f32(afmoe_nvlink_f32_to_bf16_bits(x));
}

// Encode a float32 value into OCP FP8 E4M3 (bias 7, max finite 448.0, no inf).
__device__ __forceinline__ unsigned char afmoe_nvlink_encode_e4m3(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    unsigned int abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u) {
        return 0x7fu; // NaN
    }
    float ax = __uint_as_float(abs_bits);
    if (ax <= 0.0f) {
        return sign;
    }
    if (ax >= 448.0f) {
        return sign | 0x7eu;
    }
    // Subnormal range: ax < 2^-6 = 0.015625f, step = 2^-9 = 1/512.
    if (ax < 0.015625f) {
        float scaled = ax * 512.0f;
        int m = __float2int_rn(scaled);
        if (m <= 0) return sign;
        if (m >= 8) return sign | (1u << 3);
        return sign | (unsigned char)m;
    }
    int exp_unbiased = ((int)(abs_bits >> 23) & 0xff) - 127;
    float mant = __uint_as_float((abs_bits & 0x007fffffu) | 0x3f800000u) - 1.0f;
    int e = exp_unbiased + 7;
    int m = __float2int_rn(mant * 8.0f);
    if (m >= 8) {
        m = 0;
        e++;
    }
    if (e <= 0) {
        return sign;
    }
    if (e > 15 || (e == 15 && m >= 7)) {
        return sign | 0x7eu;
    }
    return sign | (unsigned char)(e << 3) | (unsigned char)m;
}

// Compute OCP E8M0 shared exponent byte and inverse scale from a 32-element amax.
__device__ __forceinline__ unsigned char afmoe_nvlink_encode_e8m0(float amax, float* out_inv_scale) {
    if (!isfinite(amax)) {
        *out_inv_scale = 0.0f;
        return 0xffu;
    }
    if (amax <= 0.0f) {
        *out_inv_scale = 1.0f;
        return 127u;
    }
    float ratio = amax * (1.0f / 448.0f);
    int k = (int)ceilf(log2f(ratio));
    if (k < -127) k = -127;
    if (k > 127) k = 127;
    float scale = ldexpf(1.0f, k);
    if (amax / scale > 448.0f && k < 127) {
        k++;
        scale = ldexpf(1.0f, k);
    }
    *out_inv_scale = 1.0f / scale;
    return (unsigned char)(k + 127);
}

// -----------------------------------------------------------------------------
// 1. afmoe_ep4_nvlink_dispatch_bf16
// -----------------------------------------------------------------------------
// Grid: (M, top_k, 1), Block: (256, 1, 1)
// Routes each (token m, slot s) on src_rank to dst_rank = expert_id / 32
// (local_expert = expert_id % 32), atomically claims a slot in
// peer_recv_counts[dst_rank], writes the 16B metadata entry into
// peer_recv_meta[dst_rank], records the assigned peer slot into
// dispatch_dst_slots[m * top_k + s], and streams the H BF16 elements into
// peer_recv_tokens[dst_rank] using 128-bit uint4 vector loads and stores.
extern "C" __global__ void afmoe_ep4_nvlink_dispatch_bf16(
    const unsigned short* __restrict__ tokens_bf16,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weight,
    unsigned long long* __restrict__ peer_recv_tokens,
    unsigned long long* __restrict__ peer_recv_meta,
    unsigned long long* __restrict__ peer_recv_counts,
    int* __restrict__ dispatch_dst_slots,
    int M,
    int H,
    int top_k,
    int src_rank,
    int max_recv_tokens,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int m = (int)blockIdx.x;
    int s = (int)blockIdx.y;
    if (m >= M || s >= top_k) {
        return;
    }

    int route_idx = m * top_k + s;
    int expert_id = top_idx[route_idx];
    float weight = top_weight[route_idx];

    __shared__ int s_dst_rank;
    __shared__ int s_local_expert;
    __shared__ int s_recv_slot;
    __shared__ int s_abort;

    if (threadIdx.x == 0) {
        s_abort = 0;
        int total_experts = AFMOE_EP4_RANKS * AFMOE_EP4_EXPERTS_PER_RANK;
        if (expert_id < 0 || expert_id >= total_experts || !isfinite(weight) || H <= 0 || (H & 7) != 0) {
            if (d_fault != nullptr) {
                atomicOr(d_fault, 1);
            }
            s_abort = 1;
        } else {
            int dst_rank = expert_id / AFMOE_EP4_EXPERTS_PER_RANK;
            int local_expert = expert_id % AFMOE_EP4_EXPERTS_PER_RANK;
            int* peer_count_ptr = reinterpret_cast<int*>(peer_recv_counts[dst_rank]);
            int recv_slot = atomicAdd(peer_count_ptr, 1);
            if (max_recv_tokens > 0 && recv_slot >= max_recv_tokens) {
                if (d_fault != nullptr) {
                    atomicOr(d_fault, 2);
                }
                s_abort = 1;
            } else {
                s_dst_rank = dst_rank;
                s_local_expert = local_expert;
                s_recv_slot = recv_slot;
                if (dispatch_dst_slots != nullptr) {
                    dispatch_dst_slots[route_idx] = recv_slot;
                }
                AfmoeEP4DispatchMeta* meta_ring =
                    reinterpret_cast<AfmoeEP4DispatchMeta*>(peer_recv_meta[dst_rank]);
                AfmoeEP4DispatchMeta meta;
                meta.src_token = ((src_rank & 0xff) << 24) | (m & 0x00ffffff);
                meta.slot = s;
                meta.local_expert = local_expert;
                meta.weight = weight;
                meta_ring[recv_slot] = meta;
            }
        }
    }
    __syncthreads();
    if (s_abort != 0) {
        return;
    }

    const unsigned short* src_row = tokens_bf16 + (unsigned long long)m * H;
    unsigned short* dst_row =
        reinterpret_cast<unsigned short*>(peer_recv_tokens[s_dst_rank]) +
        (unsigned long long)s_recv_slot * H;

    // Vectorized uint4 (8x BF16 = 16B) P2P NVLink stores.
    int num_vec8 = H >> 3;
    const uint4* src_vec = reinterpret_cast<const uint4*>(src_row);
    uint4* dst_vec = reinterpret_cast<uint4*>(dst_row);
    for (int v = (int)threadIdx.x; v < num_vec8; v += (int)blockDim.x) {
        dst_vec[v] = src_vec[v];
    }
}

// -----------------------------------------------------------------------------
// 2. afmoe_ep4_nvlink_dispatch_mxfp8
// -----------------------------------------------------------------------------
// Grid: (M, top_k, 1), Block: (256, 1, 1)
// Quantizes each H-element BF16 token row on the fly into block-32 OCP MXFP8
// (H E4M3 data bytes + H/32 E8M0 scale bytes) and writes the compressed payload
// directly to the peer GPU's NVLink receive arena.
extern "C" __global__ void afmoe_ep4_nvlink_dispatch_mxfp8(
    const unsigned short* __restrict__ tokens_bf16,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weight,
    unsigned long long* __restrict__ peer_recv_tokens_e4m3,
    unsigned long long* __restrict__ peer_recv_scales_e8m0,
    unsigned long long* __restrict__ peer_recv_meta,
    unsigned long long* __restrict__ peer_recv_counts,
    int* __restrict__ dispatch_dst_slots,
    int M,
    int H,
    int top_k,
    int src_rank,
    int max_recv_tokens,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int m = (int)blockIdx.x;
    int s = (int)blockIdx.y;
    if (m >= M || s >= top_k) {
        return;
    }

    int route_idx = m * top_k + s;
    int expert_id = top_idx[route_idx];
    float weight = top_weight[route_idx];

    __shared__ int s_dst_rank;
    __shared__ int s_recv_slot;
    __shared__ int s_abort;

    if (threadIdx.x == 0) {
        s_abort = 0;
        int total_experts = AFMOE_EP4_RANKS * AFMOE_EP4_EXPERTS_PER_RANK;
        if (expert_id < 0 || expert_id >= total_experts || !isfinite(weight) ||
            H <= 0 || (H & (AFMOE_MXFP8_BLOCK_SIZE - 1)) != 0) {
            if (d_fault != nullptr) {
                atomicOr(d_fault, 1);
            }
            s_abort = 1;
        } else {
            int dst_rank = expert_id / AFMOE_EP4_EXPERTS_PER_RANK;
            int local_expert = expert_id % AFMOE_EP4_EXPERTS_PER_RANK;
            int* peer_count_ptr = reinterpret_cast<int*>(peer_recv_counts[dst_rank]);
            int recv_slot = atomicAdd(peer_count_ptr, 1);
            if (max_recv_tokens > 0 && recv_slot >= max_recv_tokens) {
                if (d_fault != nullptr) {
                    atomicOr(d_fault, 2);
                }
                s_abort = 1;
            } else {
                s_dst_rank = dst_rank;
                s_recv_slot = recv_slot;
                if (dispatch_dst_slots != nullptr) {
                    dispatch_dst_slots[route_idx] = recv_slot;
                }
                AfmoeEP4DispatchMeta* meta_ring =
                    reinterpret_cast<AfmoeEP4DispatchMeta*>(peer_recv_meta[dst_rank]);
                AfmoeEP4DispatchMeta meta;
                meta.src_token = ((src_rank & 0xff) << 24) | (m & 0x00ffffff);
                meta.slot = s;
                meta.local_expert = local_expert;
                meta.weight = weight;
                meta_ring[recv_slot] = meta;
            }
        }
    }
    __syncthreads();
    if (s_abort != 0) {
        return;
    }

    int num_blocks = H / AFMOE_MXFP8_BLOCK_SIZE;
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int num_warps = (int)blockDim.x >> 5;

    const unsigned short* src_row = tokens_bf16 + (unsigned long long)m * H;
    unsigned char* dst_e4m3 =
        reinterpret_cast<unsigned char*>(peer_recv_tokens_e4m3[s_dst_rank]) +
        (unsigned long long)s_recv_slot * H;
    unsigned char* dst_e8m0 =
        reinterpret_cast<unsigned char*>(peer_recv_scales_e8m0[s_dst_rank]) +
        (unsigned long long)s_recv_slot * num_blocks;

    // Each warp processes one 32-element MXFP8 block per step.
    for (int blk = warp_id; blk < num_blocks; blk += num_warps) {
        int col = blk * AFMOE_MXFP8_BLOCK_SIZE + lane;
        float val = afmoe_nvlink_bf16_to_f32(src_row[col]);
        float abs_val = fabsf(val);

        float amax = abs_val;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, amax, offset);
            amax = fmaxf(amax, other);
        }

        float inv_scale = 1.0f;
        unsigned char e8m0 = afmoe_nvlink_encode_e8m0(amax, &inv_scale);
        if (lane == 0) {
            dst_e8m0[blk] = e8m0;
        }
        unsigned char q = afmoe_nvlink_encode_e4m3(val * inv_scale);
        dst_e4m3[col] = q;
    }
}

// -----------------------------------------------------------------------------
// 3. afmoe_ep4_nvlink_combine_bf16
// -----------------------------------------------------------------------------
// Grid: (M, (H + 255) / 256, 1), Block: (256, 1, 1)
// Reads the completed expert outputs from the 4 peer buffers peer_expert_out[4],
// accumulates the weighted sum \sum_{s=0}^{top_k-1} w_{m,s} * y_{m,s} in FP32,
// adds route_scale * shared_out + residual, and writes the final BF16 hidden state.
extern "C" __global__ void afmoe_ep4_nvlink_combine_bf16(
    unsigned long long* __restrict__ peer_expert_out,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weight,
    const int* __restrict__ dispatch_dst_slots,
    const unsigned short* __restrict__ shared_out_bf16,
    const unsigned short* __restrict__ residual_bf16,
    unsigned short* __restrict__ combined_out_bf16,
    float route_scale,
    int M,
    int H,
    int top_k,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int m = (int)blockIdx.x;
    int col = (int)(blockIdx.y * blockDim.x + threadIdx.x);
    if (m >= M || col >= H) {
        return;
    }
    if (top_k < 1 || top_k > AFMOE_EP4_RANKS * AFMOE_EP4_EXPERTS_PER_RANK) {
        if (threadIdx.x == 0 && d_fault != nullptr) {
            atomicOr(d_fault, 1);
        }
        return;
    }

    int route_base = m * top_k;
    int total_experts = AFMOE_EP4_RANKS * AFMOE_EP4_EXPERTS_PER_RANK;
    float acc = 0.0f;

    for (int s = 0; s < top_k; s++) {
        int expert_id = top_idx[route_base + s];
        float w = top_weight[route_base + s];
        if (expert_id < 0 || expert_id >= total_experts || !isfinite(w)) {
            if (d_fault != nullptr) {
                atomicOr(d_fault, 2);
            }
            return;
        }
        int dst_rank = expert_id / AFMOE_EP4_EXPERTS_PER_RANK;
        int peer_slot = (dispatch_dst_slots != nullptr) ? dispatch_dst_slots[route_base + s] : (route_base + s);
        const unsigned short* peer_buf =
            reinterpret_cast<const unsigned short*>(peer_expert_out[dst_rank]);
        float y = afmoe_nvlink_bf16_to_f32(peer_buf[(unsigned long long)peer_slot * H + col]);
        float weighted = afmoe_nvlink_round_bf16(__fmul_rn(y, w));
        acc = __fadd_rn(acc, weighted);
    }

    unsigned long long elem_idx = (unsigned long long)m * H + col;
    if (shared_out_bf16 != nullptr) {
        float shared_val = afmoe_nvlink_bf16_to_f32(shared_out_bf16[elem_idx]);
        acc = __fadd_rn(acc, __fmul_rn(route_scale, shared_val));
    }
    if (residual_bf16 != nullptr) {
        float res_val = afmoe_nvlink_bf16_to_f32(residual_bf16[elem_idx]);
        acc = __fadd_rn(acc, res_val);
    }
    if (!isfinite(acc)) {
        if (d_fault != nullptr) {
            atomicOr(d_fault, 4);
        }
        return;
    }
    combined_out_bf16[elem_idx] = afmoe_nvlink_f32_to_bf16_bits(acc);
}

// -----------------------------------------------------------------------------
// 4. afmoe_nvls_multimem_allreduce_bf16
// -----------------------------------------------------------------------------
// NVLink SHARP (NVLS) fabric multicast all-reduce over 8x BF16 (128-bit) vectors.
// On Hopper/Blackwell (__CUDA_ARCH__ >= 900) when AFMOE_ENABLE_MULTIMEM_PTX is
// enabled and multimem_mc_ptr != 0, executes in-switch hardware reduction via
// multimem.ld_reduce.global.add.v4.bf16x2 and broadcasts the reduced vector to
// all 4 peers via multimem.st.global.v4.bf16x2. Includes a 4-peer P2P vector
// reduction fallback so the kernel compiles and runs on any SM architecture.
extern "C" __global__ void afmoe_nvls_multimem_allreduce_bf16(
    unsigned long long multimem_mc_ptr,
    unsigned long long* __restrict__ peer_ptrs,
    unsigned short* __restrict__ local_out_bf16,
    int num_elements,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (num_elements <= 0 || (num_elements & 7) != 0) {
        if (threadIdx.x == 0 && blockIdx.x == 0 && d_fault != nullptr) {
            atomicOr(d_fault, 1);
        }
        return;
    }

    int num_vec8 = num_elements >> 3;
    int tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int stride = (int)(gridDim.x * blockDim.x);

    for (int v = tid; v < num_vec8; v += stride) {
        unsigned long long byte_offset = (unsigned long long)v * 16ull;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(AFMOE_ENABLE_MULTIMEM_PTX)
        if (multimem_mc_ptr != 0ull) {
            unsigned int r0, r1, r2, r3;
            unsigned long long mc_addr = multimem_mc_ptr + byte_offset;
            asm volatile(
                "multimem.ld_reduce.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];\n"
                "multimem.st.global.v4.bf16x2 [%4], {%0, %1, %2, %3};\n"
                : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                : "l"(mc_addr)
                : "memory"
            );
            continue;
        }
#endif
        // 4-peer P2P vector reduction fallback (works on all SM architectures).
        float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int r = 0; r < AFMOE_EP4_RANKS; r++) {
            const uint4* peer_vec = reinterpret_cast<const uint4*>(peer_ptrs[r] + byte_offset);
            uint4 packed = *peer_vec;
            const unsigned short* halfs = reinterpret_cast<const unsigned short*>(&packed);
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                sum[j] = __fadd_rn(sum[j], afmoe_nvlink_bf16_to_f32(halfs[j]));
            }
        }
        uint4 out_packed;
        unsigned short* out_halfs = reinterpret_cast<unsigned short*>(&out_packed);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (!isfinite(sum[j])) {
                if (d_fault != nullptr) {
                    atomicOr(d_fault, 4);
                }
                return;
            }
            out_halfs[j] = afmoe_nvlink_f32_to_bf16_bits(sum[j]);
        }
        if (local_out_bf16 != nullptr) {
            reinterpret_cast<uint4*>(reinterpret_cast<char*>(local_out_bf16) + byte_offset)[0] = out_packed;
        } else {
            #pragma unroll
            for (int r = 0; r < AFMOE_EP4_RANKS; r++) {
                reinterpret_cast<uint4*>(peer_ptrs[r] + byte_offset)[0] = out_packed;
            }
        }
    }
}
