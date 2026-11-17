package mega

import (
	"fmt"
	"strings"
)

const (
	// ClusterSize is the number of CTAs a cluster row kernel splits each row over.
	ClusterSize = 8

	// ClusterMaxRows is the default largest row count for which a launcher
	// chooses a kernel's 8-CTA cluster variant; above it the launcher chooses
	// the single-block wide variant.
	ClusterMaxRows = 64
)

// ClusterPrelude holds the device helpers for 8-CTA cluster and wide row
// kernels: per-CTA shared memory macros, PTX cluster barriers and DSMEM
// rank mapping, write-back 16-byte global stores (st.global.wb.v4.u32), and
// cluster/wide reductions with matching floating-point association order.
const ClusterPrelude = `#ifndef EG_CLUSTER_PRELUDE
#define EG_CLUSTER_PRELUDE

#if defined(EG_HOST_EMU)
#define EG_SHARED(T, name, dims) EG_EMU_SHARED(T, name, dims)
#define EG_REGISTER_CLUSTER(fn) \
    static const bool eg_reg_##fn = (eg_emu_cluster_kernels.insert(reinterpret_cast<const void*>(fn)), true);
#else
#define EG_SHARED(T, name, dims) alignas(16) __shared__ T name dims
#define EG_REGISTER_CLUSTER(fn)
#endif

EG_DEV int eg_cluster_rank() {
#if defined(EG_HOST_EMU)
    return eg_emu_cluster_rank;
#else
    uint32_t r;
    asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return (int)r;
#endif
}

EG_DEV void eg_cluster_sync() {
#if defined(EG_HOST_EMU)
    eg_emu_cluster_sync();
#else
    asm volatile("barrier.cluster.arrive.aligned;\n"
                 "barrier.cluster.wait.aligned;" ::: "memory");
#endif
}

EG_DEV float* eg_map_shared_rank(float* p, int r) {
#if defined(EG_HOST_EMU)
    return eg_emu_map_shared_rank(p, r);
#else
    float* m;
    asm("mapa.u64 %0, %1, %2;" : "=l"(m) : "l"(p), "r"((uint32_t)r));
    return m;
#endif
}

// eg_stwb16 writes 16 bytes with st.global.wb.v4.u32 so nvcc never splits a
// 16-byte store into scalar stores when alignment is not proved statically.
EG_DEV void eg_stwb16(void* p, eg_u32x4 v) {
#if defined(EG_HOST_EMU)
    *reinterpret_cast<eg_u32x4*>(p) = v;
#else
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

template <int V> EG_DEV void eg_store_wb(float* p, const float* v) {
    if constexpr (V % 4 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 4) {
            eg_stwb16(p + i, eg_u32x4{
                __float_as_uint(v[i]), __float_as_uint(v[i + 1]),
                __float_as_uint(v[i + 2]), __float_as_uint(v[i + 3])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint16_t* p, const float* v) {
    if constexpr (V % 8 == 0) {
#pragma unroll
        for (int i = 0; i < V; i += 8) {
            eg_stwb16(p + i, eg_u32x4{
                eg_pack_bf16x2(v[i], v[i + 1]), eg_pack_bf16x2(v[i + 2], v[i + 3]),
                eg_pack_bf16x2(v[i + 4], v[i + 5]), eg_pack_bf16x2(v[i + 6], v[i + 7])});
        }
    } else {
        eg_store<V>(p, v);
    }
}

template <int V> EG_DEV void eg_store_wb(uint8_t* p, const float* v) {
    eg_store<V>(p, v);
}

// eg_cluster_sum sums v over an 8-CTA cluster: warp butterfly, the CTA's
// warps in order, then an xor butterfly (4, 2, 1) across the 8 CTA ranks
// via map_shared_rank. red is [2][32] of EG_SHARED memory; slot alternates
// so back-to-back calls do not race on one buffer.
EG_DEV float eg_cluster_sum(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int j = 0; j < nwarps; ++j) s += red[slot][j];
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : 0.0f;
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_block_sum8 sums v over one wide CTA of 8*chunks threads in the exact
// association order of eg_cluster_sum over 8 CTAs of chunks threads.
EG_DEV float eg_block_sum8(float v, float (*red)[32], int slot) {
    v = eg_warp_sum(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = 0.0f;
    if (lane < 8) {
        for (int j = 0; j < per; ++j) s += red[slot][lane * per + j];
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_cluster_max(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = red[slot][0];
        for (int j = 1; j < nwarps; ++j) s = fmaxf(s, red[slot][j]);
        red[slot][31] = s;
    }
    eg_cluster_sync();
    float s = lane < 8 ? eg_map_shared_rank(&red[slot][31], lane)[0] : -__uint_as_float(0x7f800000u);
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

EG_DEV float eg_block_max8(float v, float (*red)[32], int slot) {
    v = eg_warp_max(v);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, per = blockDim.x >> 8;
    if (lane == 0) red[slot][warp] = v;
    __syncthreads();
    float s = -__uint_as_float(0x7f800000u);
    if (lane < 8) {
        s = red[slot][lane * per];
        for (int j = 1; j < per; ++j) s = fmaxf(s, red[slot][lane * per + j]);
    }
#pragma unroll
    for (int m = 4; m > 0; m >>= 1) s = fmaxf(s, __shfl_xor_sync(0xffffffffu, s, m));
    return __shfl_sync(0xffffffffu, s, 0);
}

// eg_cluster_sum_slots reduces K slot sums at once across an 8-CTA cluster of
// NW warps per CTA, adding the 8 ranks in order 0..7 into tot[k].
template <int K, int NW>
EG_DEV void eg_cluster_sum_slots(const float (&ss)[K], float* red, float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float s = part[0][threadIdx.x];
#pragma unroll
        for (int j = 1; j < NW; ++j) s += part[j][threadIdx.x];
        red[threadIdx.x] = s;
    }
    eg_cluster_sync();
    if ((int)threadIdx.x < K) {
        float s = 0.0f;
        for (int r = 0; r < 8; ++r) s += eg_map_shared_rank(&red[threadIdx.x], r)[0];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

// eg_block_sum8_slots reduces K slot sums over one wide CTA of 8*NW warps in
// the exact association order of eg_cluster_sum_slots.
template <int K, int NW>
EG_DEV void eg_block_sum8_slots(const float (&ss)[K], float (*part)[K], float* tot) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float v = eg_warp_sum(ss[k]);
        if (lane == 0) part[warp][k] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < K) {
        float t = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float s = part[r * NW][threadIdx.x];
#pragma unroll
            for (int j = 1; j < NW; ++j) s += part[r * NW + j][threadIdx.x];
            t += s;
        }
        tot[threadIdx.x] = t;
    }
    __syncthreads();
}

#endif // EG_CLUSTER_PRELUDE
`

// EmitCUDALowerRowSplitHeader emits the wide or cluster kernel signature header.
func EmitCUDALowerRowSplitHeader(name string, paramsList []string, wide bool, ctaThreads, wideThreads int) string {
	var b strings.Builder
	params := "\n    " + strings.Join(paramsList, ",\n    ")
	if wide {
		fmt.Fprintf(&b, "// %s_wide: %s_cluster's %d CTAs as one block, grid (rows), %d threads.\n",
			name, name, ClusterSize, wideThreads)
		fmt.Fprintf(&b, "__global__ void __launch_bounds__(%d) %s_wide(%s) {\n",
			wideThreads, name, params)
	} else {
		fmt.Fprintf(&b, "// %s_cluster: %s split over an %d-CTA cluster, grid (%d, rows), %d threads.\n",
			name, name, ClusterSize, ClusterSize, ctaThreads)
		// Without minBlocksPerMultiprocessor = 1, ptxas caps __cluster_dims__
		// kernels at 80 registers.
		fmt.Fprintf(&b, "__global__ void __cluster_dims__(%d, 1, 1) __launch_bounds__(%d, 1) %s_cluster(%s) {\n",
			ClusterSize, ctaThreads, name, params)
	}
	return b.String()
}
