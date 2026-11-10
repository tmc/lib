// iket.cuh: CUTLASS-compatible In-Kernel Event Tracing (IKET) device primitives.
//
// Each warp writes raw 24-byte events (timestamp, event_id, pos, payload_type,
// payload) into its own per-warp segment laid out by iket.NewBuffer,
// with pairing and validation performed on the host by iket.Decode.
//
// Device API:
//   - iket_warp_begin(prof) / iket_warp_end(prof)
//   - iket_mark(prof, id[, payload])
//   - iket_range_push(prof, id[, payload]) / iket_range_pop(prof)
//   - iket_range_start(prof, id[, payload]) -> iket_range_token
//   - iket_range_end(prof, tok[, payload])
//   - iket_sentinel_token(id) -> iket_range_token
//   - iket_internal_event(prof, id)
//   - iket_cluster_filter(prof[, cx, cy, cz])
//   - iket_hw_trace_mark_b32/_b64(prof, id, payload, label) macros: PTX 9.5
//     trace.mark on sm_107f, iket_mark fallback elsewhere
//   - IKET_EMIT_PTX95_METADATA_SECTION("...") at file scope
//
// Payloads are extracted from the first active lane of the warp via
// __shfl_sync(__activemask(), val, __ffs(__activemask()) - 1).
//
// This header includes no external headers so NVRTC compiles it standalone;
// under cudahostemu (CUDAHOSTEMU), host clock and active-mask hooks are
// provided for deterministic unit tests.
#pragma once
// The guard also covers sources that paste this header in more than once,
// where #pragma once has no file to key on.
#ifndef IKET_CUH
#define IKET_CUH

typedef unsigned long long iket_u64;
typedef long long          iket_i64;
typedef unsigned int       iket_u32;
typedef int                iket_i32;
typedef unsigned short     iket_u16;
typedef short              iket_i16;
typedef unsigned char      iket_u8;
typedef signed char        iket_i8;

#define IKET_MAGIC             0x54454b49u // "IKET"
#define IKET_VERSION           1u
#define IKET_SEGMENT_HDR_SIZE  72u
#define IKET_RAW_EVENT_SIZE    24u
#define IKET_EVENT_SEAL_MASK   0x4c414500u // " EAL" in upper 24 bits; low 8 bits hold range_type
#define IKET_EVENT_POP         31u         // reserved event id for range_pop

// EventPos values matching CUTLASS iket EventPos enum.
#define IKET_POS_NONE          0u
#define IKET_POS_START         1u
#define IKET_POS_END           2u
#define IKET_POS_START_END     4u
#define IKET_POS_INTERNAL      8u

// RangeType values matching CUTLASS iket RangeType enum.
#define IKET_RANGE_INVALID     0u
#define IKET_RANGE_START_END   1u
#define IKET_RANGE_PUSH_POP    2u
#define IKET_RANGE_MULTI_EVENT 3u

// PayloadType values matching CUTLASS iket PayloadType enum.
#define IKET_PAYLOAD_NONE      0u
#define IKET_PAYLOAD_I8        1u
#define IKET_PAYLOAD_UI8       2u
#define IKET_PAYLOAD_I16       3u
#define IKET_PAYLOAD_UI16      4u
#define IKET_PAYLOAD_I32       5u
#define IKET_PAYLOAD_UI32      6u
#define IKET_PAYLOAD_I64       7u
#define IKET_PAYLOAD_CYCLES    8u
#define IKET_PAYLOAD_FP4       9u
#define IKET_PAYLOAD_FP8       10u
#define IKET_PAYLOAD_FP16      11u
#define IKET_PAYLOAD_BF16      12u
#define IKET_PAYLOAD_FP32      13u
#define IKET_PAYLOAD_FP64      14u
#define IKET_PAYLOAD_POINTER   15u

// iket_buffer_header.flags bitmask values.
#define IKET_FLAG_SUBSTAGES    (1u << 0)
#define IKET_FLAG_RING_WRAP    (1u << 1)
#define IKET_VALID_FLAGS_MASK  (IKET_FLAG_SUBSTAGES | IKET_FLAG_RING_WRAP)

// iket_buffer_header (64 bytes, 8-byte aligned) sits at offset 0 of the buffer.
struct iket_buffer_header {
    iket_u32 magic;            // 0: IKET_MAGIC
    iket_u32 version;          // 4: IKET_VERSION
    iket_u32 num_segments;     // 8: total warp segments allocated
    iket_u32 max_ts_per_warp;  // 12: event capacity per warp segment
    iket_u32 grid_x;           // 16: configured gridDim.x (0 = use runtime gridDim)
    iket_u32 grid_y;           // 20: configured gridDim.y
    iket_u32 grid_z;           // 24: configured gridDim.z
    iket_u32 warps_per_block;  // 28: configured warps per CTA (0 = derive from blockDim)
    iket_u32 filter_enabled;   // 32: non-zero when cluster/CTA filtering is active
    iket_u32 target_cluster_x; // 36: target cluster X coordinate
    iket_u32 target_cluster_y; // 40: target cluster Y coordinate
    iket_u32 target_cluster_z; // 44: target cluster Z coordinate
    iket_u32 cluster_dim_x;    // 48: CTAs per cluster along X (default 1)
    iket_u32 cluster_dim_y;    // 52: CTAs per cluster along Y (default 1)
    iket_u32 cluster_dim_z;    // 56: CTAs per cluster along Z (default 1)
    union {
        iket_u32 flags;        // 60: IKET_FLAG_* bitmask (subset of IKET_VALID_FLAGS_MASK)
        iket_u32 reserved;     // 60: legacy alias for flags
    };
};

// iket_warp_segment (72 bytes, 8-byte aligned) describes one warp's event log.
struct iket_warp_segment {
    iket_u32 used;          // 0: total events attempted on this warp
    iket_u32 overflow;      // 4: events dropped because slot >= max_ts_per_warp
    iket_u32 sm_id;         // 8: %smid + 1 (0 = unwritten, stored as smid + 1 to distinguish SM 0)
    iket_u32 tpc_id;        // 12: TPC id (0 when unavailable in PTX)
    iket_u32 gpc_id;        // 16: GPC id (0 when unavailable in PTX)
    iket_u32 cta_x;         // 20: blockIdx.x
    iket_u32 cta_y;         // 24: blockIdx.y
    iket_u32 cta_z;         // 28: blockIdx.z
    iket_u32 cluster_x;     // 32: cluster coordinate X
    iket_u32 cluster_y;     // 36: cluster coordinate Y
    iket_u32 cluster_z;     // 40: cluster coordinate Z
    iket_u32 warp_id;       // 44: logical warp index (tid / 32)
    iket_u64 grid_id;       // 48: %gridid
    iket_u64 warp_start_ts; // 56: timestamp from iket_warp_begin
    iket_u64 warp_end_ts;   // 64: timestamp from iket_warp_end
};

// iket_raw_event (24 bytes, 8-byte aligned) is one raw device event record.
struct iket_raw_event {
    iket_u64 ts;           // 0: %globaltimer timestamp (ns)
    iket_u16 event_id;     // 8: region/marker id (31 = IKET_EVENT_POP)
    iket_u8  pos;          // 10: IKETEventPos
    iket_u8  payload_type; // 11: IKETPayloadType
    iket_u32 reserved;     // 12: IKET_EVENT_SEAL_MASK | range_type
    iket_u64 payload;      // 16: 64-bit payload bits from first active lane
};

// iket_range_token represents an open start/end range or an inactive sentinel.
struct iket_range_token {
    iket_u16 id;
    iket_u8  active;
    iket_u8  payload_type;
    iket_u64 start_clock;
};

struct iket_encoded_payload {
    iket_u8  type;
    iket_u64 bits;
};

#if defined(CUDAHOSTEMU)
inline std::atomic<iket_u64> iket_emu_fixed_clock{0};
inline iket_u64 (*iket_emu_clock_fn)() = nullptr;
inline std::atomic<iket_u64> iket_emu_fixed_cycles{0};
inline iket_u64 (*iket_emu_cycles_fn)() = nullptr;
inline thread_local iket_u32 iket_emu_active_mask = 0;

inline void iket_hostemu_set_clock(iket_u64 ts) {
    iket_emu_fixed_clock.store(ts, std::memory_order_relaxed);
}
inline void iket_hostemu_set_clock_fn(iket_u64 (*fn)()) {
    iket_emu_clock_fn = fn;
}
inline void iket_hostemu_set_cycles(iket_u64 cycles) {
    iket_emu_fixed_cycles.store(cycles, std::memory_order_relaxed);
}
inline void iket_hostemu_set_cycles_fn(iket_u64 (*fn)()) {
    iket_emu_cycles_fn = fn;
}
inline void iket_hostemu_set_activemask(iket_u32 mask) {
    iket_emu_active_mask = mask;
}
inline iket_u64 iket_now() {
    if (iket_emu_clock_fn != nullptr) {
        return iket_emu_clock_fn();
    }
    iket_u64 fixed = iket_emu_fixed_clock.load(std::memory_order_relaxed);
    if (fixed != 0) {
        return fixed;
    }
    return (iket_u64)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline iket_u64 iket_clock64() {
    if (iket_emu_cycles_fn != nullptr) {
        return iket_emu_cycles_fn();
    }
    iket_u64 fixed = iket_emu_fixed_cycles.load(std::memory_order_relaxed);
    if (fixed != 0) {
        return fixed;
    }
    return iket_now() * 2ull;
}
inline iket_u32 iket_smid() { return 0u; }
inline iket_u64 iket_gridid() { return 1ull; }
#define IKET_DEV inline
#else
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
#define IKET_DEV __device__ __forceinline__
#endif

IKET_DEV iket_u32 iket_ldg_u32(const iket_u32* p) {
#if defined(__CUDA_ARCH__)
    return __ldg(p);
#else
    return *p;
#endif
}

IKET_DEV iket_encoded_payload iket_encode_payload(iket_i8 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_I8, (iket_u64)(iket_i64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_u8 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_UI8, (iket_u64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_i16 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_I16, (iket_u64)(iket_i64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_u16 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_UI16, (iket_u64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_i32 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_I32, (iket_u64)(iket_i64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_u32 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_UI32, (iket_u64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(long v) {
    iket_encoded_payload p = {
        (iket_u8)(sizeof(long) == 4 ? IKET_PAYLOAD_I32 : IKET_PAYLOAD_I64),
        (iket_u64)(iket_i64)v
    };
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(unsigned long v) {
    iket_encoded_payload p = {
        (iket_u8)((sizeof(unsigned long) == 4 || (iket_u64)v <= 0xffffffffull) ? IKET_PAYLOAD_UI32 : IKET_PAYLOAD_I64),
        (iket_u64)v
    };
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_i64 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_I64, (iket_u64)v};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(iket_u64 v) {
    iket_encoded_payload p = {
        (iket_u8)(v <= 0xffffffffull ? IKET_PAYLOAD_UI32 : IKET_PAYLOAD_I64),
        v
    };
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(float v) {
    union { float f; iket_u32 u; } u;
    u.f = v;
    iket_encoded_payload p = {IKET_PAYLOAD_FP32, (iket_u64)u.u};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(double v) {
    union { double d; iket_u64 u; } u;
    u.d = v;
    iket_encoded_payload p = {IKET_PAYLOAD_FP64, u.u};
    return p;
}
IKET_DEV iket_encoded_payload iket_encode_payload(const void* v) {
    iket_encoded_payload p = {IKET_PAYLOAD_POINTER, (iket_u64)(unsigned long long)v};
    return p;
}
#if defined(CUDAHOSTEMU)
IKET_DEV iket_encoded_payload iket_encode_payload(__nv_bfloat16 v) {
    iket_encoded_payload p = {IKET_PAYLOAD_BF16, (iket_u64)v.b};
    return p;
}
#endif

IKET_DEV void iket_query_cluster_coords(
    const iket_buffer_header* h,
    iket_u32* cur_cx, iket_u32* cur_cy, iket_u32* cur_cz,
    iket_u32* ncx, iket_u32* ncy, iket_u32* ncz
) {
    iket_u32 cdx = (h != nullptr) ? iket_ldg_u32(&h->cluster_dim_x) : 1u;
    iket_u32 cdy = (h != nullptr) ? iket_ldg_u32(&h->cluster_dim_y) : 1u;
    iket_u32 cdz = (h != nullptr) ? iket_ldg_u32(&h->cluster_dim_z) : 1u;
    if (cdx == 0u) cdx = 1u;
    if (cdy == 0u) cdy = 1u;
    if (cdz == 0u) cdz = 1u;
#if defined(CUDAHOSTEMU)
    if (cdx == 1u && eg_emu_cur_cluster != nullptr && eg_emu_cur_cluster->blocks.size() > 1u) {
        cdx = (iket_u32)eg_emu_cur_cluster->blocks.size();
    }
    *cur_cx = blockIdx.x / cdx;
    *cur_cy = blockIdx.y / cdy;
    *cur_cz = blockIdx.z / cdz;
    *ncx = gridDim.x / cdx;
    *ncy = gridDim.y / cdy;
    *ncz = gridDim.z / cdz;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (cdx > 1u || cdy > 1u || cdz > 1u) {
        *cur_cx = blockIdx.x / cdx;
        *cur_cy = blockIdx.y / cdy;
        *cur_cz = blockIdx.z / cdz;
        *ncx = gridDim.x / cdx;
        *ncy = gridDim.y / cdy;
        *ncz = gridDim.z / cdz;
    } else {
        iket_u32 hw_cx, hw_cy, hw_cz, hw_ncx, hw_ncy, hw_ncz;
        asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(hw_cx));
        asm volatile("mov.u32 %0, %%clusterid.y;" : "=r"(hw_cy));
        asm volatile("mov.u32 %0, %%clusterid.z;" : "=r"(hw_cz));
        asm volatile("mov.u32 %0, %%nclusterid.x;" : "=r"(hw_ncx));
        asm volatile("mov.u32 %0, %%nclusterid.y;" : "=r"(hw_ncy));
        asm volatile("mov.u32 %0, %%nclusterid.z;" : "=r"(hw_ncz));
        *cur_cx = hw_cx;
        *cur_cy = hw_cy;
        *cur_cz = hw_cz;
        *ncx = hw_ncx != 0u ? hw_ncx : gridDim.x;
        *ncy = hw_ncy != 0u ? hw_ncy : gridDim.y;
        *ncz = hw_ncz != 0u ? hw_ncz : gridDim.z;
    }
#else
    if (cdx > 1u || cdy > 1u || cdz > 1u) {
        *cur_cx = blockIdx.x / cdx;
        *cur_cy = blockIdx.y / cdy;
        *cur_cz = blockIdx.z / cdz;
        *ncx = gridDim.x / cdx;
        *ncy = gridDim.y / cdy;
        *ncz = gridDim.z / cdz;
    } else {
        *cur_cx = blockIdx.x;
        *cur_cy = blockIdx.y;
        *cur_cz = blockIdx.z;
        *ncx = gridDim.x;
        *ncy = gridDim.y;
        *ncz = gridDim.z;
    }
#endif
    if (*ncx == 0u) *ncx = 1u;
    if (*ncy == 0u) *ncy = 1u;
    if (*ncz == 0u) *ncz = 1u;
}

// iket_cluster_filter_coords gates recording to cluster (cx, cy, cz).
// If (cx, cy, cz) is outside the launch's cluster dimensions, it falls back
// to cluster (0, 0, 0), matching CUTLASS --enabled-cluster semantics.
IKET_DEV void* iket_cluster_filter_coords(void* prof, iket_u32 cx, iket_u32 cy, iket_u32 cz) {
#if defined(CUDAPROFILE_DISABLE)
    return nullptr;
#else
    if (prof == nullptr)
        return nullptr;
    const iket_buffer_header* h = (const iket_buffer_header*)prof;
    iket_u32 cur_cx = 0u, cur_cy = 0u, cur_cz = 0u;
    iket_u32 ncx = 1u, ncy = 1u, ncz = 1u;
    iket_query_cluster_coords(h, &cur_cx, &cur_cy, &cur_cz, &ncx, &ncy, &ncz);
    if (cx >= ncx || cy >= ncy || cz >= ncz) {
        cx = 0u;
        cy = 0u;
        cz = 0u;
    }
    if (cur_cx == cx && cur_cy == cy && cur_cz == cz)
        return prof;
    return nullptr;
#endif
}

// iket_cluster_filter overload taking explicit (cx, cy, cz) coordinates.
IKET_DEV void* iket_cluster_filter(void* prof, iket_u32 cx, iket_u32 cy, iket_u32 cz) {
    return iket_cluster_filter_coords(prof, cx, cy, cz);
}

// iket_cluster_filter overload reading filter_enabled and target_cluster_{x,y,z}
// from the buffer header.
IKET_DEV void* iket_cluster_filter(void* prof) {
#if defined(CUDAPROFILE_DISABLE)
    return nullptr;
#else
    if (prof == nullptr)
        return nullptr;
    const iket_buffer_header* h = (const iket_buffer_header*)prof;
    if (iket_ldg_u32(&h->filter_enabled) == 0u)
        return prof;
    return iket_cluster_filter_coords(
        prof,
        iket_ldg_u32(&h->target_cluster_x),
        iket_ldg_u32(&h->target_cluster_y),
        iket_ldg_u32(&h->target_cluster_z)
    );
#endif
}

IKET_DEV iket_warp_segment* iket_locate_segment(
    iket_buffer_header* h,
    iket_u32* out_warp_id,
    iket_u32* out_seg_idx
) {
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 warp_id = t >> 5;
    const iket_u32 block_threads = blockDim.x * blockDim.y * blockDim.z;
    const iket_u32 hdr_wpb = iket_ldg_u32(&h->warps_per_block);
    const iket_u32 wpb = hdr_wpb != 0u ? hdr_wpb : ((block_threads + 31u) >> 5);
    const iket_u32 hdr_gx = iket_ldg_u32(&h->grid_x);
    const iket_u32 gx = hdr_gx != 0u ? hdr_gx : gridDim.x;
    const iket_u32 hdr_gy = iket_ldg_u32(&h->grid_y);
    const iket_u32 gy = hdr_gy != 0u ? hdr_gy : gridDim.y;
    const iket_u32 block_linear = (blockIdx.z * gy + blockIdx.y) * gx + blockIdx.x;
    const iket_u32 seg_idx = block_linear * wpb + warp_id;
    if (out_warp_id != nullptr) *out_warp_id = warp_id;
    if (out_seg_idx != nullptr) *out_seg_idx = seg_idx;
    if (seg_idx >= iket_ldg_u32(&h->num_segments))
        return nullptr;
    iket_warp_segment* segs = (iket_warp_segment*)(h + 1);
    return &segs[seg_idx];
}

IKET_DEV void iket_init_segment_meta(const iket_buffer_header* h, iket_warp_segment* seg, iket_u32 warp_id) {
    if (seg->sm_id != 0u)
        return;
    iket_u32 cur_cx = blockIdx.x, cur_cy = blockIdx.y, cur_cz = blockIdx.z;
#if defined(CUDAHOSTEMU)
    iket_u32 ncx = 1u, ncy = 1u, ncz = 1u;
    iket_query_cluster_coords(h, &cur_cx, &cur_cy, &cur_cz, &ncx, &ncy, &ncz);
#else
    if (h != nullptr && (iket_ldg_u32(&h->cluster_dim_x) > 1u || iket_ldg_u32(&h->cluster_dim_y) > 1u || iket_ldg_u32(&h->cluster_dim_z) > 1u)) {
        iket_u32 ncx = 1u, ncy = 1u, ncz = 1u;
        iket_query_cluster_coords(h, &cur_cx, &cur_cy, &cur_cz, &ncx, &ncy, &ncz);
    }
#endif
    seg->sm_id = iket_smid() + 1u;
    seg->tpc_id = 0u;
    seg->gpc_id = 0u;
    seg->cta_x = blockIdx.x;
    seg->cta_y = blockIdx.y;
    seg->cta_z = blockIdx.z;
    seg->cluster_x = cur_cx;
    seg->cluster_y = cur_cy;
    seg->cluster_z = cur_cz;
    seg->warp_id = warp_id;
    seg->grid_id = iket_gridid();
}

IKET_DEV int iket_elect_first_lane() {
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
#if defined(CUDAHOSTEMU)
    const iket_u32 mask = iket_emu_active_mask;
    const int first_lane = mask != 0u ? (__builtin_ffs((int)mask) - 1) : 0;
    return lane == (iket_u32)first_lane;
#else
    const iket_u32 mask = __activemask();
    const int first_lane = __ffs((int)mask) - 1;
    return lane == (iket_u32)first_lane;
#endif
}

// iket_warp_begin records the warp's entry timestamp and segment metadata.
IKET_DEV void iket_warp_begin(void* prof) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
#if defined(CUDAHOSTEMU)
    if (iket_cluster_filter(prof) == nullptr)
        return;
    if (!iket_elect_first_lane())
        return;
    {
#else
    const iket_u32 mask = __activemask();
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
    const int first_lane = __ffs((int)mask) - 1;
    if (lane == (iket_u32)first_lane) {
        if (iket_cluster_filter(prof) == nullptr)
            return;
#endif
        const iket_u64 ts = iket_now();
        iket_buffer_header* h = (iket_buffer_header*)prof;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            iket_init_segment_meta(h, seg, warp_id);
            if (seg->warp_start_ts == 0ull || ts < seg->warp_start_ts) {
                seg->warp_start_ts = ts;
            }
        }
    }
#endif
}

// iket_warp_end records the warp's exit timestamp.
IKET_DEV void iket_warp_end(void* prof) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
#if defined(CUDAHOSTEMU)
    if (iket_cluster_filter(prof) == nullptr)
        return;
    if (!iket_elect_first_lane())
        return;
    {
        const iket_u64 ts = iket_now();
        iket_buffer_header* h = (iket_buffer_header*)prof;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            iket_init_segment_meta(h, seg, warp_id);
            if (ts > seg->warp_end_ts) {
                seg->warp_end_ts = ts;
            }
        }
    }
#else
    const iket_u32 mask = __activemask();
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
    const int first_lane = __ffs((int)mask) - 1;
    if (lane == (iket_u32)first_lane) {
        if (iket_cluster_filter(prof) == nullptr)
            return;
        const iket_u64 ts = iket_now();
        iket_buffer_header* h = (iket_buffer_header*)prof;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            seg->warp_end_ts = ts;
        }
    }
#endif
#endif
}

IKET_DEV void iket_emit_raw(
    void* prof,
    iket_u16 event_id,
    iket_u8 pos,
    iket_u8 range_type,
    iket_u8 payload_type,
    iket_u64 payload_bits
) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
    const iket_u32 t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
    const iket_u32 lane = t & 31u;
#if defined(CUDAHOSTEMU)
    if (iket_cluster_filter(prof) == nullptr)
        return;
    iket_u32 mask = iket_emu_active_mask;
    int first_lane = 0;
    iket_u64 chosen_payload = payload_bits;
    iket_u8 chosen_type = payload_type;
    if (mask != 0u) {
        first_lane = __builtin_ffs((int)mask) - 1;
        chosen_payload = __shfl_sync(mask, payload_bits, first_lane);
        chosen_type = (iket_u8)__shfl_sync(mask, (iket_u32)payload_type, first_lane);
    }
    if (lane != (iket_u32)first_lane)
        return;
    {
#else
    const iket_u32 mask = __activemask();
    const int first_lane = __ffs((int)mask) - 1;
    iket_u64 chosen_payload = payload_bits;
    const iket_u8 chosen_type = payload_type;
    if (lane == (iket_u32)first_lane) {
        if (iket_cluster_filter(prof) == nullptr)
            return;
#endif
        const iket_u64 ts = iket_now();
        iket_buffer_header* h = (iket_buffer_header*)prof;
        iket_u32 warp_id = 0u, seg_idx = 0u;
        iket_warp_segment* seg = iket_locate_segment(h, &warp_id, &seg_idx);
        if (seg != nullptr) {
            const iket_u32 slot = seg->used;
            seg->used = slot + 1u;
            if (slot == 0u && seg->sm_id == 0u) {
                iket_init_segment_meta(h, seg, warp_id);
            }
            const iket_u32 max_ts = iket_ldg_u32(&h->max_ts_per_warp);
            if (slot >= max_ts) {
                seg->overflow += 1u;
            } else {
                const iket_u32 num_segs = iket_ldg_u32(&h->num_segments);
                iket_warp_segment* segs = (iket_warp_segment*)(h + 1);
                iket_raw_event* events_base = (iket_raw_event*)(segs + num_segs);
                if (pos == IKET_POS_END && range_type == IKET_RANGE_PUSH_POP && chosen_type == IKET_PAYLOAD_CYCLES) {
                    const iket_u64 end_clk = chosen_payload;
                    chosen_payload = 0ull;
                    const iket_raw_event* warp_evs = events_base + (iket_u64)seg_idx * max_ts;
                    iket_u32 depth = 0u;
                    for (iket_u32 idx = slot; idx > 0u; --idx) {
                        const iket_raw_event* prev = &warp_evs[idx - 1u];
                        if ((prev->reserved & 0xffu) != IKET_RANGE_PUSH_POP)
                            continue;
                        if (prev->pos == IKET_POS_END) {
                            depth += 1u;
                        } else if (prev->pos == IKET_POS_START) {
                            if (depth == 0u) {
                                if (prev->payload_type == IKET_PAYLOAD_NONE) {
                                    const iket_u64 start_clk = prev->payload;
                                    chosen_payload = end_clk >= start_clk ? (end_clk - start_clk) : 0ull;
                                } else if (prev->payload_type != IKET_PAYLOAD_I64 &&
                                           prev->payload_type != IKET_PAYLOAD_FP64 &&
                                           prev->payload_type != IKET_PAYLOAD_POINTER) {
                                    const iket_u32 start_clk32 = (iket_u32)(prev->payload >> 32);
                                    const iket_u32 end_clk32 = (iket_u32)end_clk;
                                    chosen_payload = end_clk32 >= start_clk32 ? (iket_u64)(end_clk32 - start_clk32) : 0ull;
                                }
                                break;
                            }
                            depth -= 1u;
                        }
                    }
                }
                iket_raw_event* ev = events_base + (iket_u64)seg_idx * max_ts + slot;
                const iket_u32 sealed = IKET_EVENT_SEAL_MASK | (iket_u32)range_type;
#if defined(CUDAHOSTEMU)
                ev->ts = ts;
                ev->event_id = event_id;
                ev->pos = pos;
                ev->payload_type = chosen_type;
                ev->payload = chosen_payload;
                __atomic_store_n(&ev->reserved, sealed, __ATOMIC_RELEASE);
#elif defined(IKET_LIVE_STREAM)
                ev->ts = ts;
                ev->event_id = event_id;
                ev->pos = pos;
                ev->payload_type = chosen_type;
                ev->payload = chosen_payload;
                asm volatile("" ::: "memory");
                *(volatile iket_u32*)&ev->reserved = sealed;
#else
                const iket_u32 meta_lo = (iket_u32)event_id | ((iket_u32)pos << 16) | ((iket_u32)chosen_type << 24);
                const iket_u64 word1 = (iket_u64)meta_lo | ((iket_u64)sealed << 32);
                ev->ts = ts;
                *((iket_u64*)ev + 1) = word1;
                ev->payload = chosen_payload;
#endif
            }
        }
    }
#endif
}

// iket_mark records a point marker with no payload.
IKET_DEV void iket_mark(void* prof, iket_u16 id) {
    iket_emit_raw(prof, id, IKET_POS_NONE, IKET_RANGE_INVALID, IKET_PAYLOAD_NONE, 0ull);
}

// iket_mark overload recording a point marker with a first-active-lane payload.
template <typename T>
IKET_DEV void iket_mark(void* prof, iket_u16 id, T payload) {
    iket_encoded_payload p = iket_encode_payload(payload);
    iket_emit_raw(prof, id, IKET_POS_NONE, IKET_RANGE_INVALID, p.type, p.bits);
}

IKET_DEV void iket_mark_fp16(void* prof, iket_u16 id, iket_u16 fp16_bits) {
    iket_emit_raw(prof, id, IKET_POS_NONE, IKET_RANGE_INVALID, IKET_PAYLOAD_FP16, (iket_u64)fp16_bits);
}

IKET_DEV void iket_mark_bf16(void* prof, iket_u16 id, iket_u16 bf16_bits) {
    iket_emit_raw(prof, id, IKET_POS_NONE, IKET_RANGE_INVALID, IKET_PAYLOAD_BF16, (iket_u64)bf16_bits);
}

// PTX 9.5 hardware trace markers.
//
// IKET_PTX95_TRACE_MARK is 1 when iket_hw_trace_mark_b32/_b64 emit the PTX 9.5
// trace.mark instruction: device compilation for the sm_107f family
// (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1070), or any device compilation with
// IKET_USE_PTX95_TRACE_MARK defined. trace.mark exists only on sm_107f and
// later members of that family, so other family-specific targets (sm_100f,
// sm_110f, sm_120f, GB10 sm_121a) and sm_89 take the fallback, which records
// iket_mark(prof, id, payload) into the %globaltimer warp segment buffer.
//
// Hardware events go to the hardware trace stream, not to prof: iket.Decode
// does not see them. The event-label operand must name a .metadata_label of
// the module's single .metadata_section, which iket.FormatPTXMetadataSection
// writes ("iket_stage_<id>") and IKET_EMIT_PTX95_METADATA_SECTION places at
// file scope. id must be a constant in [0, 4095] on both paths.
#if !defined(CUDAHOSTEMU) && defined(__CUDA_ARCH__) && \
    (defined(IKET_USE_PTX95_TRACE_MARK) || \
     (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ == 1070))
#define IKET_PTX95_TRACE_MARK 1
#else
#define IKET_PTX95_TRACE_MARK 0
#endif

#if defined(CUDAPROFILE_DISABLE)
#define IKET_EMIT_PTX95_METADATA_SECTION(text)
#define iket_hw_trace_mark_b32(prof, id, payload, label) \
    do { (void)(prof); (void)(payload); } while (0)
#define iket_hw_trace_mark_b64(prof, id, payload, label) \
    do { (void)(prof); (void)(payload); } while (0)
#elif IKET_PTX95_TRACE_MARK
#define IKET_EMIT_PTX95_METADATA_SECTION(text) asm(text)
#define iket_hw_trace_mark_b32(prof, id, payload, label)                               \
    do {                                                                               \
        static_assert((id) >= 0 && (id) <= 4095, "trace.mark event-id outside [0, 4095]"); \
        (void)(prof);                                                                  \
        const iket_u32 iket_hw_payload_ = (iket_u32)(payload);                         \
        if (iket_elect_first_lane())                                                   \
            asm volatile("trace.mark.b32 %0, %1, " #label ";" ::"n"(id), "r"(iket_hw_payload_)); \
    } while (0)
#define iket_hw_trace_mark_b64(prof, id, payload, label)                               \
    do {                                                                               \
        static_assert((id) >= 0 && (id) <= 4095, "trace.mark event-id outside [0, 4095]"); \
        (void)(prof);                                                                  \
        const iket_u64 iket_hw_payload_ = (iket_u64)(payload);                         \
        if (iket_elect_first_lane())                                                   \
            asm volatile("trace.mark.b64 %0, %1, " #label ";" ::"n"(id), "l"(iket_hw_payload_)); \
    } while (0)
#else
#define IKET_EMIT_PTX95_METADATA_SECTION(text)
#define iket_hw_trace_mark_b32(prof, id, payload, label)                               \
    do {                                                                               \
        static_assert((id) >= 0 && (id) <= 4095, "trace.mark event-id outside [0, 4095]"); \
        iket_mark((prof), (iket_u16)(id), (iket_u32)(payload));                        \
    } while (0)
#define iket_hw_trace_mark_b64(prof, id, payload, label)                               \
    do {                                                                               \
        static_assert((id) >= 0 && (id) <= 4095, "trace.mark event-id outside [0, 4095]"); \
        iket_mark((prof), (iket_u16)(id), (iket_u64)(payload));                        \
    } while (0)
#endif

// iket_range_push pushes a LIFO range onto the warp event log without any
// fixed-depth device stack limit.
IKET_DEV void iket_range_push(void* prof, iket_u16 id) {
    iket_emit_raw(prof, id, IKET_POS_START, IKET_RANGE_PUSH_POP, IKET_PAYLOAD_NONE, iket_clock64());
}

template <typename T>
IKET_DEV void iket_range_push(void* prof, iket_u16 id, T payload) {
    iket_encoded_payload p = iket_encode_payload(payload);
    iket_u64 bits = p.bits;
    if (p.type != IKET_PAYLOAD_I64 && p.type != IKET_PAYLOAD_FP64 && p.type != IKET_PAYLOAD_POINTER) {
        bits = (bits & 0xffffffffull) | ((iket_u64)(iket_u32)iket_clock64() << 32);
    }
    iket_emit_raw(prof, id, IKET_POS_START, IKET_RANGE_PUSH_POP, p.type, bits);
}

// iket_range_pop pops the innermost open LIFO range using reserved event id 31,
// recording delta_cycles = end_clock64 - start_clock64 with IKET_PAYLOAD_CYCLES.
IKET_DEV void iket_range_pop(void* prof) {
    iket_emit_raw(prof, IKET_EVENT_POP, IKET_POS_END, IKET_RANGE_PUSH_POP, IKET_PAYLOAD_CYCLES, iket_clock64());
}

// iket_sentinel_token returns an inactive token whose iket_range_end is a no-op.
IKET_DEV iket_range_token iket_sentinel_token(iket_u16 id) {
    iket_range_token tok = {id, 0u, IKET_PAYLOAD_NONE, 0ull};
    return tok;
}

// iket_range_start begins a token-paired range with no payload.
IKET_DEV iket_range_token iket_range_start(void* prof, iket_u16 id) {
#if defined(CUDAPROFILE_DISABLE)
    iket_range_token tok = {id, 0u, IKET_PAYLOAD_NONE, 0ull};
    return tok;
#else
    if (prof == nullptr) {
        iket_range_token tok = {id, 0u, IKET_PAYLOAD_NONE, 0ull};
        return tok;
    }
    const iket_u64 c0 = iket_clock64();
    iket_emit_raw(prof, id, IKET_POS_START, IKET_RANGE_START_END, IKET_PAYLOAD_NONE, c0);
    iket_range_token tok = {id, 1u, IKET_PAYLOAD_NONE, c0};
    return tok;
#endif
}

// iket_range_start overload beginning a token-paired range with a payload.
template <typename T>
IKET_DEV iket_range_token iket_range_start(void* prof, iket_u16 id, T payload) {
#if defined(CUDAPROFILE_DISABLE)
    iket_range_token tok = {id, 0u, IKET_PAYLOAD_NONE, 0ull};
    return tok;
#else
    if (prof == nullptr) {
        iket_range_token tok = {id, 0u, IKET_PAYLOAD_NONE, 0ull};
        return tok;
    }
    const iket_u64 c0 = iket_clock64();
    iket_encoded_payload p = iket_encode_payload(payload);
    iket_emit_raw(prof, id, IKET_POS_START, IKET_RANGE_START_END, p.type, p.bits);
    iket_range_token tok = {id, 1u, p.type, c0};
    return tok;
#endif
}

// iket_range_end closes a token-paired range; if tok is a sentinel token, it is a no-op.
// When no explicit end payload is supplied, it records delta_cycles = end_clock64 - start_clock64
// with IKET_PAYLOAD_CYCLES.
IKET_DEV void iket_range_end(void* prof, iket_range_token tok) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr || tok.active == 0u)
        return;
    const iket_u64 c1 = iket_clock64();
    const iket_u64 delta = c1 >= tok.start_clock ? (c1 - tok.start_clock) : 0ull;
    iket_emit_raw(prof, tok.id, IKET_POS_END, IKET_RANGE_START_END, IKET_PAYLOAD_CYCLES, delta);
#endif
}

// iket_range_end overload closing a token-paired range with an end payload.
template <typename T>
IKET_DEV void iket_range_end(void* prof, iket_range_token tok, T payload) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr || tok.active == 0u)
        return;
    iket_encoded_payload p = iket_encode_payload(payload);
    iket_emit_raw(prof, tok.id, IKET_POS_END, IKET_RANGE_START_END, p.type, p.bits);
#endif
}

// iket_internal_event records an internal event (pos = 8) attached to the
// currently open range on the warp.
IKET_DEV void iket_internal_event(void* prof, iket_u16 event_id) {
    iket_emit_raw(prof, event_id, IKET_POS_INTERNAL, IKET_RANGE_INVALID, IKET_PAYLOAD_NONE, 0ull);
}

#endif // IKET_CUH
