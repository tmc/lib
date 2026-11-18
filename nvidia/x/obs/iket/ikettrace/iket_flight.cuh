// iket_flight.cuh — Gear-0 uniform-gated flight recorder companion header for iket.cuh.
//
// Exposes:
//   - iket_flight_cfg and __iket_flight_cfg (.nv.global 16-byte control block)
//   - iket_flight_begin([prof[, cfg]]) / iket_flight_end([prof[, cfg]]) Gear-0 uniform-gated fast path
//   - iket_flight_mark, iket_flight_range_push, iket_flight_range_pop
//   - iket_staging_ring, iket_flight_step_delta, iket_flight_step, iket_flight_step_begin/end
//
// Include after iket.cuh (or concatenate FlightHeader after Header for NVRTC).
#ifndef IKET_FLIGHT_CUH
#define IKET_FLIGHT_CUH

#if !defined(IKET_CUH)
#include "iket.cuh"
#endif

// Flight recorder modes matching IKET_FLIGHT_MODE_*
#define IKET_FLIGHT_MODE_OFF        0u
#define IKET_FLIGHT_MODE_ENTRY_EXIT 1u
#define IKET_FLIGHT_MODE_FULL       2u
#define IKET_FLIGHT_CFG_SIZE        16u

// iket_flight_cfg (16 bytes, 8-byte aligned) matches the .nv.global __iket_flight_cfg symbol ABI.
// Layout:
//   ring_ptr: uint64 (offset 0..7)  - 64-bit device pointer to flight record ring buffer
//   mode:     uint32 (offset 8..11) - 0 = off (fast path skip), 1 = entry_exit only, 2 = full tracing
//   mask:     uint32 (offset 12..15)- bitmask of active filters/warp masks
struct iket_flight_cfg {
    iket_u64 ring_ptr;
    iket_u32 mode;
    iket_u32 mask;
};
#if defined(__cplusplus)
static_assert(sizeof(iket_flight_cfg) == 16, "iket_flight_cfg size must be 16 bytes");
#endif

#if defined(CUDAHOSTEMU)
inline iket_flight_cfg __iket_flight_cfg = {0ull, 0u, 0u};

inline void iket_hostemu_set_flight_cfg(iket_u64 ring_ptr, iket_u32 mode, iket_u32 mask) {
    __iket_flight_cfg.ring_ptr = ring_ptr;
    __iket_flight_cfg.mode = mode;
    __iket_flight_cfg.mask = mask;
}
inline void iket_hostemu_set_flight_mode(iket_u32 mode) {
    __iket_flight_cfg.mode = mode;
}
inline iket_flight_cfg iket_hostemu_get_flight_cfg() {
    return __iket_flight_cfg;
}
#elif defined(__CUDA_ARCH__)
extern "C" __device__ __attribute__((weak)) iket_flight_cfg __iket_flight_cfg;
#else
extern "C" iket_flight_cfg __iket_flight_cfg;
#endif

// ---------------------------------------------------------------------------
// Gear-0 Uniform-Gated Flight Recorder
// ---------------------------------------------------------------------------

IKET_DEV iket_u32 iket_flight_get_mode(const iket_flight_cfg* cfg = nullptr) {
#if defined(CUDAPROFILE_DISABLE)
    return IKET_FLIGHT_MODE_OFF;
#else
    if (cfg != nullptr) {
#if defined(__CUDA_ARCH__)
        return __ldg(&cfg->mode);
#else
        return cfg->mode;
#endif
    }
#if defined(CUDAHOSTEMU)
    return __iket_flight_cfg.mode;
#elif defined(__CUDA_ARCH__)
    return __ldg((const iket_u32*)&__iket_flight_cfg.mode);
#else
    return __iket_flight_cfg.mode;
#endif
#endif
}

IKET_DEV iket_u32 iket_flight_get_mask(const iket_flight_cfg* cfg = nullptr) {
#if defined(CUDAPROFILE_DISABLE)
    return 0u;
#else
    if (cfg != nullptr) {
#if defined(__CUDA_ARCH__)
        return __ldg(&cfg->mask);
#else
        return cfg->mask;
#endif
    }
#if defined(CUDAHOSTEMU)
    return __iket_flight_cfg.mask;
#elif defined(__CUDA_ARCH__)
    return __ldg((const iket_u32*)&__iket_flight_cfg.mask);
#else
    return __iket_flight_cfg.mask;
#endif
#endif
}

IKET_DEV void* iket_flight_get_buffer(void* prof = nullptr, const iket_flight_cfg* cfg = nullptr) {
    if (prof != nullptr) {
        return prof;
    }
#if defined(CUDAPROFILE_DISABLE)
    return nullptr;
#else
    if (cfg != nullptr) {
#if defined(__CUDA_ARCH__)
        return (void*)__ldg((const iket_u64*)&cfg->ring_ptr);
#else
        return (void*)cfg->ring_ptr;
#endif
    }
#if defined(CUDAHOSTEMU)
    return (void*)__iket_flight_cfg.ring_ptr;
#elif defined(__CUDA_ARCH__)
    return (void*)__ldg((const iket_u64*)&__iket_flight_cfg.ring_ptr);
#else
    return (void*)__iket_flight_cfg.ring_ptr;
#endif
#endif
}

// iket_flight_begin implements the Gear-0 uniform-gated fast path.
// When mode == IKET_FLIGHT_MODE_OFF (0), it exits in a single uniform branch without
// calling __activemask(), __ffs(), __shfl_sync(), or writing any 24-byte records.
// When mode >= IKET_FLIGHT_MODE_ENTRY_EXIT (1), warp start timestamp is recorded.
IKET_DEV void iket_flight_begin(void* prof = nullptr, const iket_flight_cfg* cfg = nullptr) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode(cfg);
    if (__builtin_expect(mode == IKET_FLIGHT_MODE_OFF, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof, cfg);
    if (p == nullptr) {
        return;
    }
    iket_warp_begin(p);
#endif
}

// iket_flight_end records warp exit timestamp when mode >= IKET_FLIGHT_MODE_ENTRY_EXIT (1).
// When mode == IKET_FLIGHT_MODE_OFF (0), it exits in a single uniform branch without
// calling __activemask(), __ffs(), __shfl_sync(), or writing any 24-byte records.
IKET_DEV void iket_flight_end(void* prof = nullptr, const iket_flight_cfg* cfg = nullptr) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode(cfg);
    if (__builtin_expect(mode == IKET_FLIGHT_MODE_OFF, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof, cfg);
    if (p == nullptr) {
        return;
    }
    iket_warp_end(p);
#endif
}

// iket_flight_mark records a point marker when mode == IKET_FLIGHT_MODE_FULL (2).
// In mode 0 (OFF) and mode 1 (ENTRY_EXIT), intermediate markers are bypassed via uniform branch.
IKET_DEV void iket_flight_mark(void* prof, iket_u16 id) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode < IKET_FLIGHT_MODE_FULL, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof);
    if (p != nullptr) {
        iket_mark(p, id);
    }
#endif
}

template <typename T>
IKET_DEV void iket_flight_mark(void* prof, iket_u16 id, T payload) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode < IKET_FLIGHT_MODE_FULL, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof);
    if (p != nullptr) {
        iket_mark(p, id, payload);
    }
#endif
}

// iket_flight_range_push pushes a range when mode == IKET_FLIGHT_MODE_FULL (2).
IKET_DEV void iket_flight_range_push(void* prof, iket_u16 id) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode < IKET_FLIGHT_MODE_FULL, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof);
    if (p != nullptr) {
        iket_range_push(p, id);
    }
#endif
}

template <typename T>
IKET_DEV void iket_flight_range_push(void* prof, iket_u16 id, T payload) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode < IKET_FLIGHT_MODE_FULL, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof);
    if (p != nullptr) {
        iket_range_push(p, id, payload);
    }
#endif
}

// iket_flight_range_pop pops a range when mode == IKET_FLIGHT_MODE_FULL (2).
IKET_DEV void iket_flight_range_pop(void* prof) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode < IKET_FLIGHT_MODE_FULL, 1)) {
        return;
    }
    void* p = iket_flight_get_buffer(prof);
    if (p != nullptr) {
        iket_range_pop(p);
    }
#endif
}

// Staged step in shared memory
struct iket_staged_step {
    iket_u64 start_ts;
    iket_u64 delta_cycles;
    iket_u16 event_id;
};

// iket_staging_ring: on-chip shared-memory circular staging ring for near-zero steady-state overhead.
// Warps buffer step timings locally in SMEM and only flush to the global buffer if a step's
// cycle delta exceeds threshold_cycles, or when escalated to full flight mode.
template <iket_u32 STAGE_CAPACITY = 16>
struct iket_staging_ring {
    iket_staged_step steps[STAGE_CAPACITY];
    iket_u32 head;
    iket_u32 count;

    IKET_DEV void init() {
        head = 0;
        count = 0;
    }

    IKET_DEV void stage(iket_u16 id, iket_u64 start_ts, iket_u64 delta_cycles) {
        iket_u32 idx = head % STAGE_CAPACITY;
        steps[idx].event_id = id;
        steps[idx].start_ts = start_ts;
        steps[idx].delta_cycles = delta_cycles;
        head = (idx + 1u) % STAGE_CAPACITY;
        count++;
    }

    IKET_DEV void flush(void* prof) {
        void* p = iket_flight_get_buffer(prof);
        if (p == nullptr || count == 0) return;
        iket_u32 n = count < STAGE_CAPACITY ? count : STAGE_CAPACITY;
        iket_u32 start = count < STAGE_CAPACITY ? 0u : head;
        for (iket_u32 i = 0; i < n; i++) {
            iket_u32 idx = (start + i) % STAGE_CAPACITY;
            const iket_staged_step& s = steps[idx];
            iket_emit_raw(p, s.event_id, IKET_POS_START, IKET_RANGE_START_END, IKET_PAYLOAD_NONE, s.start_ts);
            iket_emit_raw(p, s.event_id, IKET_POS_END, IKET_RANGE_START_END, IKET_PAYLOAD_CYCLES, s.delta_cycles);
        }
        count = 0;
        head = 0;
    }
};

// iket_flight_step_delta evaluates a step given an explicit cycle delta.
// In mode 0: single uniform branch return (zero overhead).
// In mode 1: if delta_cycles > threshold_cycles, the step is escalated and recorded to global buffer.
// In mode 2: all steps are recorded to global buffer.
IKET_DEV void iket_flight_step_delta(
    void* prof,
    iket_u16 id,
    iket_u64 start_clk,
    iket_u64 delta_cycles,
    iket_u64 threshold_cycles,
    iket_staging_ring<16>* smem_ring = nullptr
) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode == IKET_FLIGHT_MODE_OFF, 1)) {
        return; // single uniform branch skip
    }
    const bool escalate = (mode == IKET_FLIGHT_MODE_FULL) || (delta_cycles > threshold_cycles);

    if (!escalate) {
        if (smem_ring != nullptr && iket_elect_first_lane()) {
            smem_ring->stage(id, start_clk, delta_cycles);
        }
        return;
    }

    void* p = iket_flight_get_buffer(prof);
    if (p == nullptr) return;

    if (smem_ring != nullptr && smem_ring->count > 0 && iket_elect_first_lane()) {
        smem_ring->flush(p);
    }
    iket_emit_raw(p, id, IKET_POS_START, IKET_RANGE_START_END, IKET_PAYLOAD_NONE, start_clk);
    iket_emit_raw(p, id, IKET_POS_END, IKET_RANGE_START_END, IKET_PAYLOAD_CYCLES, delta_cycles);
#endif
}

// iket_flight_step evaluates a step's duration measuring elapsed cycles via iket_clock64().
// In mode 0: single uniform branch return (zero overhead).
// In mode 1: if delta > threshold_cycles, the step is escalated and recorded to global buffer.
// In mode 2: all steps are recorded to global buffer.
IKET_DEV void iket_flight_step(
    void* prof,
    iket_u16 id,
    iket_u64 start_clk,
    iket_u64 threshold_cycles,
    iket_staging_ring<16>* smem_ring = nullptr
) {
#if !defined(CUDAPROFILE_DISABLE)
    const iket_u32 mode = iket_flight_get_mode();
    if (__builtin_expect(mode == IKET_FLIGHT_MODE_OFF, 1)) {
        return; // single uniform branch skip
    }
    const iket_u64 now_clk = iket_clock64();
    const iket_u64 delta = (now_clk >= start_clk) ? (now_clk - start_clk) : 0ull;
    iket_flight_step_delta(prof, id, start_clk, delta, threshold_cycles, smem_ring);
#endif
}

#define iket_flight_step_begin(clk_var) \
    iket_u64 clk_var = (iket_flight_get_mode() != IKET_FLIGHT_MODE_OFF) ? iket_clock64() : 0ull

#define iket_flight_step_end(prof, id, clk_var, threshold) \
    do { \
        if ((clk_var) != 0ull) { \
            iket_flight_step((prof), (id), (clk_var), (threshold)); \
        } \
    } while (0)

#endif // IKET_FLIGHT_CUH
