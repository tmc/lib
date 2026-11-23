// detsched.h: single-OS-thread, tape-fed deterministic fiber scheduler,
// memory-scope-aware vector-clock race detector, and L1/L2 coverage bridge
// for hostemu.
//
// Self-contained: does not include cudahostemu.h, uses zero host threads,
// zero mutexes, and zero host wall-clock timers. Every scheduling decision
// is drawn either front-to-back from a byte tape (for fuzztape / libFuzzer)
// or from SplitMix64 (for uint64 seed replay).
//
// Memory scopes modeled for release/acquire atomics and fences:
//   - cuda::thread_scope_thread (.thread): single fiber only; never syncs across fibers.
//   - cuda::thread_scope_block  (.cta):    same CTA only (block_a == block_b).
//   - cuda::thread_scope_device (.gpu):    all blocks in the grid.
//   - cuda::thread_scope_system (.sys):    all blocks in the grid (same as .gpu within a launch).
// Thread-block cluster scope (.cluster) is not modeled because detsched does
// not model cluster dimensions; cross-CTA sync requires .gpu or .sys scope.
//
// Two-TU compilation for Route E (clean L1 kernel coverage):
//   - kernel.cc: #define EG_DET_KERNEL_TU 1, #include "detsched.h", compiled
//     with clang++ -fsanitize-coverage=inline-8bit-counters,pc-table.
//   - worker.cc: #define EG_DET_WORKER_TU 1, #include "detsched.h", compiled
//     without -fsanitize-coverage so L1 counts only kernel basic blocks.
//
// Single-TU compilation for Route C (libFuzzer + ASan + UBSan):
//   - #define EG_DET_LIBFUZZER 1, compiled with
//     clang++ -fsanitize=fuzzer-no-link,address,undefined and linked with the
//     Go c-archive (-tags=libfuzzer -gcflags=all=-d=libfuzzer).
//
// Memory safety under ASan:
//   - Fiber stacks are allocated via mmap with PROT_NONE guard pages at both
//     ends and switch with __sanitizer_{start,finish}_switch_fiber inside
//     no_sanitize_address wrappers.
//   - Worker buffers use exact-size std::malloc allocations (eg_det_buf) per
//     request so std::vector capacity slack never hides 1-byte OOB accesses.
//
// Status proof hierarchy (proved vs budget-exhaustion / heuristic):
//   - Proved: EG_DET_STATUS_DEADLOCK (tier-1 structural) when runnable is
//     empty while live fibers remain blocked in __syncthreads (sync),
//     grid.sync (grid), or eg_det_spin_until (spin). Structural deadlock
//     ALWAYS outranks EG_DET_STATUS_SPIN_STUCK whenever sync+grid+spin > 0.
//   - Proved: EG_DET_STATUS_SPIN_STUCK (tier-2 watch-set) strictly when
//     n_watch > 0 && n_sync == 0 && n_grid == 0 && n_spin == 0, every watched
//     address is unchanged across the probe, no other fiber can still write it
//     (runnable is empty; all other fibers finished or unlaunched waiting on
//     slots owned by the spinner), and every watch-parked fiber confirms a
//     closed architectural state cycle: callee-saved registers (eg_det_ctx) +
//     active stack [sp, stack_top), read under no_sanitize("address"), repeat
//     identically across consecutive watched polls with zero memory writes and
//     zero clock progress, within the M = 2048 poll probe window and 64-entry
//     state ring.
//   - Budget-exhaustion / heuristic: EG_DET_STATUS_HANG (steps > max_steps).
//     Any live counter-bounded retry loop (for ANY bound, below or above
//     M = 2048) mutates its register/stack loop counter on each poll, never
//     confirms a cycle, and NEVER returns EG_DET_STATUS_SPIN_STUCK or emits
//     EG_DET_HAZARD_SPIN_STUCK; if it completes M = 2048 unchanged watched
//     polls without a confirmed cycle, rt.spin_suspected is set (surfaced as
//     the non-hazard diagnostic note "spin suspected (M-poll heuristic)") and
//     the fiber resumes in runnable until EG_DET_STATUS_OK or EG_DET_STATUS_HANG.
//   - Scope limit: assumes no untracked mutable C++ globals outside the fiber
//     stack and tracked memory; cycles of period > 64 or with changing local
//     counters escape back to runnable and resolve via DetOK or MaxSteps.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#if !defined(EG_DET_KERNEL_TU)
#include <functional>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>

#if defined(__SANITIZE_ADDRESS__)
#define EG_DET_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define EG_DET_ASAN 1
#endif
#endif

#ifdef EG_DET_ASAN
#include <sanitizer/asan_interface.h>
#include <sanitizer/common_interface_defs.h>
#endif
#endif  // !EG_DET_KERNEL_TU

// --- CUDA qualifiers & vector types ----------------------------------------

#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __maxnreg__
#define __maxnreg__(...)
#endif
#ifndef __shared__
#define __shared__
#endif

struct dim3 {
    unsigned x, y, z;
    constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};

struct uint3 {
    unsigned x, y, z;
};

// Exact-size heap buffer allocated with std::malloc so ASan places redzones
// immediately before byte 0 and after byte size() with no vector capacity slack.
struct eg_det_buf {
    uint8_t* ptr_ = nullptr;
    size_t len_ = 0;

    eg_det_buf() = default;
    explicit eg_det_buf(size_t n) { reset(n); }
    ~eg_det_buf() { std::free(ptr_); }
    eg_det_buf(const eg_det_buf&) = delete;
    eg_det_buf& operator=(const eg_det_buf&) = delete;
    eg_det_buf(eg_det_buf&& o) noexcept : ptr_(o.ptr_), len_(o.len_) {
        o.ptr_ = nullptr;
        o.len_ = 0;
    }
    eg_det_buf& operator=(eg_det_buf&& o) noexcept {
        if (this != &o) {
            std::free(ptr_);
            ptr_ = o.ptr_;
            len_ = o.len_;
            o.ptr_ = nullptr;
            o.len_ = 0;
        }
        return *this;
    }

    // Allocates a fresh exact-size block on every call (never reuses prior capacity).
    void reset(size_t n) {
        std::free(ptr_);
        ptr_ = nullptr;
        len_ = n;
        if (n > 0) {
            ptr_ = static_cast<uint8_t*>(std::malloc(n));
            if (!ptr_) std::abort();
        }
    }

    uint8_t* data() { return ptr_; }
    const uint8_t* data() const { return ptr_; }
    size_t size() const { return len_; }
    bool empty() const { return len_ == 0; }
};

#ifndef EG_DET_L2_SIZE
#define EG_DET_L2_SIZE 4096
#endif

// Exported global built-ins and opaque runtime pointer (shared across TUs).
struct eg_det_runtime;
extern eg_det_runtime* eg_det_rt;
extern dim3 blockIdx;
extern dim3 threadIdx;
extern dim3 gridDim;
extern dim3 blockDim;

// Deterministic compile-time site hash using only filename basename + line
// so temporary build directory paths never alter site IDs.
constexpr uint32_t eg_det_site_id(const char* file, unsigned line) {
    const char* base = file;
    for (const char* p = file; p && *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    uint32_t h = 2166136261u;
    for (const char* p = base; p && *p; ++p) {
        h ^= static_cast<uint8_t>(*p);
        h *= 16777619u;
    }
    h ^= line;
    h *= 16777619u;
    return h ? h : 1u;
}

// Runtime entry points implemented in the non-kernel TU.
void eg_det_sched_point_impl(uint32_t site);
void eg_det_syncthreads_impl(uint32_t site);
void eg_det_grid_sync_impl(uint32_t site);
void eg_det_track_access_impl(const void* ptr, size_t bytes, bool is_read, bool is_write,
                              bool is_atomic, int mem_order, int scope, uint32_t site);
void eg_det_fence_impl(int mem_order, int scope, uint32_t site);
void* eg_det_dynamic_smem_impl();
void* eg_det_keyed_smem_impl(const char* key, size_t bytes);
unsigned eg_det_sm_count_impl();
unsigned eg_det_smid_impl();
uint64_t eg_det_globaltimer_impl(uint32_t site);
bool eg_det_spin_until_impl(bool (*pred_fn)(void*), void* pred_ctx, uint32_t site);
void eg_det_watch_observe_impl(const void* ptr, size_t bytes, bool is_read,
                               bool value_changed, uint32_t site);

// --- CUDA-like memory-order constants, scopes & atomics --------------------

namespace cuda {
enum memory_order : int {
    memory_order_relaxed = 0,
    memory_order_acquire = 1,
    memory_order_release = 2,
    memory_order_acq_rel = 3,
    memory_order_seq_cst = 4,
};

// Note: thread-block cluster scope (.cluster) is not modeled; only .thread,
// .cta (thread_scope_block), .gpu (thread_scope_device), and .sys
// (thread_scope_system, equivalent to .gpu within one launch) are modeled.
enum thread_scope : int {
    thread_scope_thread = 0,
    thread_scope_block = 1,
    thread_scope_device = 2,
    thread_scope_system = 3,
};

inline void atomic_thread_fence(memory_order order, thread_scope scope = thread_scope_device,
                                const char* file = __builtin_FILE(),
                                unsigned line = __builtin_LINE()) {
    eg_det_fence_impl(static_cast<int>(order), static_cast<int>(scope), eg_det_site_id(file, line));
}

template <typename T, thread_scope Scope = thread_scope_device>
class atomic_ref {
    T* ptr_;
public:
    explicit atomic_ref(T& ref) : ptr_(&ref) {}

    T load(memory_order order = memory_order_seq_cst,
           const char* file = __builtin_FILE(),
           unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        eg_det_track_access_impl(ptr_, sizeof(T), true, false, true,
                                 static_cast<int>(order), static_cast<int>(Scope), site);
        T val = *ptr_;
        eg_det_watch_observe_impl(ptr_, sizeof(T), true, false, site);
        return val;
    }

    void store(T v, memory_order order = memory_order_seq_cst,
               const char* file = __builtin_FILE(),
               unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        eg_det_track_access_impl(ptr_, sizeof(T), false, true, true,
                                 static_cast<int>(order), static_cast<int>(Scope), site);
        const bool changed = (std::memcmp(ptr_, &v, sizeof(T)) != 0);
        *ptr_ = v;
        eg_det_watch_observe_impl(ptr_, sizeof(T), false, changed, site);
    }

    T fetch_add(T v, memory_order order = memory_order_seq_cst,
                const char* file = __builtin_FILE(),
                unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        eg_det_track_access_impl(ptr_, sizeof(T), true, true, true,
                                 static_cast<int>(order), static_cast<int>(Scope), site);
        T old = *ptr_;
        T next = old + v;
        *ptr_ = next;
        const bool changed = (std::memcmp(&old, &next, sizeof(T)) != 0);
        eg_det_watch_observe_impl(ptr_, sizeof(T), true, changed, site);
        return old;
    }

    T fetch_sub(T v, memory_order order = memory_order_seq_cst,
                const char* file = __builtin_FILE(),
                unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        eg_det_track_access_impl(ptr_, sizeof(T), true, true, true,
                                 static_cast<int>(order), static_cast<int>(Scope), site);
        T old = *ptr_;
        T next = old - v;
        *ptr_ = next;
        const bool changed = (std::memcmp(&old, &next, sizeof(T)) != 0);
        eg_det_watch_observe_impl(ptr_, sizeof(T), true, changed, site);
        return old;
    }

    T exchange(T v, memory_order order = memory_order_seq_cst,
               const char* file = __builtin_FILE(),
               unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        eg_det_track_access_impl(ptr_, sizeof(T), true, true, true,
                                 static_cast<int>(order), static_cast<int>(Scope), site);
        T old = *ptr_;
        *ptr_ = v;
        const bool changed = (std::memcmp(&old, &v, sizeof(T)) != 0);
        eg_det_watch_observe_impl(ptr_, sizeof(T), true, changed, site);
        return old;
    }

    bool compare_exchange_strong(T& expected, T desired,
                                 memory_order success = memory_order_seq_cst,
                                 memory_order failure = memory_order_seq_cst,
                                 const char* file = __builtin_FILE(),
                                 unsigned line = __builtin_LINE()) const {
        const uint32_t site = eg_det_site_id(file, line);
        eg_det_sched_point_impl(site);
        T old = *ptr_;
        const bool matched = (old == expected);
        eg_det_track_access_impl(ptr_, sizeof(T), true, matched, true,
                                 static_cast<int>(matched ? success : failure),
                                 static_cast<int>(Scope), site);
        if (matched) {
            *ptr_ = desired;
            const bool changed = (std::memcmp(&old, &desired, sizeof(T)) != 0);
            eg_det_watch_observe_impl(ptr_, sizeof(T), true, changed, site);
            return true;
        }
        expected = old;
        eg_det_watch_observe_impl(ptr_, sizeof(T), true, false, site);
        return false;
    }
};
}  // namespace cuda

namespace cooperative_groups {
struct thread_block {
    void sync(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) const {
        eg_det_syncthreads_impl(eg_det_site_id(file, line));
    }
};
inline thread_block this_thread_block() { return {}; }

struct grid_group {
    void sync(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) const {
        eg_det_grid_sync_impl(eg_det_site_id(file, line));
    }
    unsigned size() const {
        return gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    }
    unsigned num_blocks() const { return gridDim.x * gridDim.y * gridDim.z; }
    unsigned block_rank() const {
        return (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    }
};
inline grid_group this_grid() { return {}; }
}  // namespace cooperative_groups

inline void __syncthreads(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    eg_det_syncthreads_impl(eg_det_site_id(file, line));
}

inline void __threadfence(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    eg_det_fence_impl(static_cast<int>(cuda::memory_order_acq_rel),
                      static_cast<int>(cuda::thread_scope_device),
                      eg_det_site_id(file, line));
}

inline void __threadfence_block(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    eg_det_fence_impl(static_cast<int>(cuda::memory_order_acq_rel),
                      static_cast<int>(cuda::thread_scope_block),
                      eg_det_site_id(file, line));
}

inline void __threadfence_system(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    eg_det_fence_impl(static_cast<int>(cuda::memory_order_acq_rel),
                      static_cast<int>(cuda::thread_scope_system),
                      eg_det_site_id(file, line));
}

inline void __nanosleep(unsigned ns, const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    (void)ns;
    eg_det_sched_point_impl(eg_det_site_id(file, line));
}

inline void eg_det_yield(const char* file = __builtin_FILE(), unsigned line = __builtin_LINE()) {
    eg_det_sched_point_impl(eg_det_site_id(file, line));
}

inline uint64_t eg_det_globaltimer(const char* file = __builtin_FILE(),
                                   unsigned line = __builtin_LINE()) {
    return eg_det_globaltimer_impl(eg_det_site_id(file, line));
}

inline unsigned long long clock64(const char* file = __builtin_FILE(),
                                  unsigned line = __builtin_LINE()) {
    return static_cast<unsigned long long>(eg_det_globaltimer_impl(eg_det_site_id(file, line)));
}

// Tier-1 annotated spin wait: yields once, then parks the fiber in
// EG_DET_BLOCK_SPIN until pred() holds (re-checked without bumping steps or
// consuming tape). Supports quiescence clock jumps (clock rule b) and exact
// deadlock detection when no runnable fiber can satisfy pred().
template <typename Pred>
inline bool eg_det_spin_until(Pred&& pred,
                              const char* file = __builtin_FILE(),
                              unsigned line = __builtin_LINE()) {
    using P = std::remove_reference_t<Pred>;
    auto thunk = [](void* ctx) -> bool {
        return (*static_cast<P*>(ctx))();
    };
    return eg_det_spin_until_impl(
        thunk, const_cast<void*>(static_cast<const void*>(&pred)),
        eg_det_site_id(file, line));
}

inline unsigned eg_det_sm_count() { return eg_det_sm_count_impl(); }
inline unsigned eg_det_smid() { return eg_det_smid_impl(); }
inline void* eg_det_dynamic_smem() { return eg_det_dynamic_smem_impl(); }
inline void* eg_emu_dynamic_smem() { return eg_det_dynamic_smem_impl(); }

#define EG_DET_STR2(x) #x
#define EG_DET_STR(x) EG_DET_STR2(x)
#define CUDAHOSTEMU_SHARED(T, name, dims) \
    auto& name = *reinterpret_cast<T(*) dims>(eg_det_keyed_smem_impl(#name ":" EG_DET_STR(__LINE__), sizeof(T dims)))

// --- Tracked loads, stores, and classic CUDA atomics -----------------------

template <typename T>
inline T eg_det_load(const T* p,
                     const char* file = __builtin_FILE(),
                     unsigned line = __builtin_LINE()) {
    const uint32_t site = eg_det_site_id(file, line);
    eg_det_sched_point_impl(site);
    eg_det_track_access_impl(p, sizeof(T), true, false, false, 0,
                             static_cast<int>(cuda::thread_scope_thread), site);
    T val = *p;
    eg_det_watch_observe_impl(p, sizeof(T), true, false, site);
    return val;
}

template <typename T>
inline void eg_det_store(T* p, T v,
                         const char* file = __builtin_FILE(),
                         unsigned line = __builtin_LINE()) {
    const uint32_t site = eg_det_site_id(file, line);
    eg_det_sched_point_impl(site);
    eg_det_track_access_impl(p, sizeof(T), false, true, false, 0,
                             static_cast<int>(cuda::thread_scope_thread), site);
    const bool changed = (std::memcmp(p, &v, sizeof(T)) != 0);
    *p = v;
    eg_det_watch_observe_impl(p, sizeof(T), false, changed, site);
}

template <typename T> inline T __ldcg(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_load(p, f, l); }
template <typename T> inline T __ldg(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE())  { return eg_det_load(p, f, l); }
template <typename T> inline T __ldca(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_load(p, f, l); }
template <typename T> inline T __ldcs(const T* p, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_load(p, f, l); }
template <typename T> inline void __stcg(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { eg_det_store(p, v, f, l); }
template <typename T> inline void __stwb(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { eg_det_store(p, v, f, l); }
template <typename T> inline void __stcs(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { eg_det_store(p, v, f, l); }
template <typename T> inline void __stwt(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { eg_det_store(p, v, f, l); }

template <cuda::thread_scope Scope, typename T, typename Fn>
inline T eg_det_atomic_rmw(T* p, Fn&& fn, const char* file, unsigned line) {
    const uint32_t site = eg_det_site_id(file, line);
    eg_det_sched_point_impl(site);
    eg_det_track_access_impl(p, sizeof(T), true, true, true,
                             static_cast<int>(cuda::memory_order_relaxed),
                             static_cast<int>(Scope), site);
    T old = *p;
    T next = fn(old);
    *p = next;
    const bool changed = (std::memcmp(&old, &next, sizeof(T)) != 0);
    eg_det_watch_observe_impl(p, sizeof(T), true, changed, site);
    return old;
}

template <cuda::thread_scope Scope, typename T>
inline T eg_det_atomic_cas(T* p, T compare, T val, const char* file, unsigned line) {
    const uint32_t site = eg_det_site_id(file, line);
    eg_det_sched_point_impl(site);
    T old = *p;
    const bool matched = (old == compare);
    eg_det_track_access_impl(p, sizeof(T), true, matched, true,
                             static_cast<int>(cuda::memory_order_relaxed),
                             static_cast<int>(Scope), site);
    bool changed = false;
    if (matched) {
        *p = val;
        changed = (std::memcmp(&old, &val, sizeof(T)) != 0);
    }
    eg_det_watch_observe_impl(p, sizeof(T), true, changed, site);
    return old;
}

template <typename T> inline T atomicAdd(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return o + v; }, f, l); }
template <typename T> inline T atomicSub(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return o - v; }, f, l); }
template <typename T> inline T atomicExch(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T) { return v; }, f, l); }
template <typename T> inline T atomicCAS(T* p, T c, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_cas<cuda::thread_scope_device>(p, c, v, f, l); }
template <typename T> inline T atomicMin(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return v < o ? v : o; }, f, l); }
template <typename T> inline T atomicMax(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return v > o ? v : o; }, f, l); }
template <typename T> inline T atomicOr(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return o | v; }, f, l); }
template <typename T> inline T atomicAnd(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_device>(p, [&](T o) { return o & v; }, f, l); }

template <typename T> inline T atomicAdd_block(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_block>(p, [&](T o) { return o + v; }, f, l); }
template <typename T> inline T atomicExch_block(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_block>(p, [&](T) { return v; }, f, l); }
template <typename T> inline T atomicCAS_block(T* p, T c, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_cas<cuda::thread_scope_block>(p, c, v, f, l); }

template <typename T> inline T atomicAdd_system(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_system>(p, [&](T o) { return o + v; }, f, l); }
template <typename T> inline T atomicExch_system(T* p, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_rmw<cuda::thread_scope_system>(p, [&](T) { return v; }, f, l); }
template <typename T> inline T atomicCAS_system(T* p, T c, T v, const char* f = __builtin_FILE(), unsigned l = __builtin_LINE()) { return eg_det_atomic_cas<cuda::thread_scope_system>(p, c, v, f, l); }

// --- Arithmetic intrinsics -------------------------------------------------

inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __expf(float x) { return std::exp(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float x) { return 1.0f / x; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float x) { return std::sqrt(x); }
inline int __float2int_rn(float x) { return static_cast<int>(std::nearbyint(x)); }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
using std::max;
using std::min;

// --- Runtime implementation (compiled ONLY in worker / standalone TU) ------

#if !defined(EG_DET_KERNEL_TU)

// --- Context switch (arm64 & x86_64 SysV) ----------------------------------

struct eg_det_ctx {
    uint64_t regs[22] = {};
};

#if defined(__aarch64__)
extern "C" void eg_det_ctx_swap(eg_det_ctx* from, const eg_det_ctx* to) __asm__("eg_det_ctx_swap");
extern "C" void eg_det_fiber_trampoline() __asm__("eg_det_fiber_trampoline");
#if defined(__APPLE__)
#define EG_DET_ASM_FUNC(name) ".globl " name "\n.weak_definition " name "\n.private_extern " name "\n.p2align 2\n" name ":\n"
#else
#define EG_DET_ASM_FUNC(name) ".weak " name "\n.hidden " name "\n.type " name ", %function\n.p2align 2\n" name ":\n"
#endif
__asm__(
    ".text\n"
    EG_DET_ASM_FUNC("eg_det_ctx_swap")
    "stp x19, x20, [x0, #0]\n"
    "stp x21, x22, [x0, #16]\n"
    "stp x23, x24, [x0, #32]\n"
    "stp x25, x26, [x0, #48]\n"
    "stp x27, x28, [x0, #64]\n"
    "stp x29, x30, [x0, #80]\n"
    "mov x2, sp\n"
    "str x2, [x0, #96]\n"
    "stp d8, d9, [x0, #104]\n"
    "stp d10, d11, [x0, #120]\n"
    "stp d12, d13, [x0, #136]\n"
    "stp d14, d15, [x0, #152]\n"
    "ldp x19, x20, [x1, #0]\n"
    "ldp x21, x22, [x1, #16]\n"
    "ldp x23, x24, [x1, #32]\n"
    "ldp x25, x26, [x1, #48]\n"
    "ldp x27, x28, [x1, #64]\n"
    "ldp x29, x30, [x1, #80]\n"
    "ldr x2, [x1, #96]\n"
    "mov sp, x2\n"
    "ldp d8, d9, [x1, #104]\n"
    "ldp d10, d11, [x1, #120]\n"
    "ldp d12, d13, [x1, #136]\n"
    "ldp d14, d15, [x1, #152]\n"
    "ret\n"
    EG_DET_ASM_FUNC("eg_det_fiber_trampoline")
    "mov x0, x20\n"
    "blr x19\n"
    "brk #0\n");
#undef EG_DET_ASM_FUNC
#elif defined(__x86_64__)
extern "C" void eg_det_ctx_swap(eg_det_ctx* from, const eg_det_ctx* to) __asm__("eg_det_ctx_swap");
extern "C" void eg_det_fiber_trampoline() __asm__("eg_det_fiber_trampoline");
#if defined(__APPLE__)
#define EG_DET_ASM_FUNC(name) ".globl " name "\n.weak_definition " name "\n.private_extern " name "\n.p2align 4\n" name ":\n"
#else
#define EG_DET_ASM_FUNC(name) ".weak " name "\n.hidden " name "\n.type " name ", @function\n.p2align 4\n" name ":\n"
#endif
__asm__(
    ".text\n"
    EG_DET_ASM_FUNC("eg_det_ctx_swap")
    "movq %rbx, 0(%rdi)\n"
    "movq %rbp, 8(%rdi)\n"
    "movq %r12, 16(%rdi)\n"
    "movq %r13, 24(%rdi)\n"
    "movq %r14, 32(%rdi)\n"
    "movq %r15, 40(%rdi)\n"
    "movq (%rsp), %rax\n"
    "movq %rax, 56(%rdi)\n"
    "leaq 8(%rsp), %rax\n"
    "movq %rax, 48(%rdi)\n"
    "movq 0(%rsi), %rbx\n"
    "movq 8(%rsi), %rbp\n"
    "movq 16(%rsi), %r12\n"
    "movq 24(%rsi), %r13\n"
    "movq 32(%rsi), %r14\n"
    "movq 40(%rsi), %r15\n"
    "movq 48(%rsi), %rsp\n"
    "jmpq *56(%rsi)\n"
    EG_DET_ASM_FUNC("eg_det_fiber_trampoline")
    "movq %r13, %rdi\n"
    "callq *%r12\n"
    "ud2\n");
#undef EG_DET_ASM_FUNC
#else
#error "detsched.h requires arm64 or x86_64"
#endif

// --- Guard-paged fiber stack -----------------------------------------------

#if defined(MAP_ANONYMOUS)
#define EG_DET_MAP_ANON MAP_ANONYMOUS
#elif defined(MAP_ANON)
#define EG_DET_MAP_ANON MAP_ANON
#else
#error "detsched.h requires MAP_ANONYMOUS or MAP_ANON"
#endif

static constexpr size_t EG_DET_FIBER_STACK_BYTES = 65536;

struct eg_det_fiber_stack {
    uint8_t* mapping_ = nullptr;
    size_t mapping_size_ = 0;
    uint8_t* bottom_ = nullptr;
    size_t usable_size_ = 0;

    eg_det_fiber_stack() = default;
    explicit eg_det_fiber_stack(size_t min_bytes) { allocate(min_bytes); }
    ~eg_det_fiber_stack() { release(); }
    eg_det_fiber_stack(const eg_det_fiber_stack&) = delete;
    eg_det_fiber_stack& operator=(const eg_det_fiber_stack&) = delete;
    eg_det_fiber_stack(eg_det_fiber_stack&& o) noexcept
        : mapping_(o.mapping_), mapping_size_(o.mapping_size_),
          bottom_(o.bottom_), usable_size_(o.usable_size_) {
        o.mapping_ = nullptr;
        o.mapping_size_ = 0;
        o.bottom_ = nullptr;
        o.usable_size_ = 0;
    }
    eg_det_fiber_stack& operator=(eg_det_fiber_stack&& o) noexcept {
        if (this != &o) {
            release();
            mapping_ = o.mapping_;
            mapping_size_ = o.mapping_size_;
            bottom_ = o.bottom_;
            usable_size_ = o.usable_size_;
            o.mapping_ = nullptr;
            o.mapping_size_ = 0;
            o.bottom_ = nullptr;
            o.usable_size_ = 0;
        }
        return *this;
    }

    void allocate(size_t min_bytes) {
        release();
        long ps = ::sysconf(_SC_PAGESIZE);
        const size_t page = (ps > 0) ? static_cast<size_t>(ps) : 4096u;
        const size_t usable = ((min_bytes + page - 1) / page) * page;
        const size_t total = usable + 2 * page;  // bottom + top PROT_NONE guard pages
        void* p = ::mmap(nullptr, total, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | EG_DET_MAP_ANON, -1, 0);
        if (p == MAP_FAILED) std::abort();
        auto* base = static_cast<uint8_t*>(p);
        if (::mprotect(base, page, PROT_NONE) != 0 ||
            ::mprotect(base + page + usable, page, PROT_NONE) != 0) {
            ::munmap(base, total);
            std::abort();
        }
        mapping_ = base;
        mapping_size_ = total;
        bottom_ = base + page;
        usable_size_ = usable;
    }

    void unpoison() const {
#ifdef EG_DET_ASAN
        if (bottom_ && usable_size_ > 0) {
            __asan_unpoison_memory_region(bottom_, usable_size_);
        }
#endif
    }

    void release() {
        if (mapping_) {
            unpoison();
            ::munmap(mapping_, mapping_size_);
            mapping_ = nullptr;
            mapping_size_ = 0;
            bottom_ = nullptr;
            usable_size_ = 0;
        }
    }

    uint8_t* bottom() const { return bottom_; }
    uint8_t* top() const { return bottom_ + usable_size_; }
    size_t size() const { return usable_size_; }
    explicit operator bool() const { return bottom_ != nullptr; }
};

// --- Runtime types & state -------------------------------------------------

enum eg_det_status : uint32_t {
    EG_DET_STATUS_OK = 0,
    EG_DET_STATUS_DEADLOCK = 1,
    EG_DET_STATUS_HANG = 2,
    EG_DET_STATUS_TRAP = 3,
    EG_DET_STATUS_INVALID = 4,
    EG_DET_STATUS_SPIN_STUCK = 5,
};

enum eg_det_hazard_kind : uint32_t {
    EG_DET_HAZARD_GLOBAL_RACE = 1,
    EG_DET_HAZARD_SHARED_RACE = 2,
    EG_DET_HAZARD_DEADLOCK = 3,
    EG_DET_HAZARD_SPIN_STUCK = 4,
};

enum eg_det_conflict_kind : uint32_t {
    EG_DET_CONFLICT_RAW = 1,
    EG_DET_CONFLICT_WAR = 2,
    EG_DET_CONFLICT_WAW = 3,
};

enum eg_det_block_reason : uint32_t {
    EG_DET_BLOCK_NONE = 0,
    EG_DET_BLOCK_SYNC = 1,
    EG_DET_BLOCK_GRID = 2,
    EG_DET_BLOCK_SPIN = 3,
    EG_DET_BLOCK_WATCH = 4,
};

static constexpr uint32_t EG_DET_WATCH_THRESHOLD = 16;
static constexpr uint32_t EG_DET_WATCH_PROBE_POLLS = 2048;
static constexpr size_t EG_DET_WATCH_STATE_RING = 64;

struct eg_det_hazard {
    uint32_t kind = 0;
    uint32_t block_a = 0;
    uint32_t fiber_a = 0;
    uint32_t block_b = 0;
    uint32_t fiber_b = 0;
    uint32_t site_a = 0;
    uint32_t site_b = 0;
    uint32_t conflict_kind = 0;
    std::string detail;
};

struct eg_det_tape {
    const uint8_t* data = nullptr;
    size_t len = 0;
    size_t pos = 0;
    bool overrun = false;
    bool seed_mode = false;
    uint64_t rng = 0;

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    void reset_tape(const uint8_t* p, size_t n) {
        data = p;
        len = n;
        pos = 0;
        overrun = false;
        seed_mode = false;
        rng = 0;
    }

    void reset_seed(uint64_t s) {
        data = nullptr;
        len = 0;
        pos = 0;
        overrun = false;
        seed_mode = true;
        rng = s ? s : 0x9e3779b97f4a7c15ull;
    }

    uint8_t next_byte() {
        if (seed_mode) {
            return static_cast<uint8_t>(splitmix64(rng) & 0xffu);
        }
        if (pos >= len) {
            overrun = true;
            return 0;
        }
        return data[pos++];
    }
};

struct eg_det_access {
    int fiber = -1;
    int block = -1;
    uint32_t site = 0;
    uint32_t tick = 0;
    bool is_atomic = false;
    int scope = cuda::thread_scope_thread;
    uintptr_t base = 0;
    size_t size = 0;
};

struct eg_det_rel_clock {
    // Release clocks bound to the exact atomic (base, size) that established
    // the current release sequence. Under PTX, acquire/release synchronization
    // requires complete overlap (same base and byte size).
    // - gpu: releases at .gpu/.sys scope (visible to .gpu/.sys acquires in any block).
    // - cta: per-CTA release clocks keyed by origin linear_block (visible only to
    //   acquires executing in the same block; populated by both .cta and .gpu/.sys releases).
    uintptr_t base = 0;
    size_t size = 0;
    std::vector<uint32_t> gpu;
    std::vector<std::pair<int, std::vector<uint32_t>>> cta;

    void clear() {
        base = 0;
        size = 0;
        gpu.clear();
        cta.clear();
    }

    const std::vector<uint32_t>* find_cta(int blk) const {
        for (const auto& kv : cta) {
            if (kv.first == blk) return &kv.second;
        }
        return nullptr;
    }

    std::vector<uint32_t>& cta_for(int blk) {
        for (auto& kv : cta) {
            if (kv.first == blk) return kv.second;
        }
        cta.emplace_back(blk, std::vector<uint32_t>{});
        return cta.back().second;
    }
};

struct eg_det_shadow_byte {
    bool has_write = false;
    eg_det_access last_write;
    std::vector<eg_det_access> reads;
};

// 4-byte aligned shadow bucket with 4 independent per-byte race lanes plus a
// word-level release clock for aligned >=4B atomics. Partial-word (<4B or
// unaligned) atomic releases or partial overwrites lazily demote only that
// word to 4 per-byte release clocks so subword and mixed-size semantics stay
// exact without 4x/8x VC duplication on 32-bit/64-bit atomics.
struct eg_det_shadow_word {
    eg_det_shadow_byte lanes[4];
    eg_det_rel_clock rel;
    std::unique_ptr<std::array<eg_det_rel_clock, 4>> subword_rel;

    void demote_rel_to_subword() {
        if (subword_rel) return;
        subword_rel = std::make_unique<std::array<eg_det_rel_clock, 4>>();
        if (rel.base != 0) {
            (*subword_rel)[0] = std::move(rel);
            for (size_t i = 1; i < 4; ++i) {
                (*subword_rel)[i].base = (*subword_rel)[0].base;
                (*subword_rel)[i].size = (*subword_rel)[0].size;
            }
            rel.clear();
        }
    }

    bool rel_slice_matches(size_t lane_beg, size_t lane_end, uintptr_t base, size_t sz) const {
        if (!subword_rel) {
            return rel.base == base && rel.size == sz;
        }
        for (size_t lane = lane_beg; lane < lane_end; ++lane) {
            const eg_det_rel_clock& rc = (*subword_rel)[lane];
            if (rc.base != base || rc.size != sz) return false;
        }
        return true;
    }

    void clear_rel_slice(size_t lane_beg, size_t lane_end) {
        if (lane_beg == 0 && lane_end == 4) {
            rel.clear();
            subword_rel.reset();
            return;
        }
        if (!subword_rel && rel.base == 0) return;
        demote_rel_to_subword();
        for (size_t lane = lane_beg; lane < lane_end; ++lane) {
            (*subword_rel)[lane].clear();
        }
    }

    void stamp_rel_tag(size_t lane_beg, size_t lane_end, uintptr_t base, size_t sz) {
        if (lane_beg == 0 && lane_end == 4 && !subword_rel) {
            rel.base = base;
            rel.size = sz;
            return;
        }
        demote_rel_to_subword();
        for (size_t lane = lane_beg; lane < lane_end; ++lane) {
            (*subword_rel)[lane].base = base;
            (*subword_rel)[lane].size = sz;
        }
    }

    eg_det_rel_clock& primary_rel_for(size_t lane_beg, size_t lane_end) {
        if (lane_beg == 0 && lane_end == 4 && !subword_rel) {
            return rel;
        }
        demote_rel_to_subword();
        return (*subword_rel)[lane_beg];
    }

    const eg_det_rel_clock& primary_rel_const(size_t lane_beg) const {
        if (!subword_rel) return rel;
        return (*subword_rel)[lane_beg];
    }
};

struct eg_det_block_state {
    bool active = false;
    int linear_id = 0;
    dim3 bidx;
    int nthreads = 0;
    int live_threads = 0;
    int sync_arrived = 0;
    std::vector<int> sync_waiters;
    std::vector<int> fids;
    std::vector<uint8_t> smem;
    size_t smem_req = 0;
    std::unordered_map<std::string, std::vector<uint8_t>> keyed_smem;
};

struct eg_det_fiber {
    int id = 0;
    int block_idx = 0;  // resident slot index in rt->blocks
    int linear_block = 0;
    int tid_in_block = 0;
    dim3 bidx;
    dim3 tidx;
    bool started = false;
    bool done = false;
    bool blocked = false;
    eg_det_block_reason block_reason = EG_DET_BLOCK_NONE;
    bool (*spin_pred_fn)(void*) = nullptr;
    void* spin_pred_ctx = nullptr;
    uintptr_t watch_addr = 0;
    size_t watch_bytes = 0;
    uint32_t watch_site = 0;
    uint64_t watch_val = 0;
    uint32_t watch_streak = 0;
    eg_det_ctx ctx;
    eg_det_fiber_stack stack;
    void* fake_stack = nullptr;
    std::vector<uint32_t> vc;
    // Scope-separated pending clocks for fence + relaxed-atomic patterns:
    // - pending_acq_vc_cta: stashed from same-CTA releases; promoted by .cta or .gpu/.sys acquire fence.
    // - pending_acq_vc_gpu: stashed from .gpu/.sys releases via .gpu/.sys relaxed reads;
    //   promoted ONLY by .gpu/.sys acquire fence (never by .cta fence).
    // - pending_rel_vc_cta: snapshotted by .cta or .gpu/.sys release fence.
    // - pending_rel_vc_gpu: snapshotted ONLY by .gpu/.sys release fence.
    std::vector<uint32_t> pending_acq_vc_cta;
    std::vector<uint32_t> pending_acq_vc_gpu;
    std::vector<uint32_t> pending_rel_vc_cta;
    std::vector<uint32_t> pending_rel_vc_gpu;
    bool has_pending_acq_cta = false;
    bool has_pending_acq_gpu = false;
    bool has_pending_rel_cta = false;
    bool has_pending_rel_gpu = false;
};

struct eg_det_runtime {
    dim3 grid;
    dim3 block;
    unsigned sm_count = 48;
    unsigned blocks_per_sm = 1;
    size_t shared_bytes = 0;
    uint64_t max_steps = 200000;
    bool record_l2 = true;
    uint64_t now_ns = 0;
    bool frozen_clock = false;

    eg_det_tape tape;
    eg_det_status status = EG_DET_STATUS_OK;
    uint64_t steps = 0;
    uint64_t schedule_hash = 0xcbf29ce484222325ull;

    dim3 cur_blockIdx;
    dim3 cur_threadIdx;
    dim3 cur_gridDim;
    dim3 cur_blockDim;

    int cur_fiber = -1;
    int total_grid_fibers = 0;
    int grid_live_fibers = 0;
    bool grid_sync_oversubscribed = false;
    int grid_sync_arrived = 0;
    std::vector<int> grid_sync_waiters;
    std::vector<int> spin_waiters;
    std::vector<int> watch_waiters;
    int finished_block_slot = -1;
    bool spin_dirty = false;
    bool watch_dirty = false;
    bool in_pred_check = false;
    bool in_pred_commit = false;
    bool watch_probing = false;
    int watch_probe_fiber = -1;
    uintptr_t watch_probe_addr = 0;
    size_t watch_probe_bytes = 0;
    uint32_t watch_probe_site = 0;
    uint64_t watch_probe_val = 0;
    uint32_t watch_probe_polls = 0;
    bool watch_probe_escaped = false;
    uint32_t last_sched_site = 0;
    bool spin_suspected = false;

    const char* diagnostic() const {
        if (spin_suspected && status != EG_DET_STATUS_SPIN_STUCK) {
            return "spin suspected (M-poll heuristic)";
        }
        return "";
    }

    eg_det_ctx sched_ctx;
    void* sched_fake_stack = nullptr;
    const void* sched_stack_bottom = nullptr;
    size_t sched_stack_size = 0;

    std::function<void()> body;
    std::vector<eg_det_block_state> blocks;
    std::vector<std::unique_ptr<eg_det_fiber>> fibers;
    std::vector<eg_det_fiber_stack> stack_pool;
    std::vector<int> runnable;

    std::unordered_map<uintptr_t, eg_det_shadow_word> shadow;
    std::vector<eg_det_hazard> hazards;
    std::unordered_map<uint64_t, bool> hazard_dedup;

    // Fixed-size L2 counter array, reset per input.
    std::array<uint8_t, EG_DET_L2_SIZE> l2{};
    bool abort_wave = false;
};

eg_det_runtime* eg_det_rt = nullptr;
dim3 blockIdx;
dim3 threadIdx;
dim3 gridDim;
dim3 blockDim;

// --- L1 / L2 coverage bridge -----------------------------------------------

#if defined(EG_DET_LIBFUZZER)
extern "C" void __sanitizer_cov_8bit_counters_init(uint8_t* start, uint8_t* stop);
extern "C" void __sanitizer_cov_pcs_init(const uintptr_t* pcs_beg, const uintptr_t* pcs_end);

static uint8_t eg_det_libfuzzer_l2[EG_DET_L2_SIZE];
static uintptr_t eg_det_libfuzzer_l2_pcs[2 * EG_DET_L2_SIZE];

__attribute__((constructor)) static void eg_det_register_l2_module() {
    const char* dis = std::getenv("EG_DET_DISABLE_L2");
    if (dis && std::strcmp(dis, "1") == 0) {
        return;
    }
    __sanitizer_cov_8bit_counters_init(eg_det_libfuzzer_l2, eg_det_libfuzzer_l2 + EG_DET_L2_SIZE);
    for (size_t i = 0; i < EG_DET_L2_SIZE; ++i) {
        eg_det_libfuzzer_l2_pcs[2 * i] = reinterpret_cast<uintptr_t>(&eg_det_libfuzzer_l2[i]);
        eg_det_libfuzzer_l2_pcs[2 * i + 1] = 0;
    }
    __sanitizer_cov_pcs_init(eg_det_libfuzzer_l2_pcs, eg_det_libfuzzer_l2_pcs + 2 * EG_DET_L2_SIZE);
}

inline void eg_det_sync_l2_to_libfuzzer(const std::array<uint8_t, EG_DET_L2_SIZE>& l2) {
    for (size_t i = 0; i < EG_DET_L2_SIZE; ++i) {
        if (l2[i] > eg_det_libfuzzer_l2[i]) {
            eg_det_libfuzzer_l2[i] = l2[i];
        }
    }
}

inline void eg_det_reset_l1() {}
inline size_t eg_det_l1_total() { return 0; }
inline void eg_det_copy_l1(std::vector<uint8_t>& out) { out.clear(); }

#else  // Route E / standalone worker

static std::vector<std::pair<uint8_t*, uint8_t*>>& eg_det_l1_regions() {
    static std::vector<std::pair<uint8_t*, uint8_t*>> regions;
    return regions;
}

extern "C" void __sanitizer_cov_8bit_counters_init(uint8_t* start, uint8_t* stop) {
    if (stop > start) {
        eg_det_l1_regions().push_back({start, stop});
    }
}

extern "C" void __sanitizer_cov_pcs_init(const uintptr_t* pcs_beg, const uintptr_t* pcs_end) {
    (void)pcs_beg;
    (void)pcs_end;
}

inline size_t eg_det_l1_total() {
    size_t n = 0;
    for (auto [s, e] : eg_det_l1_regions()) n += static_cast<size_t>(e - s);
    return n;
}

inline void eg_det_reset_l1() {
    for (auto [s, e] : eg_det_l1_regions()) {
        std::memset(s, 0, static_cast<size_t>(e - s));
    }
}

inline void eg_det_copy_l1(std::vector<uint8_t>& out) {
    out.resize(eg_det_l1_total());
    size_t off = 0;
    for (auto [s, e] : eg_det_l1_regions()) {
        const size_t n = static_cast<size_t>(e - s);
        std::memcpy(out.data() + off, s, n);
        off += n;
    }
}
#endif

// --- Vector clock & scope helpers ------------------------------------------

inline void eg_det_vc_join(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src) {
    if (src.size() > dst.size()) dst.resize(src.size(), 0);
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] > dst[i]) dst[i] = src[i];
    }
}

inline uint32_t eg_det_vc_get(const std::vector<uint32_t>& vc, int idx) {
    if (idx < 0 || static_cast<size_t>(idx) >= vc.size()) return 0;
    return vc[static_cast<size_t>(idx)];
}

inline bool eg_det_is_acquire(int mem_order) {
    return mem_order == cuda::memory_order_acquire ||
           mem_order == cuda::memory_order_acq_rel ||
           mem_order == cuda::memory_order_seq_cst;
}

inline bool eg_det_is_release(int mem_order) {
    return mem_order == cuda::memory_order_release ||
           mem_order == cuda::memory_order_acq_rel ||
           mem_order == cuda::memory_order_seq_cst;
}

inline bool eg_det_scope_is_cta_or_wider(int scope) {
    return scope == cuda::thread_scope_block ||
           scope == cuda::thread_scope_device ||
           scope == cuda::thread_scope_system;
}

inline bool eg_det_scope_is_gpu_or_wider(int scope) {
    return scope == cuda::thread_scope_device ||
           scope == cuda::thread_scope_system;
}

inline bool eg_det_scope_covers(int scope, int origin_block, int origin_fiber,
                                int target_block, int target_fiber) {
    if (origin_fiber == target_fiber) return true;
    switch (scope) {
        case cuda::thread_scope_block:
            return origin_block == target_block;
        case cuda::thread_scope_device:
        case cuda::thread_scope_system:
            return true;
        default:
            return false;
    }
}

inline bool eg_det_morally_strong(bool atomic_a, int scope_a, int block_a, int fiber_a,
                                  uintptr_t base_a, size_t size_a,
                                  bool atomic_b, int scope_b, int block_b, int fiber_b,
                                  uintptr_t base_b, size_t size_b) {
    if (!atomic_a || !atomic_b) return false;
    if (base_a != base_b || size_a != size_b) return false;
    return eg_det_scope_covers(scope_a, block_a, fiber_a, block_b, fiber_b) &&
           eg_det_scope_covers(scope_b, block_b, fiber_b, block_a, fiber_a);
}

inline const char* eg_det_scope_name(int scope) {
    switch (scope) {
        case cuda::thread_scope_thread: return ".thread";
        case cuda::thread_scope_block:  return ".cta";
        case cuda::thread_scope_device: return ".gpu";
        case cuda::thread_scope_system: return ".sys";
        default:                        return ".unknown";
    }
}

inline uint64_t eg_det_mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

inline void eg_det_bump_l2(eg_det_runtime* rt, uint32_t site_a, uint32_t site_b,
                           uint32_t conflict_kind, bool ordered, bool same_block,
                           uint32_t block_a, uint32_t block_b) {
    if (!rt || !rt->record_l2) return;
    uint64_t h = 0xcbf29ce484222325ull;
    h = eg_det_mix64(h, site_a);
    h = eg_det_mix64(h, site_b);
    uint64_t order = static_cast<uint64_t>(conflict_kind) |
                     (static_cast<uint64_t>(ordered ? 1u : 0u) << 3) |
                     (static_cast<uint64_t>(same_block ? 1u : 0u) << 4) |
                     (static_cast<uint64_t>(block_a & 0xffu) << 8) |
                     (static_cast<uint64_t>(block_b & 0xffu) << 16);
    h = eg_det_mix64(h, order);
    uint8_t& c = rt->l2[h % EG_DET_L2_SIZE];
    if (c < 255) ++c;
}

inline bool eg_det_is_smem_ptr(const eg_det_runtime* rt, const void* ptr) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (const auto& b : rt->blocks) {
        if (!b.active) continue;
        if (!b.smem.empty() && p >= b.smem.data() && p < b.smem.data() + b.smem.size()) {
            return true;
        }
        for (const auto& [k, v] : b.keyed_smem) {
            (void)k;
            if (!v.empty() && p >= v.data() && p < v.data() + v.size()) {
                return true;
            }
        }
    }
    return false;
}

inline void eg_det_record_hazard(eg_det_runtime* rt, uint32_t kind,
                                 uint32_t block_a, uint32_t fiber_a,
                                 uint32_t block_b, uint32_t fiber_b,
                                 uint32_t site_a, uint32_t site_b,
                                 uint32_t conflict_kind, const std::string& detail) {
    uint64_t key = eg_det_mix64(kind, site_a);
    key = eg_det_mix64(key, site_b);
    key = eg_det_mix64(key, (static_cast<uint64_t>(block_a) << 32) | block_b);
    key = eg_det_mix64(key, conflict_kind);
    if (rt->hazard_dedup.count(key)) return;
    rt->hazard_dedup[key] = true;
    rt->hazards.push_back(eg_det_hazard{
        kind, block_a, fiber_a, block_b, fiber_b, site_a, site_b, conflict_kind, detail,
    });
}

inline void eg_det_release_barrier(eg_det_runtime* rt, std::vector<int>& waiters, int skip_id) {
    std::vector<uint32_t> joined(static_cast<size_t>(rt->total_grid_fibers), 0);
    for (int wid : waiters) eg_det_vc_join(joined, rt->fibers[static_cast<size_t>(wid)]->vc);
    for (int wid : waiters) {
        eg_det_fiber* wf = rt->fibers[static_cast<size_t>(wid)].get();
        eg_det_vc_join(wf->vc, joined);
        wf->vc[static_cast<size_t>(wid)]++;
        if (wid != skip_id) {
            wf->blocked = false;
            wf->block_reason = EG_DET_BLOCK_NONE;
            rt->runnable.push_back(wid);
        }
    }
    waiters.clear();
}

inline bool eg_det_eval_pred_peek(eg_det_runtime* rt, eg_det_fiber* f,
                                  bool (*pred_fn)(void*), void* pred_ctx) {
    const int saved_fiber = rt->cur_fiber;
    const dim3 saved_bidx = blockIdx;
    const dim3 saved_tidx = threadIdx;
    const bool saved_check = rt->in_pred_check;

    rt->cur_fiber = f->id;
    blockIdx = f->bidx;
    threadIdx = f->tidx;
    rt->in_pred_check = true;
    const bool ok = pred_fn(pred_ctx);
    rt->in_pred_check = saved_check;
    rt->cur_fiber = saved_fiber;
    blockIdx = saved_bidx;
    threadIdx = saved_tidx;
    return ok;
}

inline void eg_det_eval_pred_commit(eg_det_runtime* rt, bool (*pred_fn)(void*), void* pred_ctx) {
    const bool saved_commit = rt->in_pred_commit;
    rt->in_pred_commit = true;
    (void)pred_fn(pred_ctx);
    rt->in_pred_commit = saved_commit;
}

inline int eg_det_check_spin_waiters(eg_det_runtime* rt) {
    int woke = 0;
    size_t keep = 0;
    for (size_t i = 0; i < rt->spin_waiters.size(); ++i) {
        const int wid = rt->spin_waiters[i];
        eg_det_fiber* wf = rt->fibers[static_cast<size_t>(wid)].get();
        if (!wf || wf->done || !wf->blocked || wf->block_reason != EG_DET_BLOCK_SPIN || !wf->spin_pred_fn) {
            continue;
        }
        if (eg_det_eval_pred_peek(rt, wf, wf->spin_pred_fn, wf->spin_pred_ctx)) {
            wf->blocked = false;
            wf->block_reason = EG_DET_BLOCK_NONE;
            wf->spin_pred_fn = nullptr;
            wf->spin_pred_ctx = nullptr;
            rt->runnable.push_back(wid);
            woke++;
        } else {
            rt->spin_waiters[keep++] = wid;
        }
    }
    rt->spin_waiters.resize(keep);
    return woke;
}

inline uint64_t eg_det_read_watch_val(const void* ptr, size_t bytes) {
    uint64_t v = 0;
    const size_t n = std::min<size_t>(bytes, sizeof(v));
    std::memcpy(&v, ptr, n);
    return v;
}

inline int eg_det_wake_watchers_for_write(eg_det_runtime* rt, uintptr_t w_beg, size_t w_bytes) {
    if (rt->watch_waiters.empty()) return 0;
    const uintptr_t w_end = w_beg + w_bytes;
    int woke = 0;
    size_t keep = 0;
    for (size_t i = 0; i < rt->watch_waiters.size(); ++i) {
        const int wid = rt->watch_waiters[i];
        eg_det_fiber* wf = rt->fibers[static_cast<size_t>(wid)].get();
        if (!wf || wf->done || !wf->blocked || wf->block_reason != EG_DET_BLOCK_WATCH) {
            continue;
        }
        const bool overlaps = (w_beg < wf->watch_addr + wf->watch_bytes) && (wf->watch_addr < w_end);
        if (overlaps &&
            eg_det_read_watch_val(reinterpret_cast<const void*>(wf->watch_addr), wf->watch_bytes) != wf->watch_val) {
            wf->blocked = false;
            wf->block_reason = EG_DET_BLOCK_NONE;
            wf->watch_streak = 0;
            rt->runnable.push_back(wid);
            woke++;
        } else {
            rt->watch_waiters[keep++] = wid;
        }
    }
    rt->watch_waiters.resize(keep);
    return woke;
}

inline int eg_det_check_watch_waiters(eg_det_runtime* rt) {
    if (rt->watch_waiters.empty()) return 0;
    int woke = 0;
    size_t keep = 0;
    for (size_t i = 0; i < rt->watch_waiters.size(); ++i) {
        const int wid = rt->watch_waiters[i];
        eg_det_fiber* wf = rt->fibers[static_cast<size_t>(wid)].get();
        if (!wf || wf->done || !wf->blocked || wf->block_reason != EG_DET_BLOCK_WATCH) {
            continue;
        }
        if (eg_det_read_watch_val(reinterpret_cast<const void*>(wf->watch_addr), wf->watch_bytes) != wf->watch_val) {
            wf->blocked = false;
            wf->block_reason = EG_DET_BLOCK_NONE;
            wf->watch_streak = 0;
            rt->runnable.push_back(wid);
            woke++;
        } else {
            rt->watch_waiters[keep++] = wid;
        }
    }
    rt->watch_waiters.resize(keep);
    return woke;
}

// --- ASan-safe fiber context switches --------------------------------------

#ifdef EG_DET_ASAN
#define EG_DET_NO_ASAN __attribute__((noinline, no_sanitize("address")))
#else
#define EG_DET_NO_ASAN __noinline__
#endif

struct eg_det_state_hash {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    bool valid = true;
    bool operator==(const eg_det_state_hash& o) const {
        return valid && o.valid && h1 == o.h1 && h2 == o.h2;
    }
};

// Hash raw bytes directly without lambdas or std::memcpy: a nested lambda does
// not inherit no_sanitize("address"), and std::memcpy can invoke __asan_memcpy
// (which checks ASan shadow bytes even inside a no_sanitize("address") caller).
EG_DET_NO_ASAN static void eg_det_hash_raw_bytes(uint64_t& h1, uint64_t& h2,
                                                 const uint8_t* p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint64_t w = static_cast<uint64_t>(p[i]) |
                           (static_cast<uint64_t>(p[i + 1]) << 8) |
                           (static_cast<uint64_t>(p[i + 2]) << 16) |
                           (static_cast<uint64_t>(p[i + 3]) << 24) |
                           (static_cast<uint64_t>(p[i + 4]) << 32) |
                           (static_cast<uint64_t>(p[i + 5]) << 40) |
                           (static_cast<uint64_t>(p[i + 6]) << 48) |
                           (static_cast<uint64_t>(p[i + 7]) << 56);
        h1 = (h1 ^ w) * 0x100000001b3ull;
        h2 = eg_det_mix64(h2, w ^ (static_cast<uint64_t>(i) * 0x517cc1b727220a95ull));
    }
    for (; i < n; ++i) {
        const uint64_t b = p[i];
        h1 = (h1 ^ b) * 0x100000001b3ull;
        h2 = eg_det_mix64(h2, b | (static_cast<uint64_t>(i) << 8));
    }
}

#ifdef EG_DET_ASAN
struct eg_det_addr_range {
    uintptr_t beg = 0;
    uintptr_t end = 0;
};

// Scan aligned pointer-sized words in [p, p + n) for pointers into ASan's
// fiber fake_stack (used by detect_stack_use_after_return=1). Returns false
// if more than cap unique fake-stack frames are discovered so the caller can
// conservatively decline cycle confirmation.
EG_DET_NO_ASAN static bool eg_det_scan_fake_frames(void* fake_stack, const uint8_t* p, size_t n,
                                                   eg_det_addr_range* frames, size_t& nframes,
                                                   size_t cap) {
    const uintptr_t addr_beg = reinterpret_cast<uintptr_t>(p);
    const uintptr_t addr_end = addr_beg + n;
    const uintptr_t aligned_beg = (addr_beg + 7u) & ~uintptr_t(7u);
    for (uintptr_t cur = aligned_beg; cur + sizeof(uintptr_t) <= addr_end; cur += sizeof(uintptr_t)) {
        const auto* bp = reinterpret_cast<const uint8_t*>(cur);
        const uint64_t w = static_cast<uint64_t>(bp[0]) |
                           (static_cast<uint64_t>(bp[1]) << 8) |
                           (static_cast<uint64_t>(bp[2]) << 16) |
                           (static_cast<uint64_t>(bp[3]) << 24) |
                           (static_cast<uint64_t>(bp[4]) << 32) |
                           (static_cast<uint64_t>(bp[5]) << 40) |
                           (static_cast<uint64_t>(bp[6]) << 48) |
                           (static_cast<uint64_t>(bp[7]) << 56);
        if (w < 4096u) continue;
        void* beg = nullptr;
        void* end = nullptr;
        if (__asan_addr_is_in_fake_stack(fake_stack,
                                         reinterpret_cast<void*>(static_cast<uintptr_t>(w)),
                                         &beg, &end) &&
            beg && end > beg) {
            const uintptr_t rb = reinterpret_cast<uintptr_t>(beg);
            const uintptr_t re = reinterpret_cast<uintptr_t>(end);
            bool dup = false;
            for (size_t k = 0; k < nframes; ++k) {
                if (frames[k].beg == rb && frames[k].end == re) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                if (nframes >= cap) return false;
                frames[nframes++] = eg_det_addr_range{rb, re};
            }
        }
    }
    return true;
}
#endif

// Hash the suspended fiber's architectural state: saved callee-saved registers
// (f->ctx), active stack bytes [sp, stack_top), and under ASan any reachable
// fake-stack frames (detect_stack_use_after_return=1). Uses no_sanitize("address")
// raw byte reads so scanning across ASan stack redzones is safe at all -O levels.
EG_DET_NO_ASAN static eg_det_state_hash eg_det_fiber_state_hash(const eg_det_fiber* f) {
    uint64_t h1 = 0xcbf29ce484222325ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;

    const auto* regs_bytes = reinterpret_cast<const uint8_t*>(f->ctx.regs);
    eg_det_hash_raw_bytes(h1, h2, regs_bytes, sizeof(f->ctx.regs));

#if defined(__aarch64__)
    const uintptr_t sp = static_cast<uintptr_t>(f->ctx.regs[12]);
#elif defined(__x86_64__)
    const uintptr_t sp = static_cast<uintptr_t>(f->ctx.regs[6]);
#else
    const uintptr_t sp = 0;
#endif
    const uintptr_t bot = reinterpret_cast<uintptr_t>(f->stack.bottom());
    const uintptr_t top = reinterpret_cast<uintptr_t>(f->stack.top());
    if (!f->stack || sp < bot || sp > top) {
        return eg_det_state_hash{0, 0, false};
    }
    const auto* stack_bytes = reinterpret_cast<const uint8_t*>(sp);
    const size_t stack_len = static_cast<size_t>(top - sp);
    eg_det_hash_raw_bytes(h1, h2, stack_bytes, stack_len);

#ifdef EG_DET_ASAN
    if (f->fake_stack != nullptr) {
        constexpr size_t kMaxFakeFrames = 64;
        eg_det_addr_range frames[kMaxFakeFrames];
        size_t nframes = 0;
        if (!eg_det_scan_fake_frames(f->fake_stack, regs_bytes, sizeof(f->ctx.regs),
                                     frames, nframes, kMaxFakeFrames) ||
            !eg_det_scan_fake_frames(f->fake_stack, stack_bytes, stack_len,
                                     frames, nframes, kMaxFakeFrames)) {
            return eg_det_state_hash{0, 0, false};
        }
        // Transitive walk for fake-stack frames reachable from other fake-stack frames.
        for (size_t idx = 0; idx < nframes; ++idx) {
            const auto* fp = reinterpret_cast<const uint8_t*>(frames[idx].beg);
            const size_t flen = static_cast<size_t>(frames[idx].end - frames[idx].beg);
            if (!eg_det_scan_fake_frames(f->fake_stack, fp, flen,
                                         frames, nframes, kMaxFakeFrames)) {
                return eg_det_state_hash{0, 0, false};
            }
        }
        // Canonical insertion sort by start address before hashing.
        for (size_t i = 1; i < nframes; ++i) {
            eg_det_addr_range key = frames[i];
            size_t j = i;
            while (j > 0 && frames[j - 1].beg > key.beg) {
                frames[j] = frames[j - 1];
                --j;
            }
            frames[j] = key;
        }
        for (size_t i = 0; i < nframes; ++i) {
            const size_t flen = static_cast<size_t>(frames[i].end - frames[i].beg);
            h1 = (h1 ^ static_cast<uint64_t>(frames[i].beg)) * 0x100000001b3ull;
            h2 = eg_det_mix64(h2, static_cast<uint64_t>(flen));
            eg_det_hash_raw_bytes(h1, h2, reinterpret_cast<const uint8_t*>(frames[i].beg), flen);
        }
    }
#endif

    return eg_det_state_hash{h1, h2, true};
}

EG_DET_NO_ASAN static void eg_det_switch_to_fiber(eg_det_runtime* rt, eg_det_fiber* nf) {
#ifdef EG_DET_ASAN
    __sanitizer_start_switch_fiber(&rt->sched_fake_stack, nf->stack.bottom(), nf->stack.size());
#endif
    eg_det_ctx_swap(&rt->sched_ctx, &nf->ctx);
#ifdef EG_DET_ASAN
    __sanitizer_finish_switch_fiber(rt->sched_fake_stack, nullptr, nullptr);
#endif
}

EG_DET_NO_ASAN static void eg_det_switch_to_scheduler(eg_det_runtime* rt) {
    eg_det_fiber* cur = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
#ifdef EG_DET_ASAN
    __sanitizer_start_switch_fiber(&cur->fake_stack, rt->sched_stack_bottom, rt->sched_stack_size);
#endif
    eg_det_ctx_swap(&cur->ctx, &rt->sched_ctx);
#ifdef EG_DET_ASAN
    __sanitizer_finish_switch_fiber(cur->fake_stack, nullptr, nullptr);
#endif
}

EG_DET_NO_ASAN static void eg_det_exit_to_scheduler(eg_det_runtime* rt) {
    eg_det_fiber* cur = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
#ifdef EG_DET_ASAN
    __sanitizer_start_switch_fiber(nullptr, rt->sched_stack_bottom, rt->sched_stack_size);
#endif
    eg_det_ctx_swap(&cur->ctx, &rt->sched_ctx);
}

__noinline__ static void eg_det_fiber_run(eg_det_runtime* rt) {
    // Mandatory entry yield before instruction 0 so the tape chooses which
    // block/fiber executes first.
    eg_det_sched_point_impl(0x00000001u);

    if (!rt->abort_wave) {
        rt->body();
    }

    // Fiber exit: release any block/grid barriers if live count drops, and signal
    // slot retirement back to the scheduler once the block's last thread exits.
    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    eg_det_block_state& blk = rt->blocks[static_cast<size_t>(f->block_idx)];
    blk.live_threads--;
    rt->grid_live_fibers--;
    f->done = true;

    if (blk.sync_arrived > 0 && blk.sync_arrived >= blk.live_threads) {
        eg_det_release_barrier(rt, blk.sync_waiters, -1);
        blk.sync_arrived = 0;
    }
    if (!rt->grid_sync_oversubscribed && rt->grid_sync_arrived > 0 &&
        rt->grid_sync_arrived >= rt->grid_live_fibers) {
        eg_det_release_barrier(rt, rt->grid_sync_waiters, -1);
        rt->grid_sync_arrived = 0;
    }
    if (blk.live_threads == 0) {
        rt->finished_block_slot = f->block_idx;
    }
}

EG_DET_NO_ASAN static void eg_det_fiber_entry(void* arg) {
    auto* rt = static_cast<eg_det_runtime*>(arg);
#ifdef EG_DET_ASAN
    const void* prev_bottom = nullptr;
    size_t prev_size = 0;
    __sanitizer_finish_switch_fiber(nullptr, &prev_bottom, &prev_size);
    if (prev_bottom) {
        rt->sched_stack_bottom = prev_bottom;
        rt->sched_stack_size = prev_size;
    }
#endif
    eg_det_fiber_run(rt);
    eg_det_exit_to_scheduler(rt);
}

inline void eg_det_init_fiber_ctx(eg_det_fiber* f, eg_det_runtime* rt) {
    f->ctx = eg_det_ctx{};
    uintptr_t top = reinterpret_cast<uintptr_t>(f->stack.top());
    top &= ~uintptr_t(15);
#if defined(__aarch64__)
    f->ctx.regs[0] = reinterpret_cast<uint64_t>(&eg_det_fiber_entry);       // x19
    f->ctx.regs[1] = reinterpret_cast<uint64_t>(rt);                        // x20
    f->ctx.regs[10] = 0;                                                    // x29 fp
    f->ctx.regs[11] = reinterpret_cast<uint64_t>(&eg_det_fiber_trampoline); // x30 lr
    f->ctx.regs[12] = static_cast<uint64_t>(top);                           // sp
#elif defined(__x86_64__)
    f->ctx.regs[1] = 0;                                                     // rbp
    f->ctx.regs[2] = reinterpret_cast<uint64_t>(&eg_det_fiber_entry);       // r12
    f->ctx.regs[3] = reinterpret_cast<uint64_t>(rt);                        // r13
    f->ctx.regs[6] = static_cast<uint64_t>(top);                            // rsp
    f->ctx.regs[7] = reinterpret_cast<uint64_t>(&eg_det_fiber_trampoline);  // rip
#endif
}

// --- Scheduler, barrier, fence, and memory-access runtime hooks ------------

// Prepare a fiber yield in its own noinline frame so sanitizer basic-block
// splits around rt->steps++ never leave a changing spill of rt->steps on the
// fiber stack when eg_det_switch_to_scheduler saves sp (even at -O0).
__noinline__ static bool eg_det_sched_prepare(eg_det_runtime* rt, uint32_t site) {
    if (rt->in_pred_check || rt->in_pred_commit) return false;
    if (rt->abort_wave) return true;
    rt->steps++;
    if (rt->steps > rt->max_steps) {
        rt->status = EG_DET_STATUS_HANG;
        rt->abort_wave = true;
        return true;
    }
    eg_det_fiber* cur = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    if (!cur->blocked && !cur->done) {
        rt->runnable.push_back(cur->id);
    }
    rt->last_sched_site = site;
    return true;
}

void eg_det_sched_point_impl(uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return;
    if (!eg_det_sched_prepare(rt, site)) return;
    eg_det_switch_to_scheduler(rt);
}

void eg_det_syncthreads_impl(uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return;
    eg_det_sched_point_impl(site);
    if (rt->abort_wave) return;

    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    eg_det_block_state& blk = rt->blocks[static_cast<size_t>(f->block_idx)];
    blk.sync_arrived++;
    blk.sync_waiters.push_back(f->id);
    if (blk.sync_arrived >= blk.live_threads) {
        eg_det_release_barrier(rt, blk.sync_waiters, f->id);
        blk.sync_arrived = 0;
        return;
    }
    f->blocked = true;
    f->block_reason = EG_DET_BLOCK_SYNC;
    eg_det_switch_to_scheduler(rt);
}

void eg_det_grid_sync_impl(uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return;
    eg_det_sched_point_impl(site);
    if (rt->abort_wave) return;

    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    rt->grid_sync_arrived++;
    rt->grid_sync_waiters.push_back(f->id);
    if (!rt->grid_sync_oversubscribed && rt->grid_sync_arrived >= rt->grid_live_fibers) {
        eg_det_release_barrier(rt, rt->grid_sync_waiters, f->id);
        rt->grid_sync_arrived = 0;
        return;
    }
    f->blocked = true;
    f->block_reason = EG_DET_BLOCK_GRID;
    eg_det_switch_to_scheduler(rt);
}

bool eg_det_spin_until_impl(bool (*pred_fn)(void*), void* pred_ctx, uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return pred_fn(pred_ctx);
    eg_det_sched_point_impl(site);
    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    for (;;) {
        if (rt->abort_wave) return false;
        if (eg_det_eval_pred_peek(rt, f, pred_fn, pred_ctx)) {
            // Perform one tracked commit evaluation (without yielding, advancing
            // steps, or consuming tape) so acquire/pending_acq VCs and shadow/L2
            // state reflect the satisfying read.
            eg_det_eval_pred_commit(rt, pred_fn, pred_ctx);
            return true;
        }
        f->blocked = true;
        f->block_reason = EG_DET_BLOCK_SPIN;
        f->spin_pred_fn = pred_fn;
        f->spin_pred_ctx = pred_ctx;
        rt->spin_waiters.push_back(f->id);
        eg_det_switch_to_scheduler(rt);
    }
}

void eg_det_fence_impl(int mem_order, int scope, uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return;
    eg_det_sched_point_impl(site);
    if (rt->abort_wave) return;
    if (!eg_det_scope_is_cta_or_wider(scope)) return;

    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    const bool is_gpu = eg_det_scope_is_gpu_or_wider(scope);

    // Acquire fence promotes pending relaxed-read release clocks at matching scope.
    if (eg_det_is_acquire(mem_order)) {
        if (f->has_pending_acq_cta) {
            eg_det_vc_join(f->vc, f->pending_acq_vc_cta);
        }
        if (is_gpu && f->has_pending_acq_gpu) {
            eg_det_vc_join(f->vc, f->pending_acq_vc_gpu);
        }
        f->vc[static_cast<size_t>(f->id)]++;
    }

    // Release fence snapshots this fiber's VC for subsequent relaxed atomic writes/RMWs.
    if (eg_det_is_release(mem_order)) {
        f->pending_rel_vc_cta = f->vc;
        f->has_pending_rel_cta = true;
        if (is_gpu) {
            f->pending_rel_vc_gpu = f->vc;
            f->has_pending_rel_gpu = true;
        }
        f->vc[static_cast<size_t>(f->id)]++;
    }
}

void eg_det_track_access_impl(const void* ptr, size_t bytes, bool is_read, bool is_write,
                              bool is_atomic, int mem_order, int scope, uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0 || !ptr || bytes == 0) return;
    if (rt->in_pred_check) return;
    if (is_write) {
        rt->spin_dirty = true;
    }
    eg_det_fiber* cur = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();

    const bool is_smem = eg_det_is_smem_ptr(rt, ptr);
    const uint32_t race_kind = is_smem ? EG_DET_HAZARD_SHARED_RACE : EG_DET_HAZARD_GLOBAL_RACE;
    const bool scope_cta = eg_det_scope_is_cta_or_wider(scope);
    const bool scope_gpu = eg_det_scope_is_gpu_or_wider(scope);

    const uintptr_t raw_beg = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t raw_end = raw_beg + bytes;
    const uintptr_t first_word = raw_beg & ~uintptr_t(3);

    // Deduplicate L2 conflict bumps across byte lanes of one multi-byte access
    // so an aligned multi-byte conflict counts once per distinct peer/site
    // while distinct overlapping subword peers still record separately.
    struct l2_dedup_key {
        int fiber;
        uint32_t site;
        uint32_t ckind;
        bool ordered;
    };
    constexpr size_t kL2DedupCap = 32;
    l2_dedup_key l2_seen[kL2DedupCap];
    size_t l2_seen_n = 0;
    auto bump_l2_once = [&](const eg_det_access& peer, uint32_t ckind, bool ordered) {
        for (size_t i = 0; i < l2_seen_n; ++i) {
            if (l2_seen[i].fiber == peer.fiber && l2_seen[i].site == peer.site &&
                l2_seen[i].ckind == ckind && l2_seen[i].ordered == ordered) {
                return;
            }
        }
        if (l2_seen_n < kL2DedupCap) {
            l2_seen[l2_seen_n++] = l2_dedup_key{peer.fiber, peer.site, ckind, ordered};
        }
        const bool same_blk = (peer.block == cur->linear_block);
        eg_det_bump_l2(rt, peer.site, site, ckind, ordered, same_blk,
                       static_cast<uint32_t>(peer.block), static_cast<uint32_t>(cur->linear_block));
    };

    // Resolve shadow buckets once (1 hash lookup for aligned 1/2/4-byte accesses).
    // std::unordered_map preserves element addresses across insertions.
    struct word_slice {
        eg_det_shadow_word* word;
        size_t lane_beg;
        size_t lane_end;
    };
    constexpr size_t kInlineWords = 8;
    word_slice inline_slices[kInlineWords];
    std::vector<word_slice> heap_slices;
    size_t num_slices = 0;
    for (uintptr_t word_addr = first_word; word_addr < raw_end; word_addr += 4u) {
        const size_t lane_beg = (raw_beg > word_addr) ? static_cast<size_t>(raw_beg - word_addr) : 0u;
        const uintptr_t word_lim = word_addr + 4u;
        const size_t lane_end = (raw_end < word_lim) ? static_cast<size_t>(raw_end - word_addr) : 4u;
        word_slice ws{&rt->shadow[word_addr], lane_beg, lane_end};
        if (heap_slices.empty() && num_slices < kInlineWords) {
            inline_slices[num_slices++] = ws;
        } else {
            if (heap_slices.empty()) {
                heap_slices.assign(inline_slices, inline_slices + num_slices);
            }
            heap_slices.push_back(ws);
        }
    }
    const word_slice* slices = heap_slices.empty() ? inline_slices : heap_slices.data();
    if (!heap_slices.empty()) {
        num_slices = heap_slices.size();
    }

    // Phase 1: Check RAW/WAW/WAR conflicts on every exact touched byte lane
    // against cur->vc before any acquire edge from this access updates cur->vc.
    for (size_t si = 0; si < num_slices; ++si) {
        eg_det_shadow_word& sw = *slices[si].word;
        for (size_t lane = slices[si].lane_beg; lane < slices[si].lane_end; ++lane) {
            const eg_det_shadow_byte& sb = sw.lanes[lane];

            // 1. Check conflict against prior write (RAW / WAW).
            if (sb.has_write && sb.last_write.fiber != cur->id) {
                const eg_det_access& pw = sb.last_write;
                const bool ordered = pw.tick <= eg_det_vc_get(cur->vc, pw.fiber);
                const uint32_t ckind = is_write ? EG_DET_CONFLICT_WAW : EG_DET_CONFLICT_RAW;
                bump_l2_once(pw, ckind, ordered);
                const bool strong = eg_det_morally_strong(
                    pw.is_atomic, pw.scope, pw.block, pw.fiber, pw.base, pw.size,
                    is_atomic, scope, cur->linear_block, cur->id, raw_beg, bytes);
                if (!ordered && !strong) {
                    char buf[224];
                    if (is_atomic && pw.is_atomic) {
                        if (pw.base != raw_beg || pw.size != bytes) {
                            std::snprintf(buf, sizeof(buf),
                                          "%s mixed-size atomic race (%zuB vs %zuB): block %d fiber %d vs block %d fiber %d",
                                          is_write ? "WAW" : "RAW", pw.size, bytes,
                                          pw.block, pw.fiber, cur->linear_block, cur->id);
                        } else {
                            std::snprintf(buf, sizeof(buf),
                                          "%s scope race (%s vs %s): block %d fiber %d vs block %d fiber %d",
                                          is_write ? "WAW" : "RAW", eg_det_scope_name(pw.scope),
                                          eg_det_scope_name(scope), pw.block, pw.fiber,
                                          cur->linear_block, cur->id);
                        }
                    } else {
                        std::snprintf(buf, sizeof(buf), "%s race: block %d fiber %d vs block %d fiber %d",
                                      is_write ? "WAW" : "RAW", pw.block, pw.fiber,
                                      cur->linear_block, cur->id);
                    }
                    eg_det_record_hazard(rt, race_kind,
                                         static_cast<uint32_t>(pw.block), static_cast<uint32_t>(pw.fiber),
                                         static_cast<uint32_t>(cur->linear_block), static_cast<uint32_t>(cur->id),
                                         pw.site, site, ckind, buf);
                }
            }

            // 2. If this is a write, check conflict against prior reads (WAR).
            if (is_write) {
                for (const eg_det_access& pr : sb.reads) {
                    if (pr.fiber == cur->id) continue;
                    const bool ordered = pr.tick <= eg_det_vc_get(cur->vc, pr.fiber);
                    bump_l2_once(pr, EG_DET_CONFLICT_WAR, ordered);
                    const bool strong = eg_det_morally_strong(
                        pr.is_atomic, pr.scope, pr.block, pr.fiber, pr.base, pr.size,
                        is_atomic, scope, cur->linear_block, cur->id, raw_beg, bytes);
                    if (!ordered && !strong) {
                        char buf[224];
                        if (is_atomic && pr.is_atomic) {
                            if (pr.base != raw_beg || pr.size != bytes) {
                                std::snprintf(buf, sizeof(buf),
                                              "WAR mixed-size atomic race (%zuB vs %zuB): block %d fiber %d vs block %d fiber %d",
                                              pr.size, bytes,
                                              pr.block, pr.fiber, cur->linear_block, cur->id);
                            } else {
                                std::snprintf(buf, sizeof(buf),
                                              "WAR scope race (%s vs %s): block %d fiber %d vs block %d fiber %d",
                                              eg_det_scope_name(pr.scope), eg_det_scope_name(scope),
                                              pr.block, pr.fiber, cur->linear_block, cur->id);
                            }
                        } else {
                            std::snprintf(buf, sizeof(buf), "WAR race: block %d fiber %d vs block %d fiber %d",
                                          pr.block, pr.fiber, cur->linear_block, cur->id);
                        }
                        eg_det_record_hazard(rt, race_kind,
                                             static_cast<uint32_t>(pr.block), static_cast<uint32_t>(pr.fiber),
                                             static_cast<uint32_t>(cur->linear_block), static_cast<uint32_t>(cur->id),
                                             pr.site, site, EG_DET_CONFLICT_WAR, buf);
                    }
                }
            }
        }
    }

    // Phase 2: Scope-aware atomic acquire / relaxed-read clocks across touched slices.
    // Under PTX, release/acquire synchronization requires complete overlap (every
    // touched byte must belong to a release sequence with the exact same base and size).
    bool bump_vc = false;
    bool all_lanes_match_rel = false;
    if (is_atomic && num_slices > 0) {
        all_lanes_match_rel = true;
        for (size_t si = 0; si < num_slices; ++si) {
            if (!slices[si].word->rel_slice_matches(slices[si].lane_beg, slices[si].lane_end, raw_beg, bytes)) {
                all_lanes_match_rel = false;
                break;
            }
        }
    }
    if (is_atomic && is_read && scope_cta && all_lanes_match_rel) {
        const eg_det_rel_clock& rc = slices[0].word->primary_rel_const(slices[0].lane_beg);
        const std::vector<uint32_t>* cta_vc = rc.find_cta(cur->linear_block);
        const bool has_cta = (cta_vc != nullptr && !cta_vc->empty());
        const bool has_gpu = (scope_gpu && !rc.gpu.empty());
        if (eg_det_is_acquire(mem_order)) {
            if (has_cta) {
                eg_det_vc_join(cur->vc, *cta_vc);
                bump_vc = true;
            }
            if (has_gpu) {
                eg_det_vc_join(cur->vc, rc.gpu);
                bump_vc = true;
            }
        } else {
            if (has_cta) {
                eg_det_vc_join(cur->pending_acq_vc_cta, *cta_vc);
                cur->has_pending_acq_cta = true;
            }
            if (has_gpu) {
                eg_det_vc_join(cur->pending_acq_vc_gpu, rc.gpu);
                cur->has_pending_acq_gpu = true;
            }
        }
    }

    // Phase 3: Atomic release clocks (stored once on the primary word/lane with
    // exact (base, size) tags across all touched slices) and per-byte shadow updates.
    if (is_atomic && is_write) {
        // A pure store or a mismatched/partially-overwritten RMW starts a fresh
        // release sequence; only a same-base, same-size RMW extends an existing one.
        if (!is_read || !all_lanes_match_rel) {
            for (size_t si = 0; si < num_slices; ++si) {
                slices[si].word->clear_rel_slice(slices[si].lane_beg, slices[si].lane_end);
            }
        }
        if (scope_cta) {
            bool wrote_rel = false;
            if (eg_det_is_release(mem_order)) {
                eg_det_rel_clock& primary = slices[0].word->primary_rel_for(slices[0].lane_beg, slices[0].lane_end);
                eg_det_vc_join(primary.cta_for(cur->linear_block), cur->vc);
                if (scope_gpu) {
                    eg_det_vc_join(primary.gpu, cur->vc);
                }
                bump_vc = true;
                wrote_rel = true;
            } else {
                if (cur->has_pending_rel_cta) {
                    eg_det_rel_clock& primary = slices[0].word->primary_rel_for(slices[0].lane_beg, slices[0].lane_end);
                    eg_det_vc_join(primary.cta_for(cur->linear_block), cur->pending_rel_vc_cta);
                    wrote_rel = true;
                }
                if (scope_gpu && cur->has_pending_rel_gpu) {
                    eg_det_rel_clock& primary = slices[0].word->primary_rel_for(slices[0].lane_beg, slices[0].lane_end);
                    eg_det_vc_join(primary.gpu, cur->pending_rel_vc_gpu);
                    wrote_rel = true;
                }
            }
            if (wrote_rel) {
                for (size_t si = 0; si < num_slices; ++si) {
                    slices[si].word->stamp_rel_tag(slices[si].lane_beg, slices[si].lane_end, raw_beg, bytes);
                }
            }
        }
    } else if (!is_atomic && is_write) {
        // Plain write overwrites any prior atomic release clock on touched bytes.
        for (size_t si = 0; si < num_slices; ++si) {
            slices[si].word->clear_rel_slice(slices[si].lane_beg, slices[si].lane_end);
        }
    }

    const eg_det_access acc{cur->id, cur->linear_block, site,
                            cur->vc[static_cast<size_t>(cur->id)], is_atomic, scope,
                            raw_beg, bytes};
    for (size_t si = 0; si < num_slices; ++si) {
        eg_det_shadow_word& sw = *slices[si].word;
        for (size_t lane = slices[si].lane_beg; lane < slices[si].lane_end; ++lane) {
            eg_det_shadow_byte& sb = sw.lanes[lane];

            if (is_write) {
                sb.has_write = true;
                sb.last_write = acc;
                sb.reads.erase(
                    std::remove_if(sb.reads.begin(), sb.reads.end(), [&](const eg_det_access& r) {
                        return r.fiber == cur->id || r.tick <= eg_det_vc_get(cur->vc, r.fiber);
                    }),
                    sb.reads.end());
            } else {
                bool updated = false;
                for (auto& r : sb.reads) {
                    if (r.fiber == cur->id) {
                        r = acc;
                        updated = true;
                        break;
                    }
                }
                if (!updated) sb.reads.push_back(acc);
            }
        }
    }

    if (bump_vc) {
        cur->vc[static_cast<size_t>(cur->id)]++;
    }
}

void* eg_det_dynamic_smem_impl() {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return nullptr;
    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    return rt->blocks[static_cast<size_t>(f->block_idx)].smem.data();
}

void* eg_det_keyed_smem_impl(const char* key, size_t bytes) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return nullptr;
    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    auto& m = rt->blocks[static_cast<size_t>(f->block_idx)].keyed_smem;
    auto it = m.find(key);
    if (it != m.end()) return it->second.data();
    auto& buf = m[key];
    buf.assign(bytes, 0xffu);
    return buf.data();
}

unsigned eg_det_sm_count_impl() {
    return eg_det_rt ? eg_det_rt->sm_count : 48u;
}

unsigned eg_det_smid_impl() {
    if (!eg_det_rt || eg_det_rt->cur_fiber < 0) return 0u;
    unsigned sm = eg_det_rt->sm_count ? eg_det_rt->sm_count : 1u;
    return static_cast<unsigned>(eg_det_rt->fibers[static_cast<size_t>(eg_det_rt->cur_fiber)]->linear_block) % sm;
}

uint64_t eg_det_globaltimer_impl(uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0) return 0;
    if (rt->in_pred_check || rt->in_pred_commit) return rt->now_ns;
    eg_det_sched_point_impl(site);
    if (rt->abort_wave) return rt->now_ns;
    if (rt->frozen_clock) {
        return rt->now_ns;
    }
    const uint8_t b = rt->tape.next_byte();
    const uint64_t delta = (b == 0) ? 1ull : (1ull << (b & 31u));
    rt->now_ns += delta;
    rt->schedule_hash = eg_det_mix64(rt->schedule_hash,
                                     rt->now_ns ^ (static_cast<uint64_t>(b) << 56));
    // Non-frozen clock progress means a timeout-bounded spin loop is advancing,
    // not stuck on unchanging state.
    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();
    f->watch_streak = 0;
    if (rt->watch_probing && f->id == rt->watch_probe_fiber) {
        rt->watch_probe_escaped = true;
    }
    return rt->now_ns;
}

void eg_det_watch_observe_impl(const void* ptr, size_t bytes, bool is_read,
                               bool value_changed, uint32_t site) {
    eg_det_runtime* rt = eg_det_rt;
    if (!rt || rt->cur_fiber < 0 || !ptr || bytes == 0) return;
    if (rt->in_pred_check || rt->in_pred_commit || rt->abort_wave) return;

    eg_det_fiber* f = rt->fibers[static_cast<size_t>(rt->cur_fiber)].get();

    // Value-changing writes reset streak, wake matching watch-parked fibers,
    // and mark an active probe as escaped.
    if (value_changed) {
        f->watch_streak = 0;
        rt->watch_dirty = true;
        if (rt->watch_probing && f->id == rt->watch_probe_fiber) {
            rt->watch_probe_escaped = true;
        }
        eg_det_wake_watchers_for_write(rt, reinterpret_cast<uintptr_t>(ptr), bytes);
        return;
    }

    // Pure stores that wrote the same value do not trigger read-poll parking.
    if (!is_read) {
        if (rt->watch_probing && f->id == rt->watch_probe_fiber) {
            rt->watch_probe_escaped = true;
        }
        return;
    }

    if (bytes > sizeof(uint64_t)) {
        if (rt->watch_probing && f->id == rt->watch_probe_fiber) {
            rt->watch_probe_escaped = true;
        }
        return;
    }

    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uint64_t val = eg_det_read_watch_val(ptr, bytes);

    if (rt->watch_probing && f->id == rt->watch_probe_fiber) {
        if (addr == rt->watch_probe_addr && bytes == rt->watch_probe_bytes &&
            site == rt->watch_probe_site && val == rt->watch_probe_val) {
            rt->watch_probe_polls++;
        } else {
            rt->watch_probe_escaped = true;
        }
        return;
    }

    if (addr == f->watch_addr && bytes == f->watch_bytes &&
        site == f->watch_site && val == f->watch_val) {
        f->watch_streak++;
    } else {
        f->watch_addr = addr;
        f->watch_bytes = bytes;
        f->watch_site = site;
        f->watch_val = val;
        f->watch_streak = 1;
    }

    if (f->watch_streak >= EG_DET_WATCH_THRESHOLD) {
        f->blocked = true;
        f->block_reason = EG_DET_BLOCK_WATCH;
        rt->watch_waiters.push_back(f->id);
        rt->last_sched_site = 0;
        eg_det_switch_to_scheduler(rt);
    }
}

// --- Per-block slot management & deterministic launch runner ---------------

inline void eg_det_retire_block(eg_det_runtime& rt, int slot) {
    eg_det_block_state& bs = rt.blocks[static_cast<size_t>(slot)];
    if (!bs.active) return;

    // Check dynamic shared-memory guard tail before reusing this resident slot.
    if (rt.status == EG_DET_STATUS_OK && rt.shared_bytes > 0) {
        for (size_t i = bs.smem_req; i < bs.smem.size(); ++i) {
            if (bs.smem[i] != 0xffu) {
                rt.status = EG_DET_STATUS_TRAP;
                rt.abort_wave = true;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "block %d wrote dynamic smem byte %zu past size %zu",
                              bs.linear_id, i, bs.smem_req);
                eg_det_record_hazard(&rt, EG_DET_HAZARD_SHARED_RACE,
                                     static_cast<uint32_t>(bs.linear_id), 0, 0, 0, 0, 0, 0, buf);
                break;
            }
        }
    }

    // Purge this block's block-local shared-memory shadow entries before heap reuse,
    // leaving all global-memory shadow entries intact across slot refills.
    if (!rt.shadow.empty()) {
        const uintptr_t s_beg = bs.smem.empty() ? 0 : reinterpret_cast<uintptr_t>(bs.smem.data());
        const uintptr_t s_end = s_beg + bs.smem.size();
        for (auto it = rt.shadow.begin(); it != rt.shadow.end();) {
            const uintptr_t a = it->first;
            bool drop = (s_beg != s_end && a + 4u > s_beg && a < s_end);
            if (!drop) {
                for (const auto& [k, v] : bs.keyed_smem) {
                    (void)k;
                    if (!v.empty()) {
                        const uintptr_t kb = reinterpret_cast<uintptr_t>(v.data());
                        if (a + 4u > kb && a < kb + v.size()) {
                            drop = true;
                            break;
                        }
                    }
                }
            }
            it = drop ? rt.shadow.erase(it) : std::next(it);
        }
    }

    // Return finished fibers' stacks to stack_pool and release their VC storage.
    for (int fid : bs.fids) {
        eg_det_fiber* f = rt.fibers[static_cast<size_t>(fid)].get();
        if (f && f->stack && (!f->started || f->done)) {
            f->stack.unpoison();
            rt.stack_pool.push_back(std::move(f->stack));
        }
        if (f) {
            std::vector<uint32_t>().swap(f->vc);
            std::vector<uint32_t>().swap(f->pending_acq_vc_cta);
            std::vector<uint32_t>().swap(f->pending_acq_vc_gpu);
            std::vector<uint32_t>().swap(f->pending_rel_vc_cta);
            std::vector<uint32_t>().swap(f->pending_rel_vc_gpu);
        }
    }
    bs.active = false;
    bs.fids.clear();
    bs.sync_waiters.clear();
    bs.sync_arrived = 0;
    bs.keyed_smem.clear();
    bs.smem.clear();
}

inline void eg_det_launch_block_into_slot(eg_det_runtime& rt, int slot, long linear_b,
                                          dim3 grid, dim3 block, long nthreads,
                                          int total_grid_fibers, size_t smem_alloc) {
    const unsigned bx = static_cast<unsigned>(linear_b % grid.x);
    const unsigned by = static_cast<unsigned>((linear_b / grid.x) % grid.y);
    const unsigned bz = static_cast<unsigned>(linear_b / (grid.x * grid.y));
    eg_det_block_state& bs = rt.blocks[static_cast<size_t>(slot)];
    bs.active = true;
    bs.linear_id = static_cast<int>(linear_b);
    bs.bidx = dim3(bx, by, bz);
    bs.nthreads = static_cast<int>(nthreads);
    bs.live_threads = static_cast<int>(nthreads);
    bs.sync_arrived = 0;
    bs.sync_waiters.clear();
    bs.fids.clear();
    bs.fids.reserve(static_cast<size_t>(nthreads));
    bs.smem_req = rt.shared_bytes;
    bs.smem.assign(smem_alloc, 0xffu);
    bs.keyed_smem.clear();

    for (long ti = 0; ti < nthreads; ++ti) {
        const int fid = static_cast<int>(linear_b * nthreads + ti);
        const unsigned tx = static_cast<unsigned>(ti % block.x);
        const unsigned ty = static_cast<unsigned>((ti / block.x) % block.y);
        const unsigned tz = static_cast<unsigned>(ti / (block.x * block.y));
        auto f = std::make_unique<eg_det_fiber>();
        f->id = fid;
        f->block_idx = slot;
        f->linear_block = static_cast<int>(linear_b);
        f->tid_in_block = static_cast<int>(ti);
        f->bidx = bs.bidx;
        f->tidx = dim3(tx, ty, tz);
        if (!rt.stack_pool.empty()) {
            f->stack = std::move(rt.stack_pool.back());
            rt.stack_pool.pop_back();
        } else {
            f->stack.allocate(EG_DET_FIBER_STACK_BYTES);
        }
        f->vc.assign(static_cast<size_t>(total_grid_fibers), 0);
        f->vc[static_cast<size_t>(fid)] = 1;
        f->pending_acq_vc_cta.assign(static_cast<size_t>(total_grid_fibers), 0);
        f->pending_acq_vc_gpu.assign(static_cast<size_t>(total_grid_fibers), 0);
        eg_det_init_fiber_ctx(f.get(), &rt);
        bs.fids.push_back(fid);
        rt.runnable.push_back(fid);
        rt.fibers[static_cast<size_t>(fid)] = std::move(f);
    }
}

template <typename F>
inline eg_det_status eg_det_run_launch(eg_det_runtime& rt, dim3 grid, dim3 block, F&& body) {
    const long nblocks = static_cast<long>(grid.x) * grid.y * grid.z;
    const long nthreads = static_cast<long>(block.x) * block.y * block.z;
    if (nblocks <= 0 || nthreads <= 0 || nthreads > 1024 || nblocks > 4096) {
        rt.status = EG_DET_STATUS_INVALID;
        return rt.status;
    }

    const int total_grid_fibers = static_cast<int>(nblocks * nthreads);
    const long resident_cap = std::max<long>(1, static_cast<long>(rt.sm_count) *
                                                std::max<unsigned>(1u, rt.blocks_per_sm));
    const long initial_blocks = std::min<long>(resident_cap, nblocks);

    rt.grid = grid;
    rt.block = block;
    rt.cur_gridDim = grid;
    rt.cur_blockDim = block;
    gridDim = grid;
    blockDim = block;
    rt.status = EG_DET_STATUS_OK;
    rt.steps = 0;
    rt.now_ns = 0;
    rt.schedule_hash = 0xcbf29ce484222325ull;
    rt.total_grid_fibers = total_grid_fibers;
    rt.grid_live_fibers = total_grid_fibers;
    rt.grid_sync_oversubscribed = (nblocks > resident_cap);
    rt.grid_sync_arrived = 0;
    rt.grid_sync_waiters.clear();
    rt.spin_waiters.clear();
    rt.watch_waiters.clear();
    rt.finished_block_slot = -1;
    rt.spin_dirty = false;
    rt.watch_dirty = false;
    rt.in_pred_check = false;
    rt.in_pred_commit = false;
    rt.watch_probing = false;
    rt.watch_probe_fiber = -1;
    rt.watch_probe_escaped = false;
    rt.last_sched_site = 0;
    rt.spin_suspected = false;
    rt.shadow.clear();
    rt.hazards.clear();
    rt.hazard_dedup.clear();
    rt.l2.fill(0);
    rt.abort_wave = false;
    rt.body = std::forward<F>(body);

    rt.runnable.clear();
    rt.blocks.clear();
    rt.blocks.resize(static_cast<size_t>(initial_blocks));
    rt.fibers.clear();
    rt.fibers.resize(static_cast<size_t>(total_grid_fibers));

    eg_det_reset_l1();
    eg_det_rt = &rt;

    const size_t smem_alloc = std::max<size_t>(rt.shared_bytes, 4096) + 256;
    long next_block = 0;
    for (long slot = 0; slot < initial_blocks; ++slot) {
        eg_det_launch_block_into_slot(rt, static_cast<int>(slot), next_block++,
                                      grid, block, nthreads, total_grid_fibers, smem_alloc);
    }

    // Main cooperative scheduler loop (single OS thread) with per-block slot refill,
    // tier-1 spin-predicate re-checks, quiescence clock rule (b), and tier-2
    // watch-set spin-stuck recognition with counter-bounded M=2048 probe.
    int last_ran = -1;
    while (!rt.abort_wave) {
        if (!rt.spin_waiters.empty() && (rt.spin_dirty || rt.runnable.empty())) {
            rt.spin_dirty = false;
            eg_det_check_spin_waiters(&rt);
        }
        if (!rt.watch_waiters.empty() && (rt.watch_dirty || rt.runnable.empty())) {
            rt.watch_dirty = false;
            eg_det_check_watch_waiters(&rt);
        }
        if (rt.runnable.empty()) {
            // Clock rule (b): quiescence clock jump when all live fibers are blocked
            // and at least one is parked in EG_DET_BLOCK_SPIN.
            if (rt.grid_live_fibers > 0 && !rt.spin_waiters.empty() && !rt.frozen_clock) {
                constexpr uint64_t kMaxQuiescenceNs = 1ull << 40;
                uint64_t jump = 0;
                while (rt.runnable.empty() && !rt.spin_waiters.empty() && rt.now_ns < kMaxQuiescenceNs) {
                    jump = jump ? (jump * 2) : 1ull;
                    rt.now_ns += jump;
                    if (eg_det_check_spin_waiters(&rt) > 0) {
                        rt.schedule_hash = eg_det_mix64(rt.schedule_hash,
                                                        rt.now_ns ^ 0x51a1c10c00000000ull);
                        break;
                    }
                }
            }
        }
        // Tier-2 watch-set probe: before declaring spin_stuck, free-run each
        // watch-parked fiber for up to M=2048 additional watched polls while
        // checking whether its architectural state (f->ctx + [sp, stack_top))
        // forms a closed cycle. Any bounded retry loop (even for bounds >> M)
        // mutates its loop counter in regs/stack on every poll, so it never
        // confirms a cycle and resumes normally as DetOK (or DetHang on MaxSteps).
        if (rt.runnable.empty() && rt.grid_live_fibers > 0 && !rt.watch_waiters.empty()) {
            std::vector<int> candidates = rt.watch_waiters;
            bool any_escaped = false;
            for (int wid : candidates) {
                eg_det_fiber* wf = rt.fibers[static_cast<size_t>(wid)].get();
                if (!wf || wf->done || !wf->blocked || wf->block_reason != EG_DET_BLOCK_WATCH) {
                    continue;
                }
                // Remove wid from watch_waiters during probe.
                rt.watch_waiters.erase(
                    std::remove(rt.watch_waiters.begin(), rt.watch_waiters.end(), wid),
                    rt.watch_waiters.end());

                wf->blocked = false;
                wf->block_reason = EG_DET_BLOCK_NONE;
                wf->watch_streak = 0;

                rt.watch_probing = true;
                rt.watch_probe_fiber = wid;
                rt.watch_probe_addr = wf->watch_addr;
                rt.watch_probe_bytes = wf->watch_bytes;
                rt.watch_probe_site = wf->watch_site;
                rt.watch_probe_val = wf->watch_val;
                rt.watch_probe_polls = 0;
                rt.watch_probe_escaped = false;

                std::array<eg_det_state_hash, EG_DET_WATCH_STATE_RING> seen_states{};
                size_t seen_count = 0;
                size_t seen_idx = 0;
                uint32_t repeat_hits = 0;
                bool cycle_confirmed = false;

                uint32_t probe_steps = 0;
                constexpr uint32_t kMaxProbeSteps = 4u * EG_DET_WATCH_PROBE_POLLS;
                while (!rt.abort_wave && !rt.watch_probe_escaped && !cycle_confirmed &&
                       rt.watch_probe_polls < EG_DET_WATCH_PROBE_POLLS) {
                    rt.cur_fiber = wid;
                    rt.last_sched_site = 0;
                    blockIdx = wf->bidx;
                    threadIdx = wf->tidx;
                    gridDim = grid;
                    blockDim = block;
                    eg_det_switch_to_fiber(&rt, wf);
                    rt.cur_fiber = -1;
                    probe_steps++;

                    if (rt.finished_block_slot >= 0) {
                        const int slot = rt.finished_block_slot;
                        rt.finished_block_slot = -1;
                        eg_det_retire_block(rt, slot);
                        if (!rt.abort_wave && next_block < nblocks) {
                            eg_det_launch_block_into_slot(rt, slot, next_block++,
                                                          grid, block, nthreads, total_grid_fibers, smem_alloc);
                        }
                    }
                    if (!rt.spin_waiters.empty() && rt.spin_dirty) {
                        rt.spin_dirty = false;
                        eg_det_check_spin_waiters(&rt);
                    }
                    if (wf->done || wf->blocked) {
                        rt.watch_probe_escaped = true;
                        break;
                    }
                    // Check if any OTHER fiber became runnable (e.g. barrier wake, slot refill, watcher wake).
                    bool other_runnable = false;
                    for (int rid : rt.runnable) {
                        if (rid != wid) {
                            other_runnable = true;
                            break;
                        }
                    }
                    if (other_runnable || probe_steps >= kMaxProbeSteps) {
                        rt.watch_probe_escaped = true;
                        break;
                    }
                    // At the watched poll's sched point, hash (ctx + active stack [+ ASan fake frames])
                    // to distinguish a closed state cycle (true spin_stuck) from a live bounded loop.
                    if (!rt.abort_wave && !rt.watch_probe_escaped &&
                        rt.last_sched_site == rt.watch_probe_site) {
                        const eg_det_state_hash sh = eg_det_fiber_state_hash(wf);
                        if (!sh.valid) {
                            repeat_hits = 0;
                        } else {
                            bool matched = false;
                            if (rt.watch_probe_polls >= 1) {
                                for (size_t si = 0; si < seen_count; ++si) {
                                    if (seen_states[si] == sh) {
                                        matched = true;
                                        break;
                                    }
                                }
                            }
                            if (matched) {
                                repeat_hits++;
                                if (repeat_hits >= 2) {
                                    cycle_confirmed = true;
                                    break;
                                }
                            } else {
                                seen_states[seen_idx] = sh;
                                seen_idx = (seen_idx + 1) % EG_DET_WATCH_STATE_RING;
                                if (seen_count < EG_DET_WATCH_STATE_RING) seen_count++;
                                repeat_hits = 0;
                            }
                        }
                    }
                    if (!rt.watch_probe_escaped && !cycle_confirmed &&
                        rt.watch_probe_polls < EG_DET_WATCH_PROBE_POLLS) {
                        rt.runnable.erase(
                            std::remove(rt.runnable.begin(), rt.runnable.end(), wid),
                            rt.runnable.end());
                    }
                }

                rt.watch_probing = false;
                rt.watch_probe_fiber = -1;

                if (rt.abort_wave) {
                    any_escaped = true;
                    break;
                }
                // Only re-park as stuck if a closed architectural state cycle was
                // confirmed. If state kept changing across all M=2048 polls (e.g. a
                // bounded retry counter with max_retries > M), record a non-hazard
                // diagnostic note and release back to runnable.
                if (!cycle_confirmed) {
                    if (!rt.watch_probe_escaped && rt.watch_probe_polls >= EG_DET_WATCH_PROBE_POLLS) {
                        rt.spin_suspected = true;
                    }
                    wf->watch_streak = 0;
                    if (!wf->done && !wf->blocked &&
                        std::find(rt.runnable.begin(), rt.runnable.end(), wid) == rt.runnable.end()) {
                        rt.runnable.push_back(wid);
                    }
                    any_escaped = true;
                    break;
                }
                // Confirmed closed architectural state cycle: re-park in EG_DET_BLOCK_WATCH.
                rt.runnable.erase(
                    std::remove(rt.runnable.begin(), rt.runnable.end(), wid),
                    rt.runnable.end());
                wf->blocked = true;
                wf->block_reason = EG_DET_BLOCK_WATCH;
                wf->watch_streak = EG_DET_WATCH_THRESHOLD;
                rt.watch_waiters.push_back(wid);
            }
            if (any_escaped) {
                continue;
            }
        }
        if (rt.runnable.empty()) {
            if (rt.grid_live_fibers > 0) {
                int n_sync = 0, n_grid = 0, n_spin = 0, n_watch = 0;
                const int n_unlaunched = static_cast<int>((nblocks - next_block) * nthreads);
                for (const auto& f : rt.fibers) {
                    if (!f || f->done || !f->blocked) continue;
                    switch (f->block_reason) {
                        case EG_DET_BLOCK_SYNC:  n_sync++; break;
                        case EG_DET_BLOCK_GRID:  n_grid++; break;
                        case EG_DET_BLOCK_SPIN:  n_spin++; break;
                        case EG_DET_BLOCK_WATCH: n_watch++; break;
                        default: break;
                    }
                }
                char buf[224];
                // Structural deadlock (sync/grid/spin) ALWAYS outranks spin_stuck.
                // Reserve EG_DET_STATUS_SPIN_STUCK strictly for proved watch-only spins.
                if (n_watch > 0 && n_sync == 0 && n_grid == 0 && n_spin == 0) {
                    rt.status = EG_DET_STATUS_SPIN_STUCK;
                    std::snprintf(buf, sizeof(buf),
                                  "spin_stuck: %d live fibers (sync=%d grid=%d spin=%d watch=%d unlaunched=%d)",
                                  rt.grid_live_fibers, n_sync, n_grid, n_spin, n_watch, n_unlaunched);
                    eg_det_record_hazard(&rt, EG_DET_HAZARD_SPIN_STUCK, 0, 0, 0, 0, 0, 0, 0, buf);
                } else {
                    rt.status = EG_DET_STATUS_DEADLOCK;
                    std::snprintf(buf, sizeof(buf),
                                  "deadlock: %d live fibers (sync=%d grid=%d spin=%d watch=%d unlaunched=%d)",
                                  rt.grid_live_fibers, n_sync, n_grid, n_spin, n_watch, n_unlaunched);
                    eg_det_record_hazard(&rt, EG_DET_HAZARD_DEADLOCK, 0, 0, 0, 0, 0, 0, 0, buf);
                }
            }
            break;
        }

        size_t pick = 0;
        uint8_t b = 0;
        const size_t r = rt.runnable.size();
        if (r > 1) {
            b = rt.tape.next_byte();
            if (b == 0) {
                pick = 0;  // Canonical FIFO round-robin.
            } else if (b == 1 && last_ran >= 0 && rt.runnable.back() == last_ran) {
                pick = r - 1;  // Fast-forward: stay on the fiber that just yielded.
            } else {
                pick = static_cast<size_t>(b - 1) % r;  // Explicit runnable selection.
            }
        }

        const int next_id = rt.runnable[pick];
        rt.runnable.erase(rt.runnable.begin() + static_cast<std::ptrdiff_t>(pick));
        rt.schedule_hash = eg_det_mix64(
            rt.schedule_hash, static_cast<uint64_t>(next_id) | (static_cast<uint64_t>(b) << 32));
        last_ran = next_id;

        eg_det_fiber* nf = rt.fibers[static_cast<size_t>(next_id)].get();
        rt.cur_fiber = next_id;
        blockIdx = nf->bidx;
        threadIdx = nf->tidx;
        gridDim = grid;
        blockDim = block;
        nf->started = true;

        eg_det_switch_to_fiber(&rt, nf);
        rt.cur_fiber = -1;

        // Per-block slot refill: immediately retire a completed block on the scheduler
        // stack and launch the next unlaunched block into its resident slot.
        if (rt.finished_block_slot >= 0) {
            const int slot = rt.finished_block_slot;
            rt.finished_block_slot = -1;
            eg_det_retire_block(rt, slot);
            if (!rt.abort_wave && next_block < nblocks) {
                eg_det_launch_block_into_slot(rt, slot, next_block++,
                                              grid, block, nthreads, total_grid_fibers, smem_alloc);
            }
        }
    }

    // Retire any remaining active blocks (clean completion or abort) and return only
    // cleanly exited/unused stacks to stack_pool (abandoned fibers release via munmap).
    for (size_t slot = 0; slot < rt.blocks.size(); ++slot) {
        if (rt.blocks[slot].active) {
            eg_det_retire_block(rt, static_cast<int>(slot));
        }
    }
    rt.fibers.clear();
    rt.blocks.clear();
    rt.spin_waiters.clear();
    rt.watch_waiters.clear();
    rt.grid_sync_waiters.clear();

#if defined(EG_DET_LIBFUZZER)
    eg_det_sync_l2_to_libfuzzer(rt.l2);
#endif
    eg_det_rt = nullptr;
    return rt.status;
}

// --- Persistent pipe worker helpers (Route E) ------------------------------

#if defined(EG_DET_WORKER_TU)

inline bool eg_det_read_exact(FILE* f, void* buf, size_t n) {
    if (n == 0) return true;
    return std::fread(buf, 1, n, f) == n;
}

inline bool eg_det_write_exact(FILE* f, const void* buf, size_t n) {
    if (n == 0) return true;
    return std::fwrite(buf, 1, n, f) == n;
}

inline bool eg_det_read_u32(FILE* f, uint32_t& v) { return eg_det_read_exact(f, &v, 4); }
inline bool eg_det_read_u64(FILE* f, uint64_t& v) { return eg_det_read_exact(f, &v, 8); }
inline bool eg_det_write_u32(FILE* f, uint32_t v) { return eg_det_write_exact(f, &v, 4); }
inline bool eg_det_write_u64(FILE* f, uint64_t v) { return eg_det_write_exact(f, &v, 8); }

template <typename DispatchFn>
inline int eg_det_worker_main(uint32_t num_buffers, DispatchFn dispatch) {
    // Hello frame: "DET1" | l1_count | l2_count | num_buffers.
    const char hello[4] = {'D', 'E', 'T', '1'};
    if (!eg_det_write_exact(stdout, hello, 4) ||
        !eg_det_write_u32(stdout, static_cast<uint32_t>(eg_det_l1_total())) ||
        !eg_det_write_u32(stdout, static_cast<uint32_t>(EG_DET_L2_SIZE)) ||
        !eg_det_write_u32(stdout, num_buffers)) {
        return 1;
    }
    std::fflush(stdout);

    eg_det_runtime rt;
    std::vector<uint8_t> tape_buf;
    std::vector<uint64_t> scalars;
    std::vector<uint8_t> l1_out;

    for (;;) {
        char magic[4];
        if (!eg_det_read_exact(stdin, magic, 4)) {
            break;  // Clean EOF closes worker.
        }
        if (std::memcmp(magic, "REQ1", 4) != 0) {
            std::fprintf(stderr, "detsched worker: bad request magic\n");
            return 2;
        }
        uint32_t gx, gy, gz, bx, by, bz;
        uint32_t sm_count, blocks_per_sm, shared_bytes, max_steps;
        uint32_t mode, flags, tape_len, num_scalars, req_bufs;
        uint64_t seed;
        if (!eg_det_read_u32(stdin, gx) || !eg_det_read_u32(stdin, gy) || !eg_det_read_u32(stdin, gz) ||
            !eg_det_read_u32(stdin, bx) || !eg_det_read_u32(stdin, by) || !eg_det_read_u32(stdin, bz) ||
            !eg_det_read_u32(stdin, sm_count) || !eg_det_read_u32(stdin, blocks_per_sm) ||
            !eg_det_read_u32(stdin, shared_bytes) || !eg_det_read_u32(stdin, max_steps) ||
            !eg_det_read_u32(stdin, mode) || !eg_det_read_u64(stdin, seed) ||
            !eg_det_read_u32(stdin, flags) || !eg_det_read_u32(stdin, tape_len)) {
            return 2;
        }
        tape_buf.resize(tape_len);
        if (!eg_det_read_exact(stdin, tape_buf.data(), tape_len)) return 2;

        if (!eg_det_read_u32(stdin, num_scalars)) return 2;
        scalars.resize(num_scalars);
        for (uint32_t i = 0; i < num_scalars; ++i) {
            if (!eg_det_read_u64(stdin, scalars[i])) return 2;
        }

        if (!eg_det_read_u32(stdin, req_bufs)) return 2;
        // Allocate each request buffer fresh at exact byte size via std::malloc
        // so ASan catches 1-byte OOB even after larger prior requests.
        std::vector<eg_det_buf> bufs(req_bufs);
        for (uint32_t i = 0; i < req_bufs; ++i) {
            uint32_t blen = 0;
            if (!eg_det_read_u32(stdin, blen)) return 2;
            bufs[i].reset(blen);
            if (!eg_det_read_exact(stdin, bufs[i].data(), blen)) return 2;
        }

        rt.sm_count = sm_count ? sm_count : 48u;
        rt.blocks_per_sm = blocks_per_sm ? blocks_per_sm : 1u;
        rt.shared_bytes = shared_bytes;
        rt.max_steps = max_steps ? max_steps : 200000u;
        rt.record_l2 = (flags & 2u) != 0;
        rt.frozen_clock = (flags & 4u) != 0;
        if (mode == 1) {
            rt.tape.reset_seed(seed);
        } else {
            rt.tape.reset_tape(tape_buf.data(), tape_buf.size());
        }

        eg_det_status st = eg_det_run_launch(rt, dim3(gx, gy, gz), dim3(bx, by, bz), [&] {
            dispatch(bufs, scalars);
        });
        eg_det_copy_l1(l1_out);

        const char rsp[4] = {'R', 'S', 'P', '1'};
        const uint32_t rsp_flags =
            (rt.tape.overrun ? 1u : 0u) |
            ((rt.spin_suspected && st != EG_DET_STATUS_SPIN_STUCK) ? 2u : 0u);
        if (!eg_det_write_exact(stdout, rsp, 4) ||
            !eg_det_write_u32(stdout, static_cast<uint32_t>(st)) ||
            !eg_det_write_u32(stdout, static_cast<uint32_t>(rt.tape.pos)) ||
            !eg_det_write_u32(stdout, rsp_flags) ||
            !eg_det_write_u64(stdout, rt.schedule_hash) ||
            !eg_det_write_u64(stdout, rt.steps) ||
            !eg_det_write_u32(stdout, static_cast<uint32_t>(rt.hazards.size()))) {
            return 3;
        }
        for (const auto& h : rt.hazards) {
            if (!eg_det_write_u32(stdout, h.kind) ||
                !eg_det_write_u32(stdout, h.block_a) ||
                !eg_det_write_u32(stdout, h.fiber_a) ||
                !eg_det_write_u32(stdout, h.block_b) ||
                !eg_det_write_u32(stdout, h.fiber_b) ||
                !eg_det_write_u32(stdout, h.site_a) ||
                !eg_det_write_u32(stdout, h.site_b) ||
                !eg_det_write_u32(stdout, h.conflict_kind) ||
                !eg_det_write_u32(stdout, static_cast<uint32_t>(h.detail.size())) ||
                !eg_det_write_exact(stdout, h.detail.data(), h.detail.size())) {
                return 3;
            }
        }
        if (!eg_det_write_u32(stdout, static_cast<uint32_t>(l1_out.size())) ||
            !eg_det_write_exact(stdout, l1_out.data(), l1_out.size()) ||
            !eg_det_write_u32(stdout, static_cast<uint32_t>(rt.l2.size())) ||
            !eg_det_write_exact(stdout, rt.l2.data(), rt.l2.size()) ||
            !eg_det_write_u32(stdout, static_cast<uint32_t>(bufs.size()))) {
            return 3;
        }
        for (const auto& b : bufs) {
            if (!eg_det_write_u32(stdout, static_cast<uint32_t>(b.size())) ||
                !eg_det_write_exact(stdout, b.data(), b.size())) {
                return 3;
            }
        }
        std::fflush(stdout);
    }
    return 0;
}

#endif  // EG_DET_WORKER_TU
#endif  // !EG_DET_KERNEL_TU
