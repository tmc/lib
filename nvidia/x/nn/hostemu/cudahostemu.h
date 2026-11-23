// cudahostemu.h: host emulation of a CUDA kernel subset, for testing kernel
// text on a CPU with a C++20 compiler.
//
// Each CUDA thread is a std::thread. Blocks run one after another, except
// that the blocks of one thread-block cluster run at once. A function-local
// static stands in for __shared__ memory; all of them live in one linker
// section, which each block (each cluster, when clusters are used) starts
// with filled with 0xff bytes, NaN as FP32, BF16, F16 and E4M3, as is
// dynamic shared memory: a kernel that reads shared memory it did not write
// in that block reads NaN here, as it may read garbage on a GPU. Define
// EG_EMU_ZERO_SMEM to start from zeros instead. cudaMalloc memory starts
// as 0xff bytes for the same reason.
//
// Warp collectives (shuffles, ballot/any/all, ldmatrix, mma.sync) exchange
// operands through a per-warp buffer between two mask-aware barrier phases
// and follow the PTX ISA fragment layouts; disjoint sub-warp masks (such as
// 0xff << 8k) synchronize independently without deadlocking the rest of the
// warp. Named CTA barriers (eg_emu_bar_sync / bar_sync, ids 0..15) synchronize
// a multiple-of-32 thread subset and fail loudly on invalid counts or
// incomplete barriers. cp.async is modeled at its latest legal timing:
// issue fills the destination with 0xff and the data lands only when
// cp.async.wait_group retires its group. Hopper mbarriers and bulk copies
// (eg_emu_mbar_*, eg_emu_cp_async_bulk, eg_emu_cp_async_bulk_tensor_2d) are
// modeled as adversarially: a copy's data lands only when a wait observes
// its phase, and a satisfied wait returns only when no other thread of the
// block can run. wgmma (bf16, f16 and e4m3, with
// shared-A or register-A, K-major or MN-major, and no/32B/64B/128B swizzle)
// is modeled the same way once a thread calls eg_emu_wgmma_fence: the
// accumulator reads NaN, and shared memory is read, only at the
// wgmma.wait_group that retires the op. A thread that returns early drops
// out of its barriers, so early exit never deadlocks the emulation (on a
// GPU it is the kernel's responsibility). Warps may be partial.
//
// Clusters: run_cluster_grid, or eg_emu_launch_cluster, runs the blocks of
// each cluster at once. Static __shared__ storage is one object shared by
// those blocks, so per-block shared memory in a cluster kernel must come
// from MOE8_SHARED (or CUDAHOSTEMU_SHARED), which is per block and starts
// zeroed, or from dynamic shared memory. cooperative_groups::this_cluster()
// provides sync, block_rank, num_blocks and map_shared_rank for both.
//
// The runtime subset (cudaMalloc, cudaMemcpy, cudaMemset, streams,
// cudaGetLastError) works on host memory and completes synchronously.
// Kernels launch with eg_emu_launch or CUDAHOSTEMU_LAUNCH, since <<<>>> is
// not C++.
//
// The eg_emu_* functions are the primitives egraph's hopper prelude calls
// under EG_HOST_EMU; run_grid, run_cluster_grid, MOE8_SHARED, read_file and
// write_file are moe8ops's. Their names and meanings are a contract with
// that generated code.
#pragma once

#define EG_HOST_EMU 1
#define CUDAHOSTEMU 1

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <math.h>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
#define __maxnreg__(...)
#define __cluster_dims__(...)
#define __grid_constant__
#ifndef __align__
#define __align__(n) alignas(n)
#endif

#if defined(__APPLE__)
#define __shared__ static __attribute__((section("__DATA,__eg_shared")))
extern unsigned char eg_emu_shared_start[] __asm("section$start$__DATA$__eg_shared");
extern unsigned char eg_emu_shared_end[] __asm("section$end$__DATA$__eg_shared");
#else
#define __shared__ static __attribute__((section("eg_shared")))
extern unsigned char __start_eg_shared[], __stop_eg_shared[];
#define eg_emu_shared_start __start_eg_shared
#define eg_emu_shared_end __stop_eg_shared
#endif

// The anchor keeps the section, and its bounds, defined in a program
// without shared memory. A precompiled header leaves the anchor to the
// translation unit, so the code below names only its size.
__attribute__((used)) __shared__ unsigned char eg_emu_shared_anchor;
constexpr long eg_emu_shared_anchor_size = 1;

#if defined(EG_EMU_ZERO_SMEM)
constexpr unsigned char eg_emu_smem_fill = 0;
#else
constexpr unsigned char eg_emu_smem_fill = 0xff;
#endif

// --- types ----------------------------------------------------------------

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

struct __nv_bfloat16 { uint16_t b; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };

inline thread_local dim3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;
constexpr int warpSize = 32;

// --- blocks, warps and clusters --------------------------------------------

inline thread_local int eg_emu_lane;
inline void eg_emu_wake_delayers();
inline void eg_emu_warp_deadlock(uint32_t mask);
inline void eg_emu_swap_lane_tls(int prev, int next);

struct eg_emu_ctx {
    uint64_t regs[22] = {};
};

#if defined(__aarch64__)
// eg_emu_ctx_swap saves the callee-saved registers, the frame and link
// registers and the stack pointer into from and loads them from to, so
// that it returns into the fiber to was saved from. eg_emu_fiber_trampoline,
// the first return into a new fiber, calls x19 with x20. Both are written in
// file-scope assembly, not as naked functions: GCC spills a naked
// function's arguments at -O0, which moves the stack pointer it saves.
// Each is a weak hidden symbol, so a program that includes this header
// in more than one translation unit links.
extern "C" void eg_emu_ctx_swap(eg_emu_ctx* from, const eg_emu_ctx* to) __asm__("eg_emu_ctx_swap");
extern "C" void eg_emu_fiber_trampoline() __asm__("eg_emu_fiber_trampoline");
#if defined(__APPLE__)
#define EG_EMU_ASM_FUNC(name) ".globl " name "\n.weak_definition " name "\n.private_extern " name "\n.p2align 2\n" name ":\n"
#else
#define EG_EMU_ASM_FUNC(name) ".weak " name "\n.hidden " name "\n.type " name ", %function\n.p2align 2\n" name ":\n"
#endif
__asm__(
    ".text\n"
    EG_EMU_ASM_FUNC("eg_emu_ctx_swap")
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
    EG_EMU_ASM_FUNC("eg_emu_fiber_trampoline")
    "mov x0, x20\n"
    "blr x19\n"
    "brk #0\n");
#undef EG_EMU_ASM_FUNC
#else
inline void eg_emu_ctx_swap(eg_emu_ctx*, const eg_emu_ctx*) {}
inline void eg_emu_fiber_trampoline() {}
#endif
struct eg_emu_warp {
    std::mutex mu;
    std::condition_variable cv;
    uint32_t active_mask;
    uint32_t arrived_mask = 0;
    uint32_t target_mask[32] = {};
    uint32_t released_eff[32] = {};
    unsigned lane_gen[32] = {};
    unsigned full_gen = 0;
    unsigned ldmat_gen = 0xffffffffu;
    uint64_t val[2][32] = {};
    uint64_t div_val[32] = {};
    const void* ptr[2][32] = {};
    uint32_t ldmat_out[2][32][4] = {};
    uint32_t regs[2][32][8] = {};
    std::vector<float> bulk_val[2][32];
    std::atomic<int>* stalled = nullptr;  // the block's count of lanes blocked here

    bool fiber_mode = false;
    int cur_fiber = -1;
    // Schedule points the current lane has passed since the warp last
    // switched fibers, and when it passed the 65536th (eg_emu_fiber_spin_check).
    uint64_t unswitched = 0;
    std::chrono::steady_clock::time_point unswitched_t0;
    int local_stalled = 0;
    // Lanes that have arrived at __syncthreads but are not yet in the
    // block's count, which the warp's last runnable lane adds them to.
    // eg_emu_stuck reads it from other host threads.
    std::atomic<int> local_sync_arrived{0};
    uint32_t runnable_mask = 0;
    uint32_t sync_mask = 0;
    uint32_t mbar_mask = 0;
    uint32_t cluster_mask = 0;
    uint32_t named_mask[16] = {};
    eg_emu_ctx sched_ctx;
    eg_emu_ctx fiber_ctx[32];
    dim3 lane_tidx[32];
    dim3 lane_bidx[32];

    // The warp's tcgen05.ld and tcgen05.st in issue order, which
    // eg_emu_tcgen05_check_taddr compares lane by lane: tc_seq[l] counts
    // those lane l has issued, and tc_ops[k - tc_base] is the k-th, as the
    // first lane to reach it issued it.
    struct tc_op {
        const char* op;
        uint32_t taddr;
        int lane;
        uint32_t seen;  // lanes that have issued it
    };
    std::mutex tc_mu;
    uint32_t tc_seq[32] = {};
    uint32_t tc_base = 0;
    std::vector<tc_op> tc_ops;

    explicit eg_emu_warp(int n)
        : active_mask(n >= 32 ? 0xffffffffu : ((1u << n) - 1u)),
          runnable_mask(active_mask) {}

    int next_runnable(int after_lane) const {
        uint32_t higher = (after_lane < 31) ? (runnable_mask & ~((1u << (after_lane + 1)) - 1u)) : 0u;
        return __builtin_ctz(higher ? higher : runnable_mask);
    }

    void flush_stalled() {
        if (local_stalled != 0 && stalled) {
            stalled->fetch_add(local_stalled);
            local_stalled = 0;
        }
    }

    void switch_to(int next) {
        int prev = cur_fiber;
        if (next == prev) return;
        if (prev >= 0) {
            lane_tidx[prev] = threadIdx;
            lane_bidx[prev] = blockIdx;
        }
        eg_emu_swap_lane_tls(prev, next);
        cur_fiber = next;
        unswitched = 0;
        if (next >= 0) {
            eg_emu_lane = next;
            threadIdx = lane_tidx[next];
            blockIdx = lane_bidx[next];
        }
        eg_emu_ctx* from = (prev >= 0) ? &fiber_ctx[prev] : &sched_ctx;
        const eg_emu_ctx* to = (next >= 0) ? &fiber_ctx[next] : &sched_ctx;
        eg_emu_ctx_swap(from, to);
    }

    void yield_runnable() {
        if (!fiber_mode || runnable_mask == 0) return;
        int next = next_runnable(cur_fiber);
        if (next != cur_fiber) switch_to(next);
    }

    void yield_mbar(std::unique_lock<std::mutex>& lock) {
        flush_stalled();
        const uint32_t bit = 1u << cur_fiber;
        mbar_mask |= bit;
        runnable_mask &= ~bit;
        if (runnable_mask != 0) {
            int next = next_runnable(cur_fiber);
            lock.unlock();
            switch_to(next);
            lock.lock();
        }
    }

    void finish_mbar(std::unique_lock<std::mutex>& lock) {
        const uint32_t bit = 1u << cur_fiber;
        mbar_mask &= ~bit;
        runnable_mask |= bit;
        if (mbar_mask != 0) {
            int next = __builtin_ctz(mbar_mask);
            mbar_mask &= ~(1u << next);
            runnable_mask |= (1u << next);
            lock.unlock();
            switch_to(next);
            lock.lock();
        }
    }

    uint32_t sync(uint32_t mask, int lane) {
        const uint32_t bit = 1u << lane;
        if (!(mask & bit)) {
            std::fprintf(stderr, "cudahostemu: lane %d not in warp sync mask %#x\n", lane, mask);
            std::fflush(stderr);
            std::_Exit(3);
        }
        if (fiber_mode) {
            uint32_t eff = mask & active_mask;
            for (uint32_t m = eff & arrived_mask; m; m &= m - 1) {
                int k = __builtin_ctz(m);
                if ((target_mask[k] & active_mask) != eff) {
                    std::fprintf(stderr, "cudahostemu: conflicting warp sync masks %#x (lane %d) and %#x (lane %d)\n",
                                 mask, lane, target_mask[k], k);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            arrived_mask |= bit;
            target_mask[lane] = mask;
            unsigned g = lane_gen[lane];
            if ((arrived_mask & eff) == eff) {
                arrived_mask &= ~eff;
                if (eff == 0xffffffffu) ++full_gen;
                for (uint32_t m = eff; m; m &= m - 1) {
                    int k = __builtin_ctz(m);
                    target_mask[k] = 0;
                    released_eff[k] = eff;
                    ++lane_gen[k];
                }
                int released_others = __builtin_popcount(eff) - 1;
                local_stalled -= released_others;
                if (local_stalled < 0) {
                    if (stalled) stalled->fetch_add(local_stalled);
                    local_stalled = 0;
                }
                runnable_mask |= eff;
                int next = __builtin_ctz(runnable_mask);
                if (next != lane) switch_to(next);
                return eff;
            }
            runnable_mask &= ~bit;
            ++local_stalled;
            while (lane_gen[lane] == g) {
                if (runnable_mask != 0) {
                    switch_to(next_runnable(lane));
                    continue;
                }
                if (mbar_mask != 0) {
                    flush_stalled();
                    int next = __builtin_ctz(mbar_mask);
                    mbar_mask &= ~(1u << next);
                    runnable_mask |= (1u << next);
                    switch_to(next);
                    continue;
                }
                flush_stalled();
                eg_emu_warp_deadlock(mask);
            }
            return released_eff[lane];
        }
        std::unique_lock<std::mutex> lock(mu);
        uint32_t eff = mask & active_mask;
        for (uint32_t m = eff & arrived_mask; m; m &= m - 1) {
            int k = __builtin_ctz(m);
            if ((target_mask[k] & active_mask) != eff) {
                std::fprintf(stderr, "cudahostemu: conflicting warp sync masks %#x (lane %d) and %#x (lane %d)\n",
                             mask, lane, target_mask[k], k);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
        arrived_mask |= bit;
        target_mask[lane] = mask;
        unsigned g = lane_gen[lane];
        if ((arrived_mask & eff) == eff) {
            arrived_mask &= ~eff;
            if (eff == 0xffffffffu) ++full_gen;
            for (uint32_t m = eff; m; m &= m - 1) {
                int k = __builtin_ctz(m);
                target_mask[k] = 0;
                released_eff[k] = eff;
                ++lane_gen[k];
            }
            if (stalled) stalled->fetch_sub(__builtin_popcount(eff) - 1);
            cv.notify_all();
            return eff;
        }
        if (stalled) {
            stalled->fetch_add(1);
            eg_emu_wake_delayers();
        }
        cv.wait(lock, [&] { return lane_gen[lane] != g; });
        return released_eff[lane];
    }

    void drop(int lane) {
        if (fiber_mode) {
            active_mask &= ~(1u << lane);
            runnable_mask &= ~(1u << lane);
            for (int k = 0; k < 32; ++k) {
                if (!(arrived_mask & (1u << k))) continue;
                uint32_t eff = target_mask[k] & active_mask;
                if (eff && (arrived_mask & eff) == eff) {
                    arrived_mask &= ~eff;
                    for (uint32_t m = eff; m; m &= m - 1) {
                        int j = __builtin_ctz(m);
                        target_mask[j] = 0;
                        released_eff[j] = eff;
                        ++lane_gen[j];
                    }
                    int released = __builtin_popcount(eff);
                    local_stalled -= released;
                    if (local_stalled < 0) {
                        if (stalled) stalled->fetch_add(local_stalled);
                        local_stalled = 0;
                    }
                    runnable_mask |= eff;
                }
            }
            flush_stalled();
            return;
        }
        std::lock_guard<std::mutex> lock(mu);
        active_mask &= ~(1u << lane);
        bool woke = false;
        for (int k = 0; k < 32; ++k) {
            if (!(arrived_mask & (1u << k))) continue;
            uint32_t eff = target_mask[k] & active_mask;
            if (eff && (arrived_mask & eff) == eff) {
                arrived_mask &= ~eff;
                for (uint32_t m = eff; m; m &= m - 1) {
                    int j = __builtin_ctz(m);
                    target_mask[j] = 0;
                    released_eff[j] = eff;
                    ++lane_gen[j];
                }
                if (stalled) stalled->fetch_sub(__builtin_popcount(eff));
                woke = true;
            }
        }
        if (woke) cv.notify_all();
    }
};

struct eg_emu_named_bar {
    std::condition_variable cv;
    int arrived = 0;
    int expected = 0;
    unsigned gen = 0;
};

// An mbarrier (eg_emu_mbar_*). phase is the current, incomplete phase; it
// completes when pending arrivals and tx transaction bytes both reach zero.
// count is the expected arrivals of each phase, which arrive_drop lowers.
// id names this init of the barrier in the state tokens arrivals return.
struct eg_emu_mbar_waiter;
struct eg_emu_mbar {
    int count = 0;
    int pending = 0;
    int64_t tx = 0;
    int64_t phase = 0;
    uint64_t id = 0;
    bool inval = false;      // invalidated by eg_emu_mbar_inval
    std::vector<int> timed_out;  // threads whose bounded try_wait returned false in this phase
    std::vector<std::pair<unsigned char*, uint64_t>> copies;  // undelivered bulk copies: dst, seq
    std::vector<std::pair<int64_t, std::function<void()>>> effects;  // undelivered arrival effects: phase, effect
    std::vector<eg_emu_mbar_waiter*> waiters;
};

// A thread blocked in eg_emu_mbar_wait until phase target completes.
struct eg_emu_mbar_waiter {
    int64_t target;
    uint64_t gen = 0;  // the block's delay generation when target completed
    bool done = false;
};

// A cp.async.bulk copy whose data has not been delivered to its destination.
struct eg_emu_bulk {
    uint64_t* bar;
    int64_t phase;  // the phase of bar whose completion the copy signals
    uint64_t seq;
    std::vector<unsigned char> data;
};

// --- dynamic shared memory -------------------------------------------------

// An eg_emu_smem_buf is one block's dynamic shared memory: size() bytes at
// a 1024-byte aligned address, followed by eg_emu_smem_guard bytes of 0xff.
// A read past the end therefore reads 0xff bytes, and a write past the end
// (within the guard) fails the run when the block is destroyed: the
// emulation cannot check an index, since kernels reach the memory through
// plain pointers, but it does not let such a write pass silently.
//
// Launchers call assign with the launch's size plus eg_emu_smem_slack, the
// 16 bytes of slack they allocated before the guard existed; assign takes
// it off, so that size() is the launch's size and the launch code (which
// other packages' tests patch by its text) is unchanged.
constexpr size_t eg_emu_smem_align = 1024, eg_emu_smem_guard = 1024, eg_emu_smem_slack = 16;
struct eg_emu_smem_buf {
    std::vector<unsigned char> raw;
    size_t off = 0, n = 0;

    void assign(size_t bytes, unsigned char fill) {
        n = bytes < eg_emu_smem_slack ? 0 : bytes - eg_emu_smem_slack;
        raw.assign(n + eg_emu_smem_guard + eg_emu_smem_align, 0xff);
        off = (eg_emu_smem_align - (uintptr_t)raw.data() % eg_emu_smem_align) % eg_emu_smem_align;
        std::memset(data(), fill, n);
    }
    unsigned char* data() { return raw.data() + off; }
    const unsigned char* data() const { return raw.data() + off; }
    size_t size() const { return n; }
    bool empty() const { return n == 0; }
    ~eg_emu_smem_buf() {
        for (size_t i = 0; i < eg_emu_smem_guard && !raw.empty(); ++i) {
            if (data()[n + i] == 0xff) continue;
            std::fprintf(stderr, "cudahostemu: a block wrote byte %zu of its dynamic shared memory, past the launch's %zu bytes\n", n + i, n);
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
};

inline unsigned char* eg_emu_dynamic_smem();

// Dynamic shared memory declared the CUDA way. C++ has no spelling for
// "extern __shared__ T name[];", so cudahostemu.RewriteExternShared (which
// cudahostemu.Run applies) turns each such declaration into one of the two
// forms below. Either way every declaration names the start of the current
// block's dynamic shared memory, whose size is the launch's smem argument,
// so several declarations alias one region, as they do on a GPU, and static
// __shared__ arrays are separate storage.
//
// In a function body the name becomes a reference to an array of unknown
// bound, "T (&name)[] = eg_emu_dynamic_shared_array<T[]>();", which behaves
// as the array does in every expression.
template <class A> A& eg_emu_dynamic_shared_array() {
    return *reinterpret_cast<A*>(eg_emu_dynamic_smem());
}

// At namespace scope there is no per-block object to bind a reference to,
// so the name becomes an eg_emu_dynamic_shared<T>, which converts to T* on
// each use: name[i], name + n, a C-style cast and passing it as a T* work;
// reinterpret_cast<U*>(name) and deducing a template argument from name do
// not compile (write &name[0]).
template <class T> struct eg_emu_dynamic_shared {
    operator T*() const { return reinterpret_cast<T*>(eg_emu_dynamic_smem()); }
    template <class U> explicit operator U*() const { return (U*)eg_emu_dynamic_smem(); }
};

struct eg_emu_block {
    int nthreads;
    std::mutex bar_mu;
    int live_threads;
    // Threads blocked in each kind of wait, for deadlock detection and for
    // the mbarrier wait's late release. warp_stalled is exact: the lane that
    // releases a warp sync subtracts the lanes it releases.
    int waiting_named = 0, waiting_sync = 0, waiting_mbar = 0;
    std::atomic<int> delaying{0}, warp_stalled{0}, cluster_stalled{0};
    int lagging = 0;  // threads held by eg_emu_mbar_lag
    // Threads in a spin wait (eg_emu_spin_until), each with the condition
    // it waits for, keyed by an address on the waiting thread's stack.
    std::map<const void*, std::function<bool()>> spins;
    eg_emu_named_bar named[16];
    int sync_arrived = 0;
    unsigned sync_gen = 0;
    std::condition_variable sync_cv;
    std::condition_variable mbar_cv;
    uint64_t delay_gen = 0, bulk_seq = 0;
    std::map<uint64_t*, eg_emu_mbar> mbars;
    std::map<unsigned char*, eg_emu_bulk> bulk;  // by destination
    std::vector<std::unique_ptr<eg_emu_warp>> warps;
    eg_emu_smem_buf smem;  // dynamic shared memory

    // Keyed per-block shared memory (MOE8_SHARED / EG_EMU_SHARED).
    std::mutex mu;
    std::map<std::string, std::vector<unsigned char>> keyed;

    explicit eg_emu_block(int n) : nthreads(n), live_threads(n) {}
    void* get(const std::string& key, size_t n, unsigned char fill = 0) {
        std::lock_guard<std::mutex> l(mu);
        auto& b = keyed[key];
        if (b.empty()) b.assign(n, fill);
        return b.data();
    }
};

// An eg_emu_cluster is the blocks that run at once: one thread-block
// cluster, or, in a concurrent launch (EG_EMU_CONCURRENT), the whole grid,
// which has no cluster operations.
struct eg_emu_cluster {
    std::barrier<> bar;
    std::vector<eg_emu_block*> blocks;
    bool grid = false;
    explicit eg_emu_cluster(int threads) : bar(threads) {}
};

inline thread_local eg_emu_block* eg_emu_cur_block;
inline thread_local eg_emu_warp* eg_emu_cur_warp;
inline thread_local eg_emu_cluster* eg_emu_cur_cluster;
inline thread_local int eg_emu_rank;
inline thread_local int& eg_emu_cluster_rank = eg_emu_rank;

// eg_emu_in_cluster reports whether the current thread runs in a
// thread-block cluster of two or more blocks.
inline bool eg_emu_in_cluster() {
    eg_emu_cluster* cl = eg_emu_cur_cluster;
    return cl && !cl->grid && cl->blocks.size() > 1;
}

// --- schedule control ------------------------------------------------------
//
// These macros choose the schedule of an eg_emu_run launch. Each is a
// compile-time constant, so a failing schedule replays by rebuilding with
// the same -D flags (CUDAHOSTEMU_FLAGS does that without editing a test).
//
// EG_EMU_BLOCK_ORDER is the order in which blocks run one after another, or
// in which a concurrent launch starts them: 0 grid order, 1 reverse, 2 a
// shuffle drawn from EG_EMU_SEED. Clusters run whole, in that order.
//
// EG_EMU_CONCURRENT 1 runs every block of a non-cluster launch at once, as
// a cooperative grid runs, so a grid barrier can complete. Static
// __shared__ storage is one object, so a concurrent launch fails if the
// program has any; per-block storage comes from CUDAHOSTEMU_SHARED or
// dynamic shared memory. Cluster operations fail in a concurrent launch.
//
// EG_EMU_STALL_BLOCK k, in a concurrent launch, starts block k (linear,
// x fastest) only once every other block has exited: a peer that never
// arrives while the others wait, which bounded waits must survive.
//
// EG_EMU_SCHED_POINTS 1 perturbs threads at schedule points (spin-wait
// polls, __syncthreads, atomics): each thread draws from a generator seeded
// from EG_EMU_SEED and its block and thread index, and yields or sleeps
// for a few microseconds by the draw. A seed replays the same draws, not
// the host's exact interleaving.
//
// EG_EMU_FIBERS 1 selects the fiber engine, which runs the lanes of a warp
// as fibers on one host thread (on arm64; elsewhere it runs threads from a
// pool) instead of starting a host thread per emulated thread. Lanes then
// switch only where they synchronize or wait; results do not change for a
// program free of data races.
//
// EG_EMU_CLOCK_STEP_NS n > 0 makes eg_emu_now_ns a virtual clock: one
// process-wide counter that every read advances by n, so a bounded wait
// times out after a number of polls instead of host time. It is the rule
// of github.com/tmc/lib/nvidia/x/virtualclock. With 0, eg_emu_now_ns reads
// the host's monotonic clock.
#ifndef EG_EMU_BLOCK_ORDER
#define EG_EMU_BLOCK_ORDER 0
#endif
#ifndef EG_EMU_SEED
#define EG_EMU_SEED 0
#endif
#ifndef EG_EMU_CONCURRENT
#define EG_EMU_CONCURRENT 0
#endif
#ifndef EG_EMU_STALL_BLOCK
#define EG_EMU_STALL_BLOCK -1
#endif
#ifndef EG_EMU_SCHED_POINTS
#define EG_EMU_SCHED_POINTS 0
#endif
#ifndef EG_EMU_FIBERS
#define EG_EMU_FIBERS 0
#endif
#ifndef EG_EMU_CLOCK_STEP_NS
#define EG_EMU_CLOCK_STEP_NS 0
#endif

// eg_emu_mix is splitmix64's step: it advances s and returns a draw.
inline uint64_t eg_emu_mix(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

inline thread_local uint64_t eg_emu_sched_state;

// eg_emu_sched_point is a schedule point (EG_EMU_SCHED_POINTS).
inline void eg_emu_fiber_spin_check();

inline void eg_emu_sched_point() {
#if EG_EMU_FIBERS
    eg_emu_fiber_spin_check();
#endif
#if EG_EMU_SCHED_POINTS
    const uint64_t r = eg_emu_mix(eg_emu_sched_state);
    if ((r & 3) == 0) {
        for (uint64_t k = (r >> 2) & 63; k > 0; --k) std::this_thread::yield();
    } else if ((r & 15) == 1) {
        std::this_thread::sleep_for(std::chrono::microseconds((r >> 8) & 31));
    }
#endif
}

// eg_emu_now_ns is the emulated %globaltimer in nanoseconds (see
// EG_EMU_CLOCK_STEP_NS).
inline unsigned long long eg_emu_now_ns() {
#if EG_EMU_CLOCK_STEP_NS > 0
    static std::atomic<unsigned long long> now{0};
    return now.fetch_add(EG_EMU_CLOCK_STEP_NS) + EG_EMU_CLOCK_STEP_NS;
#else
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// eg_emu_block_order returns the order in which to run n units.
inline std::vector<size_t> eg_emu_block_order(size_t n) {
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    if (EG_EMU_BLOCK_ORDER == 1) {
        std::reverse(order.begin(), order.end());
    } else if (EG_EMU_BLOCK_ORDER == 2) {
        uint64_t s = (uint64_t)EG_EMU_SEED;
        for (size_t i = n; i > 1; --i) std::swap(order[i - 1], order[eg_emu_mix(s) % i]);
    }
    return order;
}

inline void eg_emu_wake_delayers() {
    if (eg_emu_cur_block && eg_emu_cur_block->delaying.load() > 0) eg_emu_cur_block->mbar_cv.notify_all();
}

// eg_emu_quiescent reports whether no thread of b can run until a delayed
// mbarrier wait returns. b->bar_mu must be held.
inline bool eg_emu_quiescent(eg_emu_block* b) {
    return b->waiting_named + b->waiting_sync + b->waiting_mbar + b->delaying + b->lagging +
               b->warp_stalled.load() + b->cluster_stalled.load() + (int)b->spins.size() >= b->live_threads;
}

// eg_emu_release_delayers returns every delayed mbarrier wait once b is
// quiescent. b->bar_mu must be held.
inline void eg_emu_release_delayers(eg_emu_block* b) {
    if (b->delaying > 0 && eg_emu_quiescent(b)) {
        ++b->delay_gen;
        b->delaying = 0;
        b->mbar_cv.notify_all();
    }
}

// eg_emu_check_deadlock fails if every live thread of b waits for another
// one. b->bar_mu must be held.
//
// In a cluster of two or more blocks a thread of another block may still
// arrive on an mbarrier of b, so with an mbarrier waiter the check is left
// to the waiters, which poll eg_emu_stuck.
inline void eg_emu_check_deadlock(eg_emu_block* b, const char* what) {
    if (b->live_threads > 0 && b->delaying == 0 &&
        b->waiting_named + b->waiting_sync + b->waiting_mbar + b->warp_stalled.load() == b->live_threads) {
        if (b->waiting_mbar > 0 && eg_emu_in_cluster()) return;
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) deadlock in %s: %d threads in named barriers, %d in __syncthreads, %d in mbarrier waits, %d in warp syncs\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, what, b->waiting_named, b->waiting_sync, b->waiting_mbar, b->warp_stalled.load());
        std::fflush(stderr);
        std::_Exit(3);
    }
}

// eg_emu_wait_timeout is how long a thread waits for another before the
// emulation fails even though some thread of the launch could still run:
// EG_EMU_WAIT_TIMEOUT_MS milliseconds, or 120 s. It is a backstop against
// livelock; a wait that no thread can satisfy fails at once (eg_emu_stuck).
inline std::chrono::milliseconds eg_emu_wait_timeout() {
    static const std::chrono::milliseconds d = [] {
        const char* s = std::getenv("EG_EMU_WAIT_TIMEOUT_MS");
        const long ms = s ? std::strtol(s, nullptr, 10) : 0;
        return std::chrono::milliseconds(ms > 0 ? ms : 120000);
    }();
    return d;
}

// eg_emu_fiber_spin_check fails a lane of the fiber engine that has run
// through schedule points (atomics, mostly) for eg_emu_wait_timeout without
// its warp switching fibers while another of its lanes could run. Atomics
// do not switch fibers, so a lane that spins on atomics alone, waiting for
// a lane of its own warp, would otherwise never return.
inline void eg_emu_fiber_spin_check() {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (!w || !w->fiber_mode || (++w->unswitched & 0xffff) != 0) return;
    const auto t = std::chrono::steady_clock::now();
    if (w->unswitched == 0x10000) {
        w->unswitched_t0 = t;
        return;
    }
    if (t - w->unswitched_t0 > eg_emu_wait_timeout() && (w->runnable_mask & ~(1u << eg_emu_lane)) != 0) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread (%u,%u,%u) passed %llu schedule points over %lld ms "
                     "with no fiber switch while other lanes of its warp could run: under EG_EMU_FIBERS a warp's lanes "
                     "switch only at synchronization, spin waits (eg_emu_spin_until), mbarrier waits and __nanosleep, "
                     "not at atomics\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, threadIdx.y, threadIdx.z,
                     (unsigned long long)w->unswitched,
                     (long long)std::chrono::duration_cast<std::chrono::milliseconds>(t - w->unswitched_t0).count());
        std::fflush(stderr);
        std::_Exit(3);
    }
}

// eg_emu_stuck reports whether no thread of the current cluster (the
// current block, outside clusters) can make progress: every live thread
// waits in a barrier, a warp sync or an mbarrier wait, or in a spin wait
// whose condition does not hold. It takes every block's bar_mu at once, so
// the counts are one consistent state, and reports false if one is busy.
// A thread released from a cluster barrier stays counted until it runs, so
// a block with threads in cluster barriers is never stuck.
inline bool eg_emu_stuck() {
    std::vector<eg_emu_block*> blocks;
    if (eg_emu_cur_cluster) blocks = eg_emu_cur_cluster->blocks;
    else if (eg_emu_cur_block) blocks.push_back(eg_emu_cur_block);
    if (blocks.empty()) return false;
    std::vector<std::unique_lock<std::mutex>> locks;
    for (eg_emu_block* b : blocks) {
        locks.emplace_back(b->bar_mu, std::try_to_lock);
        if (!locks.back().owns_lock()) return false;
    }
    std::vector<std::function<bool()>> spins;
    for (eg_emu_block* b : blocks) {
        if (b->live_threads == 0) continue;
        if (b->delaying > 0 || b->cluster_stalled.load() > 0) return false;
        int waiting = b->waiting_named + b->waiting_sync + b->waiting_mbar + b->warp_stalled.load() + (int)b->spins.size();
        for (auto& w : b->warps) waiting += w->local_sync_arrived.load();
        if (waiting < b->live_threads) return false;
        for (auto& [_, done] : b->spins) spins.push_back(done);
    }
    locks.clear();
    // A spin condition, once true, stays true, so one that is false now
    // was false in the state just observed.
    for (auto& done : spins)
        if (done()) return false;
    return true;
}

// eg_emu_spin_until spins until done() holds, as a GPU thread polls memory
// that other threads write, and reports whether it did. It reports false
// once no thread of the launch can make done hold (eg_emu_stuck), or after
// eg_emu_wait_timeout. done must stay true once true.
template <class F> bool eg_emu_spin_until(F done) {
    if (done()) return true;
    eg_emu_block* b = eg_emu_cur_block;
    const char key = 0;
    if (b) {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        b->spins.emplace(&key, done);
        eg_emu_release_delayers(b);
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto checked = t0;
    bool ok = true;
    while (!done()) {
        const auto t = std::chrono::steady_clock::now();
        if (t - t0 > eg_emu_wait_timeout()) {
            ok = false;
            break;
        }
        if (t - checked > std::chrono::milliseconds(1)) {
            checked = t;
            if (eg_emu_stuck()) {
                ok = false;
                break;
            }
        }
        if (eg_emu_cur_warp) eg_emu_cur_warp->yield_runnable();
        std::this_thread::yield();
        eg_emu_sched_point();
    }
    if (b) {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        b->spins.erase(&key);
    }
    return ok;
}

// eg_emu_sync_release completes a __syncthreads that waiters threads wait in.
inline void eg_emu_sync_release(eg_emu_block* b, int waiters) {
    b->waiting_sync -= waiters;
    b->sync_arrived = 0;
    ++b->sync_gen;
    b->sync_cv.notify_all();
}

inline void eg_emu_warp_deadlock(uint32_t mask) {
    if (eg_emu_block* b = eg_emu_cur_block) {
        std::lock_guard<std::mutex> lock(b->bar_mu);
        eg_emu_check_deadlock(b, "warp sync");
    }
    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) warp deadlock in sync mask %#x\n",
                 blockIdx.x, blockIdx.y, blockIdx.z, mask);
    std::fflush(stderr);
    std::_Exit(3);
}

inline void __syncthreads() {
    eg_emu_sched_point();
    eg_emu_block* b = eg_emu_cur_block;
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w && w->fiber_mode) {
        const uint32_t bit = 1u << eg_emu_lane;
        w->sync_mask |= bit;
        w->runnable_mask &= ~bit;
        ++w->local_sync_arrived;
        if (w->runnable_mask != 0) {
            w->switch_to(w->next_runnable(eg_emu_lane));
            return;
        }
        w->flush_stalled();
        std::unique_lock<std::mutex> lock(b->bar_mu);
        const unsigned g = b->sync_gen;
        for (;;) {
            if (w->local_sync_arrived > 0) {
                int arr = w->local_sync_arrived;
                w->local_sync_arrived = 0;
                b->sync_arrived += arr;
                if (b->sync_arrived == b->live_threads) {
                    eg_emu_sync_release(b, b->sync_arrived - arr);
                    break;
                }
                b->waiting_sync += arr;
            }
            if (b->sync_gen != g) break;
            if (w->runnable_mask != 0) {
                int next = w->next_runnable(eg_emu_lane);
                lock.unlock();
                w->switch_to(next);
                if (b->sync_gen != g) return;
                lock.lock();
                continue;
            }
            if (w->mbar_mask != 0) {
                int next = __builtin_ctz(w->mbar_mask);
                w->mbar_mask &= ~(1u << next);
                w->runnable_mask |= (1u << next);
                lock.unlock();
                w->switch_to(next);
                if (b->sync_gen != g) return;
                lock.lock();
                continue;
            }
            eg_emu_check_deadlock(b, "__syncthreads");
            eg_emu_release_delayers(b);
            b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
        }
        if (w->sync_mask != 0) {
            w->runnable_mask |= w->sync_mask;
            w->sync_mask = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    std::unique_lock<std::mutex> lock(b->bar_mu);
    if (++b->sync_arrived == b->live_threads) {
        eg_emu_sync_release(b, b->sync_arrived - 1);
        return;
    }
    ++b->waiting_sync;
    eg_emu_check_deadlock(b, "__syncthreads");
    eg_emu_release_delayers(b);
    const unsigned g = b->sync_gen;
    b->sync_cv.wait(lock, [&] { return b->sync_gen != g; });
}
inline void __syncwarp(unsigned mask = 0xffffffffu) { eg_emu_cur_warp->sync(mask, eg_emu_lane); }
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void __threadfence_block() { std::atomic_thread_fence(std::memory_order_seq_cst); }

// eg_emu_bar_sync emulates PTX bar.sync id, count for named barriers 0..15.
// count must be a positive multiple of 32 not exceeding the block size.
inline void eg_emu_bar_sync(int id, int count) {
    eg_emu_block* b = eg_emu_cur_block;
    if (id < 0 || id >= 16 || count <= 0 || count % 32 != 0 || count > b->nthreads) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_emu_bar_sync(%d, %d): invalid barrier id or thread count (block has %d threads)\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, id, count, b->nthreads);
        std::fflush(stderr);
        std::_Exit(3);
    }
    std::unique_lock<std::mutex> lock(b->bar_mu);
    eg_emu_named_bar& nb = b->named[id];
    if (nb.arrived == 0) {
        nb.expected = count;
    } else if (nb.expected != count) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_emu_bar_sync(%d, %d): count mismatch (expected %d)\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, id, count, nb.expected);
        std::fflush(stderr);
        std::_Exit(3);
    }
    eg_emu_warp* w = eg_emu_cur_warp;
    ++nb.arrived;
    ++b->waiting_named;
    if (nb.arrived == nb.expected) {
        b->waiting_named -= nb.expected;
        nb.arrived = 0;
        nb.expected = 0;
        ++nb.gen;
        nb.cv.notify_all();
        if (w && w->fiber_mode && w->named_mask[id] != 0) {
            w->runnable_mask |= w->named_mask[id];
            w->named_mask[id] = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    unsigned g = nb.gen;
    if (w && w->fiber_mode) {
        w->flush_stalled();
        const uint32_t bit = 1u << eg_emu_lane;
        w->named_mask[id] |= bit;
        w->runnable_mask &= ~bit;
        if (w->runnable_mask != 0) {
            int next = w->next_runnable(eg_emu_lane);
            lock.unlock();
            w->switch_to(next);
            return;
        }
        while (nb.gen == g) {
            if (w->mbar_mask != 0) {
                int next = __builtin_ctz(w->mbar_mask);
                w->mbar_mask &= ~(1u << next);
                w->runnable_mask |= (1u << next);
                lock.unlock();
                w->switch_to(next);
                if (nb.gen != g) return;
                lock.lock();
                continue;
            }
            for (int j = 0; j < 16; ++j) {
                auto& m = b->named[j];
                if (m.arrived > 0 && (b->live_threads < m.expected || b->waiting_named == b->live_threads)) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            eg_emu_check_deadlock(b, "named barrier");
            eg_emu_release_delayers(b);
            nb.cv.wait(lock, [&] { return nb.gen != g; });
        }
        if (w->named_mask[id] != 0) {
            w->runnable_mask |= w->named_mask[id];
            w->named_mask[id] = 0;
            int next = __builtin_ctz(w->runnable_mask);
            if (next != eg_emu_lane) {
                lock.unlock();
                w->switch_to(next);
                return;
            }
        }
        return;
    }
    for (int j = 0; j < 16; ++j) {
        auto& m = b->named[j];
        if (m.arrived > 0 && (b->live_threads < m.expected || b->waiting_named == b->live_threads)) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived)\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
            std::fflush(stderr);
            std::_Exit(3);
        }
    }
    eg_emu_check_deadlock(b, "named barrier");
    eg_emu_release_delayers(b);
    nb.cv.wait(lock, [&] { return nb.gen != g; });
}
inline void bar_sync(int id, int count) { eg_emu_bar_sync(id, count); }

template <class A> A* eg_emu_keyed_shared(const char* key, unsigned char fill = 0) {
    return (A*)eg_emu_cur_block->get(key, sizeof(A), fill);
}
template <class A> A* eg_emu_shared(const char* key) {
    return eg_emu_keyed_shared<A>(key, eg_emu_smem_fill);
}
#define EG_EMU_STR2(x) #x
#define EG_EMU_STR(x) EG_EMU_STR2(x)
#define CUDAHOSTEMU_SHARED(T, name, dims) T (&name) dims = *eg_emu_keyed_shared<T dims>(#name ":" EG_EMU_STR(__LINE__))
#define MOE8_SHARED(T, name, dims) CUDAHOSTEMU_SHARED(T, name, dims)
#define EG_EMU_SHARED(T, name, dims) T (&name) dims = *eg_emu_shared<T dims>(#name ":" EG_EMU_STR(__LINE__))

inline unsigned char* eg_emu_dynamic_smem() { return eg_emu_cur_block->smem.data(); }

inline void eg_emu_cluster_sync() {
    if (!eg_emu_cur_cluster || eg_emu_cur_cluster->grid) {
        std::fprintf(stderr, "cudahostemu: cluster_sync outside cluster\n");
        std::fflush(stderr);
        std::_Exit(3);
    }
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w && w->fiber_mode) {
        w->flush_stalled();
        const uint32_t bit = 1u << eg_emu_lane;
        w->cluster_mask |= bit;
        w->runnable_mask &= ~bit;
        if (w->runnable_mask != 0) {
            w->switch_to(w->next_runnable(eg_emu_lane));
            return;
        }
        int cnt = __builtin_popcount(w->cluster_mask);
        eg_emu_cur_block->cluster_stalled.fetch_add(cnt);
        eg_emu_wake_delayers();
        eg_emu_cur_cluster->bar.arrive_and_wait();
        eg_emu_cur_block->cluster_stalled.fetch_sub(cnt);
        w->runnable_mask |= w->cluster_mask;
        w->cluster_mask = 0;
        int next = __builtin_ctz(w->runnable_mask);
        if (next != eg_emu_lane) w->switch_to(next);
        return;
    }
    eg_emu_cur_block->cluster_stalled.fetch_add(1);
    eg_emu_wake_delayers();
    eg_emu_cur_cluster->bar.arrive_and_wait();
    eg_emu_cur_block->cluster_stalled.fetch_sub(1);
}

namespace cooperative_groups {
struct cluster_group {
    void sync() const { eg_emu_cluster_sync(); }
    unsigned block_rank() const { return (unsigned)eg_emu_rank; }
    unsigned num_blocks() const { return (unsigned)eg_emu_cur_cluster->blocks.size(); }
    // map_shared_rank returns the address of the same shared object, at the
    // same offset, in block r of the cluster. p must point into keyed or
    // dynamic shared memory; static __shared__ storage is not per block.
    template <class T> T* map_shared_rank(T* p, int r) const {
        if (!eg_emu_cur_cluster || eg_emu_cur_cluster->grid || r < 0 || r >= (int)eg_emu_cur_cluster->blocks.size()) {
            std::fprintf(stderr, "cudahostemu: map_shared_rank(%d) outside cluster\n", r);
            std::fflush(stderr);
            std::_Exit(3);
        }
        eg_emu_block* own = eg_emu_cur_block;
        eg_emu_block* other = eg_emu_cur_cluster->blocks.at(r);
        const unsigned char* q = (const unsigned char*)p;
        if (q >= own->smem.data() && q < own->smem.data() + own->smem.size())
            return (T*)(other->smem.data() + (q - own->smem.data()));
        std::string key;
        size_t size = 0, off = 0;
        {
            std::lock_guard<std::mutex> l(own->mu);
            for (auto& [k, buf] : own->keyed)
                if (q >= buf.data() && q < buf.data() + buf.size()) key = k, size = buf.size(), off = q - buf.data();
        }
        // Lock one block at a time: two blocks may map each other at once.
        if (size) return (T*)((unsigned char*)other->get(key, size, eg_emu_smem_fill) + off);
        std::fprintf(stderr, "cudahostemu: map_shared_rank of memory that is not per-block shared memory\n");
        std::exit(2);
    }
};
inline cluster_group this_cluster() { return {}; }
struct thread_block {
    void sync() const { __syncthreads(); }
};
inline thread_block this_thread_block() { return {}; }
}  // namespace cooperative_groups

template <typename T>
T* eg_emu_map_shared_rank(T* p, int r) {
    return cooperative_groups::this_cluster().map_shared_rank(p, r);
}

// --- arithmetic ------------------------------------------------------------

inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __expf(float x) { return std::exp(x); }
inline float __fdividef(float a, float b) { return a / b; }
inline float __frcp_rn(float x) { return 1.0f / x; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
// Separate functions, so the compiler cannot contract them into an FMA.
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float x) { return std::sqrt(x); }
// std::nearbyint rounds to nearest even in the default rounding mode, as
// cvt.rni does; out-of-range values are left to the host's conversion.
inline int __float2int_rn(float x) { return (int)std::nearbyint(x); }
// expf, sqrtf and the rest come from <math.h> in the global namespace;
// libstdc++ does not declare them in std.
using std::min; using std::max;

template <typename T> T __ldg(const T* p) { return *p; }
template <typename T> T __ldcg(const T* p) { return *p; }
template <typename T> T __ldca(const T* p) { return *p; }
template <typename T> T __ldcs(const T* p) { return *p; }
template <class T> inline void __stwb(T* p, T v) { *p = v; }
template <class T> inline void __stcg(T* p, T v) { *p = v; }
template <class T> inline void __stcs(T* p, T v) { *p = v; }
template <class T> inline void __stwt(T* p, T v) { *p = v; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }

// Every atomic takes eg_emu_atomic_mu, one lock for the whole process, so
// the atomics of a launch happen in a single total order: sequentially
// consistent, with no two overlapping. __threadfence above is a host
// seq_cst fence. A device promises less (each atomic is an indivisible
// read-modify-write; a fence orders one thread's own writes). The emulation
// therefore shows lost updates, wrong barrier and wait protocols and reads
// of memory never written, but cannot show a bug that needs a store to
// become visible late (store buffering, a missing __threadfence between a
// data write and the flag that publishes it) or one in code that mixes
// atomics with plain accesses to the same word. A green run is not an
// ordering proof.
inline std::mutex eg_emu_atomic_mu;
template <typename T> T atomicAdd(T* p, T v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    if constexpr (std::is_integral_v<T>) {
        return std::atomic_ref<T>(*p).fetch_add(v, std::memory_order_acq_rel);
    } else {
        T old = *p;
        *p = old + v;
        return old;
    }
}
inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    return std::atomic_ref<unsigned long long>(*p).fetch_add(v, std::memory_order_acq_rel);
}
template <typename T> T atomicMax(T* p, T v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    if constexpr (std::is_integral_v<T>) {
        std::atomic_ref<T> a(*p);
        T old = a.load(std::memory_order_acquire);
        while (old < v && !a.compare_exchange_weak(old, v, std::memory_order_acq_rel, std::memory_order_acquire)) {}
        return old;
    } else {
        T old = *p;
        *p = old < v ? v : old;
        return old;
    }
}
inline unsigned long long atomicMax(unsigned long long* p, unsigned long long v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    std::atomic_ref<unsigned long long> a(*p);
    unsigned long long old = a.load(std::memory_order_acquire);
    while (old < v && !a.compare_exchange_weak(old, v, std::memory_order_acq_rel, std::memory_order_acquire)) {}
    return old;
}
template <typename T> T atomicMin(T* p, T v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    T old = *p;
    *p = v < old ? v : old;
    return old;
}
template <typename T> T atomicExch(T* p, T v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    T old = *p;
    *p = v;
    return old;
}
template <typename T> T atomicCAS(T* p, T cmp, T v) {
    eg_emu_sched_point();
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    T old = *p;
    if (old == cmp) *p = v;
    return old;
}
template <typename T> T atomicOr(T* p, T v) {
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    return std::atomic_ref<T>(*p).fetch_or(v, std::memory_order_acq_rel);
}
template <typename T> T atomicAnd(T* p, T v) {
    std::lock_guard<std::mutex> lock(eg_emu_atomic_mu);
    return std::atomic_ref<T>(*p).fetch_and(v, std::memory_order_acq_rel);
}
// __nanosleep yields the host thread, and on the fiber engine first lets
// the other runnable lanes of the warp run, as a spin-wait hint.
inline void __nanosleep(unsigned) {
    if (eg_emu_cur_warp) eg_emu_cur_warp->yield_runnable();
    std::this_thread::yield();
}

// --- epoch-tagged ready counters -------------------------------------------

struct eg_emu_ready_buf {
    unsigned char* dst;
    size_t size;
    std::vector<unsigned char> data;
};
struct eg_emu_ready_entry {
    unsigned int epoch = 0;
    unsigned int expected = 0;
    bool poisoned = false;
    bool delivered = false;
    std::vector<eg_emu_ready_buf> bufs;
};
inline std::mutex eg_emu_ready_mu;
inline std::map<const unsigned long long*, eg_emu_ready_entry> eg_emu_ready_map;

// eg_emu_ready_stage registers [ptr, ptr+bytes) as produced by expected units
// on *slot in epoch. Once *slot reaches (epoch << 32) | expected,
// eg_emu_ready_signal snapshots the registered buffers and fills them with
// 0xff (NaN) until eg_emu_ready_wait(slot, epoch, need) observes the epoch
// with need >= expected.
inline void eg_emu_ready_stage(const unsigned long long* slot, unsigned int epoch,
                               unsigned int expected, void* ptr, size_t bytes) {
    if (!ptr || bytes == 0 || expected == 0) return;
    std::lock_guard<std::mutex> lock(eg_emu_ready_mu);
    eg_emu_ready_entry& e = eg_emu_ready_map[slot];
    if (e.epoch != epoch) {
        e = eg_emu_ready_entry{};
        e.epoch = epoch;
        e.expected = expected;
    }
    for (auto& b : e.bufs) {
        if (b.dst == (unsigned char*)ptr && b.size == bytes) return;
    }
    e.bufs.push_back({(unsigned char*)ptr, bytes, {}});
}

inline void eg_emu_ready_signal(unsigned long long* slot, unsigned int epoch, unsigned int units = 1) {
    if (!slot || epoch == 0) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_ready_signal(%p, epoch=%u, units=%u): bad slot or epoch 0\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, (void*)slot, epoch, units);
        std::fflush(stderr);
        std::_Exit(3);
    }
    std::atomic_thread_fence(std::memory_order_release);
    atomicMax(slot, (unsigned long long)epoch << 32);
    const unsigned long long prev = atomicAdd(slot, (unsigned long long)units);
    const unsigned long long cur = std::max(prev, (unsigned long long)epoch << 32) + units;
    std::lock_guard<std::mutex> lock(eg_emu_ready_mu);
    auto it = eg_emu_ready_map.find(slot);
    if (it != eg_emu_ready_map.end() && it->second.epoch == epoch && !it->second.poisoned) {
        const unsigned long long want = ((unsigned long long)epoch << 32) | it->second.expected;
        if (cur >= want) {
            it->second.poisoned = true;
            for (auto& b : it->second.bufs) {
                b.data.assign(b.dst, b.dst + b.size);
                std::memset(b.dst, 0xff, b.size);
            }
        }
    }
}

inline void eg_emu_ready_wait(const unsigned long long* slot, unsigned int epoch, unsigned int need) {
    if (!slot || epoch == 0) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_ready_wait(%p, epoch=%u, need=%u): bad slot or epoch 0\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, (const void*)slot, epoch, need);
        std::fflush(stderr);
        std::_Exit(3);
    }
    if (need == 0) return;
    const unsigned long long want = ((unsigned long long)epoch << 32) | need;
    unsigned long long* p = const_cast<unsigned long long*>(slot);
    auto load = [p] { return std::atomic_ref<unsigned long long>(*p).load(std::memory_order_acquire); };
    if (!eg_emu_spin_until([load, want] { return load() >= want; })) {
        const unsigned long long got = load();
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_ready_wait(%p, epoch=%u, need=%u): counter %#llx (epoch=%u, count=%u) did not reach %#llx\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, (const void*)slot, epoch, need,
                     got, (unsigned)(got >> 32), (unsigned)got, want);
        std::fflush(stderr);
        std::_Exit(3);
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    std::lock_guard<std::mutex> lock(eg_emu_ready_mu);
    auto it = eg_emu_ready_map.find(slot);
    if (it != eg_emu_ready_map.end() && it->second.epoch == epoch && it->second.poisoned && !it->second.delivered) {
        if (need < it->second.expected) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_ready_wait(%p, epoch=%u, need=%u): need < expected %u\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, (const void*)slot, epoch, need, it->second.expected);
            std::fflush(stderr);
            std::_Exit(3);
        }
        it->second.delivered = true;
        for (auto& b : it->second.bufs) {
            std::memcpy(b.dst, b.data.data(), b.size);
        }
    }
}

// --- warp collectives ------------------------------------------------------

template <typename T> T eg_emu_exchange(unsigned mask, T v, int src) {
    static_assert(sizeof(T) <= 8, "shuffle operand too large");
    eg_emu_warp* w = eg_emu_cur_warp;
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(T));
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = bits;
        w->sync(0xffffffffu, eg_emu_lane);
        uint64_t got = w->val[slot][src & 31];
        T r;
        std::memcpy(&r, &got, sizeof(T));
        return r;
    }
    w->div_val[eg_emu_lane] = bits;
    w->sync(mask, eg_emu_lane);
    uint64_t got = w->div_val[src & 31];
    w->sync(mask, eg_emu_lane);
    T r;
    std::memcpy(&r, &got, sizeof(T));
    return r;
}
// eg_emu_tcgen05_check_taddr records a warp-collective tcgen05.ld or
// tcgen05.st (op, such as "tcgen05.ld.32x32b") of tensor memory address
// taddr by the calling lane. PTX requires every thread of the warp to
// execute the same instruction with the same taddr, the base address of
// the collective operation; the lane each thread accesses is implied by its
// lane id. The k-th such operation of every active lane must therefore
// match the k-th of the first lane to issue it, and a mismatch prints both
// and exits with status 3. The check only records, so it does not change
// how the lanes are scheduled.
inline void eg_emu_tcgen05_check_taddr(const char* op, uint32_t taddr) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (!w) return;
    const int lane = eg_emu_lane;
    std::lock_guard<std::mutex> lock(w->tc_mu);
    const uint32_t k = w->tc_seq[lane]++;
    if (k - w->tc_base == w->tc_ops.size()) {
        w->tc_ops.push_back({op, taddr, lane, 0});
    }
    eg_emu_warp::tc_op& o = w->tc_ops[k - w->tc_base];
    if (std::strcmp(o.op, op) != 0 || o.taddr != taddr) {
        std::fprintf(stderr,
                     "cudahostemu: %s by lane %d of warp %u has taddr 0x%08x, but lane %d issued %s with taddr 0x%08x "
                     "(operation %u of the warp): all lanes must issue the same instruction with the same taddr\n",
                     op, lane, (unsigned)((threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) / 32),
                     (unsigned)taddr, o.lane, o.op, (unsigned)o.taddr, (unsigned)k);
        std::fflush(stderr);
        std::_Exit(3);
    }
    o.seen |= 1u << lane;
    while (!w->tc_ops.empty() && (w->tc_ops.front().seen & w->active_mask) == w->active_mask) {
        w->tc_ops.erase(w->tc_ops.begin());
        w->tc_base++;
    }
}

// eg_emu_warp_butterfly reduces v by op over a full warp as a butterfly of
// __shfl_xor_sync with masks 16, 8, 4, 2 and 1 does, and returns the result
// in every lane. Under fibers it does so in one warp exchange, not five.
template <class Op> float eg_emu_warp_butterfly(float v, Op op) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = __float_as_uint(v);
        w->sync(0xffffffffu, eg_emu_lane);
        float b[32];
        for (int i = 0; i < 32; ++i) b[i] = __uint_as_float((uint32_t)w->val[slot][i]);
        for (int m = 16; m > 0; m >>= 1) {
            float nxt[32];
            for (int i = 0; i < 32; ++i) nxt[i] = op(b[i], b[i ^ m]);
            for (int i = 0; i < 32; ++i) b[i] = nxt[i];
        }
        return b[eg_emu_lane];
    }
    for (int m = 16; m > 0; m >>= 1) v = op(v, eg_emu_exchange(0xffffffffu, v, eg_emu_lane ^ m));
    return v;
}

// eg_emu_warp_sum_many sums each of v[0:n] over a full warp, as
// eg_emu_warp_butterfly does one value.
inline void eg_emu_warp_sum_many(float* v, int n) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->bulk_val[slot][eg_emu_lane].assign(v, v + n);
        w->sync(0xffffffffu, eg_emu_lane);
        for (int k = 0; k < n; ++k) {
            float b[32];
            for (int i = 0; i < 32; ++i) b[i] = w->bulk_val[slot][i][k];
            for (int m = 16; m > 0; m >>= 1) {
                float nxt[32];
                for (int i = 0; i < 32; ++i) nxt[i] = b[i] + b[i ^ m];
                for (int i = 0; i < 32; ++i) b[i] = nxt[i];
            }
            v[k] = b[eg_emu_lane];
        }
        return;
    }
    for (int k = 0; k < n; ++k) {
        float x = v[k];
        for (int m = 16; m > 0; m >>= 1) x += eg_emu_exchange(0xffffffffu, x, eg_emu_lane ^ m);
        v[k] = x;
    }
}
template <typename T> T __shfl_xor_sync(unsigned mask, T v, int m, int = 32) {
    return eg_emu_exchange(mask, v, eg_emu_lane ^ m);
}
template <typename T> T __shfl_sync(unsigned mask, T v, int src, int width = 32) {
    return eg_emu_exchange(mask, v, (eg_emu_lane & ~(width - 1)) | (src & (width - 1)));
}
template <typename T> T __shfl_down_sync(unsigned mask, T v, int d, int width = 32) {
    int sub = eg_emu_lane & (width - 1);
    int src = sub + d < width ? eg_emu_lane + d : eg_emu_lane;
    return eg_emu_exchange(mask, v, src);
}
template <typename T> T __shfl_up_sync(unsigned mask, T v, int d, int width = 32) {
    int sub = eg_emu_lane & (width - 1);
    int src = sub - d >= 0 ? eg_emu_lane - d : eg_emu_lane;
    return eg_emu_exchange(mask, v, src);
}

inline unsigned __ballot_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = pred != 0;
        uint32_t eff = w->sync(0xffffffffu, eg_emu_lane);
        unsigned r = 0;
        for (uint32_t m = eff; m; m &= m - 1) {
            int i = __builtin_ctz(m);
            r |= (unsigned)(w->val[slot][i] & 1) << i;
        }
        return r;
    }
    w->div_val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    unsigned r = 0;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        r |= (unsigned)(w->div_val[i] & 1) << i;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}
inline int __any_sync(unsigned mask, int pred) {
    return __ballot_sync(mask, pred) != 0;
}
inline int __all_sync(unsigned mask, int pred) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && mask == 0xffffffffu && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->val[slot][eg_emu_lane] = pred != 0;
        uint32_t eff = w->sync(0xffffffffu, eg_emu_lane);
        int r = 1;
        for (uint32_t m = eff; m; m &= m - 1) {
            int i = __builtin_ctz(m);
            if (!(w->val[slot][i] & 1)) r = 0;
        }
        return r;
    }
    w->div_val[eg_emu_lane] = pred != 0;
    uint32_t eff = w->sync(mask, eg_emu_lane);
    int r = 1;
    for (uint32_t m = eff; m; m &= m - 1) {
        int i = __builtin_ctz(m);
        if (!(w->div_val[i] & 1)) r = 0;
    }
    w->sync(mask, eg_emu_lane);
    return r;
}

// --- cp.async --------------------------------------------------------------

// cp.async is modeled at its most adversarial legal timing: issue poisons
// the destination with 0xff (a BF16/FP32 NaN, so a read before the matching
// wait_group, or an overwrite of a slot still being read, shows up as NaN),
// and the data lands only when cp.async.wait_group retires its group.
struct eg_emu_cp {
    void* dst;
    unsigned char src[16];
    int n, group;
};
inline thread_local std::vector<eg_emu_cp> eg_emu_cp_pending;
inline thread_local int eg_emu_cp_committed;

inline void eg_emu_cp_async(void* dst, const void* src, int n) {
    eg_emu_cp c{dst, {}, n, -1};
    std::memcpy(c.src, src, n);
    std::memset(dst, 0xff, n);
    eg_emu_cp_pending.push_back(c);
}
inline void eg_emu_cp_async_commit() {
    for (auto& c : eg_emu_cp_pending)
        if (c.group < 0) c.group = eg_emu_cp_committed;
    ++eg_emu_cp_committed;
}
// eg_emu_cp_async_wait retires every committed group except the newest n.
inline void eg_emu_cp_async_wait(int n) {
    int keep = eg_emu_cp_committed - n;
    std::vector<eg_emu_cp> rest;
    for (auto& c : eg_emu_cp_pending) {
        if (c.group >= 0 && c.group < keep) std::memcpy(c.dst, c.src, c.n);
        else rest.push_back(c);
    }
    eg_emu_cp_pending.swap(rest);
}

// --- mbarrier and cp.async.bulk --------------------------------------------

// Hopper mbarriers and bulk copies are modeled adversarially, in the spirit
// of cp.async above. A phase completes when its pending arrivals and its
// transaction bytes (added by arrive.expect_tx, removed by each copy) both
// reach zero, as on the GPU. Issuing a copy fills its destination with 0xff
// and supersedes any undelivered copy it overlaps; the data lands only when
// a thread's eg_emu_mbar_wait (mbarrier.try_wait.parity in a loop) or
// eg_emu_mbar_test_wait (test_wait.parity) observes the completion of the
// copy's phase or a later one. A wait for the wrong parity, which returns at
// once for a phase that has not completed, therefore delivers nothing, and
// a consumer that reads without waiting reads NaN. A wait that is satisfied
// still returns as late as it legally can: only when every other live
// thread of the block is blocked too (or has exited). A producer that does
// not wait for a stage to be released therefore overwrites it, with 0xff,
// before its consumer reads. A thread that waits forever, and an exit with
// transaction bytes outstanding, fail loudly. With EG_EMU_SYNC_MBAR defined,
// as a macro or as an environment variable of the running program, copies
// land at issue and waits return when satisfied.

// eg_emu_sync_mbar reports whether EG_EMU_SYNC_MBAR is defined, as a macro
// or in the environment, which it reads once.
inline bool eg_emu_sync_mbar() {
#if defined(EG_EMU_SYNC_MBAR)
    return true;
#else
    static const bool sync = std::getenv("EG_EMU_SYNC_MBAR") != nullptr;
    return sync;
#endif
}

// The ranges of an mbarrier's counts (.layout::v0): expected and pending
// arrivals, an arrival's count, and the magnitude of the tx-count.
constexpr int64_t eg_emu_mbar_max_count = (1 << 20) - 1;
constexpr int64_t eg_emu_mbar_max_tx = (1 << 20) - 1;

inline std::atomic<uint64_t> eg_emu_mbar_ids{0};

// eg_emu_mbar_fail reports a misuse of an mbarrier by the current thread's
// block and ends the run.
[[noreturn]] inline void eg_emu_mbar_fail(const char* format, ...) {
    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) ", blockIdx.x, blockIdx.y, blockIdx.z);
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
    std::fputc('\n', stderr);
    std::fflush(stderr);
    std::_Exit(3);
}

inline eg_emu_mbar& eg_emu_mbar_get(eg_emu_block* b, uint64_t* bar, const char* op) {
    auto it = b->mbars.find(bar);
    if (it == b->mbars.end()) eg_emu_mbar_fail("%s: uninitialized mbarrier %p", op, (void*)bar);
    if (it->second.inval) eg_emu_mbar_fail("%s: mbarrier %p used after mbarrier.inval", op, (void*)bar);
    return it->second;
}

// An eg_emu_shared_loc is where an address lies in a cluster's per-block
// shared memory: block rank's dynamic shared memory (key empty) or keyed
// region key, size bytes long, at offset off. rank is -1 for any other
// address, such as static __shared__ storage, which the emulation does not
// place in a block.
struct eg_emu_shared_loc {
    int rank = -1;
    std::string key;
    size_t off = 0, size = 0;
};

inline eg_emu_shared_loc eg_emu_shared_find(const void* p) {
    eg_emu_shared_loc loc;
    std::vector<eg_emu_block*> blocks{eg_emu_cur_block};
    if (eg_emu_in_cluster()) blocks = eg_emu_cur_cluster->blocks;
    const unsigned char* q = (const unsigned char*)p;
    for (int r = 0; r < (int)blocks.size(); ++r) {
        eg_emu_block* b = blocks[r];
        if (q >= b->smem.data() && q < b->smem.data() + b->smem.size()) {
            loc.rank = r, loc.off = q - b->smem.data(), loc.size = b->smem.size();
            return loc;
        }
        std::lock_guard<std::mutex> l(b->mu);
        for (auto& [k, buf] : b->keyed)
            if (q >= buf.data() && q < buf.data() + buf.size()) {
                loc.rank = r, loc.key = k, loc.off = q - buf.data(), loc.size = buf.size();
                return loc;
            }
    }
    return loc;
}

// eg_emu_shared_rank returns the cluster rank of the block whose shared
// memory holds p: the current block's for static __shared__ storage.
inline int eg_emu_shared_rank(const void* p) {
    if (!eg_emu_in_cluster()) return eg_emu_rank;
    const int r = eg_emu_shared_find(p).rank;
    return r < 0 ? eg_emu_rank : r;
}

// eg_emu_shared_at returns the address at p's CTA-relative offset in the
// shared memory of cluster rank r (mapa), for the multicast forms.
inline void* eg_emu_shared_at(const void* p, int r, const char* op) {
    if (!eg_emu_in_cluster()) eg_emu_mbar_fail("%s: multicast outside a thread-block cluster", op);
    eg_emu_shared_loc loc = eg_emu_shared_find(p);
    if (loc.rank < 0) eg_emu_mbar_fail("%s: %p is not per-block shared memory (dynamic or CUDAHOSTEMU_SHARED)", op, p);
    eg_emu_block* other = eg_emu_cur_cluster->blocks.at(r);
    if (loc.key.empty()) return other->smem.data() + loc.off;
    return (unsigned char*)other->get(loc.key, loc.size, eg_emu_smem_fill) + loc.off;
}

// eg_emu_mbar_owner returns the block whose shared memory holds the
// mbarrier at bar. Only the shared::cluster forms (remote) may name an
// mbarrier of another block of the cluster, and that block must not have
// exited.
inline eg_emu_block* eg_emu_mbar_owner(uint64_t* bar, bool remote, const char* op) {
    if (!eg_emu_in_cluster()) return eg_emu_cur_block;
    const int r = eg_emu_shared_rank(bar);
    if (r == eg_emu_rank) return eg_emu_cur_block;
    if (!remote)
        eg_emu_mbar_fail("%s: mbarrier %p is in the shared memory of CTA rank %d, not this CTA (rank %d): "
                         "only arrive, arrive_drop, expect_tx and complete_tx reach another CTA's mbarrier (shared::cluster)",
                         op, (void*)bar, r, eg_emu_rank);
    return eg_emu_cur_cluster->blocks[r];
}

// eg_emu_mbar_check_live fails an operation on block b, another block of the
// cluster, after all of b's threads have exited. b->bar_mu must be held.
inline void eg_emu_mbar_check_live(eg_emu_block* b, uint64_t* bar, const char* op) {
    if (b != eg_emu_cur_block && b->live_threads == 0)
        eg_emu_mbar_fail("%s: mbarrier %p belongs to a CTA of the cluster that has exited", op, (void*)bar);
}

// eg_emu_mbar_add_tx adds delta to m's tx-count, which must stay in range.
inline void eg_emu_mbar_add_tx(eg_emu_mbar& m, int64_t delta, uint64_t* bar, const char* op) {
    m.tx += delta;
    if (m.tx > eg_emu_mbar_max_tx || m.tx < -eg_emu_mbar_max_tx)
        eg_emu_mbar_fail("%s: mbarrier %p tx-count %lld outside [-%lld, %lld]", op, (void*)bar, (long long)m.tx,
                         (long long)eg_emu_mbar_max_tx, (long long)eg_emu_mbar_max_tx);
}

// eg_emu_mbar_advance completes m's phase if nothing is pending. b->bar_mu
// must be held.
inline void eg_emu_mbar_advance(eg_emu_block* b, eg_emu_mbar& m) {
    if (m.pending > 0 || m.tx != 0) return;
    ++m.phase;
    m.pending = m.count;
    m.timed_out.clear();
    std::vector<eg_emu_mbar_waiter*> rest;
    for (eg_emu_mbar_waiter* w : m.waiters) {
        if (w->target >= m.phase) {
            rest.push_back(w);
            continue;
        }
        w->done = true;
        w->gen = b->delay_gen;
        --b->waiting_mbar;
        if (!eg_emu_sync_mbar()) ++b->delaying;
    }
    m.waiters.swap(rest);
    b->mbar_cv.notify_all();
}

// eg_emu_mbar_deliver copies the data of m's copies of phase c and earlier
// to their destinations. b->bar_mu must be held.
inline void eg_emu_mbar_deliver(eg_emu_block* b, eg_emu_mbar& m, int64_t c) {
    std::vector<std::pair<unsigned char*, uint64_t>> rest;
    for (auto& [dst, seq] : m.copies) {
        auto it = b->bulk.find(dst);
        if (it == b->bulk.end() || it->second.seq != seq) continue;  // superseded
        if (it->second.phase > c) {
            rest.push_back({dst, seq});
            continue;
        }
        std::memcpy(dst, it->second.data.data(), it->second.data.size());
        b->bulk.erase(it);
    }
    m.copies.swap(rest);
    std::vector<std::pair<int64_t, std::function<void()>>> later;
    for (auto& [phase, effect] : m.effects) {
        if (phase > c) {
            later.push_back({phase, std::move(effect)});
            continue;
        }
        effect();
    }
    m.effects.swap(later);
}

// eg_emu_mbar_inflight reports whether m tracks bytes of its current phase
// that have not completed. b->bar_mu must be held.
inline bool eg_emu_mbar_inflight(eg_emu_block* b, eg_emu_mbar& m) {
    if (m.tx != 0) return true;
    for (auto& [dst, seq] : m.copies) {
        auto it = b->bulk.find(dst);
        if (it != b->bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) return true;
    }
    return false;
}

// eg_emu_mbar_drop_copies forgets m's undelivered copies. b->bar_mu must be
// held.
inline void eg_emu_mbar_drop_copies(eg_emu_block* b, eg_emu_mbar& m) {
    for (auto& [dst, seq] : m.copies) {
        auto c = b->bulk.find(dst);
        if (c != b->bulk.end() && c->second.seq == seq) b->bulk.erase(c);
    }
    m.copies.clear();
}

// eg_emu_mbar_init is mbarrier.init: count arrivals complete each phase.
// Initializing an mbarrier again is allowed only after eg_emu_mbar_inval
// or while it is as a fresh init leaves it.
inline void eg_emu_mbar_init(uint64_t* bar, int count) {
    if (!bar || (uintptr_t)bar % 8 != 0 || count < 1 || count > eg_emu_mbar_max_count)
        eg_emu_mbar_fail("eg_emu_mbar_init(%p, %d): bad barrier address or count", (void*)bar, count);
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, "eg_emu_mbar_init");
    std::lock_guard<std::mutex> lock(b->bar_mu);
    auto it = b->mbars.find(bar);
    if (it != b->mbars.end()) {
        eg_emu_mbar& old = it->second;
        if (!old.waiters.empty())
            eg_emu_mbar_fail("eg_emu_mbar_init: mbarrier %p reinitialized with threads waiting on it", (void*)bar);
        if (!old.inval && (old.phase != 0 || old.pending != old.count || old.tx != 0))
            eg_emu_mbar_fail("eg_emu_mbar_init: mbarrier %p reinitialized while in use (phase %lld, %d of %d arrivals pending, "
                             "tx-count %lld): invalidate it first (mbarrier.inval)",
                             (void*)bar, (long long)old.phase, old.pending, old.count, (long long)old.tx);
        eg_emu_mbar_drop_copies(b, old);
    }
    *bar = 0;
    eg_emu_mbar& m = b->mbars[bar];
    m = eg_emu_mbar{};
    m.count = count;
    m.pending = count;
    m.id = (++eg_emu_mbar_ids) & 0x7fffff;
}

// eg_emu_mbar_inval is mbarrier.inval. Every later operation on bar but
// eg_emu_mbar_init fails. Invalidating an mbarrier that threads wait on or
// whose current phase still expects transaction bytes fails too.
inline void eg_emu_mbar_inval(uint64_t* bar) {
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, "eg_emu_mbar_inval");
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, "eg_emu_mbar_inval");
    if (!m.waiters.empty())
        eg_emu_mbar_fail("eg_emu_mbar_inval: mbarrier %p invalidated with threads waiting on it", (void*)bar);
    if (eg_emu_mbar_inflight(b, m))
        eg_emu_mbar_fail("eg_emu_mbar_inval: mbarrier %p invalidated in phase %lld with %lld transaction bytes outstanding",
                         (void*)bar, (long long)m.phase, (long long)m.tx);
    eg_emu_mbar_drop_copies(b, m);
    m.inval = true;
}

// An arrival's state token, opaque on a device, records the init of the
// barrier (bits 41-63), whether the arrival was .noComplete (bit 40), the
// phase before the arrival (bits 20-39) and the pending count before it
// (bits 0-19).
inline uint64_t eg_emu_mbar_token(const eg_emu_mbar& m, bool no_complete) {
    return m.id << 41 | (uint64_t)no_complete << 40 | ((uint64_t)m.phase & 0xfffff) << 20 | (uint64_t)m.pending;
}

// eg_emu_mbar_token_phase returns the phase that state names: m's current
// phase or the one before it, the only phases a wait may name.
inline int64_t eg_emu_mbar_token_phase(const eg_emu_mbar& m, uint64_t state, uint64_t* bar, const char* op) {
    if ((state >> 41) != m.id)
        eg_emu_mbar_fail("%s: state %#llx is not from an arrival on mbarrier %p since its last init", op,
                         (unsigned long long)state, (void*)bar);
    const uint64_t p = (state >> 20) & 0xfffff;
    if (p == ((uint64_t)m.phase & 0xfffff)) return m.phase;
    if (m.phase > 0 && p == ((uint64_t)(m.phase - 1) & 0xfffff)) return m.phase - 1;
    eg_emu_mbar_fail("%s: state from phase %llu of mbarrier %p, which is in phase %lld: "
                     "a state names the current or the immediately preceding phase",
                     op, (unsigned long long)p, (void*)bar, (long long)m.phase);
}

// eg_emu_mbar_arrive_on is an expect-tx of tx bytes followed by an arrive-on
// of count arrivals on the mbarrier at bar in block b. drop first lowers
// the expected arrivals of later phases by count (arrive_drop), and
// no_complete forbids completing the phase. It returns the state token.
// b->bar_mu must be held.
inline uint64_t eg_emu_mbar_arrive_on(eg_emu_block* b, uint64_t* bar, uint32_t count, uint32_t tx, bool drop,
                                      bool no_complete, const char* op) {
    eg_emu_mbar_check_live(b, bar, op);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    if (count < 1 || count > eg_emu_mbar_max_count)
        eg_emu_mbar_fail("%s: arrival count %u outside [1, %lld]", op, count, (long long)eg_emu_mbar_max_count);
    eg_emu_mbar_add_tx(m, tx, bar, op);
    if ((int64_t)count > m.pending)
        eg_emu_mbar_fail("%s: %u arrivals with %d pending: more than %d arrivals in phase %lld", op, count, m.pending,
                         m.count, (long long)m.phase);
    if (drop) {
        if (m.count - (int)count < 1)
            eg_emu_mbar_fail("%s: dropping %u arrivals leaves mbarrier %p expecting %d", op, count, (void*)bar,
                             m.count - (int)count);
        m.count -= count;
    }
    const uint64_t state = eg_emu_mbar_token(m, no_complete);
    m.pending -= count;
    if (no_complete && m.pending == 0 && m.tx == 0)
        eg_emu_mbar_fail("%s: a .noComplete arrival completes phase %lld of mbarrier %p", op, (long long)m.phase,
                         (void*)bar);
    eg_emu_mbar_advance(b, m);
    return state;
}

// eg_emu_mbar_arrive_at is an arrival on the mbarrier at bar, in this CTA
// or, if remote, in any CTA of the cluster.
inline uint64_t eg_emu_mbar_arrive_at(uint64_t* bar, uint32_t count, uint32_t tx, bool drop, bool no_complete,
                                      bool remote, const char* op) {
    eg_emu_block* b = eg_emu_mbar_owner(bar, remote, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    return eg_emu_mbar_arrive_on(b, bar, count, tx, drop, no_complete, op);
}

// eg_emu_mbar_arrive is mbarrier.arrive.shared::cta with count arrivals. It
// returns the state token that the _state waits take.
inline uint64_t eg_emu_mbar_arrive(uint64_t* bar, uint32_t count = 1) {
    return eg_emu_mbar_arrive_at(bar, count, 0, false, false, false, "eg_emu_mbar_arrive");
}

// eg_emu_mbar_arrive_expect_tx is mbarrier.arrive.expect_tx: the phase
// also waits for tx more bytes of copies.
inline uint64_t eg_emu_mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx) {
    return eg_emu_mbar_arrive_at(bar, 1, tx, false, false, false, "eg_emu_mbar_arrive_expect_tx");
}

// eg_emu_mbar_arrive_no_complete is mbarrier.arrive.noComplete, which must
// not complete the phase.
inline uint64_t eg_emu_mbar_arrive_no_complete(uint64_t* bar, uint32_t count) {
    return eg_emu_mbar_arrive_at(bar, count, 0, false, true, false, "eg_emu_mbar_arrive_no_complete");
}

// eg_emu_mbar_arrive_drop is mbarrier.arrive_drop: count arrivals in this
// phase, and count fewer expected in every later one.
inline uint64_t eg_emu_mbar_arrive_drop(uint64_t* bar, uint32_t count = 1) {
    return eg_emu_mbar_arrive_at(bar, count, 0, true, false, false, "eg_emu_mbar_arrive_drop");
}

// eg_emu_mbar_arrive_drop_expect_tx is mbarrier.arrive_drop.expect_tx.
inline uint64_t eg_emu_mbar_arrive_drop_expect_tx(uint64_t* bar, uint32_t tx) {
    return eg_emu_mbar_arrive_at(bar, 1, tx, true, false, false, "eg_emu_mbar_arrive_drop_expect_tx");
}

// eg_emu_mbar_arrive_drop_no_complete is mbarrier.arrive_drop.noComplete.
inline uint64_t eg_emu_mbar_arrive_drop_no_complete(uint64_t* bar, uint32_t count) {
    return eg_emu_mbar_arrive_at(bar, count, 0, true, true, false, "eg_emu_mbar_arrive_drop_no_complete");
}

// eg_emu_mbar_arrive_cluster is mbarrier.arrive.shared::cluster: bar may be
// in the shared memory of any CTA of the cluster, as eg_emu_map_shared_rank
// (mapa) returns it, and no state is returned.
inline void eg_emu_mbar_arrive_cluster(uint64_t* bar, uint32_t count = 1) {
    eg_emu_mbar_arrive_at(bar, count, 0, false, false, true, "eg_emu_mbar_arrive_cluster");
}

// eg_emu_mbar_arrive_expect_tx_cluster is mbarrier.arrive.expect_tx.
// shared::cluster.
inline void eg_emu_mbar_arrive_expect_tx_cluster(uint64_t* bar, uint32_t tx) {
    eg_emu_mbar_arrive_at(bar, 1, tx, false, false, true, "eg_emu_mbar_arrive_expect_tx_cluster");
}

// eg_emu_mbar_arrive_drop_cluster is mbarrier.arrive_drop.shared::cluster.
inline void eg_emu_mbar_arrive_drop_cluster(uint64_t* bar, uint32_t count = 1) {
    eg_emu_mbar_arrive_at(bar, count, 0, true, false, true, "eg_emu_mbar_arrive_drop_cluster");
}

// eg_emu_cta_mask checks a multicast ctaMask against the cluster's size.
inline void eg_emu_cta_mask(uint32_t mask, const char* op) {
    if (!eg_emu_in_cluster()) eg_emu_mbar_fail("%s: multicast outside a thread-block cluster", op);
    const size_t n = eg_emu_cur_cluster->blocks.size();
    if (mask == 0 || (n < 32 && (mask >> n) != 0))
        eg_emu_mbar_fail("%s: ctaMask %#x names no CTA, or a rank outside the cluster of %zu", op, mask, n);
}

// eg_emu_mbar_arrive_multicast is mbarrier.arrive.shared::cluster.
// multicast::cluster: count arrivals on the mbarrier at bar's CTA-relative
// offset in each CTA of the cluster whose rank is a bit of cta_mask.
inline void eg_emu_mbar_arrive_multicast(uint64_t* bar, uint32_t count, uint32_t cta_mask) {
    const char* op = "eg_emu_mbar_arrive_multicast";
    eg_emu_cta_mask(cta_mask, op);
    for (int r = 0; r < 32; ++r)
        if (cta_mask >> r & 1) {
            uint64_t* p = (uint64_t*)eg_emu_shared_at(bar, r, op);
            eg_emu_block* b = eg_emu_cur_cluster->blocks[r];
            std::lock_guard<std::mutex> lock(b->bar_mu);
            eg_emu_mbar_arrive_on(b, p, count, 0, false, false, op);
        }
}

// eg_emu_mbar_tx_at adds delta to the tx-count of the mbarrier at bar, in
// any CTA of the cluster, and completes its phase if that leaves nothing
// pending.
inline void eg_emu_mbar_tx_at(uint64_t* bar, int64_t delta, const char* op) {
    eg_emu_block* b = eg_emu_mbar_owner(bar, true, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar_check_live(b, bar, op);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    eg_emu_mbar_add_tx(m, delta, bar, op);
    eg_emu_mbar_advance(b, m);
}

// eg_emu_mbar_expect_tx is mbarrier.expect_tx: the current phase also waits
// for tx bytes, with no arrival. bar may be in any CTA of the cluster.
inline void eg_emu_mbar_expect_tx(uint64_t* bar, uint32_t tx) { eg_emu_mbar_tx_at(bar, tx, "eg_emu_mbar_expect_tx"); }

// eg_emu_mbar_complete_tx is mbarrier.complete_tx: tx bytes of the current
// phase complete without a copy, which may complete the phase. bar may be
// in any CTA of the cluster.
inline void eg_emu_mbar_complete_tx(uint64_t* bar, uint32_t tx) {
    eg_emu_mbar_tx_at(bar, -(int64_t)tx, "eg_emu_mbar_complete_tx");
}

// eg_emu_mbar_pending_count is mbarrier.pending_count: the pending count
// before the .noComplete arrival that returned state.
inline uint32_t eg_emu_mbar_pending_count(uint64_t state) {
    if ((state >> 41) == 0 || !(state >> 40 & 1))
        eg_emu_mbar_fail("eg_emu_mbar_pending_count: state %#llx is not from a .noComplete arrival",
                         (unsigned long long)state);
    return (uint32_t)(state & 0xfffff);
}

// eg_emu_mbar_arrive_effect is an arrival on bar by an asynchronous
// operation, such as tcgen05.commit, whose result effect makes visible. Like
// a bulk copy's data, the effect takes place only when a thread's wait
// observes the completion of the phase the arrival belongs to, or a later
// one; with EG_EMU_SYNC_MBAR defined it takes place at once. effect runs
// with the block's barrier mutex held.
inline void eg_emu_mbar_arrive_effect(uint64_t* bar, std::function<void()> effect) {
    const char* op = "eg_emu_mbar_arrive_effect";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    if (eg_emu_sync_mbar()) {
        effect();
    } else {
        eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
        m.effects.push_back({m.phase, std::move(effect)});
    }
    eg_emu_mbar_arrive_on(b, bar, 1, 0, false, false, op);
}

// eg_emu_mbar_poll_stuck fails a wait in a cluster of two or more blocks
// once no thread of the cluster can run, or after eg_emu_wait_timeout. It
// is called with lock, b->bar_mu, held and releases it meanwhile.
inline void eg_emu_mbar_poll_stuck(std::unique_lock<std::mutex>& lock, eg_emu_block* b, eg_emu_mbar_waiter& w,
                                   std::chrono::steady_clock::time_point t0) {
    lock.unlock();
    const bool stuck = eg_emu_stuck();
    lock.lock();
    if (w.done) return;
    if (stuck)
        eg_emu_mbar_fail("deadlock in mbarrier wait: no thread of the cluster can run (%d threads of this block in mbarrier waits)",
                         b->waiting_mbar);
    if (std::chrono::steady_clock::now() - t0 > eg_emu_wait_timeout())
        eg_emu_mbar_fail("mbarrier wait timed out after EG_EMU_WAIT_TIMEOUT_MS");
}

// eg_emu_mbar_await waits for the completion of phase target of m, the
// mbarrier at bar in block b (lock holds b->bar_mu), and delivers it.
// target is m.phase, the current phase, or m.phase - 1, which has
// completed. A satisfied wait returns only once b is quiescent, as
// eg_emu_mbar_wait describes. bounded makes it a try_wait, whose time limit
// may expire before the phase completes: the first bounded wait of each
// thread on an incomplete phase returns false at once, so a kernel that
// takes one try_wait for a completed wait fails; the thread's next waits
// on the phase block until it completes. It reports whether the phase
// completed.
inline bool eg_emu_mbar_await(std::unique_lock<std::mutex>& lock, eg_emu_block* b, eg_emu_mbar& m, int64_t target,
                              bool bounded) {
    int64_t c;  // the completed phase the wait observes
    uint64_t gen;
    if (target < m.phase) {
        c = target;
        gen = b->delay_gen;
        if (!eg_emu_sync_mbar()) ++b->delaying;
    } else {
        if (bounded) {
            const int tid = (int)(threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z));
            if (std::find(m.timed_out.begin(), m.timed_out.end(), tid) == m.timed_out.end()) {
                m.timed_out.push_back(tid);
                return false;
            }
        }
        eg_emu_mbar_waiter w{m.phase};
        m.waiters.push_back(&w);
        ++b->waiting_mbar;
        eg_emu_check_deadlock(b, "mbarrier wait");
        eg_emu_release_delayers(b);
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned polls = 1; !w.done; ++polls) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            eg_emu_check_deadlock(b, "mbarrier wait");
            eg_emu_release_delayers(b);
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->mbar_mask != 0) {
                eg_emu_cur_warp->runnable_mask |= eg_emu_cur_warp->mbar_mask;
                eg_emu_cur_warp->mbar_mask = 0;
            }
            if (!w.done && polls % 16 == 0 && eg_emu_in_cluster()) eg_emu_mbar_poll_stuck(lock, b, w, t0);
        }
        c = w.target;
        gen = w.gen;
    }
    if (!eg_emu_sync_mbar()) {
        while (b->delay_gen == gen) {
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->runnable_mask != (1u << eg_emu_lane)) {
                eg_emu_cur_warp->yield_mbar(lock);
                continue;
            }
            if (eg_emu_quiescent(b)) {
                ++b->delay_gen;
                b->delaying = 0;
                b->mbar_cv.notify_all();
                break;
            }
            b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
            if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode && eg_emu_cur_warp->mbar_mask != 0) {
                eg_emu_cur_warp->runnable_mask |= eg_emu_cur_warp->mbar_mask;
                eg_emu_cur_warp->mbar_mask = 0;
            }
        }
    }
    if (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode) {
        eg_emu_cur_warp->finish_mbar(lock);
    }
    eg_emu_mbar_deliver(b, m, c);
    return true;
}

// eg_emu_mbar_parity_phase returns the phase that phase_parity names: the
// current phase, if its parity is phase_parity, else the one before it.
inline int64_t eg_emu_mbar_parity_phase(const eg_emu_mbar& m, int phase_parity, const char* op) {
    if (phase_parity != 0 && phase_parity != 1) eg_emu_mbar_fail("%s: phase parity %d is not 0 or 1", op, phase_parity);
    return (m.phase & 1) == phase_parity ? m.phase : m.phase - 1;
}

// eg_emu_mbar_lag, under EG_EMU_LAG_LANE=L, holds lane L of every warp at
// the start of each parity wait until every other thread of b is blocked
// in a barrier or wait (or has exited), so the wait picks its phase as
// late as a scheduler could make it: a lane that reaches a parity wait
// after its warp's other lanes have let the barrier complete twice blocks
// on a phase that has not begun. lock holds b->bar_mu. It does nothing on
// the fiber engine.
inline void eg_emu_mbar_lag(std::unique_lock<std::mutex>& lock, eg_emu_block* b) {
#ifdef EG_EMU_LAG_LANE
    if (eg_emu_lane != EG_EMU_LAG_LANE || (eg_emu_cur_warp && eg_emu_cur_warp->fiber_mode)) return;
    ++b->lagging;
    eg_emu_release_delayers(b);
    while (b->delaying > 0 || b->waiting_named + b->waiting_sync + b->waiting_mbar + b->warp_stalled.load() +
                                      b->cluster_stalled.load() + (int)b->spins.size() + b->lagging <
                                  b->live_threads) {
        eg_emu_release_delayers(b);
        b->mbar_cv.wait_for(lock, std::chrono::microseconds(200));
    }
    --b->lagging;
#else
    (void)lock;
    (void)b;
#endif
}

// eg_emu_mbar_wait is a loop on mbarrier.try_wait.parity: it returns once
// the phase with parity phase_parity (the current phase, if its parity is
// phase_parity, else the one before it) has completed.
inline void eg_emu_mbar_wait(uint64_t* bar, int phase_parity) {
    const char* op = "eg_emu_mbar_wait";
    if (phase_parity != 0 && phase_parity != 1) eg_emu_mbar_fail("%s: phase parity %d is not 0 or 1", op, phase_parity);
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::unique_lock<std::mutex> lock(b->bar_mu);
    eg_emu_mbar_lag(lock, b);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    eg_emu_mbar_await(lock, b, m, eg_emu_mbar_parity_phase(m, phase_parity, op), false);
}

// eg_emu_mbar_wait_state is a loop on mbarrier.try_wait with the state an
// arrival on bar returned: it returns once that arrival's phase completes.
inline void eg_emu_mbar_wait_state(uint64_t* bar, uint64_t state) {
    const char* op = "eg_emu_mbar_wait_state";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::unique_lock<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    eg_emu_mbar_await(lock, b, m, eg_emu_mbar_token_phase(m, state, bar, op), false);
}

// eg_emu_mbar_try_wait is one mbarrier.try_wait.parity, with an optional
// time hint in nanoseconds: it reports whether the phase with parity
// phase_parity has completed, and may report false before it does (see
// eg_emu_mbar_await). The emulation keeps no clock; time_hint_ns does not
// change the result.
inline bool eg_emu_mbar_try_wait(uint64_t* bar, int phase_parity, uint32_t time_hint_ns = 0) {
    (void)time_hint_ns;
    const char* op = "eg_emu_mbar_try_wait";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::unique_lock<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    return eg_emu_mbar_await(lock, b, m, eg_emu_mbar_parity_phase(m, phase_parity, op), true);
}

// eg_emu_mbar_try_wait_state is one mbarrier.try_wait with a state token.
inline bool eg_emu_mbar_try_wait_state(uint64_t* bar, uint64_t state, uint32_t time_hint_ns = 0) {
    (void)time_hint_ns;
    const char* op = "eg_emu_mbar_try_wait_state";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::unique_lock<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    return eg_emu_mbar_await(lock, b, m, eg_emu_mbar_token_phase(m, state, bar, op), true);
}

// eg_emu_mbar_test_wait is mbarrier.test_wait.parity: it reports, without
// blocking or delay, whether the phase with parity phase_parity has
// completed.
inline bool eg_emu_mbar_test_wait(uint64_t* bar, int phase_parity) {
    const char* op = "eg_emu_mbar_test_wait";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    if ((m.phase & 1) == (phase_parity & 1)) return false;
    eg_emu_mbar_deliver(b, m, m.phase - 1);
    return true;
}

// eg_emu_mbar_test_wait_state is mbarrier.test_wait with a state token.
inline bool eg_emu_mbar_test_wait_state(uint64_t* bar, uint64_t state) {
    const char* op = "eg_emu_mbar_test_wait_state";
    eg_emu_block* b = eg_emu_mbar_owner(bar, false, op);
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    const int64_t p = eg_emu_mbar_token_phase(m, state, bar, op);
    if (p == m.phase) return false;
    eg_emu_mbar_deliver(b, m, p);
    return true;
}

// eg_emu_bulk_issue_in queues data for dst against the current phase of the
// mbarrier at bar, both in block b.
inline void eg_emu_bulk_issue_in(eg_emu_block* b, unsigned char* dst, std::vector<unsigned char> data, uint64_t* bar,
                                 const char* op) {
    const size_t n = data.size();
    std::lock_guard<std::mutex> lock(b->bar_mu);
    eg_emu_mbar_check_live(b, bar, op);
    eg_emu_mbar& m = eg_emu_mbar_get(b, bar, op);
    auto it = b->bulk.lower_bound(dst);
    if (it != b->bulk.begin()) {
        auto p = std::prev(it);
        if (p->first + p->second.data.size() > dst) it = p;
    }
    while (it != b->bulk.end() && it->first < dst + n) it = b->bulk.erase(it);
    // The bytes complete one at a time: if the phase's count runs out
    // within the copy, the phase completes there and the copy, not fully
    // landed, belongs to the next one.
    int64_t rest = (int64_t)n;
    if (m.pending == 0 && m.tx > 0 && m.tx < rest) {
        rest -= m.tx;
        m.tx = 0;
        eg_emu_mbar_advance(b, m);
    }
    if (eg_emu_sync_mbar()) {
        std::memcpy(dst, data.data(), n);
    } else {
        std::memset(dst, 0xff, n);
        const uint64_t seq = ++b->bulk_seq;
        b->bulk.emplace(dst, eg_emu_bulk{bar, m.phase, seq, std::move(data)});
        m.copies.push_back({dst, seq});
    }
    eg_emu_mbar_add_tx(m, -rest, bar, op);
    eg_emu_mbar_advance(b, m);
}

// eg_emu_bulk_issue queues data for dst against bar's current phase. In a
// cluster dst and bar may be in another CTA, but in the same one.
inline void eg_emu_bulk_issue(unsigned char* dst, std::vector<unsigned char> data, uint64_t* bar, const char* op) {
    eg_emu_block* b = eg_emu_cur_block;
    if (eg_emu_in_cluster()) {
        const int rd = eg_emu_shared_rank(dst), rb = eg_emu_shared_rank(bar);
        if (rd != rb)
            eg_emu_mbar_fail("%s: destination %p in CTA rank %d but mbarrier %p in CTA rank %d", op, (void*)dst, rd,
                             (void*)bar, rb);
        b = eg_emu_cur_cluster->blocks[rb];
    }
    eg_emu_bulk_issue_in(b, dst, std::move(data), bar, op);
}

// eg_emu_bulk_issue_multicast queues data, as eg_emu_bulk_issue does, at
// dst's CTA-relative offset in each CTA of the cluster whose rank is a bit
// of cta_mask, against the mbarrier at bar's offset in that CTA.
inline void eg_emu_bulk_issue_multicast(unsigned char* dst, const std::vector<unsigned char>& data, uint64_t* bar,
                                        uint32_t cta_mask, const char* op) {
    eg_emu_cta_mask(cta_mask, op);
    for (int r = 0; r < 32; ++r)
        if (cta_mask >> r & 1)
            eg_emu_bulk_issue_in(eg_emu_cur_cluster->blocks[r], (unsigned char*)eg_emu_shared_at(dst, r, op), data,
                                 (uint64_t*)eg_emu_shared_at(bar, r, op), op);
}

// eg_emu_cp_async_bulk is cp.async.bulk.shared::cluster.global.mbarrier::
// complete_tx::bytes: size bytes, a multiple of 16, between 16-byte aligned
// addresses.
inline void eg_emu_cp_async_bulk(void* smem_dst, const void* gmem_src, uint32_t size, uint64_t* bar) {
    if (size == 0 || size % 16 != 0 || (uintptr_t)smem_dst % 16 != 0 || (uintptr_t)gmem_src % 16 != 0) {
        std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) eg_emu_cp_async_bulk(%p, %p, %u): size must be a positive multiple of 16 and addresses 16-byte aligned\n",
                     blockIdx.x, blockIdx.y, blockIdx.z, smem_dst, gmem_src, size);
        std::fflush(stderr);
        std::_Exit(3);
    }
    const unsigned char* src = (const unsigned char*)gmem_src;
    eg_emu_bulk_issue((unsigned char*)smem_dst, std::vector<unsigned char>(src, src + size), bar, "eg_emu_cp_async_bulk");
}

// eg_emu_cp_async_bulk_multicast is the .multicast::cluster form of
// eg_emu_cp_async_bulk: the bytes land at smem_dst's CTA-relative offset in
// each CTA of the cluster whose rank is a bit of cta_mask, and complete on
// the mbarrier at bar's offset in that CTA.
inline void eg_emu_cp_async_bulk_multicast(void* smem_dst, const void* gmem_src, uint32_t size, uint64_t* bar,
                                           uint16_t cta_mask) {
    const char* op = "eg_emu_cp_async_bulk_multicast";
    if (size == 0 || size % 16 != 0 || (uintptr_t)smem_dst % 16 != 0 || (uintptr_t)gmem_src % 16 != 0)
        eg_emu_mbar_fail("%s(%p, %p, %u): size must be a positive multiple of 16 and addresses 16-byte aligned", op,
                         smem_dst, gmem_src, size);
    const unsigned char* src = (const unsigned char*)gmem_src;
    eg_emu_bulk_issue_multicast((unsigned char*)smem_dst, std::vector<unsigned char>(src, src + size), bar, cta_mask, op);
}

// An eg_emu_tensor_map stands in for a 2D CUtensorMap made by
// cuTensorMapEncodeTiled: a row-major global tensor of dims[1] rows of
// dims[0] elements, rows stride bytes apart, read box[1] rows of box[0]
// elements at a time, with no swizzle or the 128-byte swizzle.
struct eg_emu_tensor_map {
    const unsigned char* base;
    uint32_t elem_bytes;
    uint64_t dims[2];
    uint64_t stride;
    uint32_t box[2];
    bool swizzle_128b;
};

inline eg_emu_tensor_map eg_emu_make_tensor_map_2d(const void* base, uint32_t elem_bytes, uint64_t inner, uint64_t outer,
                                                   uint64_t stride_bytes, uint32_t box_inner, uint32_t box_outer, bool swizzle_128b) {
    const uint64_t row = (uint64_t)box_inner * elem_bytes;
    if (!base || (uintptr_t)base % 16 != 0 || stride_bytes % 16 != 0 || row % 16 != 0 ||
        box_inner < 1 || box_inner > 256 || box_outer < 1 || box_outer > 256 || (swizzle_128b && row != 128)) {
        std::fprintf(stderr, "cudahostemu: eg_emu_make_tensor_map_2d: bad tensor map (box row %llu bytes, stride %llu)\n",
                     (unsigned long long)row, (unsigned long long)stride_bytes);
        std::fflush(stderr);
        std::_Exit(3);
    }
    return {(const unsigned char*)base, elem_bytes, {inner, outer}, stride_bytes, {box_inner, box_outer}, swizzle_128b};
}

// eg_emu_tensor_box_2d returns the box of map at element (c0, c1) as it
// lands in shared memory at smem_dst, rows box[0] elements apart, elements
// outside the tensor zero, and with the 128-byte swizzle 16-byte chunk j
// of row r at chunk j ^ (r % 8). A swizzled box must start 1024-byte
// aligned in dynamic shared memory, so that the swizzle matches wgmma's.
inline std::vector<unsigned char> eg_emu_tensor_box_2d(void* smem_dst, const eg_emu_tensor_map* map, int c0, int c1,
                                                       const char* op) {
    // Alignment is relative to the start of dynamic shared memory, which the
    // emulation treats as 1024-byte aligned.
    unsigned char* dst = (unsigned char*)smem_dst;
    const unsigned char* smem = eg_emu_dynamic_smem();
    const bool dynamic = dst >= smem && dst < smem + eg_emu_cur_block->smem.size();
    const uintptr_t addr = dynamic ? (uintptr_t)(dst - smem) : (uintptr_t)dst;
    if (addr % 128 != 0 || (map->swizzle_128b && (!dynamic || addr % 1024 != 0)))
        eg_emu_mbar_fail("%s: destination %p misaligned for the box", op, smem_dst);
    const uint32_t eb = map->elem_bytes, row = map->box[0] * eb;
    std::vector<unsigned char> data((size_t)row * map->box[1], 0);
    for (uint32_t r = 0; r < map->box[1]; ++r) {
        const int64_t y = (int64_t)c1 + r;
        for (uint32_t i = 0; i < map->box[0]; ++i) {
            const int64_t x = (int64_t)c0 + i;
            if (x < 0 || y < 0 || (uint64_t)x >= map->dims[0] || (uint64_t)y >= map->dims[1]) continue;
            uint32_t o = r * row + i * eb;
            if (map->swizzle_128b) o ^= ((o >> 7) & 7u) << 4;
            std::memcpy(&data[o], map->base + (uint64_t)y * map->stride + (uint64_t)x * eb, eb);
        }
    }
    return data;
}

// eg_emu_cp_async_bulk_tensor_2d is cp.async.bulk.tensor.2d.shared::cluster.
// global.tile.mbarrier::complete_tx::bytes: the box at element (c0, c1)
// lands at smem_dst as eg_emu_tensor_box_2d describes.
inline void eg_emu_cp_async_bulk_tensor_2d(void* smem_dst, const eg_emu_tensor_map* map, int c0, int c1, uint64_t* bar) {
    const char* op = "eg_emu_cp_async_bulk_tensor_2d";
    eg_emu_bulk_issue((unsigned char*)smem_dst, eg_emu_tensor_box_2d(smem_dst, map, c0, c1, op), bar, op);
}

// eg_emu_cp_async_bulk_tensor_2d_multicast is the .multicast::cluster form
// of eg_emu_cp_async_bulk_tensor_2d: the box lands at smem_dst's
// CTA-relative offset in each CTA of the cluster whose rank is a bit of
// cta_mask, and completes bytes on the mbarrier at bar's offset in that CTA.
inline void eg_emu_cp_async_bulk_tensor_2d_multicast(void* smem_dst, const eg_emu_tensor_map* map, int c0, int c1,
                                                     uint64_t* bar, uint16_t cta_mask) {
    const char* op = "eg_emu_cp_async_bulk_tensor_2d_multicast";
    eg_emu_bulk_issue_multicast((unsigned char*)smem_dst, eg_emu_tensor_box_2d(smem_dst, map, c0, c1, op), bar, cta_mask, op);
}

// --- conversions -----------------------------------------------------------

// eg_emu_f32_to_bf16 rounds to nearest even (cvt.rn.bf16.f32); a NaN keeps
// its sign.
inline uint16_t eg_emu_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0 | ((u >> 16) & 0x8000);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// eg_emu_f32_to_f16 rounds to nearest even (cvt.rn.f16.f32).
inline uint16_t eg_emu_f32_to_f16(float f) {
    const uint32_t u = __float_as_uint(f), s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7e00u;
    if (a >= 0x477ff000u) return s | 0x7c00u;
    if (a < 0x38800000u) return s | (uint16_t)std::nearbyint(__uint_as_float(a) * 16777216.0f);
    uint32_t r = (((a >> 23) - 112u) << 10) | ((a >> 13) & 0x3ffu);
    const uint32_t rem = a & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return s | r;
}

inline float eg_emu_f16_value(uint32_t h) {
    const int e = (h >> 10) & 31, m = h & 0x3ff;
    const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 0x400), e - 25);
    return h & 0x8000u ? -v : v;
}

// eg_emu_f32_to_e4m3 converts to float8_e4m3fn, saturating to finite and
// rounding to nearest even.
inline uint8_t eg_emu_f32_to_e4m3(float f) {
    uint32_t bits = __float_as_uint(f);
    uint8_t sign = (bits >> 24) & 0x80;
    uint32_t a = bits & 0x7fffffffu;
    if (a > 0x7f800000u) return sign | 0x7f;
    if (a >= 0x43e00000u) return sign | 0x7e;
    if (a < 0x3c800000u) return sign | (uint8_t)std::nearbyint(__uint_as_float(a) * 512.0f);
    int e = (int)(a >> 23) - 127 + 7;
    uint32_t m = (a >> 20) & 7u, rem = a & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        if (++m == 8) { m = 0; ++e; }
    }
    if (e > 15 || (e == 15 && m == 7)) return sign | 0x7e;
    return sign | (uint8_t)(e << 3) | (uint8_t)m;
}

inline float eg_emu_e4m3(uint32_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    float v = e == 15 && m == 7 ? NAN : e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
    return b & 0x80 ? -v : v;
}

// moe8ops's names. f2bf, unlike eg_emu_f32_to_bf16, returns a positive NaN.
inline float bf2f(__nv_bfloat16 v) { return __uint_as_float((uint32_t)v.b << 16); }
inline __nv_bfloat16 f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return {0x7fc0};
    u += 0x7fffu + ((u >> 16) & 1u);
    return {(uint16_t)(u >> 16)};
}
inline uint8_t e4m3(float f) { return eg_emu_f32_to_e4m3(f); }

inline float2 __bfloat1622float2(__nv_bfloat162 v) { return {bf2f(v.x), bf2f(v.y)}; }
inline __nv_bfloat162 __float22bfloat162_rn(float2 v) { return {f2bf(v.x), f2bf(v.y)}; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {f2bf(a), f2bf(b)}; }
inline float __bfloat162float(__nv_bfloat16 v) { return bf2f(v); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return f2bf(f); }

enum { __NV_SATFINITE = 1, __NV_E4M3 = 1 };
inline uint16_t __nv_cvt_float2_to_fp8x2(float2 v, int, int) {
    return (uint16_t)e4m3(v.x) | ((uint16_t)e4m3(v.y) << 8);
}

// eg_emu_e4m3x2_to_f16x2 converts the low two E4M3 bytes of x to packed F16x2 (cvt.rn.f16x2.e4m3x2).
inline uint32_t eg_emu_e4m3x2_to_f16x2(uint32_t x) {
    uint16_t lo = eg_emu_f32_to_f16(eg_emu_e4m3(x & 0xffu));
    uint16_t hi = eg_emu_f32_to_f16(eg_emu_e4m3((x >> 8) & 0xffu));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
inline uint32_t cvt_e4m3x2_to_f16x2(uint32_t x) { return eg_emu_e4m3x2_to_f16x2(x); }
inline uint32_t e4m3x2_to_f16x2(uint32_t x) { return eg_emu_e4m3x2_to_f16x2(x); }

// eg_emu_e2m1 decodes a 4-bit float4_e2m1fn code (bit 3 is sign).
inline float eg_emu_e2m1(uint32_t code) {
    static constexpr float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = grid[code & 7u];
    return (code & 8u) ? -v : v;
}

// eg_emu_e2m1x2_to_f16x2 converts the two E2M1 nibbles in the low byte of byte
// (low nibble to bits 0..15, high nibble to bits 16..31) to packed F16x2
// (cvt.rn.f16x2.e2m1x2, PTX ISA 8.6+ / sm_100a+).
inline uint32_t eg_emu_e2m1x2_to_f16x2(uint32_t byte) {
    const uint16_t lo = eg_emu_f32_to_f16(eg_emu_e2m1(byte & 0xfu));
    const uint16_t hi = eg_emu_f32_to_f16(eg_emu_e2m1((byte >> 4) & 0xfu));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
inline uint32_t cvt_e2m1x2_to_f16x2(uint32_t byte) { return eg_emu_e2m1x2_to_f16x2(byte); }

inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) {
        bytes[i] = (a >> (8 * i)) & 0xffu;
        bytes[4 + i] = (b >> (8 * i)) & 0xffu;
    }
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) r |= (uint32_t)bytes[(s >> (4 * i)) & 7u] << (8 * i);
    return r;
}

inline uint32_t eg_emu_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) { bytes[i] = a >> (8 * i); bytes[4 + i] = b >> (8 * i); }
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (4 * i)) & 15u;
        uint8_t v = bytes[s & 7];
        if (s & 8) v = (v & 0x80) ? 0xff : 0x00;
        r |= (uint32_t)v << (8 * i);
    }
    return r;
}

// --- matrix instructions ---------------------------------------------------

// ldmatrix .m8n8.x4 .b16: lane l supplies the row address of matrix l/8,
// row l%8; register j of lane l receives matrix j, row l/4, columns
// 2(l%4) and 2(l%4)+1.
inline void eg_emu_ldmatrix_x4(uint32_t r[4], const void* row, bool trans) {
    eg_emu_warp* w = eg_emu_cur_warp;
    if (w->fiber_mode && w->active_mask == 0xffffffffu) {
        unsigned slot = w->full_gen & 1u;
        w->ptr[slot][eg_emu_lane] = row;
        w->sync(0xffffffffu, eg_emu_lane);
        if (w->ldmat_gen != w->full_gen) {
            w->ldmat_gen = w->full_gen;
            for (int l = 0; l < 32; ++l) {
                for (int j = 0; j < 4; ++j) {
                    uint16_t h[2];
                    for (int k = 0; k < 2; ++k) {
                        int rr = l / 4, cc = 2 * (l % 4) + k;
                        if (trans) std::swap(rr, cc);
                        std::memcpy(&h[k], (const uint16_t*)w->ptr[slot][8 * j + rr] + cc, 2);
                    }
                    w->ldmat_out[slot][l][j] = h[0] | ((uint32_t)h[1] << 16);
                }
            }
        }
        for (int j = 0; j < 4; ++j) r[j] = w->ldmat_out[slot][eg_emu_lane][j];
        return;
    }
    w->ptr[0][eg_emu_lane] = row;
    w->sync(0xffffffffu, eg_emu_lane);
    for (int j = 0; j < 4; ++j) {
        uint16_t h[2];
        for (int k = 0; k < 2; ++k) {
            int rr = eg_emu_lane / 4, cc = 2 * (eg_emu_lane % 4) + k;
            if (trans) std::swap(rr, cc);
            std::memcpy(&h[k], (const uint16_t*)w->ptr[0][8 * j + rr] + cc, 2);
        }
        r[j] = h[0] | ((uint32_t)h[1] << 16);
    }
    w->sync(0xffffffffu, eg_emu_lane);
}

inline float eg_emu_bf16(uint32_t reg, int half) { return __uint_as_float((half ? reg >> 16 : reg & 0xffffu) << 16); }
inline float eg_emu_f16(uint32_t reg, int half) { return eg_emu_f16_value(half ? reg >> 16 : reg & 0xffffu); }

// mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}, fragments per the PTX ISA:
// g = lane/4, t = lane%4; a0 (g, 2t..), a1 (g+8, 2t..), a2 (g, 2t+8..), a3 (g+8, 2t+8..);
// b0 (k 2t.., n g), b1 (k 2t+8.., n g); c0,c1 (g, 2t..), c2,c3 (g+8, 2t..).
template <float (*eg_emu_elem)(uint32_t, int)>
inline void eg_emu_mma_16816(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 8) / 2;
        int reg = (row / 8) + 2 * (col / 8);
        return eg_emu_elem(w->regs[slot][lane][reg], col & 1);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 8) / 2;
        return eg_emu_elem(w->regs[slot][lane][4 + k / 8], k & 1);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 16; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}

inline void eg_emu_mma_bf16_16816(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_mma_16816<eg_emu_bf16>(d, a, b, c);
}
inline void eg_emu_mma_f16_16816(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_mma_16816<eg_emu_f16>(d, a, b, c);
}

// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32: as m16n8k16 with four
// k values per register (low byte first): a0 (g, 4t..), a1 (g+8, 4t..),
// a2 (g, 4t+16..), a3 (g+8, 4t+16..); b0 (k 4t.., n g), b1 (k 4t+16.., n g).
inline void eg_emu_mma_e4m3_16832(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    w->sync(0xffffffffu, eg_emu_lane);
    auto A = [&](int row, int col) {
        int lane = (row % 8) * 4 + (col % 16) / 4;
        int reg = (row / 8) + 2 * (col / 16);
        return eg_emu_e4m3((w->regs[slot][lane][reg] >> (8 * (col % 4))) & 0xff);
    };
    auto B = [&](int k, int col) {
        int lane = col * 4 + (k % 16) / 4;
        return eg_emu_e4m3((w->regs[slot][lane][4 + k / 16] >> (8 * (k % 4))) & 0xff);
    };
    int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float acc = c[i];
        for (int k = 0; k < 32; ++k) acc += A(row, k) * B(k, col);
        out[i] = acc;
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}

// eg_emu_nvfp4_accumulate is one output element of the NVFP4 MMA below as
// sm_121a computes it, the same model as mxfp4.NVFP4MMAAccumulate
// (raw39-rz-c+4): c plus the 64 products a[k]*b[k]*sfa[k/16]*sfb[k/16].
// Each product is anchored at its unnormalised exponent
// ilogb(a)+ilogb(b)+ilogb(sfa)+ilogb(sfb) and c at ilogb(c)+4; bits more
// than 39 places below the largest anchor are dropped toward zero, the
// rest is summed exactly in double, and the sum is truncated to float.
inline float eg_emu_nvfp4_accumulate(float c, const float a[64], const float b[64], const float sfa[4], const float sfb[4]) {
    int anchor = INT_MIN;
    if (c != 0.0f) anchor = std::ilogb((double)c) + 4;
    double prod[64];
    for (int k = 0; k < 64; ++k) {
        const double sa = sfa[k / 16], sb = sfb[k / 16];
        prod[k] = (double)a[k] * (double)b[k] * sa * sb;  // exact
        if (prod[k] == 0.0) continue;
        const int e = std::ilogb((double)a[k]) + std::ilogb((double)b[k]) + std::ilogb(sa) + std::ilogb(sb);
        if (e > anchor) anchor = e;
    }
    if (anchor == INT_MIN) return c;
    const double unit = std::ldexp(1.0, anchor - 39);
    double s = std::trunc((double)c / unit) * unit;
    for (int k = 0; k < 64; ++k) s += std::trunc(prod[k] / unit) * unit;  // exact: under 2^(anchor+11)
    float f = (float)s;
    if (std::fabs((double)f) > std::fabs(s)) f = std::nextafterf(f, 0.0f);
    return f;
}

// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// (sm_100a / sm_120a / sm_121a Blackwell block-scaled NVFP4 MMA):
// g = lane/4, t = lane%4; each 32-bit register holds 8 E2M1 nibbles (k ascending from low nibble):
//   a0: row g,   k = 8t..8t+7;      a1: row g+8, k = 8t..8t+7;
//   a2: row g,   k = 8t+32..8t+39;  a3: row g+8, k = 8t+32..8t+39;
//   b0: col g,   k = 8t..8t+7;      b1: col g,   k = 8t+32..8t+39.
// sfa on lane (row%8)*4 + (row/8) holds the 4 E4M3 block-16 scales for A[row, 16*blk..16*blk+15]
// in byte blk (0..3); sfb on lane col*4 holds the 4 E4M3 block-16 scales for B[col, 16*blk..16*blk+15]
// in byte blk (0..3). Accumulates into d[0..3] in place, each element by
// eg_emu_nvfp4_accumulate.
inline void eg_emu_mma_nvfp4_16864(float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa, uint32_t sfb) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    uint32_t* mine = w->regs[slot][eg_emu_lane];
    for (int i = 0; i < 4; ++i) mine[i] = a[i];
    mine[4] = b[0];
    mine[5] = b[1];
    mine[6] = sfa;
    mine[7] = sfb;
    w->sync(0xffffffffu, eg_emu_lane);
    const int g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    float out[4];
    for (int i = 0; i < 4; ++i) {
        const int row = g + 8 * (i / 2), col = 2 * t + (i & 1);
        float av[64], bv[64], sav[4], sbv[4];
        for (int k = 0; k < 64; ++k) {
            const int alane = (row % 8) * 4 + (k % 32) / 8, areg = (row / 8) + 2 * (k / 32);
            av[k] = eg_emu_e2m1((w->regs[slot][alane][areg] >> (4 * (k % 8))) & 0xfu);
            const int blane = col * 4 + (k % 32) / 8;
            bv[k] = eg_emu_e2m1((w->regs[slot][blane][4 + k / 32] >> (4 * (k % 8))) & 0xfu);
        }
        for (int blk = 0; blk < 4; ++blk) {
            sav[blk] = eg_emu_e4m3((w->regs[slot][(row % 8) * 4 + (row / 8)][6] >> (8 * blk)) & 0xffu);
            sbv[blk] = eg_emu_e4m3((w->regs[slot][col * 4][7] >> (8 * blk)) & 0xffu);
        }
        out[i] = eg_emu_nvfp4_accumulate(d[i], av, bv, sav, sbv);
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
    for (int i = 0; i < 4; ++i) d[i] = out[i];
}

enum eg_emu_wg_kind {
    eg_emu_wg_kind_bf16 = 0,
    eg_emu_wg_kind_f16 = 1,
    eg_emu_wg_kind_e4m3 = 2,
};

inline uint32_t eg_emu_wgmma_swizzle(uint32_t offset, uint64_t desc) {
    switch ((desc >> 62) & 3u) {
    case 1: return offset ^ (((offset >> 7) & 7u) << 4);  // 128B swizzle
    case 2: return offset ^ (((offset >> 7) & 3u) << 4);  // 64B swizzle
    case 3: return offset ^ (((offset >> 7) & 1u) << 4);  // 32B swizzle
    default: return offset;                               // no swizzle
    }
}

inline uint64_t eg_emu_wgmma_desc(size_t start, size_t lbo, size_t sbo, uint64_t swizzle = 0) {
    return (uint64_t)((start >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | ((swizzle & 3u) << 62);
}

inline uint64_t eg_emu_wgmma_desc_128b(const void* smem_ptr, uint32_t sbo) {
    const size_t start = (const unsigned char*)smem_ptr - eg_emu_dynamic_smem();
    return eg_emu_wgmma_desc(start, 16, sbo, 1);
}

inline float eg_emu_wgmma_smem_elem(eg_emu_wg_kind kind, uint64_t desc, int r, int k, bool mn_major) {
    const unsigned char* smem = eg_emu_dynamic_smem();
    const uint32_t start = (uint32_t)(desc & 0x3fff) << 4;
    const uint32_t lbo = (uint32_t)((desc >> 16) & 0x3fff) << 4;
    const uint32_t sbo = (uint32_t)((desc >> 32) & 0x3fff) << 4;
    const uint32_t swz = (uint32_t)((desc >> 62) & 3u);
    const uint32_t w = swz ? (128u >> (swz - 1)) : 16u;
    const uint32_t eb = (kind == eg_emu_wg_kind_e4m3) ? 1u : 2u;
    uint32_t off;
    if (!mn_major) {
        const uint32_t b = (uint32_t)k * eb;
        off = start + (uint32_t)(r / 8) * sbo + (b / w) * lbo + (uint32_t)(r % 8) * w + (b % w);
    } else {
        const uint32_t b = (uint32_t)r * eb;
        off = start + (uint32_t)(k / 8) * sbo + (b / w) * lbo + (uint32_t)(k % 8) * w + (b % w);
    }
    off = eg_emu_wgmma_swizzle(off, desc);
    if (kind == eg_emu_wg_kind_e4m3) return eg_emu_e4m3(smem[off]);
    uint16_t h;
    std::memcpy(&h, smem + off, 2);
    return (kind == eg_emu_wg_kind_f16) ? eg_emu_f16(h, 0) : eg_emu_bf16(h, 0);
}

// wgmma is asynchronous on the GPU: mma_async returns at once, and the
// accumulator registers and the shared-memory operands are in use until
// wgmma.wait_group retires the op's group. The emulation models the latest
// legal timing, as it does for cp.async. A thread that calls
// eg_emu_wgmma_fence (wgmma.fence, which the PTX ISA requires before the
// first mma_async) is in async mode for the rest of the launch: each
// mma_async fills its accumulator with NaN, and the product is computed
// only when eg_emu_wgmma_wait retires its group, from shared memory as it
// is then. A read of the accumulator before the wait therefore sees NaN,
// and an operand overwritten before the wait changes the result. Ops on
// the same accumulator chain, as a k-loop does, in issue order. A thread
// that returns with ops pending is an error. Without eg_emu_wgmma_fence, or
// with EG_EMU_SYNC_WGMMA defined, as a macro or as an environment variable
// of the running program, mma_async completes at once.
struct eg_emu_wg_op {
    eg_emu_wg_kind kind;
    float* d;
    uint64_t da, db;
    int n, group;
    bool trans_a, trans_b;
    int scale_d;
    bool has_reg_a;
    float a_rows[2][32];
};
struct eg_emu_wg_acc {
    float* d;
    std::vector<float> value;  // the accumulator as the hardware would hold it
    int pending;
};
inline thread_local bool eg_emu_wg_async;

// eg_emu_sync_wgmma reports whether EG_EMU_SYNC_WGMMA is defined, as a
// macro or in the environment, which it reads once.
inline bool eg_emu_sync_wgmma() {
#if defined(EG_EMU_SYNC_WGMMA)
    return true;
#else
    static const bool sync = std::getenv("EG_EMU_SYNC_WGMMA") != nullptr;
    return sync;
#endif
}
inline thread_local std::vector<eg_emu_wg_op> eg_emu_wg_pending;
inline thread_local std::vector<eg_emu_wg_acc> eg_emu_wg_accs;
inline thread_local int eg_emu_wg_committed;

struct eg_emu_warp_tls_bank {
    std::vector<eg_emu_cp> cp_pending[32];
    int cp_committed[32] = {};
    bool wg_async[32] = {};
    std::vector<eg_emu_wg_op> wg_pending[32];
    std::vector<eg_emu_wg_acc> wg_accs[32];
    int wg_committed[32] = {};
    uint64_t sched_state[32] = {};
    // reset clears the lanes of warp w of the block at linear index block,
    // and seeds their schedule points as eg_emu_run_group seeds a thread's.
    void reset(int nlanes, uint64_t block, int w) {
        for (int i = 0; i < nlanes; ++i) {
            sched_state[i] = (uint64_t)EG_EMU_SEED ^ (block << 20) ^ (uint64_t)(32 * w + i);
            eg_emu_mix(sched_state[i]);
            cp_pending[i].clear();
            cp_committed[i] = 0;
            wg_async[i] = false;
            wg_pending[i].clear();
            wg_accs[i].clear();
            wg_committed[i] = 0;
        }
    }
};
inline thread_local eg_emu_warp_tls_bank eg_emu_tls_bank;

inline void eg_emu_swap_lane_tls(int prev, int next) {
    auto& b = eg_emu_tls_bank;
    if (prev >= 0) {
        if (!eg_emu_cp_pending.empty() || !b.cp_pending[prev].empty())
            b.cp_pending[prev].swap(eg_emu_cp_pending);
        b.cp_committed[prev] = eg_emu_cp_committed;
        b.wg_async[prev] = eg_emu_wg_async;
        if (!eg_emu_wg_pending.empty() || !b.wg_pending[prev].empty())
            b.wg_pending[prev].swap(eg_emu_wg_pending);
        if (!eg_emu_wg_accs.empty() || !b.wg_accs[prev].empty())
            b.wg_accs[prev].swap(eg_emu_wg_accs);
        b.wg_committed[prev] = eg_emu_wg_committed;
        b.sched_state[prev] = eg_emu_sched_state;
    }
    if (next >= 0) {
        if (!eg_emu_cp_pending.empty() || !b.cp_pending[next].empty())
            eg_emu_cp_pending.swap(b.cp_pending[next]);
        eg_emu_cp_committed = b.cp_committed[next];
        eg_emu_wg_async = b.wg_async[next];
        if (!eg_emu_wg_pending.empty() || !b.wg_pending[next].empty())
            eg_emu_wg_pending.swap(b.wg_pending[next]);
        if (!eg_emu_wg_accs.empty() || !b.wg_accs[next].empty())
            eg_emu_wg_accs.swap(b.wg_accs[next]);
        eg_emu_wg_committed = b.wg_committed[next];
        eg_emu_sched_state = b.sched_state[next];
    }
}

// eg_emu_wgmma_math computes wgmma.mma_async m64nNk16 (bf16/f16) or m64nNk32
// (e4m3) for one thread's elements. Thread i of the warpgroup holds
// d[nt*4 + j] = D[(i/32%4)*16 + lane/4 + 8(j/2)][nt*8 + 2(lane%4) + (j&1)],
// n/2 values.
inline void eg_emu_wgmma_math(float* d, const eg_emu_wg_op& op) {
    const int wig = (threadIdx.x / 32) % 4, g = eg_emu_lane / 4, t = eg_emu_lane % 4;
    const int K = (op.kind == eg_emu_wg_kind_e4m3) ? 32 : 16;
    for (int nt = 0; nt < op.n / 8; ++nt)
        for (int i = 0; i < 4; ++i) {
            const int row = wig * 16 + g + 8 * (i / 2), col = nt * 8 + 2 * t + (i & 1);
            float acc = op.scale_d ? d[nt * 4 + i] : 0.0f;
            for (int k = 0; k < K; ++k) {
                float av = op.has_reg_a ? op.a_rows[i / 2][k]
                                        : eg_emu_wgmma_smem_elem(op.kind, op.da, row, k, op.trans_a);
                float bv = eg_emu_wgmma_smem_elem(op.kind, op.db, col, k, op.trans_b);
                acc += av * bv;
            }
            d[nt * 4 + i] = acc;
        }
}

inline void eg_emu_wgmma_bf16_math(float* d, uint64_t da, uint64_t db, int n) {
    eg_emu_wg_op op{eg_emu_wg_kind_bf16, d, da, db, n, -1, false, false, 1, false, {}};
    eg_emu_wgmma_math(d, op);
}

inline void eg_emu_wgmma_fence() {
    if (!eg_emu_sync_wgmma()) eg_emu_wg_async = true;
}

inline void eg_emu_wgmma_issue(eg_emu_wg_op op) {
    if (!eg_emu_wg_async) {
        eg_emu_wgmma_math(op.d, op);
        return;
    }
    eg_emu_wg_acc* a = nullptr;
    for (auto& x : eg_emu_wg_accs)
        if (x.d == op.d) a = &x;
    if (!a) {
        eg_emu_wg_accs.push_back({op.d, std::vector<float>(op.d, op.d + op.n / 2), 0});
        a = &eg_emu_wg_accs.back();
    }
    ++a->pending;
    std::fill(op.d, op.d + op.n / 2, NAN);
    op.group = -1;
    eg_emu_wg_pending.push_back(op);
}

inline void eg_emu_wgmma_fill_reg_a(eg_emu_wg_op& op, const uint32_t a[4]) {
    eg_emu_warp* w = eg_emu_cur_warp;
    unsigned slot = (w->fiber_mode && w->active_mask == 0xffffffffu) ? (w->full_gen & 1u) : 0u;
    for (int i = 0; i < 4; ++i) w->regs[slot][eg_emu_lane][i] = a[i];
    w->sync(0xffffffffu, eg_emu_lane);
    const int g = eg_emu_lane / 4;
    if (op.kind == eg_emu_wg_kind_e4m3) {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 32; ++k) {
                int lane = g * 4 + (k % 16) / 4;
                int reg = r + 2 * (k / 16);
                op.a_rows[r][k] = eg_emu_e4m3((w->regs[slot][lane][reg] >> (8 * (k % 4))) & 0xffu);
            }
    } else {
        for (int r = 0; r < 2; ++r)
            for (int k = 0; k < 16; ++k) {
                int lane = g * 4 + (k % 8) / 2;
                int reg = r + 2 * (k / 8);
                uint32_t word = w->regs[slot][lane][reg];
                op.a_rows[r][k] = (op.kind == eg_emu_wg_kind_f16) ? eg_emu_f16(word, k & 1) : eg_emu_bf16(word, k & 1);
            }
    }
    if (!w->fiber_mode || w->active_mask != 0xffffffffu) w->sync(0xffffffffu, eg_emu_lane);
}

inline void eg_emu_wgmma_bf16(float* d, uint64_t da, uint64_t db, int n, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_issue({eg_emu_wg_kind_bf16, d, da, db, n, -1, trans_a != 0, trans_b != 0, scale_d, false, {}});
}
inline void eg_emu_wgmma_f16(float* d, uint64_t da, uint64_t db, int n, int trans_a = 0, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_issue({eg_emu_wg_kind_f16, d, da, db, n, -1, trans_a != 0, trans_b != 0, scale_d, false, {}});
}
inline void eg_emu_wgmma_e4m3(float* d, uint64_t da, uint64_t db, int n, int scale_d = 1) {
    eg_emu_wgmma_issue({eg_emu_wg_kind_e4m3, d, da, db, n, -1, false, false, scale_d, false, {}});
}

inline void eg_emu_wgmma_rs_bf16(float* d, const uint32_t a[4], uint64_t db, int n, int trans_b = 0, int scale_d = 1) {
    eg_emu_wg_op op{eg_emu_wg_kind_bf16, d, 0, db, n, -1, false, trans_b != 0, scale_d, true, {}};
    eg_emu_wgmma_fill_reg_a(op, a);
    eg_emu_wgmma_issue(op);
}
inline void eg_emu_wgmma_rs_f16(float* d, const uint32_t a[4], uint64_t db, int n, int trans_b = 0, int scale_d = 1) {
    eg_emu_wg_op op{eg_emu_wg_kind_f16, d, 0, db, n, -1, false, trans_b != 0, scale_d, true, {}};
    eg_emu_wgmma_fill_reg_a(op, a);
    eg_emu_wgmma_issue(op);
}
inline void eg_emu_wgmma_rs_e4m3(float* d, const uint32_t a[4], uint64_t db, int n, int scale_d = 1) {
    eg_emu_wg_op op{eg_emu_wg_kind_e4m3, d, 0, db, n, -1, false, false, scale_d, true, {}};
    eg_emu_wgmma_fill_reg_a(op, a);
    eg_emu_wgmma_issue(op);
}

template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_bf16(float* d, Ptr a, uint64_t db, int n, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_rs_bf16(d, a, db, n, trans_b, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_f16(float* d, Ptr a, uint64_t db, int n, int trans_b = 0, int scale_d = 1) {
    eg_emu_wgmma_rs_f16(d, a, db, n, trans_b, scale_d);
}
template <typename Ptr, std::enable_if_t<std::is_pointer_v<Ptr>, int> = 0>
inline void eg_emu_wgmma_e4m3(float* d, Ptr a, uint64_t db, int n, int scale_d = 1) {
    eg_emu_wgmma_rs_e4m3(d, a, db, n, scale_d);
}

inline void eg_emu_wgmma_commit() {
    for (auto& op : eg_emu_wg_pending)
        if (op.group < 0) op.group = eg_emu_wg_committed;
    ++eg_emu_wg_committed;
}

// eg_emu_wgmma_wait retires every committed group except the newest n.
inline void eg_emu_wgmma_wait(int n) {
    const int keep = eg_emu_wg_committed - n;
    std::vector<eg_emu_wg_op> rest;
    for (auto& op : eg_emu_wg_pending) {
        if (op.group < 0 || op.group >= keep) {
            rest.push_back(op);
            continue;
        }
        auto a = std::find_if(eg_emu_wg_accs.begin(), eg_emu_wg_accs.end(), [&](auto& x) { return x.d == op.d; });
        eg_emu_wgmma_math(a->value.data(), op);
        if (--a->pending == 0) {
            std::copy(a->value.begin(), a->value.end(), op.d);
            eg_emu_wg_accs.erase(a);
        }
    }
    eg_emu_wg_pending.swap(rest);
}

// --- runtime ---------------------------------------------------------------

typedef struct eg_emu_stream* cudaStream_t;
typedef int cudaError_t;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorInvalidConfiguration = 9;
enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };

inline thread_local cudaError_t eg_emu_last_error = cudaSuccess;
inline cudaError_t eg_emu_fail(cudaError_t e) { return eg_emu_last_error = e; }
inline cudaError_t cudaGetLastError() { cudaError_t e = eg_emu_last_error; eg_emu_last_error = cudaSuccess; return e; }
inline cudaError_t cudaPeekAtLastError() { return eg_emu_last_error; }
inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    }
    return "unknown error";
}

// cudaMalloc returns 256-byte aligned memory filled with 0xff bytes, as
// fresh device memory holds whatever was there before.
inline cudaError_t cudaMalloc(void** p, size_t n) {
    if (!p) return eg_emu_fail(cudaErrorInvalidValue);
    *p = std::aligned_alloc(256, (n + 255) / 256 * 256 + 256);
    if (!*p) return eg_emu_fail(cudaErrorMemoryAllocation);
    std::memset(*p, 0xff, n);
    return cudaSuccess;
}
template <class T> cudaError_t cudaMalloc(T** p, size_t n) { return cudaMalloc((void**)p, n); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (n && (!dst || !src)) return eg_emu_fail(cudaErrorInvalidValue);
    std::memmove(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind k, cudaStream_t = nullptr) {
    return cudaMemcpy(dst, src, n, k);
}
inline cudaError_t cudaMemset(void* p, int v, size_t n) {
    if (n && !p) return eg_emu_fail(cudaErrorInvalidValue);
    std::memset(p, v, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t = nullptr) { return cudaMemset(p, v, n); }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
template <typename K> cudaError_t cudaFuncSetAttribute(K, cudaFuncAttribute, int) { return cudaSuccess; }

// The emulated device: eg_emu_sms multiprocessors of eg_emu_blocks_per_sm
// resident blocks each, which launchers that size grids from the device
// see. Set them before the first launch.
inline int eg_emu_sms = 4, eg_emu_blocks_per_sm = 2;
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = eg_emu_sms; return cudaSuccess; }
template <typename K> cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, K, int, size_t) {
    *n = eg_emu_blocks_per_sm;
    return cudaSuccess;
}

// --- launch ----------------------------------------------------------------

// eg_emu_last_grid is the grid of the latest launch, valid or not, for
// tests of launchers that size it.
inline dim3 eg_emu_last_grid;

#if EG_EMU_FIBERS
// eg_emu_batch_pool runs batches of tasks on threads it keeps between
// launches, one thread per task of the largest batch so far.
struct eg_emu_batch_pool {
    std::mutex mu;
    std::condition_variable start_cv, done_cv;
    std::vector<std::thread> threads;
    std::function<void(int)> task;
    uint64_t batch_id = 0;
    int active_count = 0;
    int remaining = 0;
    bool stop = false;

    void ensure(int total) {
        while ((int)threads.size() < total) {
            int tid = (int)threads.size();
            threads.emplace_back([this, tid] {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        start_cv.wait(lk, [&] { return stop || (batch_id > seen && tid < active_count); });
                        if (stop) return;
                        seen = batch_id;
                        fn = task;
                    }
                    fn(tid);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0) done_cv.notify_one();
                    }
                }
            });
        }
    }
    void run(int total, std::function<void(int)> fn) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ensure(total);
            task = std::move(fn);
            active_count = total;
            remaining = total;
            ++batch_id;
        }
        start_cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return remaining == 0; });
    }
    ~eg_emu_batch_pool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        start_cv.notify_all();
        for (auto& t : threads) if (t.joinable()) t.join();
    }
};

// eg_emu_run_group runs body on every thread of the blocks ids, all at
// once: one cluster, or a concurrent launch's whole grid. Blocks start in
// the order of ids; the threads of block stall, if it is one of ids, start
// only once every other block's have exited.
//
// This is the fiber engine (EG_EMU_FIBERS): on arm64 each warp runs on one
// pooled host thread, its lanes as fibers that switch at warp and block
// synchronization, spin-wait polls and mbarrier waits; elsewhere each
// thread runs on a pooled host thread.
template <typename F>
void eg_emu_run_group(const std::vector<dim3>& ids, dim3 block, size_t smem, bool grid, long stall, F& body) {
    const long n = (long)block.x * block.y * block.z;
    const int count = (int)ids.size();
    const int nwarps = (int)((n + 31) / 32);
#if defined(__aarch64__)
    const bool use_fibers = true;
#else
    const bool use_fibers = false;
#endif
    std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
    eg_emu_cluster cl(use_fibers ? (nwarps * count) : (int)(n * count));
    cl.grid = grid;
    std::vector<std::unique_ptr<eg_emu_block>> blocks;
    for (int r = 0; r < count; ++r) {
        blocks.emplace_back(new eg_emu_block((int)n));
        eg_emu_block& b = *blocks.back();
        b.smem.assign(smem + 16, eg_emu_smem_fill);
        for (int w = 0; w * 32 < n; ++w) {
            int wl = std::min(32, (int)n - 32 * w);
            b.warps.emplace_back(new eg_emu_warp(wl));
            b.warps.back()->stalled = &b.warp_stalled;
            b.warps.back()->fiber_mode = use_fibers;
            for (int l = 0; l < wl; ++l) {
                int ti = w * 32 + l;
                b.warps.back()->lane_tidx[l] = dim3(ti % block.x, (ti / block.x) % block.y, ti / (block.x * block.y));
                b.warps.back()->lane_bidx[l] = ids[r];
            }
        }
        cl.blocks.push_back(&b);
    }
    auto linear = [&](int r) {
        return ((uint64_t)ids[r].z * gridDim.y + ids[r].y) * gridDim.x + ids[r].x;
    };
    // run_warp runs warp w_idx of block r, one fiber per lane.
    auto run_warp = [&](int r, int w_idx) {
        eg_emu_block& b = *blocks[r];
        eg_emu_warp* w = b.warps[w_idx].get();
        const int wl = std::min(32, (int)n - 32 * w_idx);
        blockIdx = ids[r];
        eg_emu_cur_block = &b;
        eg_emu_cur_warp = w;
        eg_emu_cur_cluster = &cl;
        eg_emu_rank = grid ? 0 : r;
        eg_emu_tls_bank.reset(wl, linear(r), w_idx);
        eg_emu_cp_pending.clear();
        eg_emu_cp_committed = 0;
        eg_emu_wg_async = false;
        eg_emu_wg_pending.clear();
        eg_emu_wg_accs.clear();
        eg_emu_wg_committed = 0;

        static thread_local std::vector<uint64_t> fiber_stacks(32 * 8192);
        auto lane_fn = [&]() {
            int i = w_idx * 32 + eg_emu_lane;
            body();
            if (!eg_emu_wg_pending.empty()) {
                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                             blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
                std::fflush(stderr);
                std::_Exit(3);
            }
            w->drop(eg_emu_lane);
            std::unique_lock<std::mutex> lock(b.bar_mu);
            --b.live_threads;
            if (w->local_sync_arrived > 0 && w->runnable_mask == 0) {
                int arr = w->local_sync_arrived;
                w->local_sync_arrived = 0;
                b.sync_arrived += arr;
                b.waiting_sync += arr;
            }
            for (int j = 0; j < 16; ++j) {
                auto& m = b.named[j];
                if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) {
                eg_emu_sync_release(&b, b.sync_arrived);
                if (w->sync_mask != 0) {
                    w->runnable_mask |= w->sync_mask;
                    w->sync_mask = 0;
                }
            }
            if (w->runnable_mask != 0) {
                int next = w->next_runnable(eg_emu_lane);
                lock.unlock();
                w->switch_to(next);
            }
            if (w->mbar_mask != 0) {
                int next = __builtin_ctz(w->mbar_mask);
                w->mbar_mask &= ~(1u << next);
                w->runnable_mask |= (1u << next);
                lock.unlock();
                w->switch_to(next);
            }
            if (w->sync_mask != 0) {
                const unsigned g = b.sync_gen;
                eg_emu_check_deadlock(&b, "thread exit");
                eg_emu_release_delayers(&b);
                b.sync_cv.wait(lock, [&] { return b.sync_gen != g; });
                w->runnable_mask |= w->sync_mask;
                w->sync_mask = 0;
                int next = __builtin_ctz(w->runnable_mask);
                lock.unlock();
                w->switch_to(next);
            }
            for (int j = 0; j < 16; ++j) {
                if (w->named_mask[j] != 0) {
                    auto& nb = b.named[j];
                    const unsigned g = nb.gen;
                    eg_emu_check_deadlock(&b, "thread exit");
                    eg_emu_release_delayers(&b);
                    nb.cv.wait(lock, [&] { return nb.gen != g; });
                    w->runnable_mask |= w->named_mask[j];
                    w->named_mask[j] = 0;
                    int next = __builtin_ctz(w->runnable_mask);
                    lock.unlock();
                    w->switch_to(next);
                }
            }
            if (w->arrived_mask != 0) {
                int next = __builtin_ctz(w->arrived_mask);
                lock.unlock();
                w->switch_to(next);
            }
            eg_emu_check_deadlock(&b, "thread exit");
            eg_emu_release_delayers(&b);
            lock.unlock();
            w->switch_to(-1);
        };
        using LaneFn = decltype(lane_fn);
        auto tramp = +[](void* arg) { (*static_cast<LaneFn*>(arg))(); };
        for (int l = 0; l < wl; ++l) {
            uint64_t sp = reinterpret_cast<uint64_t>(fiber_stacks.data() + (l + 1) * 8192) & ~15ULL;
            w->fiber_ctx[l].regs[0] = reinterpret_cast<uint64_t>(tramp);
            w->fiber_ctx[l].regs[1] = reinterpret_cast<uint64_t>(&lane_fn);
            w->fiber_ctx[l].regs[10] = 0;
            w->fiber_ctx[l].regs[11] = reinterpret_cast<uint64_t>(&eg_emu_fiber_trampoline);
            w->fiber_ctx[l].regs[12] = sp;
        }
        w->switch_to(0);
        cl.bar.arrive_and_drop();
    };
    // run_thread runs thread i of block r.
    auto run_thread = [&](int r, int i) {
        eg_emu_block& b = *blocks[r];
        threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
        blockIdx = ids[r];
        eg_emu_cur_block = &b;
        eg_emu_cur_warp = b.warps[i / 32].get();
        eg_emu_cur_cluster = &cl;
        eg_emu_lane = i % 32;
        eg_emu_rank = grid ? 0 : r;
        eg_emu_sched_state = (uint64_t)EG_EMU_SEED ^ (linear(r) << 20) ^ (uint64_t)i;
        eg_emu_mix(eg_emu_sched_state);
        eg_emu_cp_pending.clear();
        eg_emu_cp_committed = 0;
        eg_emu_wg_async = false;
        eg_emu_wg_pending.clear();
        eg_emu_wg_accs.clear();
        eg_emu_wg_committed = 0;
        body();
        if (!eg_emu_wg_pending.empty()) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
            std::fflush(stderr);
            std::_Exit(3);
        }
        eg_emu_cur_warp->drop(eg_emu_lane);
        {
            std::lock_guard<std::mutex> lock(b.bar_mu);
            --b.live_threads;
            for (int j = 0; j < 16; ++j) {
                auto& m = b.named[j];
                if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) eg_emu_sync_release(&b, b.sync_arrived);
            eg_emu_check_deadlock(&b, "thread exit");
            eg_emu_release_delayers(&b);
        }
        cl.bar.arrive_and_drop();
    };
    // Blocks start in the order of ids; block stall, if it is one of ids,
    // starts only once every other block has exited.
    static eg_emu_batch_pool pool;
    auto start = [&](const std::vector<int>& rs) {
        if (rs.empty()) return;
        if (use_fibers) {
            pool.run((int)rs.size() * nwarps, [&](int k) { run_warp(rs[k / nwarps], k % nwarps); });
        } else {
            pool.run((int)(rs.size() * n), [&](int k) { run_thread(rs[k / n], k % n); });
        }
    };
    std::vector<int> first, last;
    for (int r = 0; r < count; ++r) ((long)linear(r) == stall ? last : first).push_back(r);
    start(first);
    start(last);
    for (int r = 0; r < count; ++r) {
        eg_emu_block& b = *blocks[r];
        for (auto& [bar, m] : b.mbars) {
            bool inflight = m.tx != 0;
            for (auto& [dst, seq] : m.copies) {
                auto it = b.bulk.find(dst);
                if (it != b.bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) inflight = true;
            }
            if (inflight) {
                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) exited with mbarrier %p phase %lld incomplete: %lld transaction bytes outstanding\n",
                             ids[r].x, ids[r].y, ids[r].z, (void*)bar, (long long)m.phase, (long long)m.tx);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
    }
}
#else
// eg_emu_run_group runs body on every thread of the blocks ids, all at
// once: one cluster, or a concurrent launch's whole grid. Threads start in
// block order; the threads of block stall, if it is one of ids, start only
// once every other block's have exited. Each thread is a host thread
// started for this group.
template <typename F>
void eg_emu_run_group(const std::vector<dim3>& ids, dim3 block, size_t smem, bool grid, long stall, F& body) {
    const long n = (long)block.x * block.y * block.z;
    const int count = (int)ids.size();
    std::memset(eg_emu_shared_start, eg_emu_smem_fill, eg_emu_shared_end - eg_emu_shared_start);
    eg_emu_cluster cl((int)(n * count));
    cl.grid = grid;
    std::vector<std::unique_ptr<eg_emu_block>> blocks;
    for (int r = 0; r < count; ++r) {
        blocks.emplace_back(new eg_emu_block((int)n));
        eg_emu_block& b = *blocks.back();
        b.smem.assign(smem + 16, eg_emu_smem_fill);
        for (int w = 0; w * 32 < n; ++w) {
            b.warps.emplace_back(new eg_emu_warp(std::min(32, (int)n - 32 * w)));
            b.warps.back()->stalled = &b.warp_stalled;
        }
        cl.blocks.push_back(&b);
    }
    auto thread = [&](int r, int i) {
        eg_emu_block& b = *blocks[r];
        threadIdx = dim3(i % block.x, (i / block.x) % block.y, i / (block.x * block.y));
        blockIdx = ids[r];
        eg_emu_cur_block = &b;
        eg_emu_cur_warp = b.warps[i / 32].get();
        eg_emu_cur_cluster = &cl;
        eg_emu_lane = i % 32;
        eg_emu_rank = grid ? 0 : r;
        const uint64_t linear = ((uint64_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        eg_emu_sched_state = (uint64_t)EG_EMU_SEED ^ (linear << 20) ^ (uint64_t)i;
        eg_emu_mix(eg_emu_sched_state);
        eg_emu_cp_pending.clear();
        eg_emu_cp_committed = 0;
        eg_emu_wg_async = false;
        eg_emu_wg_pending.clear();
        eg_emu_wg_accs.clear();
        eg_emu_wg_committed = 0;
        body();
        if (!eg_emu_wg_pending.empty()) {
            std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) thread %d returned with %zu wgmma ops pending (no wgmma.wait_group)\n",
                         blockIdx.x, blockIdx.y, blockIdx.z, i, eg_emu_wg_pending.size());
            std::fflush(stderr);
            std::_Exit(3);
        }
        // Drop out of the warp first, so lanes waiting for this one are not
        // counted as stalled once it is no longer live.
        eg_emu_cur_warp->drop(eg_emu_lane);
        {
            std::lock_guard<std::mutex> lock(b.bar_mu);
            --b.live_threads;
            for (int j = 0; j < 16; ++j) {
                auto& m = b.named[j];
                if (m.arrived > 0 && (b.live_threads < m.expected || b.waiting_named == b.live_threads)) {
                    std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) named barrier %d incomplete (%d of %d threads arrived before exit)\n",
                                 blockIdx.x, blockIdx.y, blockIdx.z, j, m.arrived, m.expected);
                    std::fflush(stderr);
                    std::_Exit(3);
                }
            }
            if (b.sync_arrived > 0 && b.sync_arrived == b.live_threads) eg_emu_sync_release(&b, b.sync_arrived);
            eg_emu_check_deadlock(&b, "thread exit");
            eg_emu_release_delayers(&b);
        }
        cl.bar.arrive_and_drop();
    };
    std::vector<std::thread> threads;
    int stalled = -1;
    for (int r = 0; r < count; ++r) {
        const long linear = ((long)ids[r].z * gridDim.y + ids[r].y) * gridDim.x + ids[r].x;
        if (linear == stall) {
            stalled = r;
            continue;
        }
        for (int i = 0; i < n; ++i) threads.emplace_back(thread, r, i);
    }
    for (auto& t : threads) t.join();
    if (stalled >= 0) {
        threads.clear();
        for (int i = 0; i < n; ++i) threads.emplace_back(thread, stalled, i);
        for (auto& t : threads) t.join();
    }
    for (int r = 0; r < count; ++r) {
        eg_emu_block& b = *blocks[r];
        for (auto& [bar, m] : b.mbars) {
            bool inflight = m.tx != 0;
            for (auto& [dst, seq] : m.copies) {
                auto it = b.bulk.find(dst);
                if (it != b.bulk.end() && it->second.seq == seq && it->second.phase >= m.phase) inflight = true;
            }
            if (inflight) {
                std::fprintf(stderr, "cudahostemu: block (%u,%u,%u) exited with mbarrier %p phase %lld incomplete: %lld transaction bytes outstanding\n",
                             ids[r].x, ids[r].y, ids[r].z, (void*)bar, (long long)m.phase, (long long)m.tx);
                std::fflush(stderr);
                std::_Exit(3);
            }
        }
    }
}
#endif

// eg_emu_run runs body on every thread of grid × block, cluster blocks at a
// time along x, under the schedule the EG_EMU_* macros choose (see schedule
// control). It reports an invalid configuration through cudaGetLastError
// and runs nothing.
template <typename F>
void eg_emu_run(dim3 grid, dim3 block, size_t smem, int cluster, F body) {
    eg_emu_last_grid = grid;
    const long n = (long)block.x * block.y * block.z;
    if (n <= 0 || n > 1024 || grid.x == 0 || grid.y == 0 || grid.z == 0 ||
        cluster < 1 || cluster > 16 || grid.x % cluster != 0) {
        eg_emu_fail(cudaErrorInvalidConfiguration);
        return;
    }
    gridDim = grid;
    blockDim = block;
    // One unit per cluster, in grid order: the cluster's blocks along x.
    std::vector<std::vector<dim3>> units;
    for (unsigned bz = 0; bz < grid.z; ++bz)
    for (unsigned by = 0; by < grid.y; ++by)
    for (unsigned cx = 0; cx < grid.x; cx += cluster) {
        std::vector<dim3> u;
        for (int r = 0; r < cluster; ++r) u.push_back(dim3(cx + r, by, bz));
        units.push_back(u);
    }
    const std::vector<size_t> order = eg_emu_block_order(units.size());
    if (EG_EMU_CONCURRENT && cluster == 1) {
        if (eg_emu_shared_end - eg_emu_shared_start > eg_emu_shared_anchor_size) {
            std::fprintf(stderr, "cudahostemu: a concurrent launch needs per-block shared memory, but the program has %ld bytes of static __shared__ storage; use CUDAHOSTEMU_SHARED or dynamic shared memory\n",
                         (long)(eg_emu_shared_end - eg_emu_shared_start) - eg_emu_shared_anchor_size);
            std::fflush(stderr);
            std::_Exit(3);
        }
        std::vector<dim3> ids;
        for (size_t k : order) ids.push_back(units[k][0]);
        eg_emu_run_group(ids, block, smem, true, EG_EMU_STALL_BLOCK, body);
        return;
    }
    for (size_t k : order) eg_emu_run_group(units[k], block, smem, false, -1, body);
}

// eg_emu_cluster_kernels (aliased as shim_cluster_kernels) holds kernels that
// eg_emu_launch and sgl_mock.h's LaunchKernel dispatch as thread-block clusters
// (8 CTAs by default, or the size passed to eg_emu_register_cluster_kernel).
inline std::set<const void*> eg_emu_cluster_kernels;
inline std::set<const void*>& shim_cluster_kernels = eg_emu_cluster_kernels;
inline std::map<const void*, int> eg_emu_cluster_sizes;

template <typename K>
inline bool eg_emu_register_cluster_kernel(K kernel, int cluster = 8) {
    const void* p = reinterpret_cast<const void*>(kernel);
    eg_emu_cluster_kernels.insert(p);
    eg_emu_cluster_sizes[p] = cluster;
    return true;
}

template <typename K, typename... Args>
void eg_emu_launch_cluster(dim3 grid, dim3 block, size_t smem, int cluster, K kernel, Args... args) {
    eg_emu_run(grid, block, smem, cluster, [&] { kernel(args...); });
}
template <typename K, typename... Args>
void eg_emu_launch(dim3 grid, dim3 block, size_t smem, K kernel, Args... args) {
    if constexpr (std::is_pointer_v<std::decay_t<K>>) {
        const void* p = reinterpret_cast<const void*>(kernel);
        if (eg_emu_cluster_kernels.count(p)) {
            auto it = eg_emu_cluster_sizes.find(p);
            int cluster = (it != eg_emu_cluster_sizes.end()) ? it->second : 8;
            eg_emu_launch_cluster(grid, block, smem, cluster, kernel, args...);
            return;
        }
    }
    eg_emu_run(grid, block, smem, 1, [&] { kernel(args...); });
}

// CUDAHOSTEMU_LAUNCH stands in for kernel<<<grid, block, smem, stream>>>(...).
#define CUDAHOSTEMU_LAUNCH(kernel, grid, block, smem, stream, ...) eg_emu_launch(grid, block, smem, kernel __VA_OPT__(,) __VA_ARGS__)

// moe8ops's launchers: F is a callable run by every thread.
inline void eg_emu_check_launch(const char* what) {
    if (cudaPeekAtLastError() == cudaErrorInvalidConfiguration) {
        std::fprintf(stderr, "cudahostemu: %s: invalid launch configuration\n", what);
        std::exit(2);
    }
}
template <class F> void run_grid(dim3 grid, dim3 block, F kernel) {
    eg_emu_run(grid, block, 0, 1, kernel);
    eg_emu_check_launch("run_grid");
}
template <class F> void run_cluster_grid(dim3 grid, dim3 block, int n, F kernel) {
    eg_emu_run(grid, block, 0, n, kernel);
    eg_emu_check_launch("run_cluster_grid");
}

// --- files -----------------------------------------------------------------

inline std::vector<unsigned char> eg_emu_read(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror(path); std::exit(2); }
    std::vector<unsigned char> buf;
    unsigned char chunk[1 << 16];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof chunk, f)) > 0) buf.insert(buf.end(), chunk, chunk + n);
    std::fclose(f);
    buf.resize(buf.size() + 16);  // slack for vector over-reads past the end
    return buf;
}

inline void eg_emu_write(const char* path, const void* p, size_t n) {
    FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(p, 1, n, f) != n) { std::perror(path); std::exit(2); }
    std::fclose(f);
}

// read_file reads dir/name.bin; write_file writes dir/name.out.
inline std::vector<char> read_file(const char* dir, const char* name) {
    std::string path = std::string(dir) + "/" + name + ".bin";
    std::vector<unsigned char> b = eg_emu_read(path.c_str());
    std::vector<char> out(b.begin(), b.end() - 16);
    out.reserve(out.size() + 16);
    return out;
}
inline void write_file(const char* dir, const char* name, const std::vector<char>& b) {
    std::string path = std::string(dir) + "/" + name + ".out";
    eg_emu_write(path.c_str(), b.data(), b.size());
}
