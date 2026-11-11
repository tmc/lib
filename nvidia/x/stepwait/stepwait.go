package stepwait

import (
	"runtime"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// WaitGE polls load until it returns at least want and returns
// [stepdesc.AbortNone]. On each poll it then checks, in order:
//
//   - abort, if not nil: a nonzero cause there ends the wait with that
//     cause;
//   - the deadline: once it has passed, WaitGE raises
//     [stepdesc.AbortDeadline];
//   - spinLimit, if not zero: the spinLimit-th poll that fails raises
//     [stepdesc.AbortSpinExhausted].
//
// Raising a cause stores it into abort with [Raise] and returns the cause
// abort then holds. A deadline is required, so the wait is always bounded;
// a zero time.Time has passed already, so the wait makes one poll.
//
// WaitGE is the host form of eg_wait_ge in [Header].
func WaitGE(load func() uint64, want uint64, deadline time.Time, abort *uint32, spinLimit uint64) uint32 {
	for spins := uint64(1); ; spins++ {
		if load() >= want {
			return stepdesc.AbortNone
		}
		if abort != nil {
			if c := atomic.LoadUint32(abort); c != 0 {
				return c
			}
		}
		if !time.Now().Before(deadline) {
			return Raise(abort, stepdesc.AbortDeadline)
		}
		if spins == spinLimit {
			return Raise(abort, stepdesc.AbortSpinExhausted)
		}
		runtime.Gosched()
	}
}

// Raise stores cause into the abort word unless it already holds a
// nonzero cause, and returns the cause the word holds afterward: the first
// cause raised wins. With a nil abort word it returns cause.
func Raise(abort *uint32, cause uint32) uint32 {
	if abort == nil || atomic.CompareAndSwapUint32(abort, 0, cause) {
		return cause
	}
	return atomic.LoadUint32(abort)
}

// Header returns the device code: [stepdesc.CauseHeader] followed by
// eg_now_ns, eg_wait_ge, eg_raise, eg_grid_arrive and eg_grid_barrier.
// An include guard makes it safe to paste more than once.
func Header() string {
	return stepdesc.CauseHeader() + header
}

const header = `#ifndef STEPWAIT_H
#define STEPWAIT_H
#if defined(CUDAHOSTEMU)
#include <atomic>
#include <chrono>
#include <thread>
#endif

// eg_now_ns returns the time in nanoseconds: %globaltimer on the device,
// the host's monotonic clock under cudahostemu.
__device__ __forceinline__ unsigned long long eg_now_ns() {
#if defined(CUDAHOSTEMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// eg_load_acquire_u64 loads *p with acquire semantics at GPU scope, or
// with SYS at system scope, for words that peer GPUs write.
template <bool SYS = false>
__device__ __forceinline__ unsigned long long eg_load_acquire_u64(const unsigned long long* p) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned long long>(*const_cast<unsigned long long*>(p)).load(std::memory_order_acquire);
#elif __CUDA_ARCH__ >= 700
    unsigned long long v;
    if (SYS) {
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    } else {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    }
    return v;
#else
    const unsigned long long v = *reinterpret_cast<const volatile unsigned long long*>(p);
    __threadfence();
    return v;
#endif
}

__device__ __forceinline__ unsigned eg_load_abort(const unsigned* abort) {
#if defined(CUDAHOSTEMU)
    return std::atomic_ref<unsigned>(*const_cast<unsigned*>(abort)).load(std::memory_order_acquire);
#else
    return *reinterpret_cast<const volatile unsigned*>(abort);
#endif
}

// eg_raise stores cause into *abort unless it already holds a nonzero
// cause, and returns the cause *abort holds afterward. With a null abort
// it returns cause.
__device__ __forceinline__ unsigned eg_raise(unsigned* abort, unsigned cause) {
    if (abort == nullptr) {
        return cause;
    }
    const unsigned prev = atomicCAS(abort, 0u, cause);
    return prev != 0u ? prev : cause;
}

// eg_wait_ge polls *word with acquire loads until it is at least want and
// returns STEPDESC_ABORT_NONE. After each poll that falls short it checks,
// in order: a nonzero *abort ends the wait with that cause; a %globaltimer
// at or past deadline_ns raises STEPDESC_ABORT_DEADLINE; and the
// spin_limit-th poll, if spin_limit is not zero, raises
// STEPDESC_ABORT_SPIN_EXHAUSTED. abort may be null. There is no form
// without a deadline. eg_wait_ge<true> loads *word at system scope, for a
// word that peer GPUs publish.
template <bool SYS = false>
__device__ __forceinline__ unsigned eg_wait_ge(
    const unsigned long long* word,
    unsigned long long want,
    unsigned long long deadline_ns,
    unsigned* abort,
    unsigned long long spin_limit
) {
#if defined(CUDAHOSTEMU)
    // Without a poll count, wait as cudahostemu's spin waits do, so the
    // emulator schedules the threads that can end the wait. If it finds
    // none can, the deadline is as good as passed.
    if (spin_limit == 0ull) {
        const bool ended = eg_emu_spin_until([=] {
            return eg_load_acquire_u64<SYS>(word) >= want ||
                (abort != nullptr && eg_load_abort(abort) != 0u) ||
                eg_now_ns() >= deadline_ns;
        });
        if (eg_load_acquire_u64<SYS>(word) >= want) {
            return STEPDESC_ABORT_NONE;
        }
        if (abort != nullptr) {
            const unsigned c = eg_load_abort(abort);
            if (c != 0u) {
                return c;
            }
        }
        (void)ended;
        return eg_raise(abort, STEPDESC_ABORT_DEADLINE);
    }
#endif
    for (unsigned long long spins = 1ull;; ++spins) {
        if (eg_load_acquire_u64<SYS>(word) >= want) {
            return STEPDESC_ABORT_NONE;
        }
        if (abort != nullptr) {
            const unsigned c = eg_load_abort(abort);
            if (c != 0u) {
                return c;
            }
        }
        if (eg_now_ns() >= deadline_ns) {
            return eg_raise(abort, STEPDESC_ABORT_DEADLINE);
        }
        if (spins == spin_limit) {
            return eg_raise(abort, STEPDESC_ABORT_SPIN_EXHAUSTED);
        }
#if defined(CUDAHOSTEMU)
        std::this_thread::yield();
#elif __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

// eg_grid_arrive adds one arrival to the epoch-tagged counter *slot:
// (epoch << 32) | count, where advancing to a new epoch with atomicMax
// restarts the count, so the counter needs no reset between launches
// that use increasing epochs.
__device__ __forceinline__ void eg_grid_arrive(unsigned long long* slot, unsigned epoch) {
#if defined(CUDAHOSTEMU)
    eg_emu_ready_signal(slot, epoch, 1u);
#else
    __threadfence();
    atomicMax(slot, (unsigned long long)epoch << 32);
    atomicAdd(slot, 1ull);
#endif
}

#if defined(CUDAHOSTEMU)
#define STEPWAIT_SHARED(T, name) CUDAHOSTEMU_SHARED(T, name, [1])
#else
#define STEPWAIT_SHARED(T, name) __shared__ T name[1]
#endif

// eg_grid_barrier is a grid-wide barrier that every thread of every CTA
// calls with the same slot and epoch (nonzero, and larger than the slot's
// last). Thread 0 of each CTA arrives on *slot and waits with eg_wait_ge
// for all gridDim CTAs. It returns, alike in every thread of a CTA, zero
// when the grid may go on, or the cause it must stop for: the wait's
// cause, or else the cause *abort held after the wait, so that a grid
// stops at the next barrier after anyone raises one. After a stop the
// slot is mid-epoch, and the host must reset it before reusing the epoch.
__device__ __forceinline__ unsigned eg_grid_barrier(
    unsigned long long* slot,
    unsigned epoch,
    unsigned long long deadline_ns,
    unsigned* abort,
    unsigned long long spin_limit
) {
    STEPWAIT_SHARED(unsigned, eg_barrier_cause);
    __syncthreads();
    if (threadIdx.x == 0u && threadIdx.y == 0u && threadIdx.z == 0u) {
        const unsigned n = gridDim.x * gridDim.y * gridDim.z;
        eg_grid_arrive(slot, epoch);
        unsigned c = eg_wait_ge(slot, ((unsigned long long)epoch << 32) | n, deadline_ns, abort, spin_limit);
        if (c == 0u && abort != nullptr) {
            c = eg_load_abort(abort);
        }
#if defined(CUDAHOSTEMU)
        if (c == 0u) {
            eg_emu_ready_wait(slot, epoch, n);
        }
#endif
        eg_barrier_cause[0] = c;
    }
    __syncthreads();
    return eg_barrier_cause[0];
}
#endif
`
