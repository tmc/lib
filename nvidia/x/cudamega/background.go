package cudamega

import (
	"fmt"
	"strings"
	"time"
)

// A BackgroundTile is the body of [RoleBackground]: synthetic tensor-core
// work that holds its SMs only until it is asked to pause or leave. Each CTA
// runs up to Budget blocks. A block is Iters BF16 m16n8k16 mma.sync per warp
// on fragments loaded from a pad of [BackgroundPadWords] words, small enough
// to stay in L2, after which thread 0 adds one to a progress word. Before
// each block thread 0 reads the abort word and the yield word, once each.
//
// The yield word is an epoch. Bit 0 asks the role to leave; the bits above
// it count pauses and resumes, so that an odd count is a pause. A CTA that
// reads a new epoch at a block boundary writes it to its ack word, with
// release semantics, and then either runs its next block or, paused, waits
// at the boundary, without starting a block, until the epoch moves on. A
// resume continues the CTA's budget where it stopped. A CTA that leaves,
// because of the leave bit, an abort, its budget or a pause longer than
// MaxPause, sets bit 0 of its ack word. See [YieldPaused].
//
// A block cannot be preempted, so Iters bounds how long a foreground waits
// for a pause or leave to be acknowledged. The co-run limit is about 20 µs
// per block (arXiv 2611.08720). A paused CTA stays resident: it gives up
// issue slots and tensor cores, not registers or shared memory.
//
// Traffic selects a variant of the tile, run by
// [BackgroundTrafficKernelSource], whose blocks also read memory or only
// sleep; Footprint, ReadBytes and SleepNs parameterize it and must be zero
// for the others' kinds. Only a [GreenTile] runs a variant.
//
// The zero value is usable: Iters 0 means 64, except for [TrafficSleep],
// whose blocks run no mma.sync, Budget 0 means 1<<16 and MaxPause 0 means
// one second.
type BackgroundTile struct {
	Iters    uint32        // mma.sync per warp per block, at most 1<<20
	Budget   uint64        // blocks per CTA, at most 1<<20
	MaxPause time.Duration // longest pause before a CTA leaves instead

	Traffic   BackgroundTraffic
	Footprint int64  // TrafficL2, TrafficDRAM: bytes of the read buffer, a multiple of 16
	ReadBytes uint32 // TrafficL2, TrafficDRAM: bytes per CTA per block, a multiple of 2048
	SleepNs   uint32 // TrafficSleep: nanoseconds per block
}

// The bits of the yield word. YieldLeave asks the role to leave.
// YieldEpoch is one epoch: adding it to a running word pauses the role,
// and adding it to a paused word resumes it.
const (
	YieldLeave = 1
	YieldEpoch = 2
)

// YieldPaused reports whether the yield word w asks the role to pause.
func YieldPaused(w uint32) bool { return w&3 == YieldEpoch }

// BackgroundPadWords is the length of a [BackgroundTile]'s pad in 32-bit
// words: per lane, the four A and two B registers of a BF16 m16n8k16
// mma.sync, lane i's at words 6i to 6i+5.
const BackgroundPadWords = 6 * 32

func (t BackgroundTile) norm() (BackgroundTile, error) {
	if t.Iters == 0 && t.Traffic != TrafficSleep {
		t.Iters = 64
	}
	if t.Budget == 0 {
		t.Budget = 1 << 16
	}
	if t.MaxPause == 0 {
		t.MaxPause = time.Second
	}
	if t.MaxPause < 0 {
		return t, fmt.Errorf("cudamega: background tile max pause %v is negative", t.MaxPause)
	}
	if t.Iters > 1<<20 || t.Budget > 1<<20 {
		return t, fmt.Errorf("cudamega: background tile iters %d and budget %d must be at most %d", t.Iters, t.Budget, 1<<20)
	}
	return t, t.normTraffic()
}

// BlockFLOPs returns the floating-point operations in one block of a CTA
// of threads threads.
func (t BackgroundTile) BlockFLOPs(threads uint32) int64 {
	t, _ = t.norm()
	return int64(threads/32) * int64(t.Iters) * 2 * 16 * 8 * 16
}

// backgroundSource is the device code of the yield word and the
// background role. The partitioned kernel and [EmitWorkStealDispatchSource]
// both include it; the guard lets one translation unit include both.
//
// The pause seam is three calls, for a foreground on the device; a
// [Yield] is the same seam for the host. None of them decides when to
// pause.
//
//	cudamega_pause(yield)        moves the epoch to a pause, after a fence,
//	                             and returns the new word w
//	cudamega_wait_acks(acks, n, w, abort, spins)
//	                             waits for n ack words to hold w or the
//	                             leave bit and returns 0, the abort cause,
//	                             or CUDAMEGA_ACK_TIMEOUT after spins polls
//	cudamega_resume(yield)       moves the epoch on again
//
// One side writes a yield word: device code with these calls, or a host
// [Yield], whose writes replace the word. A device foreground that must
// end the role beside a host Yield sets a separate leave word instead.
//
//	cudamega_load_acquire_yield(yield)  reads the yield word
//	cudamega_yield_running(w)           reports whether w lets blocks start
//	cudamega_yield_paused(w)            reports whether w asks for a pause
//	cudamega_raise_yield(yield)         sets the leave bit, after a fence
//	cudamega_foreground_exit(done, n, word)
//	    counts a foreground CTA out; the n-th sets the leave bit of word,
//	    a yield or leave word
//	cudamega_background_role(pad, progress, yield, leave, abort, ack,
//	                         budget, iters, max_pause_ns, acc, stop)
//	    runs the role in the calling CTA and returns the abort cause it
//	    stopped for, or zero: a yield is not a cause. leave, if not null,
//	    is a word that ends the role when nonzero. ack is the CTA's ack
//	    word, or null. stop is one word of the CTA's shared memory. The
//	    caller must read acc, or ptxas deletes the mma.sync whose results
//	    nothing uses.
//
// The role reads the yield word with ld.acquire, but the foreground
// publishes nothing that the role reads after it, so the acquire orders
// no data today and no test can catch its removal: a plain load passed
// TestNativeBackgroundPauseLatency on GB10. It is there for a resume that
// carries work.
const backgroundSource = `
#ifndef CUDAMEGA_BACKGROUND_DEFINED
#define CUDAMEGA_BACKGROUND_DEFINED
#define CUDAMEGA_YIELD_LEAVE 1u
#define CUDAMEGA_YIELD_EPOCH 2u
#define CUDAMEGA_ACK_TIMEOUT 0xfffffffeu

__device__ __forceinline__ unsigned int cudamega_load_acquire_yield(const unsigned int* yield) {
#if defined(EG_HOST_EMU)
    return __atomic_load_n(yield, __ATOMIC_ACQUIRE);
#else
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(yield) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void cudamega_store_release_ack(unsigned int* ack, unsigned int v) {
#if defined(EG_HOST_EMU)
    __atomic_store_n(ack, v, __ATOMIC_RELEASE);
#else
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ack), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ unsigned long long cudamega_now_ns() {
#if defined(EG_HOST_EMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__device__ __forceinline__ bool cudamega_yield_running(unsigned int w) {
    return (w & (CUDAMEGA_YIELD_LEAVE | CUDAMEGA_YIELD_EPOCH)) == 0u;
}

__device__ __forceinline__ bool cudamega_yield_paused(unsigned int w) {
    return (w & (CUDAMEGA_YIELD_LEAVE | CUDAMEGA_YIELD_EPOCH)) == CUDAMEGA_YIELD_EPOCH;
}

__device__ __forceinline__ void cudamega_raise_yield(unsigned int* yield) {
    __threadfence();
    atomicOr(yield, CUDAMEGA_YIELD_LEAVE);
}

__device__ __forceinline__ unsigned int cudamega_pause(unsigned int* yield) {
    __threadfence();
    return atomicAdd(yield, CUDAMEGA_YIELD_EPOCH) + CUDAMEGA_YIELD_EPOCH;
}

__device__ __forceinline__ unsigned int cudamega_resume(unsigned int* yield) {
    __threadfence();
    return atomicAdd(yield, CUDAMEGA_YIELD_EPOCH) + CUDAMEGA_YIELD_EPOCH;
}

__device__ __forceinline__ unsigned int cudamega_load_relaxed_ack(const unsigned int* ack) {
#if defined(EG_HOST_EMU)
    return __atomic_load_n(ack, __ATOMIC_RELAXED);
#else
    unsigned int v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ack) : "memory");
    return v;
#endif
}

// cudamega_wait_acks reads the acks with relaxed loads, eight in flight at
// a time, and fences once they all hold w: acquire loads wait for one
// another, and a scan of 47 of them took 9 us on GB10.
__device__ unsigned int cudamega_wait_acks(const unsigned int* acks, unsigned int n, unsigned int w,
                                           unsigned int* abort, unsigned long long spins) {
    unsigned int i = 0u;
    for (unsigned long long spin = 0ull; spin < spins; ++spin) {
        for (; i < n; i += 8u) {
            unsigned int a[8];
#pragma unroll
            for (unsigned int j = 0u; j < 8u; ++j) {
                a[j] = i + j < n ? cudamega_load_relaxed_ack(acks + i + j) : w;
            }
            unsigned int k = 0u;
#pragma unroll
            for (unsigned int j = 0u; j < 8u; ++j) {
                if (k == j && (a[j] == w || (a[j] & CUDAMEGA_YIELD_LEAVE) != 0u)) {
                    ++k;
                }
            }
            if (k < 8u) {
                i += k;
                break;
            }
        }
        if (i >= n) {
            __threadfence();
            return 0u;
        }
        const unsigned int c = atomicAdd(abort, 0u);
        if (c != 0u) {
            return c;
        }
        __nanosleep(64);
    }
    return CUDAMEGA_ACK_TIMEOUT;
}

__device__ __forceinline__ void cudamega_foreground_exit(unsigned int* done, unsigned int n, unsigned int* yield) {
    __syncthreads();
    if (threadIdx.x == 0u && atomicAdd(done, 1u) + 1u == n) {
        cudamega_raise_yield(yield);
    }
}

__device__ __forceinline__ void cudamega_bg_mma_bf16(float d[4], const unsigned int a[4], const unsigned int b[2]) {
#if defined(EG_HOST_EMU)
    eg_emu_mma_bf16_16816(d, a, b, d);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// cudamega_background_epoch handles a yield word w that differs from the
// last epoch the CTA acknowledged, *acked, at a block boundary: it returns
// CUDAMEGA_BG_YIELDED to leave, an abort cause, or 0 to run the next block,
// once w, or a later word, lets blocks start.
#define CUDAMEGA_BG_YIELDED 0xffffffffu

// cudamega_leave_bit returns CUDAMEGA_YIELD_LEAVE if leave is set, a word
// that only the device writes, so that a host writing the yield word
// cannot overwrite it.
__device__ __forceinline__ unsigned int cudamega_leave_bit(const unsigned int* leave) {
    return leave != nullptr && cudamega_load_relaxed_ack(leave) != 0u ? CUDAMEGA_YIELD_LEAVE : 0u;
}

__device__ unsigned int cudamega_background_epoch(unsigned int w, const unsigned int* yield,
                                                  const unsigned int* leave, unsigned int* abort,
                                                  unsigned int* ack, unsigned long long max_pause_ns,
                                                  unsigned int* acked) {
    if ((w & CUDAMEGA_YIELD_LEAVE) != 0u) {
        return CUDAMEGA_BG_YIELDED;
    }
    if (ack != nullptr) {
        cudamega_store_release_ack(ack, w);
    }
    *acked = w;
    if (!cudamega_yield_paused(w)) {
        return 0u;
    }
    const unsigned long long deadline = cudamega_now_ns() + max_pause_ns;
    while (cudamega_now_ns() < deadline) {
        __nanosleep(128);
        const unsigned int c = atomicAdd(abort, 0u);
        if (c != 0u) {
            return c;
        }
        w = cudamega_load_acquire_yield(yield) | cudamega_leave_bit(leave);
        if ((w & CUDAMEGA_YIELD_LEAVE) != 0u) {
            return CUDAMEGA_BG_YIELDED;
        }
        if (w != *acked) {
            if (ack != nullptr) {
                cudamega_store_release_ack(ack, w);
            }
            *acked = w;
            if (!cudamega_yield_paused(w)) {
                return 0u;
            }
        }
    }
    return CUDAMEGA_BG_YIELDED;
}

__device__ unsigned int cudamega_background_role(
    const unsigned int* __restrict__ pad,
    unsigned int* progress,
    const unsigned int* yield,
    const unsigned int* leave,
    unsigned int* abort,
    unsigned int* ack,
    unsigned long long budget,
    unsigned int iters,
    unsigned long long max_pause_ns,
    float acc[4],
    unsigned int* stop
) {
    const unsigned int lane = threadIdx.x & 31u;
    unsigned int acked = CUDAMEGA_YIELD_LEAVE; // no epoch acknowledged yet
    if (threadIdx.x == 0u) {
        *stop = 0u;
    }
    unsigned long long blocks = 0ull;
    while (blocks < budget) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            unsigned int c = atomicAdd(abort, 0u);
            if (c == 0u) {
                const unsigned int w = cudamega_load_acquire_yield(yield) | cudamega_leave_bit(leave);
                if (w != acked || (w & CUDAMEGA_YIELD_LEAVE) != 0u) {
                    c = cudamega_background_epoch(w, yield, leave, abort, ack, max_pause_ns, &acked);
                }
            }
            *stop = c;
        }
        __syncthreads();
        if (*stop != 0u) {
            break;
        }
        unsigned int a[4], b[2];
        for (int i = 0; i < 4; ++i) a[i] = pad[6u * lane + i];
        b[0] = pad[6u * lane + 4u];
        b[1] = pad[6u * lane + 5u];
#pragma unroll 1
        for (unsigned int i = 0u; i < iters; ++i) cudamega_bg_mma_bf16(acc, a, b);
        __syncthreads();
        if (threadIdx.x == 0u) {
            atomicAdd(progress, 1u);
        }
        ++blocks;
    }
    __syncthreads();
    const unsigned int c = *stop;
    if (threadIdx.x == 0u && ack != nullptr) {
        cudamega_store_release_ack(ack, acked | CUDAMEGA_YIELD_LEAVE);
    }
    return c == CUDAMEGA_BG_YIELDED ? 0u : c;
}
#endif
`

// backgroundPadSource returns the definition of the partitioned kernel's
// pad: BF16 ones, so that each block adds 16·Iters to every accumulator.
func backgroundPadSource() string {
	words := make([]string, BackgroundPadWords)
	for i := range words {
		words[i] = "0x3f803f80u"
	}
	return fmt.Sprintf("__device__ const unsigned int cudamega_bg_pad[%d] = {%s};\n", BackgroundPadWords, strings.Join(words, ", "))
}

// BackgroundKernelEntry is the entry point of [BackgroundKernelSource].
const BackgroundKernelEntry = "cudamega_background_tile"

// BackgroundKernelSource returns CUDA source for running [RoleBackground]
// as a kernel of its own, such as on a green context beside a foreground
// that runs elsewhere:
//
//	extern "C" __global__ void cudamega_background_tile(
//	    unsigned int* words, unsigned int* acks, unsigned long long budget,
//	    unsigned int iters, unsigned long long max_pause_ns)
//
// Every CTA runs the role on a pad of BF16 ones for up to budget blocks of
// iters mma.sync per warp. words holds four words: progress (blocks run,
// over all CTAs), yield, abort, and a sum of the CTAs' thread-0
// accumulators, which keeps the mma.sync from being compiled away. acks,
// if not null, holds one ack word per CTA.
func BackgroundKernelSource() string {
	return backgroundPadSource() + backgroundSource + backgroundKernel
}

const backgroundKernel = `
extern "C" __global__ void cudamega_background_tile(unsigned int* words, unsigned int* acks, unsigned long long budget,
                                                    unsigned int iters, unsigned long long max_pause_ns) {
    __shared__ unsigned int stop;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int* const ack = acks != nullptr ? acks + blockIdx.x : nullptr;
    cudamega_background_role(cudamega_bg_pad, words + 0, words + 1, nullptr, words + 2, ack, budget, iters, max_pause_ns,
                             acc, &stop);
    if (threadIdx.x == 0u) atomicAdd(words + 3, (unsigned int)acc[0]);
}
`
