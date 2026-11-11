package cudamega

import (
	"fmt"
	"strings"
)

// A BackgroundTile is the body of [RoleBackground]: synthetic tensor-core
// work that holds its SMs only until it is asked to leave. Each CTA runs up
// to Budget blocks. A block is Iters BF16 m16n8k16 mma.sync per warp on
// fragments loaded from a pad of [BackgroundPadWords] words, small enough
// to stay in L2, after which thread 0 adds one to a progress word. Before
// each block thread 0 reads the abort word and the yield word, once each,
// and the CTA leaves if either is nonzero.
//
// A block cannot be preempted, so Iters bounds how long a foreground CTA
// waits for the SMs the role holds. The co-run limit is about 20 µs per
// block (arXiv 2611.08720); the device timing that sets Iters for a GPU is
// not done here.
//
// Traffic selects a variant of the tile, run by
// [BackgroundTrafficKernelSource], whose blocks also read memory or only
// sleep; Footprint, ReadBytes and SleepNs parameterize it and must be zero
// for the others' kinds. Only a [GreenTile] runs a variant.
//
// The zero value is usable: Iters 0 means 64, except for [TrafficSleep],
// whose blocks run no mma.sync, and Budget 0 means 1<<16.
type BackgroundTile struct {
	Iters  uint32 // mma.sync per warp per block, at most 1<<20
	Budget uint64 // blocks per CTA, at most 1<<20

	Traffic   BackgroundTraffic
	Footprint int64  // TrafficL2, TrafficDRAM: bytes of the read buffer, a multiple of 16
	ReadBytes uint32 // TrafficL2, TrafficDRAM: bytes per CTA per block, a multiple of 2048
	SleepNs   uint32 // TrafficSleep: nanoseconds per block
}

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
//	cudamega_load_acquire_yield(yield)  reads the yield word
//	cudamega_raise_yield(yield)         sets it, after a fence
//	cudamega_foreground_exit(done, n, yield)
//	    counts a foreground CTA out; the n-th raises the yield word
//	cudamega_background_role(pad, progress, yield, abort, budget, iters, acc, stop)
//	    runs the role in the calling CTA and returns the abort cause it
//	    stopped for, or zero: a yield is not a cause. stop is one word
//	    of the CTA's shared memory. The caller must read acc, or ptxas
//	    deletes the mma.sync whose results nothing uses.
const backgroundSource = `
#ifndef CUDAMEGA_BACKGROUND_DEFINED
#define CUDAMEGA_BACKGROUND_DEFINED
__device__ __forceinline__ unsigned int cudamega_load_acquire_yield(const unsigned int* yield) {
#if defined(EG_HOST_EMU)
    return __atomic_load_n(yield, __ATOMIC_ACQUIRE);
#else
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(yield) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void cudamega_raise_yield(unsigned int* yield) {
    __threadfence();
    atomicExch(yield, 1u);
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

__device__ unsigned int cudamega_background_role(
    const unsigned int* __restrict__ pad,
    unsigned int* progress,
    const unsigned int* yield,
    unsigned int* abort,
    unsigned long long budget,
    unsigned int iters,
    float acc[4],
    unsigned int* stop
) {
    constexpr unsigned int YIELDED = 0xffffffffu;
    const unsigned int lane = threadIdx.x & 31u;
    if (threadIdx.x == 0u) {
        *stop = 0u;
    }
    unsigned long long blocks = 0ull;
    while (blocks < budget) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            unsigned int c = atomicAdd(abort, 0u);
            if (c == 0u && cudamega_load_acquire_yield(yield) != 0u) {
                c = YIELDED;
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
    return c == YIELDED ? 0u : c;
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
//	    unsigned int* words, unsigned long long budget, unsigned int iters)
//
// Every CTA runs the role on a pad of BF16 ones for up to budget blocks of
// iters mma.sync per warp. words holds four words: progress (blocks run,
// over all CTAs), yield, abort, and a sum of the CTAs' thread-0
// accumulators, which keeps the mma.sync from being compiled away.
func BackgroundKernelSource() string {
	return backgroundPadSource() + backgroundSource + backgroundKernel
}

const backgroundKernel = `
extern "C" __global__ void cudamega_background_tile(unsigned int* words, unsigned long long budget, unsigned int iters) {
    __shared__ unsigned int stop;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudamega_background_role(cudamega_bg_pad, words + 0, words + 1, words + 2, budget, iters, acc, &stop);
    if (threadIdx.x == 0u) atomicAdd(words + 3, (unsigned int)acc[0]);
}
`
