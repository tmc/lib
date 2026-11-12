package cudamega

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
)

// A BackgroundTraffic is what a [BackgroundTile]'s blocks do besides, or
// instead of, their mma.sync, so that an experiment can tell which of the
// tile's demands slows a foreground beside it.
type BackgroundTraffic uint32

const (
	// TrafficNone is the compute-only tile of [BackgroundKernelSource].
	TrafficNone BackgroundTraffic = iota
	// TrafficSleep holds the SMs and does nothing else: each block,
	// with no mma.sync, sleeps for SleepNs by the global timer.
	TrafficSleep
	// TrafficL2 reads, after each block's mma.sync, ReadBytes per CTA
	// from a buffer of Footprint bytes that all CTAs share and re-read
	// cyclically. A footprint well under the L2 keeps the reads there.
	TrafficL2
	// TrafficDRAM reads ReadBytes per CTA per block as TrafficL2 does,
	// but each CTA streams its own contiguous Footprint/CTAs slice. A
	// footprint well over the L2 takes the reads from DRAM.
	TrafficDRAM
)

func (k BackgroundTraffic) String() string {
	switch k {
	case TrafficNone:
		return "none"
	case TrafficSleep:
		return "sleep"
	case TrafficL2:
		return "l2"
	case TrafficDRAM:
		return "dram"
	}
	return fmt.Sprintf("BackgroundTraffic(%d)", uint32(k))
}

// tileThreads is the CTA size the background tile kernels launch with:
// four warps.
const tileThreads = 128

// Bounds on a traffic tile's parameters.
const (
	maxSleepNs   = 1 << 24 // about 16.8 ms
	maxReadBytes = 1 << 24
	maxFootprint = 1 << 36
)

// normTraffic checks t's traffic parameters; t.Iters is already
// normalized for every kind but TrafficSleep.
func (t BackgroundTile) normTraffic() error {
	switch t.Traffic {
	case TrafficNone:
		if t.Footprint != 0 || t.ReadBytes != 0 || t.SleepNs != 0 {
			return fmt.Errorf("cudamega: background tile with no traffic has footprint %d, read bytes %d, sleep %d ns; want zero", t.Footprint, t.ReadBytes, t.SleepNs)
		}
	case TrafficSleep:
		if t.Iters != 0 || t.Footprint != 0 || t.ReadBytes != 0 {
			return fmt.Errorf("cudamega: sleep background tile has iters %d, footprint %d, read bytes %d; want zero", t.Iters, t.Footprint, t.ReadBytes)
		}
		if t.SleepNs == 0 || t.SleepNs > maxSleepNs {
			return fmt.Errorf("cudamega: sleep background tile sleeps %d ns, want 1 to %d", t.SleepNs, maxSleepNs)
		}
	case TrafficL2, TrafficDRAM:
		if t.SleepNs != 0 {
			return fmt.Errorf("cudamega: %v background tile sleeps %d ns, want zero", t.Traffic, t.SleepNs)
		}
		if t.ReadBytes == 0 || t.ReadBytes%(16*tileThreads) != 0 || t.ReadBytes > maxReadBytes {
			return fmt.Errorf("cudamega: %v background tile reads %d bytes per block, want a positive multiple of %d up to %d", t.Traffic, t.ReadBytes, 16*tileThreads, maxReadBytes)
		}
		if t.Footprint%16 != 0 || t.Footprint < int64(t.ReadBytes) || t.Footprint > maxFootprint {
			return fmt.Errorf("cudamega: %v background tile footprint %d, want a multiple of 16 from read bytes %d up to %d", t.Traffic, t.Footprint, t.ReadBytes, int64(maxFootprint))
		}
	default:
		return fmt.Errorf("cudamega: unknown background traffic %v", t.Traffic)
	}
	return nil
}

// checkGrid checks that a normalized t can run on ctas CTAs: a TrafficDRAM
// footprint must split into equal slices of whole 16-byte vectors, each
// at least ReadBytes long.
func (t BackgroundTile) checkGrid(ctas int) error {
	if t.Traffic != TrafficDRAM {
		return nil
	}
	if ctas <= 0 || t.Footprint%(16*int64(ctas)) != 0 || t.Footprint/int64(ctas) < int64(t.ReadBytes) {
		return fmt.Errorf("cudamega: dram background tile footprint %d does not split across %d CTAs into slices of %d-byte multiples of at least %d bytes", t.Footprint, ctas, 16, t.ReadBytes)
	}
	return nil
}

// BlockBytes returns the bytes one CTA's block reads: ReadBytes for
// [TrafficL2] and [TrafficDRAM], zero otherwise.
func (t BackgroundTile) BlockBytes() int64 {
	if t.Traffic != TrafficL2 && t.Traffic != TrafficDRAM {
		return 0
	}
	return int64(t.ReadBytes)
}

// BlockKey returns the key of t's measured block time on a device of sms
// SMs with compile target arch, compiled by NVRTC version nvrtc (see
// [NVRTCVersion]): the digest of the kernel that runs t,
// [BackgroundKernelDigest] for [TrafficNone] and
// [BackgroundTrafficKernelDigest] otherwise, and t's normalized
// parameters. Budget is not part of the key.
func (t BackgroundTile) BlockKey(nvrtc, arch string, sms int) BlockKey {
	t, _ = t.norm()
	k := BlockKey{NVRTC: nvrtc, Arch: arch, SMs: sms, Iters: t.Iters, Traffic: t.Traffic, Footprint: t.Footprint, ReadBytes: t.ReadBytes, SleepNs: t.SleepNs}
	if t.Traffic == TrafficNone {
		k.Kernel = BackgroundKernelDigest()
	} else {
		k.Kernel = BackgroundTrafficKernelDigest()
	}
	return k
}

// BackgroundTrafficKernelEntry is the entry point of
// [BackgroundTrafficKernelSource].
const BackgroundTrafficKernelEntry = "cudamega_background_traffic_tile"

// BackgroundTrafficKernelSource returns CUDA source for the traffic
// variants of the background tile:
//
//	extern "C" __global__ void cudamega_background_traffic_tile(
//	    unsigned int* words, unsigned int* acks, unsigned long long budget,
//	    unsigned int iters, unsigned long long max_pause_ns, unsigned int traffic,
//	    const uint4* buf, unsigned long long footprint,
//	    unsigned int read_bytes, unsigned int sleep_ns)
//
// words, acks and max_pause_ns are as for [BackgroundKernelSource], except that the fourth word
// also sums every thread's loaded words, which keeps the loads from being
// compiled away. traffic is a [BackgroundTraffic] other than
// [TrafficNone]. Each block calls the background role for one block of
// iters mma.sync per warp, which checks the abort and yield words and
// counts the block in progress, and then reads read_bytes from buf, of
// footprint bytes, with ld.global.cg, or sleeps for sleep_ns by
// %globaltimer, before the next block. A CTA pauses at a block boundary
// as the role does, and leaves on an abort, the leave bit, or after budget
// blocks.
func BackgroundTrafficKernelSource() string {
	return backgroundPadSource() + backgroundSource + backgroundTrafficKernel
}

// BackgroundTrafficKernelDigest returns a digest of
// [BackgroundTrafficKernelSource], which keys the measured block times of
// tiles with traffic.
func BackgroundTrafficKernelDigest() string {
	sum := sha256.Sum256([]byte(BackgroundTrafficKernelSource()))
	return hex.EncodeToString(sum[:8])
}

const backgroundTrafficKernel = `
__device__ __forceinline__ unsigned long long cudamega_bg_globaltimer() {
#if defined(EG_HOST_EMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

__device__ __forceinline__ unsigned int cudamega_bg_load_cg(const uint4* p) {
#if defined(EG_HOST_EMU)
    const uint4 v = *p;
#else
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
    return v.x + v.y + v.z + v.w;
}

extern "C" __global__ void cudamega_background_traffic_tile(
    unsigned int* words, unsigned int* acks, unsigned long long budget, unsigned int iters,
    unsigned long long max_pause_ns, unsigned int traffic, const uint4* buf, unsigned long long footprint,
    unsigned int read_bytes, unsigned int sleep_ns
) {
    constexpr unsigned int YIELDED = 0xffffffffu;
    constexpr unsigned int SLEEP = 1u, L2 = 2u, DRAM = 3u;
    __shared__ unsigned int stop;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    unsigned int sum = 0u;
    unsigned int* const ack = acks != nullptr ? acks + blockIdx.x : nullptr;

    // The CTA reads span vectors from base, n a block, from cursor on.
    const unsigned long long n = read_bytes / 16u;
    unsigned long long base = 0ull, span = footprint / 16ull, cursor = 0ull;
    if (traffic == DRAM) {
        span /= gridDim.x;
        base = span * blockIdx.x;
    } else if (traffic == L2 && span != 0ull) {
        cursor = (n * blockIdx.x) % span;
    }

    for (unsigned long long blocks = 0ull; blocks < budget; ++blocks) {
        if (cudamega_background_role(cudamega_bg_pad, words + 0, words + 1, nullptr, words + 2, ack, 1ull, iters, max_pause_ns,
                                     acc, &stop) != 0u ||
            stop == YIELDED) {
            break;
        }
        if (traffic == SLEEP) {
            if (threadIdx.x == 0u) {
                const unsigned long long t0 = cudamega_bg_globaltimer();
                while (cudamega_bg_globaltimer() - t0 < sleep_ns) __nanosleep(128);
            }
        } else if (traffic == L2 || traffic == DRAM) {
            for (unsigned long long k = threadIdx.x; k < n; k += blockDim.x) {
                unsigned long long i = cursor + k;
                if (i >= span) i -= span;
                sum += cudamega_bg_load_cg(buf + base + i);
            }
            cursor += n;
            if (cursor >= span) cursor -= span;
        }
        // Every thread has read stop before thread 0's next role call
        // clears it.
        __syncthreads();
    }
    if (threadIdx.x == 0u) sum += (unsigned int)acc[0];
    if (sum != 0u) atomicAdd(words + 3, sum);
}
`

// normCompute normalizes t for [RoleBackground] in a partitioned kernel,
// which runs only the compute-only tile.
func (t BackgroundTile) normCompute() (BackgroundTile, error) {
	if t.Traffic != TrafficNone {
		return t, fmt.Errorf("cudamega: partitioned background role runs no %v traffic", t.Traffic)
	}
	return t.norm()
}
