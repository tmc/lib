package streamread

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
)

// Unrolls are the loads in flight per thread for which [Source] defines a
// kernel.
var Unrolls = []int{1, 2, 4, 8, 16}

// Source is the CUDA C streaming-read kernel. stream_read_uU reads n16
// 16-byte vectors from src with __ldcs (load, evict first), U independent
// loads per thread issued before any is used, folds them into a register,
// and writes only if the result matches a value no buffer of the pattern
// produces, so the loads cannot be removed and almost nothing is written.
const Source = `
template <int U>
__device__ __forceinline__ void stream_read(const uint4* __restrict__ src, unsigned long long n16, unsigned int* sink) {
	const unsigned long long step = (unsigned long long)blockDim.x;
	const unsigned long long stride = (unsigned long long)gridDim.x * step * U;
	unsigned long long base = (unsigned long long)blockIdx.x * step * U + threadIdx.x;
	unsigned int acc = 0;
	for (; base + (U - 1) * step < n16; base += stride) {
		uint4 v[U];
#pragma unroll
		for (int j = 0; j < U; j++) {
			v[j] = __ldcs(src + base + j * step);
		}
#pragma unroll
		for (int j = 0; j < U; j++) {
			acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
		}
	}
	for (int j = 0; j < U; j++) {
		unsigned long long i = base + j * step;
		if (i < n16) {
			uint4 v = __ldcs(src + i);
			acc ^= v.x ^ v.y ^ v.z ^ v.w;
		}
	}
	if (acc == 0x5eed5eedu) {
		atomicAdd(sink, 1u);
	}
}

#define STREAM_READ(U) \
extern "C" __global__ void stream_read_u##U(const uint4* __restrict__ src, unsigned long long n16, unsigned int* sink) { \
	stream_read<U>(src, n16, sink); \
}
STREAM_READ(1)
STREAM_READ(2)
STREAM_READ(4)
STREAM_READ(8)
STREAM_READ(16)
`

// KernelName returns the name of the kernel in [Source] that keeps unroll
// loads in flight per thread.
func KernelName(unroll int) string {
	return "stream_read_u" + strconv.Itoa(unroll)
}

// A Config is one launch geometry of the streaming-read kernel. Its bytes
// in flight per SM are BlocksPerSM * Block * Unroll * 16.
type Config struct {
	Block       int // threads per block, a multiple of 32
	BlocksPerSM int // blocks launched per SM the launch may use
	Unroll      int // independent 16-byte loads in flight per thread; one of Unrolls
}

// BytesInFlightPerSM returns the bytes of loads c keeps outstanding on each
// SM, if all its blocks are resident at once.
func (c Config) BytesInFlightPerSM() int {
	return c.BlocksPerSM * c.Block * c.Unroll * 16
}

// Grid returns the blocks c launches on sms SMs.
func (c Config) Grid(sms int) int {
	return c.BlocksPerSM * sms
}

// Validate reports whether c names a kernel in [Source] and a legal block.
func (c Config) Validate() error {
	if c.Block <= 0 || c.Block > 1024 || c.Block%32 != 0 {
		return fmt.Errorf("streamread: block %d not a multiple of 32 in [32, 1024]", c.Block)
	}
	if c.BlocksPerSM <= 0 {
		return fmt.Errorf("streamread: %d blocks per SM", c.BlocksPerSM)
	}
	if !slices.Contains(Unrolls, c.Unroll) {
		return fmt.Errorf("streamread: unroll %d not one of %v", c.Unroll, Unrolls)
	}
	return nil
}

// DefaultConfigs returns the bytes-in-flight sweep the measurement runs
// when none is given: 256-thread blocks, 4 or 8 per SM, 1 to 16 loads in
// flight per thread, which spans 16 KiB to 512 KiB per SM.
func DefaultConfigs() []Config {
	var out []Config
	for _, b := range []int{4, 8} {
		for _, u := range Unrolls {
			out = append(out, Config{Block: 256, BlocksPerSM: b, Unroll: u})
		}
	}
	return out
}

// SMCounts returns the partition sizes a k-SM sweep measures: every
// multiple of granule up to the groups*granule SMs the driver can place in
// green contexts, then the whole device.
func SMCounts(total, granule, groups int) ([]int, error) {
	if total <= 0 || granule <= 0 || groups < 0 {
		return nil, fmt.Errorf("streamread: %d SMs, granule %d, %d groups", total, granule, groups)
	}
	var out []int
	for k := granule; k <= groups*granule && k < total; k += granule {
		out = append(out, k)
	}
	return append(out, total), nil
}

// Summary returns the minimum, median and maximum of samples. The median
// of an even count is the mean of the middle two.
func Summary(samples []float64) (lo, median, hi float64, err error) {
	if len(samples) == 0 {
		return 0, 0, 0, errors.New("streamread: no samples")
	}
	s := slices.Sorted(slices.Values(samples))
	for _, v := range s {
		if v <= 0 || math.IsNaN(v) || math.IsInf(v, 0) {
			return 0, 0, 0, fmt.Errorf("streamread: sample %v", v)
		}
	}
	n := len(s)
	median = s[n/2]
	if n%2 == 0 {
		median = (s[n/2-1] + s[n/2]) / 2
	}
	return s[0], median, s[n-1], nil
}
