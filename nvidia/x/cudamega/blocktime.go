package cudamega

import (
	"errors"
	"fmt"
	"time"
)

// A BlockKey identifies a measured block of the background tile: the
// kernel source, the device, and the tile parameters a block's time
// depends on. [BackgroundTile.BlockKey] makes one.
//
// SMs is the device's SM count: a block is measured with one CTA on every
// SM, so for a tile with traffic, whose CTAs share bandwidth, it bounds
// the block of a tile on fewer SMs from above rather than measuring it.
type BlockKey struct {
	Kernel    string // [BackgroundKernelDigest] or [BackgroundTrafficKernelDigest] of the source measured
	Arch      string // compile target, such as sm_121
	SMs       int    // the device's SM count
	Iters     uint32 // mma.sync per warp per block
	Traffic   BackgroundTraffic
	Footprint int64  // read buffer bytes
	ReadBytes uint32 // bytes read per CTA per block
	SleepNs   uint32 // nanoseconds slept per block
}

func (k BlockKey) String() string {
	s := fmt.Sprintf("tile %s, %s, %d SMs, %d iters", k.Kernel, k.Arch, k.SMs, k.Iters)
	switch k.Traffic {
	case TrafficNone:
	case TrafficSleep:
		s += fmt.Sprintf(", sleep %d ns", k.SleepNs)
	default:
		s += fmt.Sprintf(", %v %d of %d bytes", k.Traffic, k.ReadBytes, k.Footprint)
	}
	return s
}

// A BlockTime is the measured time of one block of the background tile,
// [BackgroundKernelSource] or [BackgroundTrafficKernelSource]: the longest
// a foreground waits for a CTA of the tile to leave its SM once asked to
// yield, since a block cannot be preempted. It is the yield bound.
type BlockTime struct {
	BlockKey
	Time time.Duration
}

// blockTimes are the block times TestNativeBackgroundBlockTime and, for
// tiles with traffic, TestNativeBackgroundTrafficBlockTime measured, one CTA of 128 threads per SM, the per-block time taken from
// budgets of 256 and 512 blocks. Each run measures CUDAMEGA_BG_ITERS and
// twice as many.
var blockTimes = []BlockTime{
	// GB10, 2026-11-11, one session of CUDAMEGA_BG_ITERS 64, 256, 1024, 4096,
	// 16384 and 25600. nvidia-smi read the SM clock at 208 MHz (idle) and
	// 46 C before the sweep, 2411 MHz and 54 C after it.
	//
	// The rows move with the device's state: an earlier sweep of the
	// previous source read about 6% lower, and run back to back the two
	// sources agree to 0.01 µs. Treat each row as ±6%.
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 64}, 1402 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 128}, 2173 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 256}, 3705 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 512}, 6776 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 1024}, 12928 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 2048}, 25218 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 4096}, 49797 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 8192}, 98950 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 16384}, 197255 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 32768}, 394546 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 25600}, 308205 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 51200}, 615969 * time.Nanosecond},
	// GB10, 2026-11-11, the sleep traffic tile. Five runs back to back
	// read 12798 to 12806 ns; nvidia-smi read the SM clock at 208 MHz
	// (idle) and 55 C before them, 2411 MHz and 56 C after. A sleep block
	// is timed by %globaltimer, so the clock barely moves it.
	{BlockKey{Kernel: gb10TrafficTile, Arch: "sm_121", SMs: 48, Traffic: TrafficSleep, SleepNs: 12000}, 12800 * time.Nanosecond},
	// GB10, 2026-11-11, the l2 and dram tiles at the test's defaults, five
	// runs each back to back, recorded at the median: l2 2370 to 2393 ns,
	// dram 4188 to 4292 ns. Doubling ReadBytes scaled the l2 block by 1.29
	// to 1.30 and the dram block by 1.72 to 1.83. nvidia-smi read 208 MHz
	// before each set and 2411 MHz after.
	{BlockKey{Kernel: gb10TrafficTile, Arch: "sm_121", SMs: 48, Iters: 64, Traffic: TrafficL2, Footprint: 4 << 20, ReadBytes: 16384}, 2376 * time.Nanosecond},
	{BlockKey{Kernel: gb10TrafficTile, Arch: "sm_121", SMs: 48, Iters: 64, Traffic: TrafficDRAM, Footprint: 3 << 29, ReadBytes: 16384}, 4262 * time.Nanosecond},
}

// gb10Tile is the digest of the tile source the GB10 sweep of 2026-11-11
// measured.
const gb10Tile = "05bc7728ba2541a2"

// gb10TrafficTile is the digest of the traffic tile source the GB10
// sleep runs of 2026-11-11 measured.
const gb10TrafficTile = "1ae8e2ab77abb85b"

// ErrUnmeasured reports a background block that no device run measured.
var ErrUnmeasured = errors.New("cudamega: background block time not measured")

// LookupBlockTime returns the measured time of the block k identifies.
// It returns an error wrapping [ErrUnmeasured] if no run measured it: a
// block time is never extrapolated.
func LookupBlockTime(k BlockKey) (BlockTime, error) {
	for _, b := range blockTimes {
		if b.BlockKey == k {
			return b, nil
		}
	}
	return BlockTime{}, fmt.Errorf("%w: %v", ErrUnmeasured, k)
}

// BlockTimes returns the measured block times of the tile with source
// digest kernel.
func BlockTimes(kernel string) []BlockTime {
	var bs []BlockTime
	for _, b := range blockTimes {
		if b.Kernel == kernel {
			bs = append(bs, b)
		}
	}
	return bs
}
