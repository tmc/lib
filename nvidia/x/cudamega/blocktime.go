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
	// GB10, 2026-11-11, sweep of CUDAMEGA_BG_ITERS 64 to 16384.
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 64}, 1305 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 128}, 2015 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 256}, 3466 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 512}, 6398 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 1024}, 12216 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 2048}, 23837 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 4096}, 47068 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 8192}, 93590 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 16384}, 186612 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 32768}, 372619 * time.Nanosecond},
	// GB10, 2026-11-11, CUDAMEGA_BG_ITERS 25600, for the co-run's long arm.
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 25600}, 288354 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, Arch: "sm_121", SMs: 48, Iters: 51200}, 581867 * time.Nanosecond},
	// GB10, 2026-11-11, traffic sweep: the sleep tile only. The l2 tile
	// failed its own control, and the dram tiles are held unreviewed.
	{BlockKey{Kernel: gb10TrafficTile, Arch: "sm_121", SMs: 48, Traffic: TrafficSleep, SleepNs: 12000}, 12805 * time.Nanosecond},
}

// gb10Tile is the digest of the tile source the GB10 sweep of 2026-11-11
// measured.
const gb10Tile = "b52f746ba40055d5"

// gb10TrafficTile is the digest of the traffic tile source the GB10
// traffic sweep of 2026-11-11 measured.
const gb10TrafficTile = "9115d73d9d77f6da"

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
