package cudamega

import (
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/nvrtc"
)

// A BlockKey identifies a measured block of the background tile: the
// kernel source, the NVRTC that compiled it, the device, and the tile
// parameters a block's time depends on. [BackgroundTile.BlockKey] makes
// one.
//
// NVRTC is part of the key because another version may compile the same
// source to other code, whose block a measurement under this one does not
// bound; a lookup under another version misses rather than borrows it.
//
// SMs is the device's SM count: a block is measured with one CTA on every
// SM, so for a tile with traffic, whose CTAs share bandwidth, it bounds
// the block of a tile on fewer SMs from above rather than measuring it.
type BlockKey struct {
	Kernel    string // [BackgroundKernelDigest] or [BackgroundTrafficKernelDigest] of the source measured
	NVRTC     string // NVRTC version that compiled the source, such as 13.5; see [NVRTCVersion]
	Arch      string // compile target, such as sm_121
	SMs       int    // the device's SM count
	Iters     uint32 // mma.sync per warp per block
	Traffic   BackgroundTraffic
	Footprint int64  // read buffer bytes
	ReadBytes uint32 // bytes read per CTA per block
	SleepNs   uint32 // nanoseconds slept per block
}

func (k BlockKey) String() string {
	s := fmt.Sprintf("tile %s, nvrtc %s, %s, %d SMs, %d iters", k.Kernel, k.NVRTC, k.Arch, k.SMs, k.Iters)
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
// tiles with traffic, TestNativeBackgroundTrafficBlockTime measured: one
// CTA of 128 threads per SM, the per-block time taken from budgets of 256
// and 512 blocks. A compute run measures CUDAMEGA_BG_ITERS and twice as
// many.
var blockTimes = []BlockTime{
	// GB10, 2026-11-11, NVRTC 13.5, one session: compute CUDAMEGA_BG_ITERS
	// 64, 256, 1024, 4096, 16384 and 25600, then five runs each of the
	// sleep, l2 and dram tiles at the tests' defaults, recorded at the
	// median. nvidia-smi read the SM clock at 208 MHz (idle) and 48 C
	// before the session, 2411 MHz and 51 C after it.
	//
	// The compute rows move with the device's state: an earlier sweep read
	// about 6% lower. The same session's NVRTC 13.0 builds read within
	// 0.2% of these (1024 iters, sleep). Treat each row as ±6%.
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 64}, 1401 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 128}, 2167 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 256}, 3717 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 512}, 6785 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 1024}, 12927 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 2048}, 25257 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 4096}, 49853 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 8192}, 99103 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 16384}, 197616 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 32768}, 394545 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 25600}, 308369 * time.Nanosecond},
	{BlockKey{Kernel: gb10Tile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 51200}, 625741 * time.Nanosecond},
	// Sleep 12795 to 12803 ns: a sleep block is timed by %globaltimer, so
	// the clock barely moves it. l2 2373 to 2378 ns, dram 4230 to 4271 ns;
	// doubling ReadBytes scaled the l2 block by 1.29 to 1.30 and the dram
	// block by 1.72 to 1.89.
	{BlockKey{Kernel: gb10TrafficTile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Traffic: TrafficSleep, SleepNs: 12000}, 12800 * time.Nanosecond},
	{BlockKey{Kernel: gb10TrafficTile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 64, Traffic: TrafficL2, Footprint: 4 << 20, ReadBytes: 16384}, 2376 * time.Nanosecond},
	{BlockKey{Kernel: gb10TrafficTile, NVRTC: "13.5", Arch: "sm_121", SMs: 48, Iters: 64, Traffic: TrafficDRAM, Footprint: 3 << 29, ReadBytes: 16384}, 4253 * time.Nanosecond},
}

// gb10Tile is the digest of the compute tile source the GB10 session of
// 2026-11-11 measured.
const gb10Tile = "05bc7728ba2541a2"

// gb10TrafficTile is the digest of the traffic tile source the GB10
// session of 2026-11-11 measured.
const gb10TrafficTile = "1ae8e2ab77abb85b"

// NVRTCVersion returns the version of the NVRTC library that compiles
// the background tile in this process, as major.minor, the form
// [BlockKey].NVRTC takes. It loads NVRTC if it is not loaded.
func NVRTCVersion() (string, error) {
	if err := nvrtc.Load(""); err != nil {
		return "", fmt.Errorf("cudamega: load nvrtc: %w", err)
	}
	major, minor, err := nvrtc.Version()
	if err != nil {
		return "", fmt.Errorf("cudamega: nvrtc version: %w", err)
	}
	return fmt.Sprintf("%d.%d", major, minor), nil
}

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
