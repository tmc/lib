package corun

import (
	"errors"
	"fmt"
	"time"
)

// A BlockTime is the measured time of one block of
// github.com/tmc/lib/nvidia/x/cudamega's background tile: the longest a
// foreground waits for a CTA of the tile to leave its SM once asked to
// yield, since a block cannot be preempted. It is the co-run's yield
// bound.
type BlockTime struct {
	Kernel string // digest of the tile's source, as the tile's opener computes it
	Arch   string // compile target, such as sm_121
	SMs    int    // the device's SM count
	Iters  uint32 // mma.sync per warp per block
	Time   time.Duration
}

// blockTimes are the block times cudamega's TestNativeBackgroundBlockTime
// measured, one CTA of 128 threads per SM, the per-block time taken from
// budgets of 256 and 512 blocks. Each run measures CUDAMEGA_BG_ITERS and
// twice as many.
var blockTimes = []BlockTime{
	// GB10, 2026-11-11, sweep of CUDAMEGA_BG_ITERS 64 to 16384.
	{gb10Tile, "sm_121", 48, 64, 1305 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 128, 2015 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 256, 3466 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 512, 6398 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 1024, 12216 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 2048, 23837 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 4096, 47068 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 8192, 93590 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 16384, 186612 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 32768, 372619 * time.Nanosecond},
	// GB10, 2026-11-11, CUDAMEGA_BG_ITERS 25600, for the co-run's long arm.
	{gb10Tile, "sm_121", 48, 25600, 288354 * time.Nanosecond},
	{gb10Tile, "sm_121", 48, 51200, 581867 * time.Nanosecond},
}

// gb10Tile is the digest of the tile source the GB10 sweep of 2026-11-11
// measured.
const gb10Tile = "b52f746ba40055d5"

// ErrUnmeasured reports a background block that no device run measured.
var ErrUnmeasured = errors.New("corun: background block time not measured")

// LookupBlockTime returns the measured time of a block of iters
// iterations of the tile with source digest kernel, compiled for arch, on
// a device of sms SMs. It returns an error wrapping [ErrUnmeasured] if no
// run measured it: a block time is never extrapolated.
func LookupBlockTime(kernel, arch string, sms int, iters uint32) (BlockTime, error) {
	for _, b := range blockTimes {
		if b.Kernel == kernel && b.Arch == arch && b.SMs == sms && b.Iters == iters {
			return b, nil
		}
	}
	return BlockTime{}, fmt.Errorf("%w: tile %s, %s, %d SMs, %d iters", ErrUnmeasured, kernel, arch, sms, iters)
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
