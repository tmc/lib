package shortconv

import (
	_ "embed"
	"fmt"
	"math"
)

// DeviceEntry is the entry point in [DeviceSource].
const DeviceEntry = "shortconv_bf16"

// DeviceSource is CUDA C++ for a one-row convolution. Compile without
// flush-to-zero. Its scalar arguments are channels, taps and residual, all
// uint32, followed by an FP32 scale. Residual is 0 or 1.
//
// The first five arguments are device pointers to BF16 words in this order:
// input, channel-major weights, oldest-first history, output, updated history.
// Input and output each have Channels words, and the other lengths are given
// by [DeviceLayout]. Callers keep output and updated history disjoint from each
// other and from all inputs. Empty histories may use null pointers. The kernel
// publishes a new history without modifying the old one. After completion, the
// caller may swap the two history buffers for the next row on the same stream.
//
//go:embed device.cu
var DeviceSource string

// DeviceShape describes the one-dimensional CUDA launch and buffer extents
// in BF16 words. Compile [DeviceSource] and launch [DeviceEntry] with its
// Blocks and Threads, leaving both other dimensions at 1.
type DeviceShape struct {
	Blocks, Threads           uint32
	WeightWords, HistoryWords int
}

// DeviceLayout computes launch geometry and exact weight and history lengths
// for the CUDA ABI. The kernel accepts any positive dimensions that fit.
func DeviceLayout(channels, taps int) (DeviceShape, error) {
	const threads = 128
	if channels <= 0 || taps <= 0 || uint64(channels) > math.MaxUint32 ||
		uint64(taps) > math.MaxUint32 || taps > math.MaxInt/channels {
		return DeviceShape{}, fmt.Errorf("shortconv: invalid device shape %d channels and %d taps", channels, taps)
	}
	return DeviceShape{
		Blocks:       uint32((uint64(channels) + threads - 1) / threads),
		Threads:      threads,
		WeightWords:  channels * taps,
		HistoryWords: channels * (taps - 1),
	}, nil
}
