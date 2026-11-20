package sample

import (
	_ "embed"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

// SamplerKernelSource is the CUDA C++ source of the SampleRows kernel.
//
//go:embed sampler.cu
var SamplerKernelSource string

// Launch geometry and scratch layout of SampleRows.
const (
	// SampleThreads is the block width SampleRows must be launched with.
	SampleThreads = 256
	// SampleTile is the number of tokens each block of a row covers.
	SampleTile = 4096
	// SamplePasses is the number of launches, pass 0 through
	// SamplePasses-1, that draw one token per row.
	SamplePasses = 6
	// SampleScratchWords is the number of 32-bit scratch words per row.
	SampleScratchWords = 1088
	// SampleStatWords is the number of 32-bit words SampleRows writes
	// per sampled row to its optional stats buffer.
	SampleStatWords = 4
)

// SampleStats is what SampleRows reports about one sampled row in its
// stats buffer: the support it drew from. It is the device's side of
// [RowLogProbs], whose Threshold and Kept it should equal.
type SampleStats struct {
	// Written reports whether the kernel wrote the row; it does not
	// write greedy rows.
	Written bool
	// KeptArgmax reports a degenerate row (no finite value, or +Inf),
	// whose token is the argmax.
	KeptArgmax bool
	VMax       float32
	// Threshold is the smallest value the top-k and top-p filters keep,
	// -Inf when neither is on.
	Threshold float32
	// Kept is the number of tokens at or above Threshold that pass
	// min_p: the support of the draw.
	Kept int
}

// DecodeSampleStats decodes the SampleStatWords words of one row.
func DecodeSampleStats(w []uint32) SampleStats {
	s := SampleStats{Written: w[3]&2 != 0, KeptArgmax: w[3]&1 != 0, VMax: keyValue(w[0]), Kept: int(w[2])}
	s.Threshold = float32(math.Inf(-1))
	if w[1] != 0 {
		s.Threshold = keyValue(w[1])
	}
	return s
}

// keyValue inverts sampler.cu's sample_key, the order-preserving map of
// a float32 to a uint32.
func keyValue(k uint32) float32 {
	if k&0x80000000 != 0 {
		return math.Float32frombits(k & 0x7fffffff)
	}
	return math.Float32frombits(^k)
}

// SampleRowParams is the device layout of one row's sampling parameters,
// the struct SampleRowParams of SamplerKernelSource. A Temperature that is
// not above 0 leaves the row's token as the argmax wrote it.
type SampleRowParams struct {
	Seed        uint64
	Step        uint64
	Temperature float32
	TopP        float32
	MinP        float32
	TopK        int32
}

// SampleBlocks returns the grid width of SampleRows for vocab tokens.
func SampleBlocks(vocab int) int {
	return (vocab + SampleTile - 1) / SampleTile
}

// CompileSampler compiles [SamplerKernelSource] for compute capability
// major.minor.
func CompileSampler(major, minor int) (*nvrtc.CompiledModule, error) {
	mod, err := nvrtc.Compile(SamplerKernelSource,
		nvrtc.WithName("cudasample_sampler.cu"),
		nvrtc.WithPhysicalArch(major, minor),
	)
	if err != nil {
		return nil, fmt.Errorf("cudasample: compile sampler: %w", err)
	}
	return mod, nil
}
