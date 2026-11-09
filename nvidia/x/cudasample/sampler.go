package cudasample

import (
	_ "embed"
	"fmt"

	"github.com/tmc/lib/nvidia/x/nvrtcx"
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
)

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
func CompileSampler(major, minor int) (*nvrtcx.CompiledModule, error) {
	mod, err := nvrtcx.Compile(SamplerKernelSource,
		nvrtcx.WithName("cudasample_sampler.cu"),
		nvrtcx.WithPhysicalArch(major, minor),
	)
	if err != nil {
		return nil, fmt.Errorf("cudasample: compile sampler: %w", err)
	}
	return mod, nil
}
