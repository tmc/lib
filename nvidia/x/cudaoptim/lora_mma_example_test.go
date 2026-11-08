package cudaoptim_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaoptim"
)

func ExampleNewLoRATask() {
	task, err := cudaoptim.NewLoRATask(cudaoptim.LoRAConfig{
		InDim:                128,
		OutDim:               96,
		Rank:                 16,
		Alpha:                32.0,
		LearningRate:         0.01,
		WeightDecay:          0.01,
		UseTensorCoreMMA:     true,
		DoubleBufferedShadow: true,
	})
	if err != nil {
		panic(err)
	}
	src, err := task.EmitCUDA("ofa_lora_mma_step")
	if err != nil {
		panic(err)
	}
	fmt.Printf("scale=%.1f adapter_bytes=%d has_mma=%t has_shadow=%t\n",
		task.Config().Scale(),
		task.AdapterBytes(),
		strings.Contains(src, "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
		strings.Contains(src, "A_serve[2]"))
	// Output:
	// scale=2.0 adapter_bytes=28672 has_mma=true has_shadow=true
}
