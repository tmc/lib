package weightdist_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/fabric/weightdist"
)

func ExampleComputeSourceID() {
	id := weightdist.SourceIdentity{
		MXVersion:            "0.8.0",
		SourceType:           weightdist.SourceWeights,
		ModelName:            "deepseek-ai/DeepSeek-V3",
		BackendFramework:     weightdist.FrameworkVLLM,
		TensorParallelSize:   8,
		PipelineParallelSize: 1,
		DType:                "bfloat16",
	}
	sourceID, err := weightdist.ComputeSourceID(id)
	if err != nil {
		panic(err)
	}
	fmt.Println(sourceID)
	// Output:
	// e0d1bc7459cb4cde
}

func ExampleAcceleratorCompatible() {
	unquantized := weightdist.CompatPolicy{
		SourceType: weightdist.SourceWeights,
		DType:      "bfloat16",
	}
	quantized := weightdist.CompatPolicy{
		SourceType:   weightdist.SourceWeights,
		Quantization: "fp8",
		DType:        "bfloat16",
	}
	fmt.Println(weightdist.AcceleratorCompatible("cuda", "xpu", unquantized))
	fmt.Println(weightdist.AcceleratorCompatible("cuda", "xpu", quantized))
	// Output:
	// true
	// false
}

func ExampleNewTopologyAwareSelector() {
	levels := weightdist.ResolveLevels("")
	local := map[string]string{"block": "b1", "rack": "r2"}
	sel := weightdist.NewTopologyAwareSelector(levels, local, 0)

	candidates := []weightdist.SourceInstanceRef{
		{SourceID: "s1", WorkerID: "remote", Topology: map[string]string{"block": "b2", "rack": "r2"}},
		{SourceID: "s1", WorkerID: "same-rack", Topology: map[string]string{"block": "b1", "rack": "r2"}},
		{SourceID: "s1", WorkerID: "same-block", Topology: map[string]string{"block": "b1", "rack": "r9"}},
	}
	ordered := sel.Order(candidates, weightdist.TargetContext{ModelName: "m", WorkerID: "t0"})
	for _, c := range ordered {
		fmt.Println(c.WorkerID)
	}
	// Output:
	// same-rack
	// same-block
	// remote
}
