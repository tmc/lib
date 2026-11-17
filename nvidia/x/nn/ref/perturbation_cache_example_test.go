package ref_test

import (
	"context"
	"fmt"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/nn/ref"
	"os"
)

func ExampleWithArtifactCache() {
	dir, err := os.MkdirTemp("", "trace-cache-")
	if err != nil {
		panic(err)
	}
	defer os.RemoveAll(dir)
	cache, err := nvrtc.New(nvrtc.Config{RootDir: dir})
	if err != nil {
		panic(err)
	}
	g := graph.NewGraph()
	x := g.AddInput("X", []int{1}, graph.Float32)
	y := g.AddUnary("neg", x)
	y.Name = "Y"
	if err := g.SetOutputs(y); err != nil {
		panic(err)
	}
	// Configuration example only: no device or compiler is loaded here.
	result, err := ref.Compare(context.Background(), g, ref.WithInputs(map[string][]float32{"X": {1}}), ref.WithArtifactCache(nvrtc.NewNVRTCAdapter(cache), "compute_80"))
	fmt.Println(result.Status == ref.StatusUnmeasured, err)
	// Output: true <nil>
}
