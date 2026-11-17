package plan_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cuda"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudaplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

func ExampleExecutablePlan_ExecutePipeline() {
	// Two streaming adds over a large tensor, which move bytes, then two
	// steps whose kernels, registered by node name on a device, would be
	// compute loops.
	g := cudair.NewGraph()
	x := g.AddInput("x", []int{1 << 22}, cudair.Float32)
	bias := g.AddInput("bias", []int{1 << 22}, cudair.Float32)
	n := g.AddBinary("add", g.AddBinary("add", x, bias), bias)
	n = g.AddUnary("exp", g.AddUnary("exp", n))
	if err := g.SetOutputs(n); err != nil {
		log.Fatal(err)
	}
	snap, err := g.Snapshot()
	if err != nil {
		log.Fatal(err)
	}
	plan, err := cudaplan.Compile(snap)
	if err != nil {
		log.Fatal(err)
	}
	defer plan.Close()

	// A memory-bound stage beside a compute-bound one, two steps each.
	// On a device, each stage's stream is that of a green context owning
	// the stage's SMs, for example
	// dev.NewGreenStream(parts.GreenCtx(s)) with parts from
	// cudagreen.OpenGroups, and each microbatch has its own bindings.
	var pools [2]*cuda.Stream
	stages := []cudaplan.Stage{{Steps: 2, Stream: pools[0]}, {Steps: 2, Stream: pools[1]}}
	first := 0
	for s, stage := range stages {
		for _, step := range plan.Steps()[first : first+stage.Steps] {
			fmt.Printf("stage %d: %s\n", s, step.NodeName)
		}
		first += stage.Steps
	}
	microbatches := []*cudaplan.Bindings{cudaplan.NewBindings(), cudaplan.NewBindings()}
	_, err = plan.ExecutePipeline(stages, microbatches)
	fmt.Println(errors.Is(err, cudaplan.ErrExecutionUnavailable))
	// Output:
	// stage 0: add_2
	// stage 0: add_3
	// stage 1: exp_4
	// stage 1: exp_5
	// true
}
