// Cuda-tensor-dsl builds a fluent tensor expression and emits its fused CUDA kernel.
package main

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	g := graph.NewGraph()
	a := graph.NewInput(g, "a", []int{1024}, graph.Float32)
	b := graph.NewInput(g, "b", []int{1024}, graph.Float32)
	scale := graph.NewInput(g, "scale", []int{1024}, graph.Float32)
	out := a.Add(b).Mul(scale).Relu().Exp()

	source, err := lower.FuseTensor(out, "fusedActivation")
	if err != nil {
		return err
	}
	if !strings.Contains(source, "fusedActivation") {
		return fmt.Errorf("generated source has no kernel name")
	}
	fmt.Printf("fused %d IR nodes into %d bytes of CUDA source\n", len(g.Nodes()), len(source))
	return nil
}
