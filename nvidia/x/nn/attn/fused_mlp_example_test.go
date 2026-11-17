package attn_test

import (
	"fmt"

	irgraph "github.com/tmc/lib/nvidia/x/ir/graph"
	nnattn "github.com/tmc/lib/nvidia/x/nn/attn"
)

func ExampleNewFusedMLP() {
	// Construct a 3-layer width-64 MLP
	mlp, err := nnattn.NewFusedMLP(64, 64, 64, 3)
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	unit, err := irgraph.EmitTree(mlp, "fused_mlp_eval")
	if err != nil {
		fmt.Printf("err: %v\n", err)
		return
	}

	fmt.Printf("num symbols: %d\n", len(unit.Symbols))
	// Output:
	// num symbols: 4
}
