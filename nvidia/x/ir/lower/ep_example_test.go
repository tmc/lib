package lower_test

import (
	"fmt"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	expertparallel "github.com/tmc/lib/nvidia/x/ir/lower"
	"log"
)

func ExampleNewEPPlan() {
	cfg := expertparallel.EPConfig{
		Ranks: 4, Tokens: 64, Hidden: 256, Inter: 128,
		Experts: 32, TopK: 8, SharedInter: 128,
		Route: cudalower.RowTopK{Normalize: true},
	}
	p, err := expertparallel.NewEPPlan(cfg, "moe")
	if err != nil {
		log.Fatal(err)
	}
	for _, s := range p.Stages() {
		fmt.Println(s.Name, s.Side, s.Collective, s.Kernels)
	}
	// Output:
	// route false false 1
	// layout false false 1
	// shared true false 2
	// dispatch false true 1
	// expert false false 4
	// combine false true 1
}
