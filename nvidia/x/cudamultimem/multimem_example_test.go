package cudamultimem_test

import (
	"errors"
	"fmt"
	"log"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudamultimem"
)

func ExampleNewPlan() {
	plan, err := cudamultimem.NewPlan(cudamultimem.PlanConfig{
		WorldSize:  4,
		Rank:       0,
		Bytes:      4096,
		Op:         cudamultimem.OpAdd,
		Prec:       cudamultimem.PrecFP32,
		Topology:   cudamultimem.TopoNVSwitchMulticast,
		TargetArch: "sm_100a",
	})
	if err != nil {
		log.Fatalf("NewPlan: %v", err)
	}

	out, err := plan.SimulateAllReduce([][]float32{
		{1, 2, 3, 4},
		{10, 20, 30, 40},
		{100, 200, 300, 400},
		{1000, 2000, 3000, 4000},
	})
	if err != nil {
		log.Fatalf("SimulateAllReduce: %v", err)
	}

	fmt.Printf("hw_multimem=%t inst=%s state=%s pending=%t sum0=%.0f\n",
		plan.UsesHardwareMultimem(),
		plan.LDReduceInstruction(),
		plan.ThroughputState(),
		errors.Is(plan.VerifyHardwareClique(), cudaerrors.ErrHardwarePending),
		out[0],
	)

	// Output:
	// hw_multimem=true inst=multimem.ld_reduce.relaxed.sys.global.add.v4.f32 state=unmeasured pending=true sum0=1111
}
