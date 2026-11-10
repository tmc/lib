package faultbench_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/faultbench"
)

func Example() {
	cmap := faultbench.DefaultCauseMap()
	k, err := faultbench.Plant(1_234_567_890_123, faultbench.DefaultSpec(), cmap)
	if err != nil {
		panic(err)
	}
	// A tool that blames host sync on every run.
	var attrs []faultbench.Attribution
	for _, r := range k.Blinded {
		attrs = append(attrs, faultbench.Attribution{Tool: faultbench.ToolAdvise, Run: r.ID, Causes: []string{"iteration-host-sync"}})
	}
	sc, err := faultbench.Score(k, cmap, attrs, nil, nil)
	if err != nil {
		panic(err)
	}
	t := sc.Tools[0]
	fmt.Printf("%d blinded runs, %d held out\n", len(k.Blinded), len(k.HeldOut))
	fmt.Printf("instances named %d of %d; no-fault runs given a cause %d of %d\n",
		t.InstancesCorrect, t.FaultInstances, t.NoFaultCaused, t.NoFaultScored)
	// Output:
	// 24 blinded runs, 40 held out
	// instances named 2 of 10; no-fault runs given a cause 4 of 4
}

func ExampleFromITL() {
	a, err := faultbench.FromITL("b001", []byte(`{"tail_above_p95":{"primary_share_pct":{"H2_single_prompt_mixed_cost":31.9,"H5_gpu_clock_power_dip":63.1}}}`))
	if err != nil {
		panic(err)
	}
	fmt.Println(a.Causes, a.P99Change == nil)
	// Output:
	// [H5_gpu_clock_power_dip H2_single_prompt_mixed_cost] true
}
