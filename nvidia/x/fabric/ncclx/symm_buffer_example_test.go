//go:build !windows

package ncclx_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

func ExampleSymmBufferManager() {
	mgr := ncclx.NewSymmBufferManager()
	planned, err := mgr.PlanAllocations([]ncclx.SymmBufferKey{
		{GroupName: "ep_decode", MaxBytes: 16384, AlignBytes: 256},
		{GroupName: "ep_prefill", MaxBytes: 65536, AlignBytes: 256},
	})
	if err != nil {
		panic(err)
	}
	view, err := mgr.GetSymmView("ep_decode", []int{32, 128}, 2)
	if err != nil {
		panic(err)
	}
	comm, comp, err := ncclx.PartitionSMBudget(148, 24)
	if err != nil {
		panic(err)
	}
	fmt.Printf("largest=%s:%d viewOffset=%d sm=%d/%d\n",
		planned[0].GroupName, planned[0].MaxBytes, view.ByteOffset, comm, comp)
	// Output:
	// largest=ep_prefill:65536 viewOffset=0 sm=24/124
}

func ExampleLayout_PlanGINWindows() {
	l, err := ncclx.NewLayout(ncclx.Config{
		S:      64,
		H:      1024,
		K:      4,
		E:      32,
		R:      8,
		NumSMs: 32,
	}, 1<<21, 1<<21)
	if err != nil {
		panic(err)
	}
	plan, err := l.PlanGINWindows(4, true)
	if err != nil {
		panic(err)
	}
	fmt.Printf("windows=%v contexts=%d signals=%d\n",
		plan.WindowNames, plan.Requirements.GinContexts, plan.Requirements.GinSignals)
	// Output:
	// windows=[hidden_buf meta_buf] contexts=4 signals=4
}
