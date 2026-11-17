package batch_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/plan"
	"github.com/tmc/lib/nvidia/x/nn/batch"
)

func ExampleContinuousBatchScheduler() {
	ctx := context.Background()
	tree, err := batch.NewRadixKVTree(32, 4)
	if err != nil {
		fmt.Println(err)
		return
	}
	table, err := plan.NewMultiBucketMegakernelTable(plan.MultiBucketTableConfig{
		Arch: "sm_121a",
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	sched, err := batch.NewContinuousBatchScheduler(tree, table, 8)
	if err != nil {
		fmt.Println(err)
		return
	}

	if err := sched.Admit(&batch.InFlightSequence{
		ID:           "req_decode",
		Phase:        batch.PhaseDecode,
		PromptTokens: []int{10, 11, 12, 13},
		DecodeToken:  101,
	}); err != nil {
		fmt.Println(err)
		return
	}
	if err := sched.Admit(&batch.InFlightSequence{
		ID:           "req_prefill",
		Phase:        batch.PhaseChunkedPrefill,
		PromptTokens: []int{10, 11, 12, 13, 20, 21},
		ChunkBudget:  2,
		DecodeToken:  202,
	}); err != nil {
		fmt.Println(err)
		return
	}

	step, err := sched.ScheduleStep(ctx)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("active=%d bucket=%d padded=%d mask=%04b prefix_hits=%d row3_write_kv=%v\n",
		step.ActiveTokens,
		step.BucketM,
		step.PaddedRows,
		step.ActiveRowMask,
		step.PrefixCacheHits,
		step.Rows[3].WriteKV)
	// Output: active=3 bucket=4 padded=1 mask=0111 prefix_hits=1 row3_write_kv=false
}
