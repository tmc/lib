package cudaptx_test

import (
	"fmt"
	"log"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaptx"
)

func ExampleNewAsyncPipelinePlan() {
	plan, err := cudaptx.NewAsyncPipelinePlan(cudaptx.AsyncPipelineConfig{
		TotalWarps:    8,
		ProducerWarps: 2,
		ConsumerWarps: 6,
		Stages:        3,
		TileBytes:     4096,
		TargetArch:    "sm_121a",
	})
	if err != nil {
		log.Fatalf("new async pipeline plan: %v", err)
	}

	rep, err := plan.EstimateOverlap(16, 120, 160)
	if err != nil {
		log.Fatalf("estimate overlap: %v", err)
	}

	cudaSrc, err := plan.EmitCUDA("ofa_async_pipeline")
	if err != nil {
		log.Fatalf("emit CUDA: %v", err)
	}

	fmt.Printf("smem=%d serial=%d pipelined=%d hidden=%.4f speedup=%.2fx has_cp_async=%t\n",
		plan.Config().SharedBufferBytes(),
		rep.SerialCycles,
		rep.PipelinedCycles,
		rep.HiddenLoadFraction,
		rep.Speedup,
		strings.Contains(cudaSrc, "cp.async.ca.shared.global [%0], [%1], 16;"),
	)

	// Output:
	// smem=12288 serial=4480 pipelined=2680 hidden=0.9375 speedup=1.67x has_cp_async=true
}
