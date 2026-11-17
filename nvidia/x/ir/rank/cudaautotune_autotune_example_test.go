package rank_test

import (
	"errors"
	"fmt"
	nvrtc "github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudaautotune "github.com/tmc/lib/nvidia/x/ir/rank"
	"log"
)

func ExampleNewCampaign() {
	basePTX := (`.version 8.5
.target sm_90a
.address_size 64

.visible .func gpu_doom_worker_always(.param .u32 tid) {
	.reg .b32 %r<2>;
	ld.param.u32 %r1, [tid];
	ret;
}

` + nvrtc.PTXEntryDirective + ` open_flapping_megakernel(.param .u64 p_state)
.maxntid 256, 1, 1
{
	.reg .b32 %r<4>;
	ret;
}`)

	camp, err := cudaautotune.NewCampaign(cudaautotune.CampaignConfig{
		EntryName:      "open_flapping_megakernel",
		BasePTX:        basePTX,
		TargetArch:     "sm_121a",
		ThreadsPerCTA:  256,
		MaxRegsPerSM:   32768,
		MaxSharedPerSM: 101376,
		MaxWarpsPerSM:  48,
		ColdCallees:    []string{"gpu_doom_worker_always"},
		Candidates: []cudaautotune.AutotuneCandidate{
			{
				Name:           "reg64_stages3_unroll4",
				MaxNReg:        64,
				UnrollFactor:   4,
				PipelineStages: 3,
				SharedBytes:    12288,
			},
			{
				Name:           "reg128_stages4_unroll8",
				MaxNReg:        128,
				UnrollFactor:   8,
				PipelineStages: 4,
				SharedBytes:    16384,
			},
		},
	})
	if err != nil {
		log.Fatalf("new campaign: %v", err)
	}

	best, err := camp.BestHeuristic()
	if err != nil {
		log.Fatalf("best heuristic: %v", err)
	}

	_, measErr := camp.BestMeasured()

	fmt.Printf("best=%s state=%s regs=%d ctas=%d warps=%d pending=%t\n",
		best.Candidate.Name,
		best.State,
		best.RegistersPerThread,
		best.ActiveCTAsPerSM,
		best.ActiveWarpsPerSM,
		errors.Is(measErr, cuda.ErrHardwarePending),
	)

	// Output:
	// best=reg64_stages3_unroll4 state=pending regs=64 ctas=2 warps=16 pending=true
}
