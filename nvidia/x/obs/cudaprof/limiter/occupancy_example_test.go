package limiter_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func ExampleAnalyzeOccupancy() {
	rep, err := limiter.AnalyzeOccupancy(limiter.OccupancyInput{
		Kernel: "bf16_flash_attn_fwd",
		Launch: limiter.Launch{
			Grid:               [3]int{192, 1, 1},
			Block:              [3]int{256, 1, 1},
			RegistersPerThread: 96,
			SharedBytes:        32768,
			SMs:                48,
		},
		ResidentBlocksPerSM: 2,
		MaxWarpsPerSM:       48,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("waves=%.1f tail_eff=%.2f theo_occ=%.1f%% spills=%v pass=%v\n",
		rep.Waves, rep.TailEfficiency, rep.TheoreticalOccupancyPct, rep.HasSpills, rep.Pass())
	// Output:
	// waves=2.0 tail_eff=1.00 theo_occ=33.3% spills=false pass=true
}
