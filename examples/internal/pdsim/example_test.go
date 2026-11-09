package pdsim_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/pdsim"
)

func Example() {
	model := pdsim.DefaultL4Llama1BCostModel()
	cfg := pdsim.DefaultSimConfig(model, pdsim.LevelGPU, 1)
	reqs := pdsim.VarWorkloadPointSet(1, 1)

	mixed := pdsim.RunClosedLoop(cfg, pdsim.NewStaticMixedPolicy(), reqs, 16)
	oracle := pdsim.RunClosedLoop(cfg, pdsim.NewPredictivePolicy(pdsim.NewOraclePredictor()), reqs, 16)

	fmt.Printf("mixed:  tok/s=%.0f ttft_p50=%.0fms itl_p99=%.0fms good=%.0f%%\n",
		mixed.ThroughputTokPerSec, mixed.TTFTP50MS, mixed.ITLP99MS, mixed.GoodFrac*100)
	fmt.Printf("oracle: tok/s=%.0f ttft_p50=%.0fms itl_p99=%.0fms good=%.0f%%\n",
		oracle.ThroughputTokPerSec, oracle.TTFTP50MS, oracle.ITLP99MS, oracle.GoodFrac*100)
	// Output:
	// mixed:  tok/s=1163 ttft_p50=32ms itl_p99=25ms good=100%
	// oracle: tok/s=1210 ttft_p50=32ms itl_p99=14ms good=100%
}
