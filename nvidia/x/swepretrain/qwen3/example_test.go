package qwen3_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/swepretrain/qwen3"
)

func ExampleDefaultConfig() {
	cfg := qwen3.DefaultConfig()
	nonEmbed, total := cfg.ParamCounts()
	fmt.Printf("layers=%d hidden=%d non_embed=%d total=%d\n", cfg.Layers, cfg.Hidden, nonEmbed, total)
	// Output:
	// layers=6 hidden=512 non_embed=22820096 total=154154240
}

func ExampleDocBoundaries() {
	ids := []int32{10, qwen3.EOSID, 20, 30, 40, 50}
	cu, maxLen := qwen3.DocBoundaries(ids, 1, 6, false)
	fmt.Printf("cu_seqlens=%v max_seqlen=%d\n", cu, maxLen)
	// Output:
	// cu_seqlens=[0 2 6] max_seqlen=4
}

func ExampleLRFactor() {
	fmt.Printf("step0=%.2f step60=%.2f step100=%.2f\n",
		qwen3.LRFactor(0, 100, 0.8),
		qwen3.LRFactor(60, 100, 0.8),
		qwen3.LRFactor(100, 100, 0.8))
	// Output:
	// step0=1.00 step60=0.50 step100=0.00
}
