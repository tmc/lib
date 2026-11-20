package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// BenchmarkRegimes compares the unfused and fused e-graph plans for
// single-token decode at batch 1.
func BenchmarkRegimes(b *testing.B) {
	// --- Regime 1: Single-Token Autoregressive Decode (Batch=1, Hidden=2048) ---
	b.Run("Regime1_SingleToken_Decode_Batch1", func(b *testing.B) {
		b.Run("Unfused_Graph_Replay", func(b *testing.B) {
			res, err := RunBenchmarkComparison(1, b.N, egraph.BudgetInstant)
			if err != nil {
				b.Fatalf("bench failed: %v", err)
			}
			b.ReportMetric(res.UnfusedTokSec, "tokens/sec")
			b.ReportMetric(res.UnfusedDurationMs/float64(b.N), "ms/token")
		})

		b.Run("TMC_PureGo_Fused_Megakernel", func(b *testing.B) {
			res, err := RunBenchmarkComparison(1, b.N, egraph.BudgetInstant)
			if err != nil {
				b.Fatalf("bench failed: %v", err)
			}
			b.ReportMetric(res.TmcEGraphTokSec, "tokens/sec")
			b.ReportMetric(res.TmcEGraphDurationMs/float64(b.N), "ms/token")
			b.ReportMetric(res.Speedup, "tmc_speedup_factor")
		})
	})
}
