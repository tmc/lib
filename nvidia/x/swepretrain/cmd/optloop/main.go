package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"
)

func main() {
	var cfg Config
	var timeout time.Duration

	flag.StringVar(&cfg.OutDir, "out", "", "output directory for candidates.jsonl, pareto.txt, and summary.json")
	flag.StringVar(&cfg.Arch, "arch", "sm_121a", "target SM architecture for ptxas and sasslint")
	flag.IntVar(&cfg.SMLimit, "sm-limit", 8, "green-context SM limit (0 uses all device SMs)")
	flag.IntVar(&cfg.Elements, "elements", 4*1024*1024, "number of float32 elements in swiglu_f32 benchmark")
	flag.IntVar(&cfg.BlockThreads, "block", 256, "threads per CTA block")
	flag.IntVar(&cfg.GridBlocks, "grid", 1024, "grid blocks for grid-stride swiglu_f32")
	flag.IntVar(&cfg.WarmupIters, "warmup", 5, "untimed warmup launches per candidate")
	flag.IntVar(&cfg.MeasureIters, "iters", 30, "CUDA-event timed launches per candidate (median reported)")
	flag.Float64Var(&cfg.ParityTol, "tol", 5e-4, "maximum allowed abs diff against float64 reference")
	flag.Float64Var(&cfg.RefClockMHz, "ref-clock-mhz", DefaultRefClockMHz, "reference SM clock MHz for normalization")
	flag.IntVar(&cfg.MaxCandidates, "max-candidates", 0, "cap number of candidates evaluated (0 = all)")
	flag.StringVar(&cfg.PTXAS, "ptxas", "", "path to ptxas binary (default: auto-detect)")
	flag.StringVar(&cfg.NVDisasm, "nvdisasm", "", "path to nvdisasm binary (default: auto-detect)")
	flag.DurationVar(&timeout, "timeout", 5*time.Minute, "overall run timeout")
	flag.Parse()

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	summary, err := runLive(ctx, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "optloop: %v\n", err)
		os.Exit(1)
	}

	fmt.Printf("optloop complete: device=%s (%s) sm_limit=%d total=%d accepted=%d tier0_rejected=%d rolled_back=%d\n",
		summary.Device, summary.ComputeCap, summary.SMLimit,
		summary.Total, summary.Accepted, summary.Tier0Rejected, summary.RolledBack)
	if summary.WinnerID != "" {
		fmt.Printf("winner: %s clock_norm_us=%.2f speedup=%.3fx pareto=%v\n\n",
			summary.WinnerID, summary.WinnerNormUS, summary.WinnerSpeedup, summary.ParetoIDs)
	}
	fmt.Print(FormatParetoTable(summary.Records))
}
