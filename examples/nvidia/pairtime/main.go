// Pairtime times a candidate Triton vector-add cubin against a baseline on
// the same device, interleaved, and reports whether the candidate is faster.
//
// Usage:
//
//	gpu-lock pairtime -base base.cubin.hex -cand cand.cubin.hex [flags]
//
// Both cubins must implement the Triton vector-add ABI
// (x, y, out *float32, n int32, plus Triton's two scratch pointers).
// Each side has its own launch shape: -base-elems and -base-threads,
// -cand-elems and -cand-threads.
//
// Pairtime first checks that both kernels produce bit-identical sums over
// n elements. It then runs warm-up launches and -rounds rounds; each round
// times one launch of each kernel with CUDA events, in a random order, so
// drift affects both alike. The per-round speedup is base time divided by
// candidate time. Pairtime reports the median speedup and a 95% bootstrap
// interval for it.
//
// The candidate passes when the interval's lower bound is at least
// -min-speedup. Pairtime exits 0 on pass, 1 when the candidate is wrong or
// not faster by that margin, and 2 on any setup or measurement error.
// Timings come from CUDA events, so time spent waiting for gpu-lock is not
// counted.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// A Report is the JSON output of pairtime.
type Report struct {
	Device        string     `json:"device"`
	N             int        `json:"n"`
	Rounds        int        `json:"rounds"`
	Base          Side       `json:"base"`
	Cand          Side       `json:"cand"`
	MedianSpeedup float64    `json:"median_speedup"`
	CI95          [2]float64 `json:"ci95"`
	MinSpeedup    float64    `json:"min_speedup"`
	Pass          bool       `json:"pass"`
	Reason        string     `json:"reason,omitempty"`
}

// A Side is one kernel's launch shape and timings.
type Side struct {
	File            string  `json:"file"`
	ElemsPerProgram int     `json:"elems_per_program"`
	Threads         int     `json:"threads"`
	MedianUs        float64 `json:"median_us"`
	GBps            float64 `json:"gbps"` // effective, 12 bytes moved per element
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("pairtime", flag.ContinueOnError)
	fs.SetOutput(stderr)
	base := fs.String("base", "", "baseline `cubin` (.cubin or .cubin.hex)")
	cand := fs.String("cand", "", "candidate `cubin` (.cubin or .cubin.hex)")
	kernel := fs.String("kernel", "add_kernel", "kernel name in both cubins")
	baseElems := fs.Int("base-elems", 512, "baseline elements per program")
	baseThreads := fs.Int("base-threads", 128, "baseline threads per block")
	candElems := fs.Int("cand-elems", 512, "candidate elements per program")
	candThreads := fs.Int("cand-threads", 128, "candidate threads per block")
	n := fs.Int("n", 1<<26, "elements per launch")
	rounds := fs.Int("rounds", 200, "timed rounds")
	warmup := fs.Int("warmup", 20, "untimed launches of each kernel first")
	minSpeedup := fs.Float64("min-speedup", 1.02, "required lower bound of the 95% interval")
	seed := fs.Uint64("seed", 1, "seed for round order and bootstrap")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *base == "" || *cand == "" || *n <= 0 || *rounds < 10 || *baseElems <= 0 || *baseThreads <= 0 || *candElems <= 0 || *candThreads <= 0 {
		fmt.Fprintln(stderr, "pairtime: need -base, -cand, positive shapes and n, and -rounds >= 10")
		return 2
	}

	baseCubin, err := kernelcheck.ReadCubin(*base)
	if err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}
	candCubin, err := kernelcheck.ReadCubin(*cand)
	if err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}

	pt, err := kernelcheck.MeasurePaired(context.Background(), baseCubin, candCubin, kernelcheck.PairedTimingConfig{
		Kernel:     *kernel,
		N:          int64(*n),
		Warmup:     *warmup,
		Rounds:     *rounds,
		Seed:       *seed,
		MinSpeedup: *minSpeedup,
		BaseLaunch: (kernelcheck.LaunchParams{ElemsPerProgram: *baseElems, Threads: *baseThreads}).LaunchContract(),
		CandLaunch: (kernelcheck.LaunchParams{ElemsPerProgram: *candElems, Threads: *candThreads}).LaunchContract(),
	})
	if err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}

	r := &Report{
		Device:        pt.Device.Name,
		N:             *n,
		Rounds:        *rounds,
		MinSpeedup:    *minSpeedup,
		MedianSpeedup: pt.Timing.MedianSpeedup,
		CI95:          pt.Timing.CI95,
		Pass:          pt.Correctness.Verdict == receipt.Pass && pt.Timing.Verdict == receipt.Pass,
		Reason:        pt.Reason,
		Base: Side{
			File:            *base,
			ElemsPerProgram: *baseElems,
			Threads:         *baseThreads,
			MedianUs:        pt.Timing.BaselineMedianUs,
			GBps:            pt.BaseGBps,
		},
		Cand: Side{
			File:            *cand,
			ElemsPerProgram: *candElems,
			Threads:         *candThreads,
			MedianUs:        pt.Timing.CandidateMedianUs,
			GBps:            pt.CandGBps,
		},
	}

	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(r); err != nil {
		fmt.Fprintf(stderr, "pairtime: %v\n", err)
		return 2
	}
	if !r.Pass {
		return 1
	}
	return 0
}
