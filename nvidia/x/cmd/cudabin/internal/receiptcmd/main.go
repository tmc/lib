package receiptcmd

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

// Run executes "cudabin receipt". When kernelcheck started this process as
// a child, Run serves that request and exits instead.
func Run(args []string) int {
	kernelcheck.RunChild()
	return run(args, os.Stdout, os.Stderr)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("receipt", flag.ContinueOnError)
	fs.SetOutput(stderr)

	base := fs.String("base", "", "baseline `cubin` (.cubin or .cubin.hex)")
	cand := fs.String("cand", "", "candidate `cubin` (.cubin or .cubin.hex)")
	baseSASS := fs.String("base-sass", "", "optional nvdisasm -hex .sass listing for baseline")
	candSASS := fs.String("cand-sass", "", "optional nvdisasm -hex .sass listing for candidate")
	baseLaunchFile := fs.String("base-launch", "", "optional .launch file for baseline")
	candLaunchFile := fs.String("cand-launch", "", "optional .launch file for candidate")

	baseElems := fs.Int("base-elems", 512, "baseline elements per program")
	baseThreads := fs.Int("base-threads", 128, "baseline threads per block")
	baseOffset := fs.Int("base-offset", 0, "baseline param 0 byte offset")
	candElems := fs.Int("cand-elems", 512, "candidate elements per program")
	candThreads := fs.Int("cand-threads", 128, "candidate threads per block")
	candOffset := fs.Int("cand-offset", 0, "candidate param 0 byte offset")

	kernel := fs.String("kernel", "add_kernel", "kernel symbol name")
	n := fs.Int64("n", 1<<26, "elements per launch")
	assumeMultiple := fs.Int64("assume-n-multiple", 0, "record that both kernels assume n is a multiple of `k` (for example 16 for Triton divisibility hints)")
	l2 := fs.String("l2", receipt.L2Warm, "paired timing L2 `mode`: warm (back to back, L2-resident) or flushed (L2 scrubbed before every timed launch)")
	rounds := fs.Int("rounds", 200, "paired timing rounds (>= 10)")
	warmup := fs.Int("warmup", 20, "untimed warmup launches per kernel")
	minSpeedup := fs.Float64("min-speedup", 1.02, "required lower bound of 95% speedup interval")
	seed := fs.Uint64("seed", 1, "seed for inputs, and root of each run's trial-order and bootstrap seed")
	runs := fs.Int("runs", receipt.MinTimingRuns, "independent paired timing runs, each in its own process (>= 3)")
	outPath := fs.String("out", "", "write receipt JSON to `file` (default: stdout)")
	toolOutputBytes := fs.Int64("tool-output-bytes", 0, "most `bytes` nvdisasm may write in one static check (0: 256 MiB)")
	toolTimeout := fs.Duration("tool-timeout", 0, "longest one nvdisasm run may take (0: 1m)")

	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: cudabin receipt -base base.cubin.hex -cand cand.cubin.hex [flags]")
		fs.PrintDefaults()
	}

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	if *base == "" || *cand == "" {
		fmt.Fprintln(stderr, "cudabin receipt: -base and -cand are required")
		return 2
	}
	if *toolOutputBytes < 0 || *toolTimeout < 0 {
		fmt.Fprintln(stderr, "cudabin receipt: -tool-output-bytes and -tool-timeout must not be negative")
		return 2
	}

	visited := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) {
		visited[f.Name] = true
	})

	baseLP := kernelcheck.DefaultLaunchParams()
	if *baseLaunchFile != "" {
		var err error
		baseLP, err = kernelcheck.ReadLaunchFile(*baseLaunchFile)
		if err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
	}
	if visited["base-elems"] {
		baseLP.ElemsPerProgram = *baseElems
	}
	if visited["base-threads"] {
		baseLP.Threads = *baseThreads
	}
	if visited["base-offset"] {
		baseLP.Offset = *baseOffset
	}

	candLP := kernelcheck.DefaultLaunchParams()
	if *candLaunchFile != "" {
		var err error
		candLP, err = kernelcheck.ReadLaunchFile(*candLaunchFile)
		if err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
	}
	if visited["cand-elems"] {
		candLP.ElemsPerProgram = *candElems
	}
	if visited["cand-threads"] {
		candLP.Threads = *candThreads
	}
	if visited["cand-offset"] {
		candLP.Offset = *candOffset
	}

	if baseLP.ElemsPerProgram <= 0 || baseLP.Threads <= 0 || baseLP.Offset < 0 ||
		candLP.ElemsPerProgram <= 0 || candLP.Threads <= 0 || candLP.Offset < 0 {
		fmt.Fprintln(stderr, "cudabin receipt: launch shapes must be positive and offsets non-negative")
		return 2
	}
	if *n <= 0 || *rounds < 10 || *warmup < 0 || *minSpeedup <= 0 {
		fmt.Fprintln(stderr, "cudabin receipt: require -n > 0, -rounds >= 10, -warmup >= 0, and -min-speedup > 0")
		return 2
	}
	if *runs < receipt.MinTimingRuns {
		fmt.Fprintf(stderr, "cudabin receipt: -runs %d, want >= %d\n", *runs, receipt.MinTimingRuns)
		return 2
	}
	if *l2 != receipt.L2Warm && *l2 != receipt.L2Flushed {
		fmt.Fprintf(stderr, "cudabin receipt: -l2 %q, want %s or %s\n", *l2, receipt.L2Warm, receipt.L2Flushed)
		return 2
	}
	if *assumeMultiple < 0 || (*assumeMultiple > 0 && *n%*assumeMultiple != 0) {
		fmt.Fprintf(stderr, "cudabin receipt: -n %d does not satisfy -assume-n-multiple %d\n", *n, *assumeMultiple)
		return 2
	}

	var assumes []receipt.ShapeAssumption
	if *assumeMultiple > 0 {
		assumes = []receipt.ShapeAssumption{{Param: "n", MultipleOf: *assumeMultiple}}
	}
	r, err := kernelcheck.BuildReceipt(context.Background(), kernelcheck.ReceiptConfig{
		BasePath:   *base,
		CandPath:   *cand,
		BaseSASS:   *baseSASS,
		CandSASS:   *candSASS,
		BaseLaunch: baseLP,
		CandLaunch: candLP,
		Kernel:     *kernel,
		N:          *n,
		Warmup:     *warmup,
		Rounds:     *rounds,
		MinSpeedup: *minSpeedup,
		Seed:       *seed,
		ToolName:   "cudabin",
		Static: kernelcheck.Checker{Disassembler: sass.Disassembler{
			MaxOutputBytes: *toolOutputBytes,
			Timeout:        *toolTimeout,
		}},
		L2:      *l2,
		Runs:    *runs,
		Assumes: assumes,
	})
	if err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}
	data, err := r.MarshalIndent()
	if err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}

	if *outPath != "" {
		if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
		if err := os.WriteFile(*outPath, data, 0o644); err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
		fmt.Fprintf(stdout, "%s: %s (%s)\n", filepath.Base(*outPath), r.Verdict, r.StatusNote())
	} else {
		if _, err := stdout.Write(data); err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
	}

	if r.Verdict != receipt.Pass {
		return 1
	}
	return 0
}
