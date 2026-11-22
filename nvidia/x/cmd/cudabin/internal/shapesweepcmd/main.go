package shapesweepcmd

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/tmc/lib/nvidia/internal/cudatool"
	"github.com/tmc/lib/nvidia/x/ir/rank"
)

const usageLine = "usage: cudabin shapesweep [flags] spec.json\n"

// openEval opens the evaluator a sweep of s runs on and returns it with
// the arch it compiles for. Tests replace it.
var openEval = func(s *spec, device int, nvcc string, minOf int) (eval rank.LoopEvaluator, arch string, close func() error, err error) {
	nvcc, err = cudatool.LookTool("nvcc", nvcc)
	if err != nil {
		return nil, "", nil, fmt.Errorf("shapesweep: %w", err)
	}
	e, err := newCUDAEval(s, device, nvcc, minOf)
	if err != nil {
		return nil, "", nil, err
	}
	return e, e.arch, e.Close, nil
}

// Run runs the shapesweep command and returns its exit status.
func Run(args []string) int {
	return run(args, os.Stdout, os.Stderr)
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("shapesweep", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var opt options
	device := fs.Int("device", 0, "CUDA device `ordinal`")
	nvcc := fs.String("nvcc", os.Getenv("NVCC"), "nvcc to use; empty means a toolkit install or PATH")
	fs.IntVar(&opt.Pairs, "pairs", 16, "A/B confirmation blocks per shape")
	fs.IntVar(&opt.AA, "aa", 0, "A/A blocks; 0 means -pairs")
	fs.Float64Var(&opt.Alpha, "alpha", 0.05, "sign-test level")
	fs.IntVar(&opt.MinOf, "min-of", 5, "launches per timed sample; the sample is their minimum")
	fs.IntVar(&opt.MaxConfirm, "max-confirm", 0, "shapes to confirm, best screen first; 0 means all")
	fs.IntVar(&opt.Limit, "limit", 256, "refuse a space with more configurations")
	asJSON := fs.Bool("json", false, "print the report as JSON")
	check := fs.Bool("check", false, "read and verify the spec and its files, then exit; touches no GPU")
	fs.Usage = func() {
		fmt.Fprint(fs.Output(), usageLine)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return 2
	}
	if opt.Pairs <= 0 || opt.AA < 0 || opt.MinOf <= 0 || opt.MaxConfirm < 0 || opt.Limit <= 0 || !(opt.Alpha > 0 && opt.Alpha < 1) {
		fmt.Fprintln(stderr, "shapesweep: -pairs, -min-of and -limit must be positive, -aa and -max-confirm non-negative, and -alpha in (0, 1)")
		return 2
	}
	s, err := readSpec(fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "shapesweep: %v\n", err)
		return 2
	}
	if *check {
		space, _, def, err := s.space()
		if err != nil {
			fmt.Fprintf(stderr, "shapesweep: %v\n", err)
			return 2
		}
		configs, err := space.Configs(opt.Limit)
		if err != nil {
			fmt.Fprintf(stderr, "shapesweep: %v\n", err)
			return 2
		}
		fmt.Fprintf(stdout, "spec ok: kernel %s, %d shapes, default %s\n", s.Entry, len(configs), def.Key())
		return 0
	}

	eval, arch, closeEval, err := openEval(s, *device, *nvcc, opt.MinOf)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if s.Arch == "" {
		s.Arch = arch
	}
	rep, err := sweep(context.Background(), s, eval, opt)
	if err := errors.Join(err, closeEval()); err != nil {
		fmt.Fprintln(stderr, err)
		return 2
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		err = enc.Encode(rep)
	} else {
		err = rep.writeText(stdout)
	}
	if err != nil {
		fmt.Fprintf(stderr, "shapesweep: %v\n", err)
		return 2
	}
	if rep.Winner == "" {
		return 1
	}
	return 0
}
