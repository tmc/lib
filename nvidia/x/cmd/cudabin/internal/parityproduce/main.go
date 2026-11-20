package parityproduce

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/tmc/lib/nvidia/x/cmd/cudabin/internal/parityrun"
)

// Run implements "cudabin receipt -parity SPEC". It returns the process
// exit code: 0 on success, 2 on any error.
func Run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("receipt -parity", flag.ContinueOnError)
	fs.SetOutput(stderr)
	specPath := fs.String("parity", "", "producer `spec` (JSON)")
	out := fs.String("out", "", "bundle `dir`ectory; evidence is cached there")
	phase := fs.String("phase", "all", "runs to do: gpu, cpu or all")
	cases := fs.String("cases", "", "comma-separated case id `patterns` to run (default all)")
	only := fs.String("only", "", "comma-separated subject and oracle `ids` to run (default all)")
	python := fs.String("python", "python3", "runtime `interpreter` with torch")
	cudaHome := fs.String("cuda-home", os.Getenv("CUDA_HOME"), "CUDA toolkit `dir` for load_inline")
	workDir := fs.String("work", "", "scratch `dir` for case directories (default private temp dir)")
	extDir := fs.String("torch-ext", "", "torch extension cache `dir` (default under -work)")
	timeout := fs.Duration("run-timeout", parityrun.DefaultRunTimeout, "limit for each driver process")
	cpuPar := fs.Int("cpu-parallel", 4, "concurrent CPU oracle processes")
	minimal := fs.String("minimal", "", "also write a minimal bundle to `dir`")
	minimalOracle := fs.String("minimal-oracle", "", "also write a minimal+oracle bundle to `dir`")
	fs.Usage = func() {
		fmt.Fprint(stderr, `usage: cudabin receipt -parity spec.json -out dir [flags]

GPU runs need the GPU lock, so run the producer under gpu-lock, which
takes no flags of its own. For example, the NSA refutation bundle:

	gpu-lock cudabin receipt -parity nsa-spec.json -out bundle \
		-python .venv/bin/python -cuda-home /usr/local/cuda-13.5 \
		-minimal bundle-minimal -minimal-oracle bundle-minimal-oracle

Flags:
`)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if *specPath == "" || *out == "" || fs.NArg() != 0 {
		fs.Usage()
		return 2
	}
	switch *phase {
	case "gpu", "cpu", "all":
	default:
		fmt.Fprintf(stderr, "cudabin receipt: -phase %q, want gpu, cpu or all\n", *phase)
		return 2
	}
	spec, err := ReadSpec(*specPath)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}
	opts := Options{
		Out:   *out,
		Phase: *phase,
		Run: parityrun.Options{
			Python:      *python,
			CUDAHome:    *cudaHome,
			WorkDir:     *workDir,
			TorchExtDir: *extDir,
			RunTimeout:  *timeout,
			Log:         stderr,
		},
		CPUParallel: *cpuPar,
		Log:         stderr,
	}
	if *only != "" {
		opts.Only = strings.Split(*only, ",")
		if *phase == "all" {
			fmt.Fprintln(stderr, "cudabin receipt: -only needs -phase gpu or cpu")
			return 2
		}
	}
	if *cases != "" {
		opts.Cases = strings.Split(*cases, ",")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	p, err := New(spec, opts)
	if err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}
	if err := p.Collect(ctx); err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}
	if *phase != "all" {
		fmt.Fprintf(stdout, "%s phase complete in %s\n", *phase, *out)
		return 0
	}
	r, err := p.WriteReceipt()
	if err != nil {
		fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
		return 2
	}
	pr := r.Parity
	fmt.Fprintf(stdout, "wrote %s: parity %s", filepath.Join(*out, "receipt.json"), pr.Verdict)
	if pr.Reason != "" {
		fmt.Fprintf(stdout, " (%s)", pr.Reason)
	}
	fmt.Fprintf(stdout, ", %d cases refuted, counts exact %d pass_tolerance %d fail %d\n",
		len(pr.Refutes), pr.Counts.Exact, pr.Counts.PassTolerance, pr.Counts.Fail)
	for _, b := range []struct{ dir, kind string }{{*minimal, BundleMinimal}, {*minimalOracle, BundleMinimalOracle}} {
		if b.dir == "" {
			continue
		}
		if _, err := WriteBundle(*out, b.dir, b.kind); err != nil {
			fmt.Fprintf(stderr, "cudabin receipt: %v\n", err)
			return 2
		}
		fmt.Fprintf(stdout, "wrote %s bundle %s\n", b.kind, b.dir)
	}
	return 0
}
