// Command rmsnorm-roofline benchmarks and compares unfused 2-kernel CUDA,
// fused single-pass CUDA, and PyTorch (F.rms_norm) ResidualAdd+RMSNorm
// implementations against Nsight Compute (ncu) raw-page hardware counters and
// obsmodel roofline ceilings.
//
// Usage:
//
//	# Analyze Nsight Compute raw-page CSV captures on any host (no GPU needed):
//	rmsnorm-roofline -mode analyze -ncu-unfused unfused.csv -ncu-fused fused.csv [-ncu-pytorch pt.csv] -rows 1024 -hidden 4096 -arch sm_121a
//
//	# Run CUDA-event ABBA benchmarks on a CUDA host under gpu-lock:
//	gpu-lock rmsnorm-roofline -mode bench -rows 1024 -hidden 4096 -rounds 12
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func splitFilters(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	var out []string
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part != "" {
			out = append(out, part)
		}
	}
	return out
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("rmsnorm-roofline", flag.ContinueOnError)
	fs.SetOutput(stderr)

	mode := fs.String("mode", "analyze", "mode: analyze or bench")
	ncuUnfused := fs.String("ncu-unfused", "", "path to ncu --csv --page raw file for unfused baseline")
	ncuFused := fs.String("ncu-fused", "", "path to ncu --csv --page raw file for fused kernel")
	ncuPyTorch := fs.String("ncu-pytorch", "", "optional path to ncu --csv --page raw file for PyTorch F.rms_norm")
	unfusedFilter := fs.String("unfused-filter", "", "optional comma-separated kernel name substrings for unfused CSV")
	fusedFilter := fs.String("fused-filter", "", "optional comma-separated kernel name substrings for fused CSV")
	pytorchFilter := fs.String("pytorch-filter", "", "optional comma-separated kernel name substrings for PyTorch CSV")
	iters := fs.Int("iters", 1, "profiled iterations captured inside each ncu CSV")

	rows := fs.Int("rows", 1024, "number of token rows")
	hidden := fs.Int("hidden", 4096, "hidden dimension")
	eps := fs.Float64("eps", 1e-5, "RMSNorm epsilon")
	bf16 := fs.Bool("bf16", false, "use BF16 output kernel and traffic model")
	arch := fs.String("arch", "", "architecture or device name for obsmodel ceiling lookup (default: NCU CSV device or attached GPU)")
	residency := fs.String("residency", string(obsmodel.DeviceResident), "memory residency: device or host_page_table")
	ceilingGBps := fs.Float64("ceiling-gbps", 0, "optional explicit memory ceiling override in GB/s (0 uses obsmodel)")
	format := fs.String("format", "both", "output format for analyze mode: both, markdown, or json")

	benchArm := fs.String("bench-arm", "all", "bench mode arm: all, unfused, or fused")
	warmup := fs.Int("warmup", 4, "warmup iterations for bench mode")
	rounds := fs.Int("rounds", 12, "timed rounds (or ABBA blocks) for bench mode")
	verify := fs.Bool("verify", true, "verify GPU parity against pure-Go float64 oracle in bench mode")

	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}

	shape := attn.ResidualRMSNormShape{
		Rows:   *rows,
		Hidden: *hidden,
		Eps:    float32(*eps),
	}
	if err := shape.Validate(); err != nil {
		fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
		return 2
	}

	switch *mode {
	case "analyze":
		if *ncuUnfused == "" || *ncuFused == "" {
			fmt.Fprintln(stderr, "rmsnorm-roofline: -mode analyze requires -ncu-unfused and -ncu-fused")
			return 2
		}
		unfusedArm, err := ParseNCUArmFile(*ncuUnfused, "unfused-cuda", splitFilters(*unfusedFilter), *iters)
		if err != nil {
			fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
			return 2
		}
		fusedArm, err := ParseNCUArmFile(*ncuFused, "fused-cuda", splitFilters(*fusedFilter), *iters)
		if err != nil {
			fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
			return 2
		}
		var pytorchArm *NCUArmMeasurement
		if *ncuPyTorch != "" {
			pytorchArm, err = ParseNCUArmFile(*ncuPyTorch, "pytorch", splitFilters(*pytorchFilter), *iters)
			if err != nil {
				fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
				return 2
			}
		}

		comp, err := CompareRoofline(CompareConfig{
			Shape:             shape,
			BF16Out:           *bf16,
			Arch:              *arch,
			Residency:         obsmodel.Residency(*residency),
			CustomCeilingGBps: *ceilingGBps,
		}, unfusedArm, fusedArm, pytorchArm)
		if err != nil {
			fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
			return 2
		}

		switch *format {
		case "markdown":
			_, _ = io.WriteString(stdout, RenderMarkdown(comp))
		case "json":
			b, err := RenderJSON(comp)
			if err != nil {
				fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
				return 2
			}
			_, _ = stdout.Write(b)
		case "both":
			_, _ = io.WriteString(stdout, RenderMarkdown(comp))
			_, _ = io.WriteString(stdout, "\n")
			b, err := RenderJSON(comp)
			if err != nil {
				fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
				return 2
			}
			_, _ = stdout.Write(b)
		default:
			fmt.Fprintf(stderr, "rmsnorm-roofline: unknown -format %q (want both, markdown, or json)\n", *format)
			return 2
		}
		return 0

	case "bench":
		rep, err := RunBench(BenchConfig{
			Shape:   shape,
			BF16Out: *bf16,
			Arm:     *benchArm,
			Warmup:  *warmup,
			Rounds:  *rounds,
			Verify:  *verify,
		})
		if err != nil {
			fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
			return 2
		}
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			fmt.Fprintf(stderr, "rmsnorm-roofline: %v\n", err)
			return 2
		}
		return 0

	default:
		fmt.Fprintf(stderr, "rmsnorm-roofline: unknown -mode %q (want analyze or bench)\n", *mode)
		return 2
	}
}
