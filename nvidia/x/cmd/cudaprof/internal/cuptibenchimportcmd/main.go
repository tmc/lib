// Command cuptibench-import converts canonical external measurements or
// ScoreABBA JSON receipts to Go benchstat-compatible benchmark text. It reads
// one JSON document from a file argument or standard input.
package cuptibenchimportcmd

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/tmc/lib/nvidia/x/cmd/cudaprof/internal/calibrationcmd"
	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

const maxReadBytes = 64 << 20

func Run(args []string) int {
	if err := run(args, os.Stdin, os.Stdout, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}

func run(args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	var (
		format          string
		verdictPath     string
		resourcesPath   string
		slotFilter      string
		benchmarkPrefix string
		pkgHeader       string
		maxThreadsPerSM int
	)
	fs := flag.NewFlagSet("cuptibench-import", flag.ContinueOnError)
	fs.SetOutput(stderr)
	var calibration calibrationcmd.Options
	calibration.Flags(fs, "calibration-ledger")
	fs.StringVar(&format, "format", "auto", "input JSON format: auto, benchfmt, or scoreabba")
	fs.StringVar(&verdictPath, "verdict", "", "optional ScoreABBA verdict JSON file to merge with shape stats")
	fs.StringVar(&resourcesPath, "resources", "", "optional kernel resources JSON file (KernelMetrics map or cudaprof kernels -json)")
	fs.StringVar(&slotFilter, "slot", "", "optional ScoreABBA slot name filter (for example slot1_bf16_gemm)")
	fs.StringVar(&benchmarkPrefix, "benchmark", "BenchmarkScoreABBA", "Go benchmark name prefix for ScoreABBA rows")
	fs.StringVar(&pkgHeader, "pkg", "", "optional pkg config header for ScoreABBA output")
	fs.IntVar(&maxThreadsPerSM, "max-threads-per-sm", 0, "optional SM max threads used to derive occ-pct from cudaprof kernels -json")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "usage: cuptibench-import [flags] [run.json]\n\nConvert canonical benchfmt JSON or ScoreABBA receipts to benchstat input; no workload is executed.")
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if fs.NArg() > 1 {
		return fmt.Errorf("cuptibench-import: expected at most one JSON file")
	}
	switch format {
	case "auto", "benchfmt", "scoreabba":
	default:
		return fmt.Errorf("cuptibench-import: unsupported -format %q (want auto, benchfmt, or scoreabba)", format)
	}

	input := stdin
	sourceName := "stdin.json"
	if fs.NArg() == 1 {
		path := fs.Arg(0)
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		defer f.Close()
		input = f
		sourceName = filepath.Base(path)
	}

	if format == "benchfmt" {
		if verdictPath != "" || resourcesPath != "" || slotFilter != "" || calibration.Enabled() {
			return fmt.Errorf("cuptibench-import: -verdict, -resources, and -slot apply only to ScoreABBA input")
		}
		measured, err := benchfmt.Decode(input)
		if err != nil {
			return err
		}
		return benchfmt.Write(stdout, measured)
	}

	data, err := readBounded(input, maxReadBytes)
	if err != nil {
		return err
	}

	resolvedFormat := format
	if resolvedFormat == "auto" {
		resolvedFormat, err = benchfmt.DetectJSONFormat(data)
		if err != nil {
			return err
		}
	}

	if resolvedFormat == "benchfmt" {
		if verdictPath != "" || resourcesPath != "" || slotFilter != "" || calibration.Enabled() {
			return fmt.Errorf("cuptibench-import: -verdict, -resources, and -slot apply only to ScoreABBA input")
		}
		measured, err := benchfmt.Decode(bytes.NewReader(data))
		if err != nil {
			return err
		}
		return benchfmt.Write(stdout, measured)
	}

	receipt, err := benchfmt.DecodeScoreABBA(bytes.NewReader(data))
	if err != nil {
		return err
	}

	opts := benchfmt.ScoreABBAOptions{
		Source:          sourceName,
		BenchmarkPrefix: benchmarkPrefix,
		Package:         pkgHeader,
		SlotFilter:      slotFilter,
	}
	if verdictPath != "" {
		vf, err := os.Open(verdictPath)
		if err != nil {
			return err
		}
		defer vf.Close()
		verdict, err := benchfmt.DecodeScoreABBAVerdict(vf)
		if err != nil {
			return err
		}
		opts.Verdict = &verdict
	}
	if resourcesPath != "" {
		rf, err := os.Open(resourcesPath)
		if err != nil {
			return err
		}
		defer rf.Close()
		res, err := benchfmt.DecodeKernelResources(rf, maxThreadsPerSM)
		if err != nil {
			return err
		}
		opts.Resources = res
	}

	measured, err := benchfmt.ConvertScoreABBA(receipt, opts)
	if err != nil {
		return err
	}
	if calibration.Enabled() {
		verdict := receipt.Verdict
		if opts.Verdict != nil {
			verdict = opts.Verdict.Result
		}
		if _, _, err := calibration.AppendScoreABBA(verdict); err != nil {
			return fmt.Errorf("cuptibench-import: calibrate verdict: %w", err)
		}
	}
	return benchfmt.Write(stdout, measured)
}

func readBounded(r io.Reader, limit int64) ([]byte, error) {
	data, err := io.ReadAll(&io.LimitedReader{R: r, N: limit + 1})
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("benchfmt: input exceeds %d bytes", limit)
	}
	return data, nil
}
