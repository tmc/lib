package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
)

const sanitizeUsage = "usage: cudavet sanitize [-tool memcheck|racecheck|synccheck|initcheck|all] [-cubin FILE] [-kernel NAME] [-dyn-smem N] [-block X[,Y,Z]] [-shape K=V,...] [-receipt FILE] [-json] -- <cmd> [args...]"

func runSanitize(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet sanitize", flag.ContinueOnError)
	fs.SetOutput(stderr)
	toolFlag := fs.String("tool", "all", "sanitizer tool: memcheck, racecheck, synccheck, initcheck, or all")
	cubinPath := fs.String("cubin", "", "optional compiled cubin for static SASS proof cross-check")
	kernelName := fs.String("kernel", "", "kernel symbol name (for receipt and static cross-check)")
	dynSmem := fs.Int64("dyn-smem", 0, "dynamic shared memory bytes for static cross-check")
	blockFlag := fs.String("block", "", "block dimensions X[,Y,Z] for static cross-check")
	shapeFlag := fs.String("shape", "", "comma-separated k=v shape parameters recorded in receipt")
	receiptPath := fs.String("receipt", "", "optional path to write sancheckreceipt/v0 JSON")
	asJSON := fs.Bool("json", false, "write JSON receipt to stdout")
	fs.Usage = func() {
		fmt.Fprintln(stderr, sanitizeUsage)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() == 0 {
		fmt.Fprintln(stderr, sanitizeUsage)
		return 2
	}

	var tools []sancheck.Tool
	switch strings.ToLower(strings.TrimSpace(*toolFlag)) {
	case "all":
		tools = sancheck.ExternalTools()
	case "memcheck":
		tools = []sancheck.Tool{sancheck.ToolMemcheck}
	case "racecheck":
		tools = []sancheck.Tool{sancheck.ToolRacecheck}
	case "synccheck":
		tools = []sancheck.Tool{sancheck.ToolSynccheck}
	case "initcheck":
		tools = []sancheck.Tool{sancheck.ToolInitcheck}
	default:
		fmt.Fprintf(stderr, "cudavet sanitize: unknown -tool %q\n", *toolFlag)
		return 2
	}

	shape := make(map[string]int)
	if *shapeFlag != "" {
		var kv kvInt64Flag
		if err := kv.Set(*shapeFlag); err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: -shape: %v\n", err)
			return 2
		}
		for k, v := range kv {
			shape[k] = int(v)
		}
	}

	var block [3]int
	if *blockFlag != "" {
		var err error
		block, err = parseBlockDim(*blockFlag)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: -block: %v\n", err)
			return 2
		}
	}

	bin, err := sancheck.FindBinary()
	if err != nil {
		fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
		return 2
	}

	ctx := context.Background()
	toolVer := sancheck.ToolVersion(ctx, bin)
	drvVer := sancheck.DriverVersion(ctx)
	targetCmd := fs.Arg(0)
	targetArgs := fs.Args()[1:]

	rec := &sancheck.Receipt{
		Format:         sancheck.FormatVersion,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
		Verdict:        receipt.Pass,
		DriverVersion:  drvVer,
		KernelsChecked: 1,
		KernelsTotal:   1,
	}

	for _, tool := range tools {
		res, err := sancheck.Run(ctx, bin, tool, targetCmd, targetArgs...)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}
		v := receipt.Pass
		if res.ErrorCount > 0 || res.ExitCode != 0 {
			v = receipt.Fail
			rec.Verdict = receipt.Fail
		}
		rec.Entries = append(rec.Entries, sancheck.Entry{
			Kernel:        *kernelName,
			Tool:          tool,
			ToolVersion:   toolVer,
			DriverVersion: drvVer,
			ShapeSource:   "cli",
			Shape:         shape,
			Verdict:       v,
			ErrorCount:    res.ErrorCount,
			Findings:      res.Findings,
			DurationMS:    res.Duration.Milliseconds(),
		})
	}

	if *cubinPath != "" && *kernelName != "" {
		raw, err := os.ReadFile(*cubinPath)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: read -cubin: %v\n", err)
			return 2
		}
		proof, err := sancheck.AnalyzeStaticCubin(raw, *kernelName, *dynSmem, block)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: static cross-check: %v\n", err)
		} else if bugs := sancheck.CrossCheckStatic(proof, rec.Entries); len(bugs) > 0 {
			rec.SoundnessBugs = bugs
			rec.Verdict = receipt.Fail
		}
	}

	if *receiptPath != "" {
		if err := rec.WriteJSON(*receiptPath); err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}
	}

	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(rec)
	} else {
		for _, b := range rec.SoundnessBugs {
			fmt.Fprintf(stdout, "%s %s (%s): %s\n", b.Code, b.Kernel, b.Check, b.Message)
		}
		for _, e := range rec.Entries {
			fmt.Fprintf(stdout, "%s %s tool=%s errors=%d (%dms)\n", e.Verdict, e.Kernel, e.Tool, e.ErrorCount, e.DurationMS)
		}
	}
	if rec.Verdict != receipt.Pass {
		return 1
	}
	return 0
}
