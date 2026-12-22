package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/sancheck"
)

const sanitizeUsage = `usage:
  cudavet sanitize -pkg PKG [-kernels K1,K2] [-filter F1,F2] [-tools sanpatch,memcheck,racecheck,synccheck,initcheck] [-run REGEX] [-tags TAGS] [-receipt-dir DIR] [-dump-cubin-dir DIR] [-json]
  cudavet sanitize [-tool memcheck|racecheck|synccheck|initcheck|all] [-cubin FILE] [-kernel NAME] [-dyn-smem N] [-block X[,Y,Z]] [-shape K=V,...] [-receipt FILE] [-json] -- <cmd> [args...]`

type pkgSanitizeConfig struct {
	Pkg          string
	Kernels      string
	Filter       string
	Tools        []sancheck.Tool
	RunRegex     string
	Tags         string
	ReceiptDir   string
	DumpCubinDir string
}

func buildGoTestCompileArgs(cfg pkgSanitizeConfig, binPath string) []string {
	tags := strings.TrimSpace(cfg.Tags)
	if tags == "" {
		tags = "sanitizer"
	}
	return []string{"test", "-c", "-tags", tags, "-o", binPath, cfg.Pkg}
}

// resolvePkgDir returns the on-disk directory of pkg (matching go test's
// working directory when running the compiled test binary).
func resolvePkgDir(ctx context.Context, pkg string) (string, error) {
	out, err := exec.CommandContext(ctx, "go", "list", "-f", "{{.Dir}}", pkg).CombinedOutput()
	if err == nil {
		if dir := strings.TrimSpace(string(out)); dir != "" {
			return dir, nil
		}
	}
	if fi, sErr := os.Stat(pkg); sErr == nil && fi.IsDir() {
		return filepath.Abs(pkg)
	}
	return "", fmt.Errorf("resolve package dir for %q: %w (%s)", pkg, err, strings.TrimSpace(string(out)))
}

func buildPkgToolCommand(
	cfg pkgSanitizeConfig,
	sanitizerBin, testBin string,
	tool sancheck.Tool,
	toolReceiptDir string,
) (cmdName string, cmdArgs []string, env []string, err error) {
	mode := "external"
	if tool == sancheck.ToolSanpatch {
		mode = "sanpatch"
	}
	env = append(env, "SANCHECK_MODE="+mode)
	if k := strings.TrimSpace(cfg.Kernels); k != "" {
		env = append(env, "SANCHECK_KERNELS="+k)
	}
	if f := strings.TrimSpace(cfg.Filter); f != "" {
		env = append(env, "SANCHECK_FILTER="+f)
	}
	if toolReceiptDir != "" {
		env = append(env, "SANCHECK_RECEIPT_DIR="+toolReceiptDir)
	}
	if d := strings.TrimSpace(cfg.DumpCubinDir); d != "" {
		env = append(env, "SANCHECK_DUMP_CUBIN_DIR="+d)
	}

	testArgs := []string{"-test.v"}
	if r := strings.TrimSpace(cfg.RunRegex); r != "" {
		testArgs = append(testArgs, "-test.run="+r)
	}

	if tool == sancheck.ToolSanpatch {
		return testBin, testArgs, env, nil
	}
	flags, err := sancheck.ToolArgs(tool)
	if err != nil {
		return "", nil, nil, err
	}
	args := make([]string, 0, len(flags)+1+len(testArgs))
	args = append(args, flags...)
	args = append(args, testBin)
	args = append(args, testArgs...)
	return sanitizerBin, args, env, nil
}

func collectToolReceipts(dir string) (bugs []sancheck.SoundnessBug, checked, excluded, total int) {
	if dir == "" {
		return nil, 0, 0, 0
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, 0, 0, 0
	}
	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, de.Name()))
		if err != nil {
			continue
		}
		var r sancheck.Receipt
		if err := json.Unmarshal(raw, &r); err != nil || r.Format != sancheck.FormatVersion {
			continue
		}
		bugs = append(bugs, r.SoundnessBugs...)
		checked += r.KernelsChecked
		excluded += r.KernelsExcluded
		total += r.KernelsTotal
	}
	return bugs, checked, excluded, total
}

func runSanitize(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("cudavet sanitize", flag.ContinueOnError)
	fs.SetOutput(stderr)

	// Package-mode flags (one-command brief gate).
	pkgFlag := fs.String("pkg", "", "Go package to compile with 'go test -c -tags sanitizer' and run under sanitizer tools")
	kernelsFlag := fs.String("kernels", "", "comma-separated kernel names (sets SANCHECK_KERNELS)")
	filterFlag := fs.String("filter", "", "comma-separated kernel family names (sets SANCHECK_FILTER)")
	toolsFlag := fs.String("tools", "", "comma-separated tools for -pkg mode: sanpatch,memcheck,racecheck,synccheck,initcheck,all")
	runRegex := fs.String("run", "", "optional -test.run regex for -pkg mode")
	tagsFlag := fs.String("tags", "sanitizer", "build tags for 'go test -c' in -pkg mode")
	receiptDir := fs.String("receipt-dir", "", "directory to write per-tool and summary receipts in -pkg mode")
	dumpCubinDir := fs.String("dump-cubin-dir", "", "optional directory for SANCHECK_DUMP_CUBIN_DIR in -pkg mode")

	// Command-wrap mode flags.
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

	if strings.TrimSpace(*pkgFlag) != "" {
		toolsSpec := strings.TrimSpace(*toolsFlag)
		if toolsSpec == "" {
			toolsSpec = "sanpatch,memcheck,racecheck,synccheck,initcheck"
		}
		tools, err := sancheck.ParseTools(toolsSpec)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: -tools: %v\n", err)
			return 2
		}
		cfg := pkgSanitizeConfig{
			Pkg:          strings.TrimSpace(*pkgFlag),
			Kernels:      strings.TrimSpace(*kernelsFlag),
			Filter:       strings.TrimSpace(*filterFlag),
			Tools:        tools,
			RunRegex:     strings.TrimSpace(*runRegex),
			Tags:         strings.TrimSpace(*tagsFlag),
			ReceiptDir:   strings.TrimSpace(*receiptDir),
			DumpCubinDir: strings.TrimSpace(*dumpCubinDir),
		}
		return runPkgSanitize(cfg, *receiptPath, *asJSON, stdout, stderr)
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

func runPkgSanitize(cfg pkgSanitizeConfig, receiptPath string, asJSON bool, stdout, stderr io.Writer) int {
	needExternal := false
	for _, t := range cfg.Tools {
		if t != sancheck.ToolSanpatch {
			needExternal = true
			break
		}
	}

	var sanBin string
	if needExternal {
		var err error
		sanBin, err = sancheck.FindBinary()
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}
	}

	tmpDir, err := os.MkdirTemp("", "cudavet-sanitize-*")
	if err != nil {
		fmt.Fprintf(stderr, "cudavet sanitize: mktemp: %v\n", err)
		return 2
	}
	defer func() { _ = os.RemoveAll(tmpDir) }()

	testBin := filepath.Join(tmpDir, "sancheck.test")
	ctx := context.Background()
	pkgDir, err := resolvePkgDir(ctx, cfg.Pkg)
	if err != nil {
		fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
		return 2
	}
	compileArgs := buildGoTestCompileArgs(cfg, testBin)
	compileCmd := exec.CommandContext(ctx, "go", compileArgs...)
	if out, err := compileCmd.CombinedOutput(); err != nil {
		fmt.Fprintf(stderr, "cudavet sanitize: go %s: %v\n%s\n", strings.Join(compileArgs, " "), err, out)
		return 2
	}

	drvVer := sancheck.DriverVersion(ctx)
	sanVer := ""
	if sanBin != "" {
		sanVer = sancheck.ToolVersion(ctx, sanBin)
	}

	baseReceiptDir := cfg.ReceiptDir
	if baseReceiptDir == "" {
		baseReceiptDir = filepath.Join(tmpDir, "receipts")
	}

	label := cfg.Pkg
	if cfg.Kernels != "" {
		label = cfg.Kernels
	} else if cfg.Filter != "" {
		label = cfg.Filter
	}

	rec := &sancheck.Receipt{
		Format:        sancheck.FormatVersion,
		CreatedAt:     time.Now().UTC().Format(time.RFC3339),
		Verdict:       receipt.Pass,
		DriverVersion: drvVer,
	}

	for _, tool := range cfg.Tools {
		toolDir := filepath.Join(baseReceiptDir, string(tool))
		if err := os.MkdirAll(toolDir, 0o755); err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: mkdir %s: %v\n", toolDir, err)
			return 2
		}
		cmdName, cmdArgs, extraEnv, err := buildPkgToolCommand(cfg, sanBin, testBin, tool, toolDir)
		if err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}

		start := time.Now()
		var (
			exitCode   int
			errCount   int
			findings   []sancheck.Finding
			toolVer    string
			rawOutput  string
		)
		if tool == sancheck.ToolSanpatch {
			toolVer = "sanpatch-multi"
			cmd := exec.CommandContext(ctx, cmdName, cmdArgs...)
			cmd.Dir = pkgDir
			cmd.Env = append(os.Environ(), extraEnv...)
			out, runErr := cmd.CombinedOutput()
			rawOutput = string(out)
			if runErr != nil {
				var exitErr *exec.ExitError
				if errors.As(runErr, &exitErr) {
					exitCode = exitErr.ExitCode()
				} else {
					fmt.Fprintf(stderr, "cudavet sanitize: exec %s: %v\n", cmdName, runErr)
					return 2
				}
				errCount = 1
				findings = append(findings, sancheck.Finding{
					Severity: "error",
					Headline: fmt.Sprintf("sanpatch test binary exited with status %d", exitCode),
				})
			}
		} else {
			toolVer = sanVer
			testArgs := []string{"-test.v"}
			if cfg.RunRegex != "" {
				testArgs = append(testArgs, "-test.run="+cfg.RunRegex)
			}
			res, runErr := sancheck.RunInDir(ctx, sanBin, tool, pkgDir, extraEnv, testBin, testArgs...)
			if runErr != nil {
				fmt.Fprintf(stderr, "cudavet sanitize: %v\n", runErr)
				return 2
			}
			exitCode = res.ExitCode
			errCount = res.ErrorCount
			findings = res.Findings
			rawOutput = res.RawOutput
		}
		dur := time.Since(start)

		bugs, checked, excluded, total := collectToolReceipts(toolDir)
		if len(bugs) > 0 {
			rec.SoundnessBugs = append(rec.SoundnessBugs, bugs...)
			rec.Verdict = receipt.Fail
		}
		if checked > rec.KernelsChecked {
			rec.KernelsChecked = checked
		}
		if excluded > rec.KernelsExcluded {
			rec.KernelsExcluded = excluded
		}
		if total > rec.KernelsTotal {
			rec.KernelsTotal = total
		}

		v := receipt.Pass
		if errCount > 0 || exitCode != 0 || len(bugs) > 0 {
			v = receipt.Fail
			rec.Verdict = receipt.Fail
			if rawOutput != "" && len(findings) > 0 {
				lines := strings.Split(strings.TrimSpace(rawOutput), "\n")
				if len(lines) > 8 {
					lines = lines[len(lines)-8:]
				}
				findings[0].Detail = strings.Join(lines, "\n")
			}
		}
		rec.Entries = append(rec.Entries, sancheck.Entry{
			Kernel:        label,
			Tool:          tool,
			ToolVersion:   toolVer,
			DriverVersion: drvVer,
			ShapeSource:   "pkg-gate",
			Verdict:       v,
			ErrorCount:    errCount,
			Findings:      findings,
			DurationMS:    dur.Milliseconds(),
		})
	}

	if cfg.ReceiptDir != "" {
		summaryPath := filepath.Join(cfg.ReceiptDir, "cudavet_sanitize_summary.json")
		if err := rec.WriteJSON(summaryPath); err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}
	}
	if receiptPath != "" {
		if err := rec.WriteJSON(receiptPath); err != nil {
			fmt.Fprintf(stderr, "cudavet sanitize: %v\n", err)
			return 2
		}
	}

	if asJSON {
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
		fmt.Fprintf(stdout, "summary: verdict=%s kernels_checked=%d kernels_excluded=%d kernels_total=%d soundness_bugs=%d\n",
			rec.Verdict, rec.KernelsChecked, rec.KernelsExcluded, rec.KernelsTotal, len(rec.SoundnessBugs))
	}
	if rec.Verdict != receipt.Pass {
		return 1
	}
	return 0
}
