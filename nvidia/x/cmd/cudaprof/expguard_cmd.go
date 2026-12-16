package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/expguard"
)

const abbaUsage = `usage:
  cudaprof abba quiet [--prelock] [--wait=30s] [--min-avail-gib=90] [--min-disk-gib=0] [--gpu=0] [--json]
  cudaprof abba run --arm=A|B|C|G --out=DIR [--floor-gib=8] [--min-avail-gib=0] [--max-dur=0s] [--gpu=0] [--json] -- cmd [args...]
  cudaprof abba series --manifest=spec.json --out=DIR [--session-budget=3400s] [--floor-gib=8] [--min-avail-gib=90] [--emit-agent-dir=DIR] [--gpu=0] [--json]
  cudaprof abba verify [--in=series-input.json] [--out=DIR] [--emit-agent-dir=DIR] [--json]`

const repeatabilityUsage = `usage:
  cudaprof repeatability --runs=N [--max-fail-rate=0.10] [--confidence=0.95] [--min-mem-avail-gib=12] [--hash-file=PATH] [--receipt-file=PATH] [--capture-diff] [--stop-on-fail=true] [--gpu=0] [--json] [-o DIR] -- cmd [args...]
  cudaprof repeatability --runs=N --evaluate-failures=K [--max-fail-rate=0.10] [--confidence=0.95] [--compare-failures=K2 --compare-runs=N2] [--json]`

type expguardDeps struct {
	host    expguard.HostProvider
	openGPU func(gpuIndex uint32, mode string) (expguard.GPUProvider, error)
	getenv  func(string) string
}

func defaultExpguardDeps() expguardDeps {
	return expguardDeps{
		openGPU: openExpguardGPUProvider,
		getenv:  os.Getenv,
	}
}

func openExpguardGPUProvider(gpuIndex uint32, mode string) (expguard.GPUProvider, error) {
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "", "nvml":
		return expguard.NewNVMLProvider(gpuIndex)
	case "cli":
		return expguard.NewCLIGPUProvider(gpuIndex, "nvidia-smi", expguard.DefaultStalenessWindow), nil
	case "none":
		return nil, nil
	default:
		return nil, fmt.Errorf("unknown --gpu-provider %q (want nvml, cli, or none)", mode)
	}
}

func isExpguardInvocation(args []string) bool {
	if len(args) == 0 {
		return false
	}
	if args[0] == "abba" || args[0] == "repeatability" {
		return true
	}
	return len(args) == 2 && args[0] == "help" && (args[1] == "abba" || args[1] == "repeatability")
}

func runExpguardCLI(args []string, stdout, stderr io.Writer) error {
	return runExpguardCLIWithDeps(context.Background(), args, stdout, stderr, defaultExpguardDeps())
}

func runExpguardCLIWithDeps(ctx context.Context, args []string, stdout, stderr io.Writer, deps expguardDeps) error {
	if len(args) == 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New(abbaUsage)}
	}
	if args[0] == "help" && len(args) == 2 {
		if args[1] == "abba" {
			_, err := fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		if args[1] == "repeatability" {
			_, err := fmt.Fprintln(stdout, repeatabilityUsage)
			return err
		}
	}
	switch args[0] {
	case "abba":
		return runABBACommand(ctx, args[1:], stdout, stderr, deps)
	case "repeatability":
		return runRepeatabilityCommand(ctx, args[1:], stdout, stderr, deps)
	default:
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("unknown expguard subcommand %q", args[0])}
	}
}

func runABBACommand(ctx context.Context, args []string, stdout, stderr io.Writer, deps expguardDeps) error {
	if len(args) == 0 || isHelpFlag(args[0]) {
		if len(args) > 0 && isHelpFlag(args[0]) {
			_, err := fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New(abbaUsage)}
	}
	switch args[0] {
	case "quiet":
		return runABBAQuiet(ctx, args[1:], stdout, deps)
	case "run":
		return runABBARun(ctx, args[1:], stdout, stderr, deps)
	case "series":
		return runABBASeriesCmd(ctx, args[1:], stdout, deps)
	case "verify":
		return runABBAVerify(args[1:], stdout)
	default:
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba: unknown mode %q\n%s", args[0], abbaUsage)}
	}
}

func runABBAQuiet(ctx context.Context, args []string, stdout io.Writer, deps expguardDeps) error {
	fs := flag.NewFlagSet("abba quiet", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	prelock := fs.Bool("prelock", false, "skip GPU_LOCK_HELD=1 check before acquiring gpu-lock")
	waitDur := fs.Duration("wait", 0, "poll duration before failing with exit 42")
	minAvailGiB := fs.Float64("min-avail-gib", expguard.DefaultAdmissionAvailGiB, "minimum host MemAvailable in GiB")
	minDiskGiB := fs.Float64("min-disk-gib", 0, "minimum free disk space in GiB")
	outDir := fs.String("out", "", "target output directory to check before mkdir")
	gpuIdx := fs.Uint("gpu", 0, "NVML GPU index")
	gpuMode := fs.String("gpu-provider", "nvml", "GPU telemetry provider: nvml, cli, or none")
	procRoot := fs.String("proc-root", "", "override /proc root directory")
	jsonOut := fs.Bool("json", false, "emit JSON report")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba quiet: %w", err)}
	}
	if fs.NArg() > 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New(abbaUsage)}
	}

	host := resolveHostProvider(deps, *procRoot)
	gpu, err := deps.openGPU(uint32(*gpuIdx), *gpuMode)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitBusy, Err: fmt.Errorf("abba quiet: %w", err)}
	}
	if gpu != nil {
		defer gpu.Close()
	}

	var minDiskBytes uint64
	if *minDiskGiB > 0 {
		minDiskBytes = uint64(*minDiskGiB * 1024 * 1024 * 1024)
	}

	rep, admErr := expguard.CheckAdmission(ctx, expguard.AdmissionConfig{
		OutDir:           *outDir,
		RequireGPULock:   !*prelock,
		MinAvailGiB:      *minAvailGiB,
		MinFreeDiskBytes: minDiskBytes,
		WaitDuration:     *waitDur,
		Host:             host,
		GPU:              gpu,
		Getenv:           deps.getenv,
	})
	if *jsonOut {
		_ = writeIndentedJSON(stdout, rep)
	} else if rep != nil {
		fmt.Fprintf(stdout, "admitted=%v lock=%v mem_avail=%.2fGiB gpu=%s polls=%d\n",
			rep.Admitted, rep.GPULockHeld, rep.MemAvailGiB, rep.GPUUUID, rep.Polls)
		if rep.Reason != "" {
			fmt.Fprintf(stdout, "reason: %s\n", rep.Reason)
		}
	}
	if admErr != nil {
		var ae *expguard.AdmissionError
		if errors.As(admErr, &ae) {
			return &exitCodeError{Code: ae.ExitCode(), Err: ae}
		}
		return &exitCodeError{Code: expguard.ExitBusy, Err: admErr}
	}
	return nil
}

func runABBARun(ctx context.Context, args []string, stdout, stderr io.Writer, deps expguardDeps) error {
	flagArgs, cmdArgs := splitDoubleDash(args)
	fs := flag.NewFlagSet("abba run", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	arm := fs.String("arm", "", "experiment arm label (A, B, C, or G)")
	outDir := fs.String("out", "", "output directory for guard.tsv, run.log, and run-summary.json")
	floorGiB := fs.Float64("floor-gib", expguard.DefaultABBAFloorGiB, "MemAvailable killpg floor in GiB")
	minAvailGiB := fs.Float64("min-avail-gib", 0, "pre-mkdir MemAvailable admission floor in GiB")
	minDiskGiB := fs.Float64("min-disk-gib", 0, "pre-mkdir free disk floor in GiB")
	maxDur := fs.Duration("max-dur", 0, "maximum child execution duration")
	prelock := fs.Bool("prelock", false, "skip GPU_LOCK_HELD=1 admission gate")
	gpuIdx := fs.Uint("gpu", 0, "NVML GPU index")
	gpuMode := fs.String("gpu-provider", "nvml", "GPU telemetry provider: nvml, cli, or none")
	procRoot := fs.String("proc-root", "", "override /proc root directory")
	jsonOut := fs.Bool("json", false, "emit JSON run summary")
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba run: %w", err)}
	}
	if len(cmdArgs) == 0 {
		cmdArgs = fs.Args()
	}
	if strings.TrimSpace(*arm) == "" || strings.TrimSpace(*outDir) == "" || len(cmdArgs) == 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("abba run: --arm, --out, and command are required\n" + abbaUsage)}
	}

	host := resolveHostProvider(deps, *procRoot)
	var minDiskBytes uint64
	if *minDiskGiB > 0 {
		minDiskBytes = uint64(*minDiskGiB * 1024 * 1024 * 1024)
	}
	getenv := deps.getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	adm := expguard.AdmissionConfig{
		OutDir:           *outDir,
		RequireGPULock:   !*prelock,
		MinAvailGiB:      *minAvailGiB,
		MinFreeDiskBytes: minDiskBytes,
		Host:             host,
		Getenv:           getenv,
	}
	if adm.RequireGPULock && getenv("GPU_LOCK_HELD") != "1" {
		return &exitCodeError{Code: expguard.ExitBusy, Err: errors.New("abba run: GPU_LOCK_HELD=1 is required")}
	}
	gpu, err := deps.openGPU(uint32(*gpuIdx), *gpuMode)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitBlocked, Err: fmt.Errorf("abba run: %w", err)}
	}
	if gpu != nil {
		defer gpu.Close()
	}
	adm.GPU = gpu

	var childStdout io.Writer
	if !*jsonOut {
		childStdout = stdout
	}
	sum, runErr := expguard.RunGuarded(ctx, expguard.GuardConfig{
		Arm:         *arm,
		Command:     cmdArgs,
		OutDir:      *outDir,
		FloorGiB:    *floorGiB,
		Admission:   &adm,
		MaxDuration: *maxDur,
		Host:        host,
		GPU:         gpu,
		Stdout:      childStdout,
		Stderr:      stderr,
	})
	if *jsonOut && sum != nil {
		_ = writeIndentedJSON(stdout, sum)
	} else if sum != nil {
		fmt.Fprintf(stdout, "arm=%s status=%s guard_exit=%d child_exit=%d ticks=%d gaps=%d gpu=%s\n",
			sum.Arm, sum.Status, sum.GuardExitCode, sum.ChildExitCode, sum.TickCount, sum.InteriorGaps, sum.GPUUUID)
	}
	if runErr != nil {
		var ae *expguard.AdmissionError
		if errors.As(runErr, &ae) {
			return &exitCodeError{Code: ae.ExitCode(), Err: ae}
		}
		return &exitCodeError{Code: expguard.ExitError, Err: runErr}
	}
	if sum != nil && sum.GuardExitCode != expguard.ExitOK {
		return &exitCodeError{Code: sum.GuardExitCode}
	}
	return nil
}

func runABBASeriesCmd(ctx context.Context, args []string, stdout io.Writer, deps expguardDeps) error {
	fs := flag.NewFlagSet("abba series", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	manifestPath := fs.String("manifest", "", "JSON ABBASeriesSpec manifest")
	outDir := fs.String("out", "", "output directory")
	emitAgentDir := fs.String("emit-agent-dir", "", "optional directory for base/cand snapshots and parity-receipt.json")
	sessionBudget := fs.Duration("session-budget", 3400*time.Second, "total session wall budget")
	floorGiB := fs.Float64("floor-gib", 0, "override MemAvailable floor in GiB")
	minAvailGiB := fs.Float64("min-avail-gib", expguard.DefaultAdmissionAvailGiB, "pre-mkdir MemAvailable admission floor in GiB")
	prelock := fs.Bool("prelock", false, "skip GPU_LOCK_HELD=1 admission gate")
	gpuIdx := fs.Uint("gpu", 0, "NVML GPU index")
	gpuMode := fs.String("gpu-provider", "nvml", "GPU telemetry provider: nvml, cli, or none")
	procRoot := fs.String("proc-root", "", "override /proc root directory")
	jsonOut := fs.Bool("json", false, "emit JSON ABBAReport")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba series: %w", err)}
	}
	if strings.TrimSpace(*manifestPath) == "" || fs.NArg() > 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("abba series: --manifest is required\n" + abbaUsage)}
	}
	raw, err := os.ReadFile(*manifestPath)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitError, Err: fmt.Errorf("abba series: read manifest: %w", err)}
	}
	var spec expguard.ABBASeriesSpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba series: parse manifest: %w", err)}
	}
	if *outDir != "" {
		spec.OutDir = *outDir
	}
	if spec.OutDir == "" {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("abba series: --out is required")}
	}
	if *emitAgentDir != "" {
		spec.EmitAgentDir = *emitAgentDir
	}
	if *sessionBudget > 0 {
		spec.SessionBudget = *sessionBudget
	}
	if *floorGiB > 0 {
		spec.Config.FloorGiB = *floorGiB
	}

	host := resolveHostProvider(deps, *procRoot)
	getenv := deps.getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	if !*prelock && getenv("GPU_LOCK_HELD") != "1" {
		return &exitCodeError{Code: expguard.ExitBusy, Err: errors.New("abba series: GPU_LOCK_HELD=1 is required")}
	}
	gpu, err := deps.openGPU(uint32(*gpuIdx), *gpuMode)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitBlocked, Err: fmt.Errorf("abba series: %w", err)}
	}
	if gpu != nil {
		defer gpu.Close()
	}

	spec.Host = host
	spec.GPU = gpu
	spec.Admission = &expguard.AdmissionConfig{
		OutDir:         spec.OutDir,
		RequireGPULock: !*prelock,
		MinAvailGiB:    *minAvailGiB,
		Host:           host,
		GPU:            gpu,
		Getenv:         getenv,
	}

	_, rep, runErr := expguard.RunABBASeries(ctx, spec)
	if runErr != nil {
		var ae *expguard.AdmissionError
		if errors.As(runErr, &ae) {
			return &exitCodeError{Code: ae.ExitCode(), Err: ae}
		}
		return &exitCodeError{Code: expguard.ExitError, Err: runErr}
	}
	renderABBAReport(stdout, rep, *jsonOut)
	if rep.ExitCode != expguard.ExitOK {
		return &exitCodeError{Code: rep.ExitCode}
	}
	return nil
}

func runABBAVerify(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("abba verify", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	inPath := fs.String("in", "", "path to series-input.json (defaults to <out>/series-input.json)")
	outDir := fs.String("out", "", "series directory to verify and write summary.json + rows.csv")
	emitAgentDir := fs.String("emit-agent-dir", "", "optional directory to write base-snapshot.json, cand-snapshot.json, and parity-receipt.json")
	floorGiB := fs.Float64("floor-gib", 0, "override MemAvailable floor in GiB")
	maxCV := fs.Float64("max-cv", 0, "override maximum arm CV")
	clockDrift := fs.Float64("clock-drift", 0, "override maximum paired SM clock drift fraction")
	jsonOut := fs.Bool("json", false, "emit JSON ABBAReport")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, abbaUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba verify: %w", err)}
	}
	if fs.NArg() > 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New(abbaUsage)}
	}

	srcPath := strings.TrimSpace(*inPath)
	writeDir := strings.TrimSpace(*outDir)
	if srcPath == "" && writeDir != "" {
		if fi, err := os.Stat(writeDir); err == nil && !fi.IsDir() {
			srcPath = writeDir
			writeDir = ""
		} else {
			srcPath = filepath.Join(writeDir, "series-input.json")
		}
	}
	if srcPath == "" {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("abba verify: --in or --out is required\n" + abbaUsage)}
	}
	raw, err := os.ReadFile(srcPath)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitError, Err: fmt.Errorf("abba verify: read %s: %w", srcPath, err)}
	}
	var input expguard.ABBAInput
	if err := json.Unmarshal(raw, &input); err != nil {
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("abba verify: parse %s: %w", srcPath, err)}
	}
	if *floorGiB > 0 {
		input.Config.FloorGiB = *floorGiB
	}
	if *maxCV > 0 {
		input.Config.MaxCV = *maxCV
	}
	if *clockDrift > 0 {
		input.Config.MaxClockDriftFrac = *clockDrift
	}

	rep := expguard.EvaluateABBA(input)
	if writeDir != "" {
		if err := expguard.WriteABBAArtifacts(writeDir, input, rep, *emitAgentDir); err != nil {
			return &exitCodeError{Code: expguard.ExitError, Err: err}
		}
	} else if strings.TrimSpace(*emitAgentDir) != "" {
		tmpArtifacts := filepath.Join(*emitAgentDir, "abba-summary")
		if err := expguard.WriteABBAArtifacts(tmpArtifacts, input, rep, *emitAgentDir); err != nil {
			return &exitCodeError{Code: expguard.ExitError, Err: err}
		}
	}

	renderABBAReport(stdout, rep, *jsonOut)
	if rep.ExitCode != expguard.ExitOK {
		return &exitCodeError{Code: rep.ExitCode}
	}
	return nil
}

func runRepeatabilityCommand(ctx context.Context, args []string, stdout, _ io.Writer, deps expguardDeps) error {
	flagArgs, cmdArgs := splitDoubleDash(args)
	fs := flag.NewFlagSet("repeatability", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	runs := fs.Int("runs", 0, "number of fresh-process repeatability trials")
	maxFailRate := fs.Float64("max-fail-rate", expguard.DefaultMaxFailRate, "target Clopper-Pearson upper failure-rate bound")
	confidence := fs.Float64("confidence", expguard.DefaultConfidence, "Clopper-Pearson confidence level (0..1)")
	minMemAvailGiB := fs.Float64("min-mem-avail-gib", expguard.DefaultRepeatFloorGiB, "MemAvailable killpg floor in GiB")
	minAdmissionGiB := fs.Float64("min-avail-gib", 0, "pre-mkdir MemAvailable admission threshold in GiB")
	hashFile := fs.String("hash-file", "", "output file path to SHA-256 compare across fresh trials")
	receiptFile := fs.String("receipt-file", "", "parity.Receipt JSON file path per trial")
	captureDiff := fs.Bool("capture-diff", false, "run diff.Compare automatically on clean vs first diverged capture")
	stopOnFail := fs.Bool("stop-on-fail", true, "stop remaining trials on first divergence")
	evalFailures := fs.Int("evaluate-failures", -1, "offline mode: evaluate Clopper-Pearson bound for K failures across --runs")
	cmpFailures := fs.Int("compare-failures", -1, "reference arm failure count for two-sided Fisher exact test")
	cmpRuns := fs.Int("compare-runs", 0, "reference arm run count for two-sided Fisher exact test")
	prelock := fs.Bool("prelock", false, "skip GPU_LOCK_HELD=1 admission check")
	gpuIdx := fs.Uint("gpu", 0, "NVML GPU index")
	gpuMode := fs.String("gpu-provider", "nvml", "GPU telemetry provider: nvml, cli, or none")
	procRoot := fs.String("proc-root", "", "override /proc root directory")
	outShort := fs.String("o", "", "output directory for trial artifacts and repeatability.json")
	outLong := fs.String("out", "", "output directory for trial artifacts and repeatability.json")
	jsonOut := fs.Bool("json", false, "emit JSON report")
	if err := fs.Parse(flagArgs); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, repeatabilityUsage)
			return err
		}
		return &exitCodeError{Code: expguard.ExitUsage, Err: fmt.Errorf("repeatability: %w", err)}
	}
	if len(cmdArgs) == 0 {
		cmdArgs = fs.Args()
	}
	if *runs <= 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("repeatability: --runs >= 1 is required\n" + repeatabilityUsage)}
	}
	outDir := strings.TrimSpace(*outShort)
	if outDir == "" {
		outDir = strings.TrimSpace(*outLong)
	}

	var compareArm *expguard.ArmFailureCounts
	if *cmpRuns > 0 && *cmpFailures >= 0 {
		compareArm = &expguard.ArmFailureCounts{Failures: *cmpFailures, Runs: *cmpRuns}
	}

	// Offline statistical bound mode (--evaluate-failures=K without spawning processes).
	if *evalFailures >= 0 && len(cmdArgs) == 0 {
		bound := expguard.EvaluateRepeatability(*evalFailures, *runs, *maxFailRate, *confidence)
		rep := &expguard.RepeatabilityReport{
			Verdict:   bound.Verdict,
			ExitCode:  bound.ExitCode,
			ValidRuns: *runs,
			Failures:  *evalFailures,
			Bound:     bound,
		}
		if compareArm != nil {
			p := expguard.FisherExactP(*evalFailures, *runs, compareArm.Failures, compareArm.Runs)
			rep.FisherP = &p
		}
		renderRepeatabilityReport(stdout, rep, *jsonOut)
		if rep.ExitCode != expguard.ExitOK {
			return &exitCodeError{Code: rep.ExitCode}
		}
		return nil
	}

	if len(cmdArgs) == 0 {
		return &exitCodeError{Code: expguard.ExitUsage, Err: errors.New("repeatability: command after '--' (or --evaluate-failures=K) is required\n" + repeatabilityUsage)}
	}

	host := resolveHostProvider(deps, *procRoot)
	getenv := deps.getenv
	if getenv == nil {
		getenv = os.Getenv
	}
	if !*prelock && getenv("GPU_LOCK_HELD") != "1" {
		return &exitCodeError{Code: expguard.ExitBusy, Err: errors.New("repeatability: GPU_LOCK_HELD=1 is required")}
	}
	gpu, err := deps.openGPU(uint32(*gpuIdx), *gpuMode)
	if err != nil {
		return &exitCodeError{Code: expguard.ExitBlocked, Err: fmt.Errorf("repeatability: %w", err)}
	}
	if gpu != nil {
		defer gpu.Close()
	}

	adm := &expguard.AdmissionConfig{
		OutDir:         outDir,
		RequireGPULock: !*prelock,
		MinAvailGiB:    *minAdmissionGiB,
		Host:           host,
		GPU:            gpu,
		Getenv:         getenv,
	}

	rep, runErr := expguard.RunRepeatability(ctx, expguard.RepeatabilityConfig{
		Runs:           *runs,
		MaxFailRate:    *maxFailRate,
		Confidence:     *confidence,
		MinMemAvailGiB: *minMemAvailGiB,
		Command:        cmdArgs,
		OutDir:         outDir,
		HashFile:       *hashFile,
		ReceiptFile:    *receiptFile,
		CaptureDiff:    *captureDiff,
		StopOnFail:     *stopOnFail,
		CompareArm:     compareArm,
		Admission:      adm,
		Host:           host,
		GPU:            gpu,
	})
	if runErr != nil {
		var ae *expguard.AdmissionError
		if errors.As(runErr, &ae) {
			return &exitCodeError{Code: ae.ExitCode(), Err: ae}
		}
		return &exitCodeError{Code: expguard.ExitError, Err: runErr}
	}
	renderRepeatabilityReport(stdout, rep, *jsonOut)
	if rep.ExitCode != expguard.ExitOK {
		return &exitCodeError{Code: rep.ExitCode}
	}
	return nil
}

func resolveHostProvider(deps expguardDeps, procRoot string) expguard.HostProvider {
	if deps.host != nil && procRoot == "" {
		return deps.host
	}
	return expguard.NewProcHostProvider(procRoot)
}

func splitDoubleDash(args []string) (flags []string, cmd []string) {
	for i, a := range args {
		if a == "--" {
			return args[:i], args[i+1:]
		}
	}
	return args, nil
}

func writeIndentedJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

func renderABBAReport(w io.Writer, rep *expguard.ABBAReport, jsonOut bool) {
	if rep == nil {
		return
	}
	if jsonOut {
		_ = writeIndentedJSON(w, rep)
		return
	}
	fmt.Fprintf(w, "verdict: %s (exit=%d pairs=%d base=%s cand=%s)\n",
		rep.Verdict, rep.ExitCode, rep.NPairs, rep.BaseArm, rep.CandArm)
	fmt.Fprintf(w, "summary: %s\n", rep.ClaimSummary)
	for _, name := range rep.MetricOrder {
		m, ok := rep.Metrics[name]
		if !ok {
			continue
		}
		fmt.Fprintf(w, "metric %s: median_%s/%s=%.4f iqr=%.4f %s_med=%.4f(cv=%.4f) %s_med=%.4f(cv=%.4f) dir=%s p=%.6g\n",
			name, rep.CandArm, rep.BaseArm, m.PairedRatios.Median, m.PairedRatios.IQR,
			rep.BaseArm, m.Base.Median, m.Base.CV, rep.CandArm, m.Cand.Median, m.Cand.CV, m.Direction, m.SignTestP)
	}
	for _, d := range rep.HoldDetails {
		fmt.Fprintf(w, "hold: %s\n", d)
	}
}

func renderRepeatabilityReport(w io.Writer, rep *expguard.RepeatabilityReport, jsonOut bool) {
	if rep == nil {
		return
	}
	if jsonOut {
		_ = writeIndentedJSON(w, rep)
		return
	}
	fmt.Fprintf(w, "verdict: %s (exit=%d failures=%d/%d upper_bound=%.4f max_fail_rate=%.4f runs_needed=%d)\n",
		rep.Verdict, rep.ExitCode, rep.Failures, rep.ValidRuns, rep.Bound.UpperBound, rep.Bound.MaxFailRate, rep.Bound.RunsNeeded)
	if rep.FisherP != nil {
		fmt.Fprintf(w, "fisher_p: %.6g\n", *rep.FisherP)
	}
	if rep.DivergenceAgentReport != "" {
		fmt.Fprint(w, rep.DivergenceAgentReport)
	}
}
