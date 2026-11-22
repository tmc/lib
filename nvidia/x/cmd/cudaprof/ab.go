package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// Ab runs a matched A/B: it captures a base and a target command back to
// back with the same capture flags, optionally captures the base command a
// second time as a control, and compares base with target and base with
// control over the same window.
//
// A delta between two captures is the change plus whatever the two runs did
// differently on their own: clocks, temperature, another process, the
// allocator's luck. The control is the same program run twice, so its delta
// is that run-to-run drift with no change in it, measured under the same
// conditions and by the same arithmetic as the delta that matters. A
// base-to-target delta is worth reading only when it clears the control's.
// The control runs last by default, so the target lies between the two
// runs of the base and the control also carries drift across the whole run.
//
// The base and target commands are split into words as a shell would split
// them, honoring quotes and backslashes, but nothing is expanded, and each
// runs as the capture's target process with no shell in between: capture
// reads the range edges from the target process's own journal, so a shell
// wrapping the workload would leave every capture without a range and
// without the clocks read at its edges. Use env to set variables.
//
// Ab does not lock the GPU. It is meant to run inside one hold of whatever
// lock the GPU's users share, so that no other work runs between or during
// its captures; captures taken in separate holds are separated by other
// agents' work and by the GPU's thermal history. Because a lock keeps out
// only the processes that take it, the -quiet command, when given, runs
// through sh -c before each capture, and a nonzero exit stops the run
// before that capture: a script that waits until no other compute process
// holds the GPU is the usual check.
//
// Each capture records the CUPTI library its agent loaded. Ab prints its
// version per capture and warns when the captures loaded different ones: a
// process can load a CUPTI of its own, as a Python environment's
// nvidia-cuda-cupti wheel does, and its records are then not the same
// instrument's as the other arm's.
//
// Each capture's range edges carry the SM and memory clocks, temperature
// and power NVML reported. Ab prints them per capture and warns when the
// target or control ran at an SM clock more than -clock-tolerance percent
// or a temperature more than -temp-tolerance degrees away from the base.
//
// Ab also watches the device at NVML index -gpu itself, through one
// telemetry.ArmObserver for the whole run. It refuses to start a capture
// while a process that is not one of its own descendants holds a compute
// context on the device, samples the process list while the capture runs,
// and reads the SM clock and the driver's clocks-event reasons over each
// capture's range. The verdict over the arms is the report's environment:
// void when a foreign process was seen, the driver reported a
// clock-reducing event, or the arms' SM clocks were more than
// -clock-tolerance percent apart; unchecked when that evidence is missing;
// clear otherwise. A void environment fails the A/B unless
// -allow-void-environment is given, and -require-environment fails one that
// is not clear. The capture's own gpu_isolation receipt is separate and is
// not changed by this verdict.

const abUsage = "usage: cudaprof ab -o dir -manifest file -base 'command' -target 'command' [-base-capture-flags 'flags'] [-target-capture-flags 'flags'] [-control] [-order base,target,control] [-quiet 'command'] [-compare 'compare flags'] [-clock-tolerance=pct] [-temp-tolerance=C] [-gpu N] [-allow-void-environment] [-require-environment] [-json] [-- capture flags...]"

// The arms of an A/B.
const (
	armBase    = "base"
	armTarget  = "target"
	armControl = "control"
)

type abOptions struct {
	dir     string
	base    []string
	target  []string
	control bool
	order   []string
	quiet   string
	json    bool

	// clockTolerance is a percentage of the base SM clock, tempTolerance
	// degrees Celsius.
	clockTolerance float64
	tempTolerance  float64

	// captureFlags are passed to every capture, and baseFlags and
	// targetFlags after them to the base's (and the control's) and the
	// target's alone; compareArgs are compare's flags. Compare reads the
	// limits each capture records, so capture's limit flags need no
	// counterpart here.
	captureFlags []string
	baseFlags    []string
	targetFlags  []string
	compareArgs  []string

	// capture captures command to out, writing its output to log. It is a
	// field so tests can run without a GPU.
	capture func(flags []string, out, log string, command []string) error

	// observe opens the observer of the device at NVML index gpuIndex. It
	// is a field for the same reason. allowVoid keeps a void environment
	// from failing the A/B, and requireEnvironment fails one that is not
	// clear.
	observe            func() (armObserver, error)
	gpuIndex           uint
	allowVoid          bool
	requireEnvironment bool

	// manifest binds the binaries to a source revision, self is this
	// cudaprof, harness runs the preflight, and checkCapture checks each
	// capture against the manifest's revision (captureHarnessCheck).
	manifest     string
	self         string
	harness      harness
	checkCapture func(cap *cudaprof.Capture, revision string) error
}

// runABCommand implements "cudaprof ab".
func runABCommand(args []string, stdout, stderr io.Writer) error {
	opts, err := parseABArgs(args, stdout)
	if err != nil || opts == nil {
		return err
	}
	opts.capture = captureSelf
	opts.observe = func() (armObserver, error) { return openABObserver(uint32(opts.gpuIndex)) }
	if opts.self, err = os.Executable(); err != nil {
		return err
	}
	opts.harness = defaultHarness(opts.manifest)
	opts.checkCapture = captureHarnessCheck
	return runAB(opts, stdout, stderr)
}

// parseABArgs returns nil options and a nil error when help was requested
// and printed.
func parseABArgs(args []string, stdout io.Writer) (*abOptions, error) {
	opts := &abOptions{}
	fs := flag.NewFlagSet("ab", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	fs.StringVar(&opts.dir, "o", "", "write captures, logs and comparisons to `dir`")
	base := fs.String("base", "", "base `command`, split into words and run without a shell")
	target := fs.String("target", "", "target `command`, split into words and run without a shell")
	fs.BoolVar(&opts.control, "control", false, "capture the base command again as a control")
	order := fs.String("order", "", "comma-separated run `order` of base, target and control (default base,target[,control])")
	fs.StringVar(&opts.quiet, "quiet", "", "`command` run by sh -c before each capture; a nonzero exit stops the run")
	compare := fs.String("compare", "", "compare `flags`, separated by spaces")
	fs.Float64Var(&opts.clockTolerance, "clock-tolerance", 2, "warn when an SM clock differs from the base by more than `pct` percent")
	fs.Float64Var(&opts.tempTolerance, "temp-tolerance", 5, "warn when a temperature differs from the base by more than `C` degrees")
	fs.UintVar(&opts.gpuIndex, "gpu", 0, "NVML `index` of the GPU the commands run on")
	fs.BoolVar(&opts.allowVoid, "allow-void-environment", false, "run and judge the A/B although a foreign process is on the GPU or the arms' clocks differ")
	fs.BoolVar(&opts.requireEnvironment, "require-environment", false, "fail unless the GPU environment was observed and is clear")
	fs.BoolVar(&opts.json, "json", false, "write the summary as JSON")
	fs.StringVar(&opts.manifest, "manifest", "", "JSON `file` naming the source_revision and the sha256 of the agent, this cudaprof and both commands' binaries")
	baseFlags := fs.String("base-capture-flags", "", "capture `flags` for the base and control captures alone, after the shared ones")
	targetFlags := fs.String("target-capture-flags", "", "capture `flags` for the target capture alone, after the shared ones")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(stdout, abUsage)
			fs.SetOutput(stdout)
			fs.PrintDefaults()
			return nil, nil
		}
		return nil, fmt.Errorf("ab: %w\n%s", err, abUsage)
	}
	if opts.dir == "" || opts.manifest == "" || *base == "" || *target == "" {
		return nil, errors.New(abUsage)
	}
	var err error
	if opts.base, err = splitWords(*base); err != nil {
		return nil, fmt.Errorf("ab: -base: %w", err)
	}
	if opts.target, err = splitWords(*target); err != nil {
		return nil, fmt.Errorf("ab: -target: %w", err)
	}
	if len(opts.base) == 0 || len(opts.target) == 0 {
		return nil, errors.New(abUsage)
	}
	if opts.clockTolerance < 0 || opts.tempTolerance < 0 {
		return nil, errors.New("ab: negative tolerance")
	}
	opts.captureFlags = fs.Args()
	if opts.baseFlags, err = splitWords(*baseFlags); err != nil {
		return nil, fmt.Errorf("ab: -base-capture-flags: %w", err)
	}
	if opts.targetFlags, err = splitWords(*targetFlags); err != nil {
		return nil, fmt.Errorf("ab: -target-capture-flags: %w", err)
	}
	for _, f := range slices.Concat(opts.captureFlags, opts.baseFlags, opts.targetFlags) {
		name, _, _ := strings.Cut(f, "=")
		switch name {
		case "-o", "--":
			return nil, fmt.Errorf("ab: capture flag %s is set by ab", f)
		}
	}

	opts.order = []string{armBase, armTarget}
	if opts.control {
		opts.order = append(opts.order, armControl)
	}
	if *order != "" {
		opts.order = strings.Split(*order, ",")
		for i, arm := range opts.order {
			if arm != armBase && arm != armTarget && arm != armControl {
				return nil, fmt.Errorf("ab: -order: unknown arm %q", arm)
			}
			if slices.Contains(opts.order[:i], arm) {
				return nil, fmt.Errorf("ab: -order: %s appears twice", arm)
			}
		}
		if !slices.Contains(opts.order, armBase) || !slices.Contains(opts.order, armTarget) {
			return nil, errors.New("ab: -order must name base and target")
		}
		if slices.Contains(opts.order, armControl) {
			opts.control = true
		} else if opts.control {
			return nil, errors.New("ab: -control given but -order has no control")
		}
	}

	opts.compareArgs = strings.Fields(*compare)
	if _, _, err := parseCompareArgs(append(slices.Clone(opts.compareArgs), "b", "t"), io.Discard); err != nil {
		return nil, fmt.Errorf("ab: -compare: %w", err)
	}
	return opts, nil
}

// flagsFor returns an arm's capture flags: the shared flags, then the
// target's own for the target and the base's for the base and the control.
func (opts *abOptions) flagsFor(arm string) []string {
	if arm == armTarget {
		return slices.Concat(opts.captureFlags, opts.targetFlags)
	}
	return slices.Concat(opts.captureFlags, opts.baseFlags)
}

// abReport is what an A/B run reports.
type abReport struct {
	Dir          string   `json:"dir"`
	Order        []string `json:"order"`
	CaptureFlags []string `json:"capture_flags"`
	// ArmCaptureFlags is the base's and the target's own capture flags,
	// which follow CaptureFlags in their captures; the control takes the
	// base's.
	ArmCaptureFlags map[string][]string `json:"arm_capture_flags,omitempty"`
	CompareFlags    []string            `json:"compare_flags"`
	Runs            []*abRun            `json:"runs"`

	// Target is base to target; Control, base to control, is the noise
	// floor Target is read against. Each is one run per arm.
	Target   *abDelta `json:"target,omitempty"`
	Control  *abDelta `json:"control,omitempty"`
	Warnings []string `json:"warnings,omitempty"`

	// Preflight binds the binaries to the manifest's source revision, and
	// NativeKnobs is each command's agent knobs as capture exports them.
	// Refused says why the preflight refused the A/B, which then ran
	// nothing and has no verdict.
	Preflight   *harnessPreflight                     `json:"preflight,omitempty"`
	NativeKnobs map[string]map[string]nativeKnobValue `json:"native_knobs,omitempty"`
	Refused     string                                `json:"refused,omitempty"`
	Postflight  *harnessPostflight                    `json:"postflight,omitempty"`
	// Diagnostic says an arm ran a diagnostic configuration, and
	// DiagnosticArms names its switches; the verdict is then UNQUALIFIED
	// at best.
	Diagnostic     bool            `json:"diagnostic"`
	DiagnosticArms diagnosticArms  `json:"diagnostic_arms,omitempty"`
	Verdict        *harnessVerdict `json:"verdict,omitempty"`

	// Environment is the verdict over what ab's own observer saw on the
	// device around each capture. It is nil only for a refused A/B.
	Environment *telemetry.Environment `json:"environment,omitempty"`
}

// abRun is one capture of an A/B.
type abRun struct {
	Arm          string    `json:"arm"`
	Command      []string  `json:"command"`
	CaptureFlags []string  `json:"capture_flags"`
	Capture      string    `json:"capture"`
	Log          string    `json:"log"`
	Started      time.Time `json:"started"`
	WallNanos    int64     `json:"wall_ns"`

	// Diagnostic names the diagnostic switches the capture's agent
	// reports; see diagnosticArms.
	Diagnostic []string `json:"diagnostic,omitempty"`

	// Outcome is what became of the run, and Failure why it did not pass.
	Outcome diag.EvidenceOutcome `json:"outcome,omitempty"`
	Failure string               `json:"failure,omitempty"`
	// captured is set once the capture exists to be measured.
	captured bool

	// env is the device evidence for the run, nil for a run never
	// started. phase says the capture's window is its phase receipt's,
	// whose edges phaseStart and phaseStop are on CLOCK_MONOTONIC.
	env                   *telemetry.ArmCheck
	phase                 bool
	phaseStart, phaseStop int64

	WindowNanos int64          `json:"window_ns"`
	BusyNanos   int64          `json:"busy_ns"`
	KernelNanos int64          `json:"kernel_exclusive_ns"`
	IdleNanos   int64          `json:"idle_ns"`
	Clocks      *compareClocks `json:"clocks"`

	// CUPTI is the CUPTI library the capture's agent loaded, or nil when
	// the capture does not record it.
	CUPTI *abCUPTI `json:"cupti,omitempty"`
}

// abCUPTI is the CUPTI library a capture's agent loaded.
type abCUPTI struct {
	// Runtime is the loaded library's cuptiGetVersion, and Compile the
	// CUPTI_API_VERSION the agent was built against.
	Runtime uint32 `json:"runtime"`
	Compile uint32 `json:"compile"`
	Library string `json:"library,omitempty"`
}

// captureCUPTI returns the CUPTI library cap's agent reported loading in its
// capability record, or nil when the capture does not say.
func captureCUPTI(cap *cudaprof.Capture) *abCUPTI {
	var status struct {
		Status struct {
			Capability struct {
				Runtime uint32 `json:"runtime_cupti"`
				Compile uint32 `json:"compile_cupti"`
				Library string `json:"library"`
			} `json:"capability"`
		} `json:"status"`
	}
	if json.Unmarshal(cap.Files["capture-status.json"], &status) != nil || status.Status.Capability.Runtime == 0 {
		return nil
	}
	c := status.Status.Capability
	return &abCUPTI{Runtime: c.Runtime, Compile: c.Compile, Library: c.Library}
}

// version formats a CUPTI version: CUDA 13 and later encode it as
// major*10000 + minor*100 + patch, and earlier releases as a bare API number.
func (c *abCUPTI) version() string {
	if c == nil {
		return "-"
	}
	if v := c.Runtime; v >= 130000 {
		return fmt.Sprintf("%d.%d.%d", v/10000, v/100%100, v%100)
	}
	return fmt.Sprintf("api %d", c.Runtime)
}

// abDelta is one comparison of an A/B: its identity terms and the files
// holding the whole of it.
//
// Terms are single-run differences. Window is their window term as a
// summary over runs: with one run per arm it is always UNMEASURED, and no
// delta of an A/B is a result.
type abDelta struct {
	Name   string         `json:"name"`
	Terms  []GapIntDelta  `json:"terms"`
	Window diag.Statistic `json:"window_ns"`
	Text   string         `json:"text"`
	JSON   string         `json:"json"`
}

// abPreflight runs the harness preflight over the agent, this cudaprof and
// both commands' binaries, and builds each command's native knob receipt as
// capture will export it, refusing inherited switches.
func abPreflight(opts *abOptions, dir string) (harnessPreflight, map[string]map[string]nativeKnobValue, error) {
	var files []harnessRole
	knobs := make(map[string]map[string]nativeKnobValue)
	var bad []string
	for _, arm := range []string{armBase, armTarget} {
		cmd := opts.base
		if arm == armTarget {
			cmd = opts.target
		}
		path, err := exec.LookPath(cmd[0])
		if err != nil {
			return harnessPreflight{}, nil, fmt.Errorf("preflight refused: %s: %w", arm, err)
		}
		capture, err := parseCaptureArgs(append(append(opts.flagsFor(arm), "-o", filepath.Join(dir, "preflight.pprof"), "--"), cmd...))
		if err != nil {
			return harnessPreflight{}, nil, fmt.Errorf("preflight refused: %s: %w", arm, err)
		}
		if arm == armBase {
			if capture.Inject == "" {
				return harnessPreflight{}, nil, errors.New("preflight refused: no injection library (--inject or CUDAPROF_INJECT)")
			}
			files = append(files, harnessRole{"agent", capture.Inject}, harnessRole{"cudaprof", opts.self})
		} else if capture.Inject != files[0].path {
			return harnessPreflight{}, nil, fmt.Errorf("preflight refused: the arms inject different agents, %s and %s", files[0].path, capture.Inject)
		}
		files = append(files, harnessRole{arm + "_binary", path})
		knobs[arm] = nativeKnobReceipt(os.Environ(), captureEnvironment(capture, "preflight", dir), captureKnobSources(capture))
		if err := refuseInheritedSwitches(knobs[arm]); err != nil {
			bad = append(bad, fmt.Sprintf("%s: %v", arm, err))
		}
	}
	pre, err := opts.harness.preflight(files, os.Environ())
	if err != nil {
		bad = append(bad, err.Error())
	}
	if len(bad) > 0 {
		return pre, knobs, errors.New(strings.Join(bad, "; "))
	}
	return pre, knobs, nil
}

func runAB(opts *abOptions, stdout, stderr io.Writer) error {
	if opts.observe == nil {
		return errors.New("ab: no environment observer")
	}
	dir, err := filepath.Abs(opts.dir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("ab: %w", err)
	}
	rep := &abReport{Dir: dir, Order: opts.order, CaptureFlags: opts.captureFlags, CompareFlags: opts.compareArgs}
	if len(opts.baseFlags)+len(opts.targetFlags) > 0 {
		rep.ArmCaptureFlags = map[string][]string{armBase: opts.baseFlags, armTarget: opts.targetFlags}
	}
	for _, arm := range opts.order {
		r := &abRun{Arm: arm, Command: opts.base, CaptureFlags: opts.flagsFor(arm),
			Capture: filepath.Join(dir, arm+".pprof"), Log: filepath.Join(dir, arm+".log")}
		if arm == armTarget {
			r.Command = opts.target
		}
		// Refuse before spending GPU time, not after the first capture.
		if _, err := os.Stat(r.Capture); err == nil {
			return fmt.Errorf("ab: %s exists", r.Capture)
		}
		rep.Runs = append(rep.Runs, r)
	}
	pre, knobs, err := abPreflight(opts, dir)
	rep.Preflight, rep.NativeKnobs = &pre, knobs
	if err != nil {
		rep.Refused = err.Error()
		if werr := rep.save(stdout, opts.json); werr != nil {
			return werr
		}
		return fmt.Errorf("ab: %w", err)
	}

	// Without an observer every arm's evidence is unread and the
	// environment unchecked, which -require-environment refuses.
	obs, obsErr := opts.observe()
	if obsErr != nil {
		obs = nil
		fmt.Fprintf(stderr, "ab: environment observer: %v\n", obsErr)
	}

	// A run that fails stops the A/B: the runs after it are missing.
	var failed error
	for i, r := range rep.Runs {
		if opts.quiet != "" {
			fmt.Fprintf(stderr, "ab: quiet check before %s\n", r.Arm)
			if err := runQuiet(opts.quiet, filepath.Join(dir, "quiet.log"), r.Arm); err != nil {
				failed = fmt.Errorf("ab: quiet check before %s: %w", r.Arm, err)
				break
			}
		}
		if obs != nil {
			if err := obs.Start(r.Arm); err != nil {
				var contended *telemetry.ContendedError
				if errors.As(err, &contended) && !opts.allowVoid {
					r.env = finishArm(obs, obsErr, r.Arm)
					failed = fmt.Errorf("ab: before %s: %w", r.Arm, err)
					break
				}
				// A process list that cannot be read is recorded as
				// unread and leaves the environment unchecked.
				fmt.Fprintf(stderr, "ab: environment before %s: %v\n", r.Arm, err)
			}
		}
		fmt.Fprintf(stderr, "ab: capture %d/%d %s: %s\n", i+1, len(rep.Runs), r.Arm, strings.Join(r.Command, " "))
		r.Started = time.Now()
		err := opts.capture(r.CaptureFlags, r.Capture, r.Log, r.Command)
		r.WallNanos = int64(time.Since(r.Started))
		r.env = finishArm(obs, obsErr, r.Arm)
		if err != nil {
			r.Outcome, r.Failure = diag.Errored, err.Error()
			failed = fmt.Errorf("ab: capture %s: %w (log %s)", r.Arm, err, r.Log)
			break
		}
		if post := pre.postflight(); len(post.Changed) > 0 {
			r.Outcome, r.Failure = diag.Failed, "binary: "+strings.Join(post.Changed, "; ")
			failed = fmt.Errorf("ab: after %s: %s", r.Arm, r.Failure)
			break
		}
		r.captured = true
	}
	// Every capture taken is measured and checked, whatever came after it.
	sides, err := measureAB(opts, rep, pre.Revision)
	if failed == nil {
		failed = err
	}
	rep.Environment = judgeABEnvironment(obs, rep.Runs, opts.clockTolerance/100)
	if obs != nil {
		if err := obs.Close(); err != nil {
			fmt.Fprintf(stderr, "ab: environment observer: %v\n", err)
		}
	}
	if failed == nil {
		failed = compareAB(opts, rep, sides)
		rep.Warnings = abWarnings(rep.Runs, opts)
	}

	post := pre.postflight()
	rep.Postflight = &post
	var failures []string
	for _, c := range post.Changed {
		failures = append(failures, "postflight: "+c)
	}
	if env := rep.Environment; env.State == telemetry.EnvironmentVoid && !opts.allowVoid ||
		env.State != telemetry.EnvironmentClear && opts.requireEnvironment {
		failures = append(failures, "environment: "+strings.Join(reasonTexts(env), "; "))
	}
	var plan []diag.Planned
	var runs []diag.EvidenceRun
	for _, r := range rep.Runs {
		plan = append(plan, diag.Planned{Arm: r.Arm, Runs: 1})
		if r.Outcome != "" {
			runs = append(runs, diag.EvidenceRun{Arm: r.Arm, Outcome: r.Outcome, Reason: r.Failure})
		}
	}
	v := judge(plan, runs, failures)
	diagnostic := diagnosticArms{}
	for arm, k := range rep.NativeKnobs {
		diagnostic.add(arm, diagnosticExports(k))
	}
	for _, r := range rep.Runs {
		diagnostic.add(r.Arm, r.Diagnostic)
	}
	v.EvidenceJudgment = diagnostic.unqualify(v.EvidenceJudgment)
	rep.Diagnostic, rep.DiagnosticArms = len(diagnostic) > 0, diagnostic
	rep.Verdict = &v
	if err := rep.save(stdout, opts.json); err != nil {
		return err
	}
	if failed == nil && v.Verdict != diag.Complete {
		failed = fmt.Errorf("ab: VERDICT %s", v.Verdict)
	}
	return failed
}

// measureAB measures each capture once and drops it: a large capture's
// journals take far more memory than its measured side. A capture whose
// checks fail is a failed run; one that cannot be read or measured, an
// errored one.
func measureAB(opts *abOptions, rep *abReport, revision string) (map[string]*CompareSide, error) {
	copts, rules, stages, err := abCompareOptions(opts)
	if err != nil {
		return nil, err
	}
	sides := map[string]*CompareSide{}
	var first error
	for _, r := range rep.Runs {
		if !r.captured {
			continue
		}
		err := measureABRun(opts, r, revision, copts, rules, stages, sides)
		r.Outcome = runOutcome(err)
		if err != nil {
			r.Failure = err.Error()
			if first == nil {
				first = err
			}
		}
	}
	return sides, first
}

func measureABRun(opts *abOptions, r *abRun, revision string, copts compareOptions, rules opRules, stages stageBoundaries, sides map[string]*CompareSide) error {
	cap, err := readCapturePathLimits(r.Capture, copts.limits)
	if err != nil {
		return fmt.Errorf("ab: read capture %s: %w", r.Capture, err)
	}
	r.Diagnostic = captureDiagnostic(cap)
	if err := opts.checkCapture(cap, revision); err != nil {
		return fmt.Errorf("ab: %s: %w", r.Arm, err)
	}
	s, err := measureCompareSide(cap, rules, stages, copts)
	if err != nil {
		return fmt.Errorf("ab: %s: %w", r.Arm, err)
	}
	s.Capture = r.Capture
	sides[r.Arm] = s
	r.WindowNanos, r.BusyNanos, r.KernelNanos, r.IdleNanos = s.WindowNanos, s.BusyNanos, s.KernelNanos, s.IdleNanos
	r.Clocks = s.Clocks
	if s.Window == "phase" {
		r.phase, r.phaseStart, r.phaseStop = true, s.StartTimestamp, s.StopTimestamp
	}
	r.CUPTI = captureCUPTI(cap)
	return nil
}

// compareAB compares base with the target and the control. Each delta is
// one run per arm, so its summary is UNMEASURED.
func compareAB(opts *abOptions, rep *abReport, sides map[string]*CompareSide) error {
	copts, rules, stages, err := abCompareOptions(opts)
	if err != nil {
		return err
	}
	arms := []string{armTarget}
	if opts.control {
		arms = append(arms, armControl)
	}
	for _, arm := range arms {
		c, err := compareSides(sides[armBase], sides[arm], rules, stages, copts)
		if err != nil {
			return fmt.Errorf("ab: compare base with %s: %w", arm, err)
		}
		d := &abDelta{Name: "base -> " + arm, Terms: c.Terms,
			Text: filepath.Join(rep.Dir, "base-"+arm+".txt"), JSON: filepath.Join(rep.Dir, "base-"+arm+".json")}
		d.Window = diag.Median([]float64{float64(d.window())})
		if err := writeComparison(c, d.Text, d.JSON); err != nil {
			return fmt.Errorf("ab: %w", err)
		}
		if arm == armTarget {
			rep.Target = d
		} else {
			rep.Control = d
		}
	}
	return nil
}

// abCompareOptions is compare's configuration for ab's -compare flags.
func abCompareOptions(opts *abOptions) (compareOptions, opRules, stageBoundaries, error) {
	copts, _, err := parseCompareArgs(append(slices.Clone(opts.compareArgs), "b", "t"), io.Discard)
	if err != nil {
		return copts, nil, nil, fmt.Errorf("ab: %w", err)
	}
	rules, combines, err := readOpsFile(copts.opsPath)
	if err != nil {
		return copts, nil, nil, fmt.Errorf("ab: %w", err)
	}
	copts.combines = combines
	stages, err := readStageBoundaries(copts.stagesPath)
	if err != nil {
		return copts, nil, nil, fmt.Errorf("ab: %w", err)
	}
	return copts, rules, stages, nil
}

// save writes rep to ab.json and ab.txt in its directory, and one of them
// to stdout.
func (rep *abReport) save(stdout io.Writer, asJSON bool) error {
	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(rep.Dir, "ab.json"), append(data, '\n'), 0o644); err != nil {
		return fmt.Errorf("ab: %w", err)
	}
	var text strings.Builder
	if err := rep.write(&text); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(rep.Dir, "ab.txt"), []byte(text.String()), 0o644); err != nil {
		return fmt.Errorf("ab: %w", err)
	}
	if asJSON {
		_, err = stdout.Write(append(data, '\n'))
		return err
	}
	_, err = io.WriteString(stdout, text.String())
	return err
}

// captureSelf runs "cudaprof capture" in a child process of this
// executable, so each capture is exactly what the capture command makes.
func captureSelf(flags []string, out, log string, command []string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	f, err := os.Create(log)
	if err != nil {
		return err
	}
	defer f.Close()
	args := append([]string{"capture"}, flags...)
	args = append(args, "--json", "-o", out, "--")
	args = append(args, command...)
	cmd := exec.Command(exe, args...)
	cmd.Stdout, cmd.Stderr = f, f
	if err := cmd.Run(); err != nil {
		return err
	}
	return f.Close()
}

// splitWords splits s into words at unquoted white space. Single quotes
// keep everything up to the next single quote; a backslash outside them
// keeps the next character, and inside double quotes keeps a following
// double quote or backslash.
func splitWords(s string) ([]string, error) {
	var words []string
	var w strings.Builder
	inWord := false
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c == ' ' || c == '\t' || c == '\n':
			if inWord {
				words = append(words, w.String())
				w.Reset()
				inWord = false
			}
			continue
		case c == '\'':
			j := strings.IndexByte(s[i+1:], '\'')
			if j < 0 {
				return nil, errors.New("unterminated single quote")
			}
			w.WriteString(s[i+1 : i+1+j])
			i += j + 1
		case c == '"':
			i++
			for ; i < len(s) && s[i] != '"'; i++ {
				if s[i] == '\\' && i+1 < len(s) && (s[i+1] == '"' || s[i+1] == '\\') {
					i++
				}
				w.WriteByte(s[i])
			}
			if i == len(s) {
				return nil, errors.New("unterminated double quote")
			}
		case c == '\\':
			if i+1 == len(s) {
				return nil, errors.New("trailing backslash")
			}
			i++
			w.WriteByte(s[i])
		default:
			w.WriteByte(c)
		}
		inWord = true
	}
	if inWord {
		words = append(words, w.String())
	}
	return words, nil
}

// runQuiet runs the quiet check, appending its output to log.
func runQuiet(command, log, arm string) error {
	f, err := os.OpenFile(log, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	fmt.Fprintf(f, "%s before %s: %s\n", time.Now().Format(time.RFC3339), arm, command)
	cmd := exec.Command("sh", "-c", command)
	cmd.Stdout, cmd.Stderr = f, f
	if err := cmd.Run(); err != nil {
		return err
	}
	return f.Close()
}

// writeComparison writes c as compare's text and JSON.
func writeComparison(c *Comparison, text, js string) error {
	var b strings.Builder
	if err := c.write(&b); err != nil {
		return err
	}
	if err := os.WriteFile(text, []byte(b.String()), 0o644); err != nil {
		return err
	}
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(js, append(data, '\n'), 0o644)
}

func (d *abDelta) term(name string) int64 {
	for _, t := range d.Terms {
		if t.Name == name {
			return t.Delta
		}
	}
	return 0
}

func (d *abDelta) window() int64 { return d.term("window") }

// firstReading returns field of the first device that reported it at s.
func firstReading(s *gpuEdgeSample, field func(gpuReading) *uint32) (uint32, bool) {
	if s == nil {
		return 0, false
	}
	for _, d := range s.Devices {
		if v := field(d); v != nil {
			return *v, true
		}
	}
	return 0, false
}

var (
	smClockField  = func(r gpuReading) *uint32 { return r.SMClockMHz }
	memClockField = func(r gpuReading) *uint32 { return r.MemClockMHz }
	tempField     = func(r gpuReading) *uint32 { return r.TemperatureC }
	powerField    = func(r gpuReading) *uint32 { return r.PowerMilliwatts }
)

// abWarnings compares the GPU state of the target and control with that of
// the base, edge by edge.
func abWarnings(runs []*abRun, opts *abOptions) []string {
	warnings := cuptiWarnings(runs)
	var base *abRun
	for _, r := range runs {
		if r.Clocks != nil && r.Clocks.NotRecorded != "" {
			warnings = append(warnings, fmt.Sprintf("%s: clocks not recorded: %s", r.Arm, r.Clocks.NotRecorded))
		}
		if r.Arm == armBase {
			base = r
		}
	}
	for _, r := range runs {
		if r == base || base.Clocks == nil || r.Clocks == nil {
			continue
		}
		arm := r.Arm
		for _, e := range []struct {
			name    string
			base, s *gpuEdgeSample
		}{{"start", base.Clocks.Start, r.Clocks.Start}, {"stop", base.Clocks.Stop, r.Clocks.Stop}} {
			if bc, ok := firstReading(e.base, smClockField); ok {
				if c, ok := firstReading(e.s, smClockField); ok {
					if pct := 100 * math.Abs(float64(c)-float64(bc)) / float64(bc); pct > opts.clockTolerance {
						warnings = append(warnings, fmt.Sprintf("SM clock at the %s edge was %d MHz in base and %d MHz in %s, %.1f%% apart (tolerance %g%%)", e.name, bc, c, arm, pct, opts.clockTolerance))
					}
				}
			}
			if bt, ok := firstReading(e.base, tempField); ok {
				if t, ok := firstReading(e.s, tempField); ok {
					if d := math.Abs(float64(t) - float64(bt)); d > opts.tempTolerance {
						warnings = append(warnings, fmt.Sprintf("temperature at the %s edge was %d C in base and %d C in %s, %g C apart (tolerance %g C)", e.name, bt, t, arm, d, opts.tempTolerance))
					}
				}
			}
		}
	}
	return warnings
}

// cuptiWarnings warns when the captures did not all load the same CUPTI
// library, or when a capture does not say which it loaded.
func cuptiWarnings(runs []*abRun) []string {
	var warnings []string
	var first *abRun
	for _, r := range runs {
		if r.CUPTI == nil {
			warnings = append(warnings, fmt.Sprintf("%s: CUPTI version not recorded", r.Arm))
			continue
		}
		if first == nil {
			first = r
			continue
		}
		if *r.CUPTI != *first.CUPTI {
			warnings = append(warnings, fmt.Sprintf("CUPTI DIFFERS: %s loaded CUPTI %s (%s) and %s loaded CUPTI %s (%s); the arms were not measured by the same CUPTI",
				first.Arm, first.CUPTI.version(), first.CUPTI.Library, r.Arm, r.CUPTI.version(), r.CUPTI.Library))
		}
	}
	return warnings
}

// edgeCell formats a reading at the start and stop edges as "start/stop".
func edgeCell(c *compareClocks, field func(gpuReading) *uint32, scale uint32) string {
	cell := func(s *gpuEdgeSample) string {
		v, ok := firstReading(s, field)
		if !ok {
			return "-"
		}
		return fmt.Sprint(v / scale)
	}
	if c == nil {
		return "-"
	}
	return cell(c.Start) + "/" + cell(c.Stop)
}

func abMillis(ns int64) string { return fmt.Sprintf("%.3f", float64(ns)/1e6) }

func (rep *abReport) write(w io.Writer) error {
	fmt.Fprintf(w, "ab: %d captures in %s, order %s\n", len(rep.Runs), rep.Dir, strings.Join(rep.Order, ", "))
	if len(rep.CaptureFlags) > 0 {
		fmt.Fprintf(w, "capture flags: %s\n", strings.Join(rep.CaptureFlags, " "))
	}
	for _, arm := range []string{armBase, armTarget} {
		if f := rep.ArmCaptureFlags[arm]; len(f) > 0 {
			fmt.Fprintf(w, "%s capture flags: %s\n", arm, strings.Join(f, " "))
		}
	}
	if len(rep.CompareFlags) > 0 {
		fmt.Fprintf(w, "compare flags: %s\n", strings.Join(rep.CompareFlags, " "))
	}
	fmt.Fprintln(w)
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "arm\twindow ms\tbusy ms\tkernel ms\tidle ms\tsm MHz\tmem MHz\ttemp C\tpower W\tcapture s\tcupti\t")
	for _, r := range rep.Runs {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%.1f\t%s\t\n", r.Arm,
			abMillis(r.WindowNanos), abMillis(r.BusyNanos), abMillis(r.KernelNanos), abMillis(r.IdleNanos),
			edgeCell(r.Clocks, smClockField, 1), edgeCell(r.Clocks, memClockField, 1),
			edgeCell(r.Clocks, tempField, 1), edgeCell(r.Clocks, powerField, 1000),
			time.Duration(r.WallNanos).Seconds(), r.CUPTI.version())
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	fmt.Fprintln(w, "(gpu columns are start/stop range edges)")
	fmt.Fprintln(w)
	if rep.Target != nil {
		fmt.Fprintf(w, "single-run differences; Δwindow %s, a delta needs %d runs per arm\n", rep.Target.Window.Format(""), diag.MinRuns)
		tw = tabwriter.NewWriter(w, 0, 0, 2, ' ', tabwriter.AlignRight)
		fmt.Fprintln(tw, "\tΔwindow ms\tΔbusy ms\tΔkernel ms\tΔidle ms\t\t")
		for _, d := range []*abDelta{rep.Target, rep.Control} {
			if d == nil {
				continue
			}
			note := ""
			if d == rep.Control {
				note = "noise floor"
			}
			fmt.Fprintf(tw, "%s\t%+.3f\t%+.3f\t%+.3f\t%+.3f\t%s\t\n", d.Name,
				float64(d.window())/1e6, float64(d.term("busy"))/1e6, float64(d.term("kernel"))/1e6, float64(d.term("idle"))/1e6, note)
		}
		if err := tw.Flush(); err != nil {
			return err
		}
		if rep.Control == nil {
			fmt.Fprintln(w, "no control: the difference has no noise floor to be read against (-control)")
		}
	}
	if env := rep.Environment; env != nil {
		fmt.Fprintf(w, "environment: %s\n", env.State)
		for _, r := range env.Reasons {
			fmt.Fprintf(w, "  %s\n", r.Text)
		}
	}
	for _, s := range rep.Warnings {
		fmt.Fprintf(w, "warning: %s\n", s)
	}
	if rep.Target != nil {
		fmt.Fprintf(w, "\ncomparisons: %s", rep.Target.Text)
		if rep.Control != nil {
			fmt.Fprintf(w, ", %s", rep.Control.Text)
		}
		fmt.Fprintln(w)
	}
	if rep.Refused != "" {
		fmt.Fprintf(w, "refused: %s\n", rep.Refused)
	}
	if rep.Verdict != nil {
		rep.Verdict.write(w)
	}
	return nil
}
