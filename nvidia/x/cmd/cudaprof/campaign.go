package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/iteration"
	"github.com/tmc/lib/nvidia/x/obs/diag"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

// campaign runs independent ABBA blocks; each launch gets an ordinary-process
// control. Injection and collection overhead is end-to-end, not kernel causal.
type campaignOptions struct {
	domain    string
	dir       string
	commands  [2][]string
	blocks    int
	timeout   time.Duration
	marker    *regexp.Regexp
	expect    [2]int
	skip      int
	expected  string
	stamps    map[string]string
	optimizer *optimizerCampaign
	run       func(context.Context, campaignJob) error
	measure   func(string, int) (campaignMeasurement, error)

	// shape compares a block's paired steady windows; it returns an
	// error wrapping errShapeUnqualified when the gate has nothing to
	// match on. shapeGate is "nvtx", the gate, or "none", declared off.
	shape     func(timeline.Records, timeline.Records) error
	shapeGate string

	// flags are the capture flags of every profiled run, and armFlags
	// each command's own, appended to them: a profiler configuration
	// compared as the A/B's change, such as --args on the target alone.
	flags            []string
	armFlags         [2][]string
	requireIsolation [2]bool

	// manifest binds the binaries to a source revision; agent is the
	// capture flags' injection library and self this cudaprof. harness
	// runs the preflight, and checkCapture checks a profiled run's capture
	// against the manifest's revision (see captureHarnessCheck).
	manifest     string
	agent        string
	self         string
	harness      harness
	checkCapture func(path, revision string) error
}

// captureFlags returns arm's capture flags: the shared flags, then its
// own.
func (o *campaignOptions) captureFlags(arm int) []string {
	return slices.Concat(o.flags, o.armFlags[arm])
}

type campaignJob struct {
	Command                               []string
	Capture, Stdout, Stderr, CollectorLog string
	Flags                                 []string
	Timeout                               time.Duration
	SystemInfo                            *diag.SystemInfo
}

type campaignRun struct {
	Isolation     *cudaprof.Result `json:"gpu_isolation,omitempty"`
	Arm           string           `json:"arm"`
	Profiled      bool             `json:"profiled"`
	Command       []string         `json:"command"`
	Stdout        string           `json:"stdout"`
	Stderr        string           `json:"stderr"`
	CollectorLog  string           `json:"collector_log,omitempty"`
	Capture       string           `json:"capture,omitempty"`
	CaptureFlags  []string         `json:"capture_flags,omitempty"`
	CaptureSHA256 string           `json:"capture_sha256,omitempty"`
	// Diagnostic names the diagnostic switches the capture's agent
	// reports; see diagnosticArms.
	Diagnostic   []string                  `json:"diagnostic,omitempty"`
	HostWindow   *cudaprof.IsolationWindow `json:"host_window,omitempty"`
	WallNanos    int64                     `json:"wall_ns"`
	WindowNanos  int64                     `json:"window_ns,omitempty"`
	Iteration    *campaignIteration        `json:"iteration,omitempty"`
	OutputSHA256 string                    `json:"output_sha256,omitempty"`
	Outcome      diag.EvidenceOutcome      `json:"outcome"`
	Failure      string                    `json:"failure,omitempty"`
}

type campaignBlock struct {
	Number   int           `json:"number"`
	Runs     []campaignRun `json:"runs"`
	Excluded []string      `json:"excluded,omitempty"`
	// ShapeUnevaluable is each pair whose shape gate found no difference
	// and could not match every kernel for want of evidence, with the
	// counts. The block is measured; the verdict is UNQUALIFIED at best.
	ShapeUnevaluable      []string   `json:"shape_unevaluable,omitempty"`
	DeviceWindowEffectPct *float64   `json:"device_window_effect_pct,omitempty"`
	OverheadPct           []*float64 `json:"profile_overhead_pct,omitempty"`
}

type campaignInterval struct {
	Blocks     int     `json:"independent_blocks"`
	Median     float64 `json:"median_effect_pct"`
	Lower      float64 `json:"conditional_95pct_lower"`
	Upper      float64 `json:"conditional_95pct_upper"`
	Seed       int64   `json:"bootstrap_seed"`
	Assumption string  `json:"assumption"`
}

type campaignReport struct {
	WindowProcess       *cudaprof.Process `json:"window_process,omitempty"`
	WindowGPU           string            `json:"window_gpu,omitempty"`
	OptimizerPlanSHA256 string            `json:"optimizer_plan_sha256,omitempty"`
	Isolation           cudaprof.Result   `json:"gpu_isolation"`
	Domain              string            `json:"api_domain"`
	Version             int               `json:"version"`
	ExpectedSHA256      string            `json:"expected_output_sha256"`
	ArtifactSHA256      map[string]string `json:"artifact_sha256"`
	EnvironmentSHA256   string            `json:"environment_sha256"`
	Marker              string            `json:"iteration_marker"`
	ExpectedMarkers     [2]int            `json:"expected_markers"`
	SkipIterations      int               `json:"skip_iterations"`
	CaptureFlags        []string          `json:"capture_flags"`
	// ShapeGate is "nvtx" or "none" (-shape-gate). Stopped says why the
	// campaign ran fewer blocks than planned: a shape gate that cannot be
	// evaluated for the workload.
	ShapeGate string `json:"shape_gate"`
	Stopped   string `json:"stopped,omitempty"`
	// ArmCaptureFlags is each command's own capture flags, which follow
	// CaptureFlags in its profiled runs.
	ArmCaptureFlags map[string][]string `json:"arm_capture_flags,omitempty"`
	Blocks          []campaignBlock     `json:"blocks"`
	Interval        *campaignInterval   `json:"interval,omitempty"`
	Limits          string              `json:"limits"`

	// Preflight binds the binaries to the manifest's source revision;
	// NativeKnobs is each arm's agent knobs as capture exports them.
	// Refused says why the preflight refused the campaign, which then ran
	// nothing and has no verdict.
	Preflight   *harnessPreflight                     `json:"preflight,omitempty"`
	NativeKnobs map[string]map[string]nativeKnobValue `json:"native_knobs,omitempty"`
	// NVTX is each arm's NVTX injection as capture arms it; each profiled
	// run's capture status has the agent's own account.
	NVTX       map[string]*nvtxInjection `json:"nvtx_injection,omitempty"`
	Refused    string                    `json:"refused,omitempty"`
	Postflight *harnessPostflight        `json:"postflight,omitempty"`

	// Effect summarizes the blocks' device-window effects, and Overhead
	// each arm's profile overhead, over the blocks that produced one.
	Effect   *diag.Statistic           `json:"device_window_effect_pct,omitempty"`
	Overhead map[string]diag.Statistic `json:"profile_overhead_pct,omitempty"`
	// Diagnostic says an arm ran a diagnostic configuration, and
	// DiagnosticArms names its switches. The effect and overheads above
	// are then the diagnostic's, reported and not qualified: the verdict
	// is UNQUALIFIED at best.
	Diagnostic     bool            `json:"diagnostic"`
	DiagnosticArms diagnosticArms  `json:"diagnostic_arms,omitempty"`
	Verdict        *harnessVerdict `json:"verdict,omitempty"`
}

type campaignStamps map[string]string

func (s campaignStamps) String() string { return "role=path" }
func (s campaignStamps) Set(value string) error {
	role, path, ok := strings.Cut(value, "=")
	if !ok || role == "" || path == "" || s[role] != "" {
		return errors.New("stamp-file requires a unique role=path")
	}
	s[role] = path
	return nil
}

func runCampaignCommand(args []string, stdout, stderr io.Writer) error {
	o, err := parseCampaignArgs(args, stdout)
	if err != nil || o == nil {
		return err
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		return errors.New("campaign: GPU_LOCK_HELD is unset; run under one existing gpu-lock hold")
	}
	return executeCampaign(o, stdout, stderr)
}

func executeCampaign(o *campaignOptions, stdout, stderr io.Writer) error {
	var err error
	if o.self, err = os.Executable(); err != nil {
		return err
	}
	o.harness = defaultHarness(o.manifest)
	o.checkCapture = func(path, revision string) error {
		cap, _, err := readAlignmentCapture(path, cudaprof.Limits{})
		if err != nil {
			return err
		}
		return captureHarnessCheck(cap, revision)
	}
	o.run = runCampaignJob
	o.measure = o.measureCapture
	o.shape = campaignShape(o.domain)
	return runCampaign(o, stdout, stderr)
}

func (o *campaignOptions) measureCapture(path string, arm int) (campaignMeasurement, error) {
	cap, _, err := readAlignmentCapture(path, cudaprof.Limits{})
	if err != nil {
		return campaignMeasurement{}, err
	}
	return o.measureRetainedCapture(cap, arm)
}

func (o *campaignOptions) measureRetainedCapture(cap *cudaprof.Capture, arm int) (campaignMeasurement, error) {
	if err := cudaprof.Require(captureIsolation(cap), o.requireIsolation[arm]); err != nil {
		return campaignMeasurement{}, err
	}
	status, records, err := decodeCompleteCapture(cap, 0, 0)
	if err != nil {
		return campaignMeasurement{Records: records}, err
	}
	if o.optimizer != nil && (status.Metrics == nil || status.Metrics.Requested != metricsOff ||
		status.Metrics.Sampled != 0 || status.Metrics.Sets != 0) {
		return campaignMeasurement{}, errors.New("optimizer campaign: timing capture did not attest disabled counter sampling")
	}
	m, err := measureCampaign(records, o.domain, iteration.Options{Marker: o.marker, Expect: o.expect[arm], Skip: o.skip})
	if err == nil && o.optimizer != nil {
		m.hardware, err = o.optimizer.checkCapture(cap, m.Records, arm)
	}
	return m, err
}

// A campaignMeasurement is a profiled run's capture as the campaign
// measures it: the records of its steady window and the window's length.
type campaignMeasurement struct {
	Records     timeline.Records
	WindowNanos int64
	Iteration   *campaignIteration
	hardware    optimizerHardware
}

// campaignIteration is a profiled run's iteration gate in the receipt:
// what assigned kernels to iterations, and the device timestamps checked
// against each stream's submission order.
type campaignIteration struct {
	Boundaries   string                `json:"boundaries"`
	StepFallback string                `json:"step_fallback,omitempty"`
	StreamOrder  iteration.StreamOrder `json:"stream_order"`
}

// errGateIndeterminate is an iteration gate the device timestamps cannot
// decide (see measureCampaign).
var errGateIndeterminate = errors.New("iteration gate cannot be judged")

// measureCampaign runs the iteration gate on a run's records and returns
// its steady window. A workload whose NVTX step ranges carry a token
// (marker.Metadata.Token) in domain is counted step by step, by the step
// each kernel was submitted in; otherwise, or when the steps are not one
// per marker, by device start. A gate that fails on the evidence is a
// failed check. One that the device timestamps cannot decide, because
// they violate a stream's submission order across a boundary the gate
// uses, is an error: the run is INCOMPLETE, never a kernel-count FAIL.
func measureCampaign(records timeline.Records, domain string, opts iteration.Options) (campaignMeasurement, error) {
	m := campaignMeasurement{Records: records}
	opts.Steps = campaignSteps(records, domain)
	r, err := iteration.Analyze(records, opts)
	if err != nil {
		return m, err
	}
	m.Iteration = &campaignIteration{Boundaries: r.Boundaries, StepFallback: r.StepFallback, StreamOrder: r.StreamOrder}
	if opts.Steps == nil {
		m.Iteration.StepFallback = "no kernel's launch carries an NVTX step token"
	}
	switch {
	case len(r.Gate.Failures) > 0:
		return m, failedCheck("iteration gate", errors.New(strings.Join(r.Gate.Failures, "; ")))
	case len(r.Gate.Indeterminate) > 0:
		return m, fmt.Errorf("%w: %s", errGateIndeterminate, strings.Join(r.Gate.Indeterminate, "; "))
	}
	var start, end int64
	for _, it := range r.Iterations {
		if it.Steady {
			if start == 0 {
				start = it.Start
			}
			end = it.End
		}
	}
	m.Records, err = campaignSteadyRecords(records, start, end)
	if err != nil {
		return m, err
	}
	m.WindowNanos = r.Steady.WindowNanos
	return m, nil
}

// campaignSteps returns the NVTX step token of each activity's launch in
// domain, -1 for none, or nil when no kernel has one.
func campaignSteps(records timeline.Records, domain string) []int {
	steps := make([]int, len(records.Activities))
	var any bool
	for i, c := range timeline.Correlations(records, domain) {
		steps[i] = -1
		if c.Metadata != nil && c.Metadata.Token != nil {
			steps[i] = *c.Metadata.Token
			any = any || records.Activities[i].Subtype == "" || records.Activities[i].Subtype == "kernel"
		}
	}
	if !any {
		return nil
	}
	return steps
}

// errShapeUnqualified is the shape gate with nothing to match on.
var errShapeUnqualified = errors.New("shape gate cannot be evaluated: no kernel in either steady window carries NVTX application metadata, the only evidence it matches on")

// errShapeUnevaluable is the shape gate that found no shape difference
// but could not match every kernel for want of evidence (see
// shape.Report.Unevaluable).
var errShapeUnevaluable = errors.New("shape gate cannot be evaluated for every kernel")

// campaignShape is the shape gate: shape.Compare over a block's paired
// steady windows. A pair in which no kernel carries application metadata
// is not compared: the gate cannot be evaluated for the workload, which is
// not a failure of its shapes. A pair whose comparison is unevaluable
// returns errShapeUnevaluable, and only a shape difference fails; both
// say what matched and why the rest did not.
func campaignShape(domain string) func(a, b timeline.Records) error {
	return func(a, b timeline.Records) error {
		if cudaprof.Annotated(a, domain)+cudaprof.Annotated(b, domain) == 0 {
			return errShapeUnqualified
		}
		r := cudaprof.CompareShapes(a, b, domain)
		switch {
		case r.Pass:
			return nil
		case r.Unevaluable:
			return fmt.Errorf("%w: %s; the unmatched kernels lack evidence, identically in both arms", errShapeUnevaluable, shapeCounts(r, a, b))
		}
		return fmt.Errorf("shape gate: %s: %s", strings.Join(r.Failures, "; "), shapeCounts(r, a, b))
	}
}

// shapeCounts says, for a comparison, how many kernels each arm has, how
// many matched and why the rest did not.
func shapeCounts(r cudaprof.ShapeReport, a, b timeline.Records) string {
	kernels := func(r timeline.Records) int {
		n := 0
		for _, x := range r.Activities {
			if x.Subtype == "" || x.Subtype == "kernel" {
				n++
			}
		}
		return n
	}
	var matched, multisets int
	for _, g := range r.Groups {
		matched += len(g.Base)
		if g.Multiset {
			multisets++
		}
	}
	s := fmt.Sprintf("matched %d of %d base and %d of %d target kernels in %d identities (%d repeated)", matched, kernels(a), matched, kernels(b), len(r.Groups), multisets)
	reasons := slices.Sorted(maps.Keys(r.Unmatched))
	for _, k := range reasons {
		s += fmt.Sprintf("; %s %d/%d", k, r.Unmatched[k][0], r.Unmatched[k][1])
	}
	return s
}

func parseCampaignArgs(args []string, stdout io.Writer) (*campaignOptions, error) {
	o := &campaignOptions{stamps: make(map[string]string)}
	fs := flag.NewFlagSet("campaign", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "Usage: cudaprof campaign -o dir -manifest file -base command -target command [-base-capture-flags flags] [-target-capture-flags flags] [options] -- capture flags")
		fs.PrintDefaults()
	}
	fs.SetOutput(stdout)
	fs.StringVar(&o.domain, "domain", "launch", "submission API domain the shape gate links kernels in: launch (each kernel's own launch record, runtime or driver), driver or runtime")
	fs.StringVar(&o.shapeGate, "shape-gate", "nvtx", "`gate` on each block's kernels: nvtx (match by NVTX application metadata) or none (not evaluated; the verdict is then UNQUALIFIED at best)")
	fs.StringVar(&o.dir, "o", "", "new output directory")
	base := fs.String("base", "", "reference command")
	target := fs.String("target", "", "target command")
	fs.IntVar(&o.blocks, "blocks", diag.MinRuns, "independent ABBA blocks (3 to 100); summaries from fewer than 6 are UNMEASURED")
	fs.StringVar(&o.manifest, "manifest", "", "JSON manifest naming the source_revision and the sha256 of the agent, this cudaprof and both commands' binaries")
	fs.DurationVar(&o.timeout, "timeout", time.Minute, "per-launch timeout (at most 1 hour)")
	marker := fs.String("iteration-marker", "", "required kernel boundary regex")
	fs.IntVar(&o.expect[0], "base-expect-markers", 0, "required reference boundary count")
	fs.IntVar(&o.expect[1], "target-expect-markers", 0, "required target boundary count")
	fs.IntVar(&o.skip, "skip-iterations", -1, "explicit warmup iteration count")
	fs.StringVar(&o.expected, "expected-output", "", "file containing exact deterministic target stdout")
	fs.Var(campaignStamps(o.stamps), "stamp-file", "required source=path and input=path; optional model=path")
	armFlags := [2]*string{
		fs.String("base-capture-flags", "", "capture `flags` for the reference command's profiled runs alone, after the shared ones"),
		fs.String("target-capture-flags", "", "capture `flags` for the target command's profiled runs alone, after the shared ones"),
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil, nil
		}
		return nil, err
	}
	if o.dir == "" || o.manifest == "" || *base == "" || *target == "" || o.expected == "" || o.stamps["source"] == "" || o.stamps["input"] == "" || *marker == "" || o.expect[0] < 2 || o.expect[1] < 2 || o.skip < 0 {
		return nil, errors.New("campaign: output, manifest, commands, expected output, source/input stamps, iteration marker, per-arm marker counts and explicit warmup are required")
	}
	if o.domain != "driver" && o.domain != "runtime" && o.domain != "launch" {
		return nil, errors.New("campaign: invalid API domain")
	}
	if o.shapeGate != "nvtx" && o.shapeGate != "none" {
		return nil, errors.New("campaign: -shape-gate is nvtx or none")
	}
	if o.blocks < 3 || o.blocks > 100 || o.timeout <= 0 || o.timeout > time.Hour || o.skip >= min(o.expect[0], o.expect[1])-1 {
		return nil, errors.New("campaign: invalid block count, timeout or warmup")
	}
	var err error
	o.marker, err = regexp.Compile(*marker)
	if err != nil {
		return nil, fmt.Errorf("campaign marker: %w", err)
	}
	for i, s := range []string{*base, *target} {
		o.commands[i], err = splitWords(s)
		if err != nil || len(o.commands[i]) == 0 {
			return nil, errors.New("campaign: invalid command")
		}
	}
	o.flags = fs.Args()
	for i, f := range armFlags {
		if o.armFlags[i], err = splitWords(*f); err != nil {
			return nil, fmt.Errorf("campaign: -%s-capture-flags: %w", []string{"base", "target"}[i], err)
		}
	}
	for _, f := range slices.Concat(o.flags, o.armFlags[0], o.armFlags[1]) {
		name, _, _ := strings.Cut(f, "=")
		if name == "-o" || name == "--output" || name == "--" {
			return nil, errors.New("campaign: capture output and command are managed by campaign")
		}
	}
	// Parse before any workload starts, including collector configuration
	// errors. Both arms inject the one agent the preflight checks.
	for i, cmd := range o.commands {
		capture, err := parseCaptureArgs(append(append(o.captureFlags(i), "-o", filepath.Join(o.dir, "preflight.pprof"), "--"), cmd...))
		if err != nil {
			return nil, fmt.Errorf("campaign capture flags: %w", err)
		}
		if capture.NoInject || capture.Inject == "" {
			return nil, errors.New("campaign: an injection library is required for profiled runs")
		}
		if o.agent != "" && capture.Inject != o.agent {
			return nil, fmt.Errorf("campaign: the arms inject different agents, %s and %s", o.agent, capture.Inject)
		}
		o.requireIsolation[i] = capture.RequireIsolation
		o.agent = capture.Inject
	}
	return o, nil
}

func campaignHash(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func campaignArtifacts(o *campaignOptions) (map[string]string, error) {
	out := make(map[string]string)
	for role, path := range o.stamps {
		h, err := campaignHash(path)
		if err != nil {
			return nil, fmt.Errorf("stamp %s: %w", role, err)
		}
		out[role] = h
	}
	for i, cmd := range o.commands {
		p, err := exec.LookPath(cmd[0])
		if err != nil {
			return nil, err
		}
		h, err := campaignHash(p)
		if err != nil {
			return nil, err
		}
		out[[]string{"base_binary", "target_binary"}[i]] = h
	}
	if o.optimizer != nil {
		if err := o.optimizer.checkArtifacts(out); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// campaignPreflight runs the harness preflight over the agent, this
// cudaprof and both commands' binaries, and builds each arm's native knob
// receipt and NVTX injection as capture will export them, refusing
// inherited switches.
func campaignPreflight(o *campaignOptions) (harnessPreflight, map[string]map[string]nativeKnobValue, map[string]*nvtxInjection, error) {
	files := []harnessRole{{"agent", o.agent}, {"cudaprof", o.self}}
	knobs := make(map[string]map[string]nativeKnobValue)
	nvtx := make(map[string]*nvtxInjection)
	var bad []string
	for i, cmd := range o.commands {
		role := []string{"base", "target"}[i]
		path, err := exec.LookPath(cmd[0])
		if err != nil {
			return harnessPreflight{}, nil, nil, fmt.Errorf("preflight refused: %s: %w", role, err)
		}
		files = append(files, harnessRole{role + "_binary", path})
		capture, err := parseCaptureArgs(append(append(o.captureFlags(i), "-o", filepath.Join(o.dir, "preflight.pprof"), "--"), cmd...))
		if err != nil {
			return harnessPreflight{}, nil, nil, fmt.Errorf("preflight refused: %s: %w", role, err)
		}
		env, n := captureLaunchEnvironment(capture, "preflight", o.dir)
		knobs[role], nvtx[role] = nativeKnobReceipt(os.Environ(), env, captureKnobSources(capture)), n
		if err := refuseInheritedSwitches(knobs[role]); err != nil {
			bad = append(bad, fmt.Sprintf("%s: %v", role, err))
		}
	}
	pre, err := o.harness.preflight(files, os.Environ())
	if err != nil {
		bad = append(bad, err.Error())
	}
	if len(bad) > 0 {
		return pre, knobs, nvtx, errors.New(strings.Join(bad, "; "))
	}
	return pre, knobs, nvtx, nil
}

// campaignArms are the verdict's arms: each command, ordinary and profiled.
var campaignArms = []string{"base/ordinary", "base/profiled", "target/ordinary", "target/profiled"}

func runCampaign(o *campaignOptions, stdout, stderr io.Writer) error {
	expected, err := campaignHash(o.expected)
	if err != nil {
		return err
	}
	artifacts, err := campaignArtifacts(o)
	if err != nil {
		return err
	}
	env := os.Environ()
	slices.Sort(env)
	envHash := sha256.Sum256([]byte(strings.Join(env, "\x00")))
	r := campaignReport{Version: 1, Domain: o.domain, ExpectedSHA256: expected, ArtifactSHA256: artifacts, EnvironmentSHA256: hex.EncodeToString(envHash[:]), Marker: o.marker.String(), ExpectedMarkers: o.expect, SkipIterations: o.skip, CaptureFlags: o.flags, ArmCaptureFlags: campaignArmFlags(o.armFlags), ShapeGate: o.shapeGate,
		Isolation: cudaprof.Evaluate(nil, "", cudaprof.Binding{}),
		Limits:    "Campaign isolation is unchecked without a bound shared-hold receipt covering ordinary controls and all arms; contaminated profile evidence excludes the whole original block. ABBA block delivery uses retained steady device windows. Bootstrap is conditional on unverified exchangeability of independent blocks. Ordinary-process controls measure end-to-end launch/injection/collection overhead, not kernel causal overhead. Output hashes establish only equality to supplied expected bytes. GPU_LOCK_HELD is an inherited lock declaration, not proof of absence of other GPU users."}
	if o.optimizer != nil {
		r.OptimizerPlanSHA256 = o.optimizer.planDigest
		p := captureProcessIdentity(os.Getpid())
		if p.Start != "" {
			r.WindowProcess = &p
		}
		if o.optimizer.systemInfo != nil {
			r.WindowGPU = o.optimizer.systemInfo.UUID
		}
	}
	if err := os.Mkdir(o.dir, 0700); err != nil {
		return fmt.Errorf("campaign output: %w", err)
	}
	// Refuse before any GPU work: the first launch is an ordinary process.
	pre, knobs, nvtx, err := campaignPreflight(o)
	r.Preflight, r.NativeKnobs, r.NVTX = &pre, knobs, nvtx
	diagnostic := diagnosticArms{}
	for arm, k := range knobs {
		diagnostic.add(arm, diagnosticExports(k))
	}
	r.Diagnostic, r.DiagnosticArms = len(diagnostic) > 0, diagnostic
	if err != nil {
		r.Refused = err.Error()
		if werr := writeCampaignReport(o.dir, r, stdout); werr != nil {
			return werr
		}
		return fmt.Errorf("campaign: %w", err)
	}
	check := func() error {
		if o.optimizer != nil && o.optimizer.checkLease != nil {
			if err := o.optimizer.checkLease(); err != nil {
				return failedCheck("GPU lease", err)
			}
		}
		now, err := campaignArtifacts(o)
		if err != nil {
			return failedCheck("artifact", err)
		}
		for role, h := range artifacts {
			if now[role] != h {
				return failedCheck("artifact", fmt.Errorf("%s changed", role))
			}
		}
		h, err := campaignHash(o.expected)
		if err != nil {
			return failedCheck("artifact", err)
		}
		if h != expected {
			return failedCheck("artifact", errors.New("expected output changed"))
		}
		if post := pre.postflight(); len(post.Changed) > 0 {
			return failedCheck("binary", errors.New(strings.Join(post.Changed, "; ")))
		}
		return nil
	}
	var runs []diag.EvidenceRun
	var failures []string
	// unqualified is why the shape gate could not be evaluated. The first
	// block whose runs all pass decides it, and the campaign stops there:
	// no later block can qualify a workload the gate has nothing to match
	// on.
	var unqualified, stopped string
	// unevaluated is why some block's shape gate could not be evaluated
	// for every kernel, and unevaluatedBlocks how many such blocks ran.
	var unevaluated string
	var unevaluatedBlocks int
	// indeterminate is each run whose iteration gate the device
	// timestamps could not decide. The run errored, so the verdict is
	// INCOMPLETE at best; this says why.
	var indeterminate []string
	overheads := map[string][]float64{}
	var effects []float64
	for block := 0; block < o.blocks; block++ {
		b := campaignBlock{Number: block + 1}
		var windows [4]int64
		var walls [4][2]int64
		var records [4]timeline.Records
		for pos, arm := range []int{0, 1, 1, 0} {
			modes := []bool{false, true}
			if pos >= 2 {
				modes = []bool{true, false}
			}
			for _, profiled := range modes {
				stem := filepath.Join(o.dir, fmt.Sprintf("block-%03d-%s-%s", block+1, qualifyArms[pos], map[bool]string{false: "ordinary", true: "profiled"}[profiled]))
				run := campaignRun{Arm: qualifyArms[pos], Profiled: profiled, Command: o.commands[arm], Stdout: stem + ".stdout", Stderr: stem + ".stderr"}
				if profiled {
					run.Capture = stem + ".pprof"
					run.CollectorLog = stem + ".collector.log"
					run.CaptureFlags = o.captureFlags(arm)
				}
				err := check()
				if err == nil {
					ctx, cancel := context.WithTimeout(context.Background(), o.timeout)
					start := time.Now()
					job := campaignJob{Command: run.Command, Capture: run.Capture, Stdout: run.Stdout, Stderr: run.Stderr, CollectorLog: run.CollectorLog, Flags: run.CaptureFlags, Timeout: o.timeout}
					if profiled && o.optimizer != nil {
						job.SystemInfo = o.optimizer.systemInfo
					}
					var began int64
					if o.optimizer != nil {
						began = optimizerWindowNow()
					}
					err = o.run(ctx, job)
					if began > 0 {
						if ended := optimizerWindowNow(); ended > began {
							run.HostWindow = &cudaprof.IsolationWindow{Domain: optimizerWindowClock, Start: began, End: ended}
						}
					}
					run.WallNanos = time.Since(start).Nanoseconds()
					cancel()
					if err == nil {
						err = check()
					}
				}
				if h, e := campaignHash(run.Stdout); e == nil {
					run.OutputSHA256 = h
					if err == nil && h != expected {
						err = failedCheck("output", errors.New("stdout differs from expected output"))
					}
				} else if err == nil {
					err = e
				}
				mode := 0
				if profiled {
					mode = 1
				}
				walls[pos][mode] = run.WallNanos
				if profiled && err == nil && o.optimizer != nil {
					run.CaptureSHA256, err = campaignHash(run.Capture)
				}
				if profiled && err == nil {
					var m campaignMeasurement
					m, err = o.measure(run.Capture, arm)
					records[pos], run.WindowNanos, run.Iteration = m.Records, m.WindowNanos, m.Iteration
					windows[pos] = run.WindowNanos
				}
				if profiled && err == nil {
					err = o.checkCapture(run.Capture, pre.Revision)
				}
				if profiled {
					if cap, _, readErr := readAlignmentCapture(run.Capture, cudaprof.Limits{}); readErr == nil {
						run.Diagnostic = captureDiagnostic(cap)
						diagnostic.add([]string{"base", "target"}[arm], run.Diagnostic)
						result := captureIsolation(cap)
						run.Isolation = &result
						if gateErr := cudaprof.Require(result, false); gateErr != nil {
							if err == nil {
								err = gateErr
							} else {
								err = fmt.Errorf("%v; %w", err, gateErr)
							}
						}
					}
				}
				if profiled && err == nil && o.optimizer != nil {
					err = checkCampaignFile(run.Capture, run.CaptureSHA256)
				}
				run.Outcome = runOutcome(err)
				if errors.Is(err, errGateIndeterminate) {
					indeterminate = append(indeterminate, fmt.Sprintf("block %d %s: %v", b.Number, run.Arm, err))
				}
				if err != nil {
					run.Failure = err.Error()
					b.Excluded = append(b.Excluded, run.Arm+": "+run.Failure)
				}
				b.Runs = append(b.Runs, run)
				name := []string{"base", "target"}[arm] + map[bool]string{false: "/ordinary", true: "/profiled"}[profiled]
				runs = append(runs, diag.EvidenceRun{Arm: name, Outcome: run.Outcome, Reason: fmt.Sprintf("block %d %s: %s", b.Number, run.Arm, run.Failure)})
			}
		}
		if len(b.Excluded) == 0 && o.shapeGate != "none" {
			for _, pair := range [][2]int{{0, 1}, {3, 2}} {
				err := o.shape(records[pair[0]], records[pair[1]])
				switch {
				case errors.Is(err, errShapeUnqualified):
					b.Excluded = append(b.Excluded, err.Error())
					unqualified = err.Error() + unarmedNVTX(r.NVTX)
				case errors.Is(err, errShapeUnevaluable):
					b.ShapeUnevaluable = append(b.ShapeUnevaluable, err.Error())
					if unevaluated == "" {
						unevaluated = err.Error()
					}
				case err != nil:
					b.Excluded = append(b.Excluded, err.Error())
					failures = append(failures, fmt.Sprintf("block %d: %v", b.Number, err))
				}
			}
		}
		if len(b.Excluded) == 0 {
			if windows[0] <= 0 || windows[3] <= 0 {
				b.Excluded = append(b.Excluded, "empty reference window")
				failures = append(failures, fmt.Sprintf("block %d: empty reference window from runs that passed", b.Number))
			} else {
				effect := (float64(windows[1]-windows[0]) + float64(windows[2]-windows[3])) / float64(windows[0]+windows[3]) * 100
				b.DeviceWindowEffectPct = &effect
				effects = append(effects, effect)
				b.OverheadPct = make([]*float64, 2)
				for arm, positions := range [][2]int{{0, 3}, {1, 2}} {
					ordinary := walls[positions[0]][0] + walls[positions[1]][0]
					profiled := walls[positions[0]][1] + walls[positions[1]][1]
					if ordinary > 0 {
						overhead := float64(profiled-ordinary) / float64(ordinary) * 100
						b.OverheadPct[arm] = &overhead
						name := []string{"base", "target"}[arm]
						overheads[name] = append(overheads[name], overhead)
					}
				}
			}
		}
		for _, run := range b.Runs {
			if run.Isolation != nil && run.Isolation.State == "contaminated" {
				r.Isolation.State = "contaminated"
				r.Isolation.Reasons = append(r.Isolation.Reasons, fmt.Sprintf("block %d arm %s observed contamination; original block excluded", b.Number, run.Arm))
			}
		}
		if len(b.ShapeUnevaluable) > 0 {
			unevaluatedBlocks++
		}
		r.Blocks = append(r.Blocks, b)
		if unqualified != "" {
			stopped = fmt.Sprintf("after block %d of %d", b.Number, o.blocks)
			r.Stopped = stopped + ": " + unqualified
			break
		}
	}
	post := pre.postflight()
	r.Postflight = &post
	for _, c := range post.Changed {
		failures = append(failures, "postflight: "+c)
	}
	effect := diag.Median(effects)
	r.Effect = &effect
	if effect.Status == diag.StatusMeasured {
		v := campaignBootstrap(effects)
		r.Interval = &v
	}
	r.Overhead = map[string]diag.Statistic{}
	for _, arm := range []string{"base", "target"} {
		r.Overhead[arm] = diag.Median(overheads[arm])
	}
	// A stopped campaign is judged on the blocks it ran; Stopped and the
	// verdict's reason say why the rest were not.
	var plan []diag.Planned
	for _, arm := range campaignArms {
		plan = append(plan, diag.Planned{Arm: arm, Runs: 2 * len(r.Blocks)})
	}
	v := judge(plan, runs, failures)
	v.Reasons = append(v.Reasons, indeterminate...)
	switch {
	case unqualified != "":
		v.EvidenceJudgment = v.Unqualify(fmt.Sprintf("%s; campaign stopped %s; -shape-gate=none measures without the gate", unqualified, stopped))
	case o.shapeGate == "none":
		v.EvidenceJudgment = v.Unqualify("shape gate not evaluated (-shape-gate=none): the arms' kernels were not shown to match")
	case unevaluated != "":
		v.EvidenceJudgment = v.Unqualify(fmt.Sprintf("in %d of %d blocks, %s (first: %s)", unevaluatedBlocks, len(r.Blocks), errShapeUnevaluable, unevaluated))
	}
	v.EvidenceJudgment = diagnostic.unqualify(v.EvidenceJudgment)
	r.Diagnostic, r.DiagnosticArms = len(diagnostic) > 0, diagnostic
	r.Verdict = &v
	if err := writeCampaignReport(o.dir, r, stdout); err != nil {
		return err
	}
	fmt.Fprintf(stderr, "device-window effect: %s\n", effect.Format("%+.3f%%"))
	for _, arm := range []string{"base", "target"} {
		fmt.Fprintf(stderr, "%s profile overhead: %s\n", arm, r.Overhead[arm].Format("%+.3f%%"))
	}
	v.write(stderr)
	switch {
	case v.Verdict != diag.Complete:
		return fmt.Errorf("campaign: VERDICT %s; see campaign.json", v.Verdict)
	case effect.Status != diag.StatusMeasured:
		return fmt.Errorf("campaign: device-window effect %s; see campaign.json exclusions", effect.Format(""))
	}
	return nil
}

// unarmedNVTX says which arms could not have NVTX injection armed, a
// cause of a shape gate with nothing to match on.
func unarmedNVTX(nvtx map[string]*nvtxInjection) string {
	var s string
	for _, arm := range []string{"base", "target"} {
		if n := nvtx[arm]; n != nil && n.State != nvtxArmed {
			s += fmt.Sprintf("; %s %s", arm, n)
		}
	}
	return s
}

// campaignArmFlags is the receipt's arm_capture_flags: each arm's own
// flags, nil when neither has any.
func campaignArmFlags(flags [2][]string) map[string][]string {
	if len(flags[0])+len(flags[1]) == 0 {
		return nil
	}
	return map[string][]string{"base": flags[0], "target": flags[1]}
}

// writeCampaignReport writes r to dir/campaign.json and to stdout.
func writeCampaignReport(dir string, r campaignReport, stdout io.Writer) error {
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(dir, "campaign.json"), data, 0600); err != nil {
		return err
	}
	_, err = stdout.Write(data)
	return err
}

func campaignBootstrap(effects []float64) campaignInterval {
	const seed = 1
	rng := rand.New(rand.NewSource(seed))
	med := func(v []float64) float64 {
		slices.Sort(v)
		if len(v)%2 != 0 {
			return v[len(v)/2]
		}
		return (v[len(v)/2-1] + v[len(v)/2]) / 2
	}
	draws := make([]float64, 10000)
	for i := range draws {
		sample := make([]float64, len(effects))
		for j := range sample {
			sample[j] = effects[rng.Intn(len(effects))]
		}
		draws[i] = med(sample)
	}
	slices.Sort(draws)
	return campaignInterval{Blocks: len(effects), Median: med(slices.Clone(effects)), Lower: draws[249], Upper: draws[9749], Seed: seed, Assumption: "conditional percentile block bootstrap; independent exchangeable blocks assumed, exchangeability unverified; launches are not independent samples"}
}

func runCampaignJob(ctx context.Context, job campaignJob) error {
	return runCampaignJobWithCapture(ctx, job, runCapture)
}

func runCampaignJobWithCapture(ctx context.Context, job campaignJob, capture func(context.Context, captureOptions) (captureResult, error)) error {
	out, err := os.OpenFile(job.Stdout, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer out.Close()
	stderr, err := os.OpenFile(job.Stderr, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer stderr.Close()
	if job.Capture == "" {
		cmd := exec.CommandContext(ctx, job.Command[0], job.Command[1:]...)
		cmd.Stdout, cmd.Stderr = out, stderr
		cmd.Stdin = os.Stdin
		cmd.WaitDelay = time.Second
		return cmd.Run()
	}
	log, err := os.OpenFile(job.CollectorLog, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer log.Close()
	opts, err := parseCaptureArgs(append(append(slices.Clone(job.Flags), "-o", job.Capture, "--"), job.Command...))
	if err != nil {
		return err
	}
	opts.Stdout, opts.Stderr, opts.Log, opts.Timeout = out, stderr, log, job.Timeout
	opts.scratch = new(captureScratch)
	opts.deviceStamp = job.SystemInfo
	if opts.StampDevice && opts.deviceStamp == nil {
		opts.deviceStamp, err = singleCaptureDevice()
		if err != nil {
			return fmt.Errorf("stamp campaign device: %w", err)
		}
	}
	result, runErr := capture(ctx, opts)
	if opts.RequireIsolation || opts.IsolationReceipt != "" {
		attachCaptureIsolation(&result, opts.IsolationReceipt)
	}
	budget := captureArtifactBudget{
		FileBytes:            opts.CaptureFileBytes,
		TotalBytes:           opts.CaptureTotalBytes,
		ModuleCodeBudget:     opts.ModuleCodeBudget,
		ModuleCodeMaxEntry:   opts.ModuleCodeMaxEntry,
		ModuleFilter:         opts.ModuleFilter,
		CaptureActiveModules: opts.CaptureActiveModules,
	}
	result.recordLimits(opts.MaxJournalRecords, budget)
	result.keepScratch = opts.KeepScratch
	if _, err := writeCapture(job.Capture, result, budget); err != nil {
		opts.scratch.release(log, "the capture output was not written")
		return err
	}
	keep := ""
	if opts.KeepScratch {
		keep = "--keep-scratch"
	}
	opts.scratch.release(log, keep)
	if runErr != nil {
		return runErr
	}
	if !result.CaptureSuccess {
		return fmt.Errorf("capture unsuccessful: %s: %s", result.Outcome, result.CaptureError)
	}
	if opts.RequireIsolation {
		return cudaprof.Require(*result.Isolation, true)
	}
	return nil
}

// campaignSteadyRecords refuses partially observed work at the selected edges.
// Full containment is required rather than silently dropping or clipping a
// launch whose duration extends beyond the qualified observation window.
func campaignSteadyRecords(records timeline.Records, start, end int64) (timeline.Records, error) {
	if end <= start {
		return records, errors.New("campaign: empty steady window")
	}
	var acts []timeline.Activity
	for i, a := range records.Activities {
		if a.Start < end && a.End > start {
			if a.Start < start || a.End > end {
				return records, fmt.Errorf("campaign: activity %d in journal %q crosses steady window boundary", i, a.Journal)
			}
			acts = append(acts, a)
		}
	}
	if len(acts) == 0 {
		return records, errors.New("campaign: no fully contained steady activities")
	}
	records.Activities = acts
	return records, nil
}
