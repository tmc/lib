package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// switchOn is, for every switch with a capability field, a value the agent
// takes as asked for.
var switchOn = map[string]string{
	"CUDAPROF_API_CALLBACKS": "all",
	"CUDAPROF_API_RECORDS":   "all",
	"CUDAPROF_ARGS":          "1",
	"CUDAPROF_CAPTURE_RANGE": "cudaProfilerApi",
	"CUDAPROF_CRASH_TRACE":   "4",
	"CUDAPROF_DEPENDENCIES":  "1",
	"CUDAPROF_DIAG_TIMING":   "1",
	"CUDAPROF_DORMANT":       "1",
	"CUDAPROF_FINALIZE":      "profiler-stop",
	// A file that never appears: the switch is the watcher, not a finalize.
	"CUDAPROF_FINALIZE_REQUEST": "/nonexistent/finalize.request",
	"CUDAPROF_GEMMS":            "1",
	"CUDAPROF_GRAPH_LIFECYCLE":  "1",
	"CUDAPROF_GRAPH_TRACE":      "node",
	"CUDAPROF_HOST_SAMPLE":      "10",
	"CUDAPROF_HW_TRACE":         "1",
	"CUDAPROF_MEMORY_POLICY":    "1",
	"CUDAPROF_MEMORY_TIMELINE":  "1",
	"CUDAPROF_MEMSETS":          "1",
	"CUDAPROF_MODULES":          "1",
	"CUDAPROF_PCSAMPLING":       "1",
	"CUDAPROF_PM_SAMPLING":      "1",
	"CUDAPROF_UNIFIED_MEMORY":   "1",
}

// TestCheckNativeKnobsSwitches: a switch the capability record reports
// taken otherwise than the receipt's value asks is named, whichever way
// it differs; one that agrees is not.
func TestCheckNativeKnobsSwitches(t *testing.T) {
	off := map[string]any{
		"api_callback_mode": "off", "api_record_mode": "referenced", "arg_capture": "off", "capture_range": "none", "crash_trace": "off",
		"dependencies": "off", "diag_timing": "off", "dormant": "off", "finalize": "exit", "finalize_request": false, "gemms": "off", "graph_lifecycle": "off",
		"graph_trace_mode": "graph", "host_sample": "off", "hw_trace_requested": false, "memory_policy": map[string]any{"requested": false}, "memory_timeline": map[string]any{"requested": false},
		"memsets_requested": false, "modules": "off", "pc_sampling": "off", "pm_sampling": "off", "unified_memory": map[string]any{"requested": false},
	}
	on := map[string]any{
		"CUDAPROF_API_CALLBACKS": "all", "CUDAPROF_API_RECORDS": "all", "CUDAPROF_ARGS": "collected", "CUDAPROF_CAPTURE_RANGE": "cudaProfilerApi",
		"CUDAPROF_CRASH_TRACE": "armed", "CUDAPROF_DEPENDENCIES": "requested_unavailable", "CUDAPROF_DIAG_TIMING": "on", "CUDAPROF_DORMANT": "armed",
		"CUDAPROF_FINALIZE": "profiler-stop", "CUDAPROF_FINALIZE_REQUEST": true, "CUDAPROF_GEMMS": "requested", "CUDAPROF_GRAPH_LIFECYCLE": "collected",
		"CUDAPROF_GRAPH_TRACE": "node", "CUDAPROF_HOST_SAMPLE": "sampling", "CUDAPROF_HW_TRACE": true, "CUDAPROF_MEMORY_POLICY": true, "CUDAPROF_MEMORY_TIMELINE": true,
		"CUDAPROF_MEMSETS": true, "CUDAPROF_MODULES": "collected", "CUDAPROF_PCSAMPLING": "requested", "CUDAPROF_PM_SAMPLING": "requested", "CUDAPROF_UNIFIED_MEMORY": true,
	}
	if len(on) != len(switchOn) {
		t.Fatalf("%d switches here, %d in switchOn", len(on), len(switchOn))
	}
	capability := func(name string) []byte {
		c := map[string]any{}
		for k, v := range off {
			c[k] = v
		}
		if name != "" {
			k := knobNamed(t, name)
			field, nested, _ := strings.Cut(k.Capability, ".")
			if nested != "" {
				c[field] = map[string]any{nested: on[name]}
			} else {
				c[field] = on[name]
			}
		}
		b, err := json.Marshal(c)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	defaults := nativeKnobReceipt(nil, pinNativeSwitches(nil, nil), nil)
	if bad := checkNativeKnobs(defaults, capability("")); len(bad) != 0 {
		t.Fatalf("every switch off: mismatches %q", bad)
	}
	checked := 0
	for _, k := range nativeKnobs {
		if k.Kind != "switch" || k.Capability == "" {
			continue
		}
		checked++
		t.Run(k.Name, func(t *testing.T) {
			asked := nativeKnobReceipt(nil, pinNativeSwitches([]string{k.Name + "=" + switchOn[k.Name]}, map[string]string{k.Name: switchOn[k.Name]}), nil)
			if bad := checkNativeKnobs(asked, capability(k.Name)); len(bad) != 0 {
				t.Errorf("asked and taken: mismatches %q", bad)
			}
			// Taken behind the launcher's back.
			bad := checkNativeKnobs(defaults, capability(k.Name))
			if len(bad) != 1 || !strings.HasPrefix(bad[0], k.Name+": ") {
				t.Errorf("taken, not exported: mismatches %q, want only %s", bad, k.Name)
			}
			// Exported and not taken.
			bad = checkNativeKnobs(asked, capability(""))
			if len(bad) != 1 || !strings.HasPrefix(bad[0], k.Name+": ") {
				t.Errorf("exported, not taken: mismatches %q, want only %s", bad, k.Name)
			}
		})
	}
	if checked != len(switchOn) {
		t.Errorf("checked %d switches, want %d", checked, len(switchOn))
	}
}

func knobNamed(t *testing.T, name string) nativeKnob {
	t.Helper()
	for _, k := range nativeKnobs {
		if k.Name == name {
			return k
		}
	}
	t.Fatalf("no knob %s", name)
	return nativeKnob{}
}

// TestNativeSwitchRulesMatchAgent runs the stub agent with every switch
// unset, then with each switch that has a capability field set to a value
// the agent takes, and checks the rules in nativeKnobs against the agent's
// own capability record: unset agrees with a receipt of defaults, and each
// switch set agrees with a receipt that says so and is named by one that
// does not. The agent is the oracle, so a rule that misreads its parse
// fails here.
func TestNativeSwitchRulesMatchAgent(t *testing.T) {
	target := stubAgentTarget(t)
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CUDAPROF_") {
			env = append(env, kv)
		}
	}
	capability := func(extra ...string) json.RawMessage {
		dir := t.TempDir()
		const session = "00112233445566778899aabbccddeeff"
		cmd := exec.Command(target, "args")
		cmd.Env = append(append(slices.Clone(env), "CUDAPROF_TRANSPORT="+dir, "CUDAPROF_SESSION="+session), extra...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("stub agent with %q: %v\n%s", extra, err, out)
		}
		journals, _ := filepath.Glob(filepath.Join(dir, "*.journal"))
		nested, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
		journals = append(journals, nested...)
		if len(journals) != 1 {
			t.Fatalf("found journals %q, want one", journals)
		}
		// A switch such as FINALIZE=profiler-stop leaves the journal
		// unfinalized; the capability record is written at start.
		_, state, _, _, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
		if len(state.capabilityData) == 0 {
			t.Fatalf("stub agent with %q: no capability record (%v)", extra, err)
		}
		return state.capabilityData
	}
	unset := capability()
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(unset, &fields); err != nil {
		t.Fatal(err)
	}
	// The stub runs with no budget set, at the agent's defaults, which are
	// the launchers'.
	defaults := nativeKnobReceipt(nil, pinNativeBudgets(pinNativeSwitches(nil, nil), nil, nil), nil)
	if bad := checkNativeKnobs(defaults, unset); len(bad) != 0 {
		t.Errorf("every switch unset: mismatches %q", bad)
	}
	for _, k := range nativeKnobs {
		if k.Kind != "switch" || k.Capability == "" {
			continue
		}
		// The check skips a field the record lacks, so a misspelled one
		// would check nothing.
		if _, ok := capabilityField(fields, k.Capability); !ok {
			t.Errorf("%s: capability record has no %s", k.Name, k.Capability)
		}
		v, ok := switchOn[k.Name]
		if !ok {
			t.Errorf("%s: no value to turn it on", k.Name)
			continue
		}
		t.Run(k.Name, func(t *testing.T) {
			extra := []string{k.Name + "=" + v}
			if k.Name == "CUDAPROF_CAPTURE_RANGE" {
				// Capture-range gating defaults dormant mode ON unless CUDAPROF_DORMANT=0;
				// pass CUDAPROF_DORMANT=0 here to isolate the capture_range switch.
				extra = append(extra, "CUDAPROF_DORMANT=0")
			}
			c := capability(extra...)
			asked := nativeKnobReceipt(nil, pinNativeBudgets(pinNativeSwitches([]string{k.Name + "=" + v}, map[string]string{k.Name: v}), nil, nil), nil)
			if bad := checkNativeKnobs(asked, c); len(bad) != 0 {
				t.Errorf("exported and taken: mismatches %q", bad)
			}
			bad := checkNativeKnobs(defaults, c)
			if len(bad) != 1 || !strings.HasPrefix(bad[0], k.Name+": ") {
				t.Errorf("taken behind the launcher: mismatches %q, want only %s", bad, k.Name)
			}
		})
	}
}

// step7Arm is one arm of the GB10 step 7 smoke's campaign: the receipt
// capture exported and the capability record the agent wrote.
type step7Arm struct {
	Knobs      map[string]nativeKnobValue `json:"native_knobs"`
	Mismatch   []string                   `json:"native_knob_mismatch"`
	Capability json.RawMessage            `json:"capability"`
}

func readStep7Arms(t *testing.T) map[string]step7Arm {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "step7-gb10-switch.json"))
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		Arms map[string]step7Arm `json:"arms"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	return f.Arms
}

// TestStep7SmokeArgsArm replays the GB10 smoke's receipts. Its target
// command was "env CUDAPROF_ARGS=1 python3 ...": capture exported ARGS=0,
// the agent collected arguments, and the receipt's mismatch list, which
// compared budgets alone, was empty. The check names ARGS now, and the
// base arm, run without the env prefix, still passes.
func TestStep7SmokeArgsArm(t *testing.T) {
	arms := readStep7Arms(t)
	base, target := arms["base"], arms["target"]
	if len(target.Mismatch) != 0 || target.Knobs["CUDAPROF_ARGS"].Value != "0" {
		t.Fatalf("fixture: target mismatch %q, ARGS %+v", target.Mismatch, target.Knobs["CUDAPROF_ARGS"])
	}
	if bad := checkNativeKnobs(base.Knobs, base.Capability); len(bad) != 0 {
		t.Errorf("base arm: mismatches %q", bad)
	}
	bad := checkNativeKnobs(target.Knobs, target.Capability)
	if want := []string{`CUDAPROF_ARGS: exported "0", agent reports arg_capture "collected"`}; !slices.Equal(bad, want) {
		t.Errorf("target arm: mismatches %q, want %q", bad, want)
	}
	for arm, a := range arms {
		cap := statusCapture(t, map[string]any{"capability": a.Capability, "native_knobs": a.Knobs})
		err := captureHarnessCheck(cap, "61aa086c017d")
		switch {
		case arm == "base" && err != nil:
			t.Errorf("base: %v", err)
		case arm == "target" && (runOutcome(err) != diag.Failed || !strings.Contains(err.Error(), "CUDAPROF_ARGS")):
			t.Errorf("target: %v, want a failed check naming CUDAPROF_ARGS", err)
		}
	}
}

var (
	revisionStubOnce sync.Once
	revisionStubPath string
	revisionStubErr  error
)

// revisionStubTarget is stubAgentTarget built with testRevision's first
// nine digits as its agent revision, so its captures pass the harness's
// revision check.
func revisionStubTarget(t *testing.T) string {
	t.Helper()
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "cc"
	}
	if _, err := exec.LookPath(cc); err != nil {
		t.Skipf("no C toolchain: %v", err)
	}
	revisionStubOnce.Do(func() {
		dir, err := os.MkdirTemp("", "cudaprof-revision-stub")
		if err != nil {
			revisionStubErr = err
			return
		}
		src := filepath.Join("..", "..", "..", "internal", "cudainject", "native")
		revisionStubPath = filepath.Join(dir, "cupti-agent-control")
		ctx := testdeadline.Context(t)
		out, err := testdeadline.Command(ctx, cc, "-std=c11", "-rdynamic", "-I", filepath.Join(src, "testcupti"),
			"-DCUDAPROF_TEST_HARNESS=1", `-DCUDAPROF_AGENT_REVISION="`+testRevision[:9]+`"`,
			filepath.Join(src, "cupti_agent.c"), filepath.Join(src, "testcupti", "stubcupti.c"), filepath.Join(src, "cupti_agent_control.c"),
			"-o", revisionStubPath, "-lpthread").CombinedOutput()
		if err != nil {
			revisionStubErr = fmt.Errorf("%w\n%s", testdeadline.Err(ctx, err), out)
		}
	})
	if revisionStubErr != nil {
		t.Fatalf("build stub agent: %v", revisionStubErr)
	}
	return revisionStubPath
}

// stubCampaign is a campaign over the stub agent: every profiled run is a
// real capture of the stub's args scenario under the arm's capture flags,
// checked by the real harness check. The stub's own stdout is replaced by
// the expected output, and the iteration gate by a constant window: the
// subject is which switches each arm's agent took.
func stubCampaign(t *testing.T, base, target []string) (*campaignOptions, map[string][][]string) {
	t.Helper()
	stub := revisionStubTarget(t)
	o := testCampaignOptions(t)
	o.blocks = 3
	for i, cmd := range [][]string{base, target} {
		o.commands[i] = append(slices.Clone(cmd), stub, "args")
	}
	o.harness = testHarness(t, o.agent, o.self, stub, o.commands[1][0])
	o.manifest = o.harness.manifest
	o.flags = []string{"--no-inject"}
	flags := map[string][][]string{}
	write := o.run
	o.run = func(ctx context.Context, job campaignJob) error {
		if job.Capture == "" {
			return write(ctx, job)
		}
		// The stem names the ABBA position: C1 and C2 run the base, G1
		// and G2 the target.
		arm := "base"
		if strings.Contains(filepath.Base(job.Capture), "-G") {
			arm = "target"
		}
		flags[arm] = append(flags[arm], job.Flags)
		if err := runCampaignJob(ctx, job); err != nil {
			return err
		}
		return os.WriteFile(job.Stdout, []byte("expected\n"), 0600)
	}
	o.checkCapture = func(path, revision string) error {
		cap, _, err := readAlignmentCapture(path, cudaprof.Limits{})
		if err != nil {
			return err
		}
		return captureHarnessCheck(cap, revision)
	}
	o.measure = func(string, int) (campaignMeasurement, error) { return campaignMeasurement{WindowNanos: 100}, nil }
	return o, flags
}

// captureArgCapture reads a capture's capability arg_capture.
func captureArgCapture(t *testing.T, path string) string {
	t.Helper()
	cap, _, err := readAlignmentCapture(path, cudaprof.Limits{})
	if err != nil {
		t.Fatal(err)
	}
	var s struct {
		Status struct {
			Capability struct {
				ArgCapture string `json:"arg_capture"`
			} `json:"capability"`
		} `json:"status"`
	}
	if err := json.Unmarshal(cap.Files["capture-status.json"], &s); err != nil {
		t.Fatal(err)
	}
	return s.Status.Capability.ArgCapture
}

// TestCampaignArmSetsSwitchBehindTheLauncher replays the step 7 smoke on
// the stub agent: the target arm's command sets CUDAPROF_ARGS=1 through
// env, after capture exported 0. Every target capture fails its check,
// naming ARGS, and the campaign's verdict is FAIL; the base arm passes.
func TestCampaignArmSetsSwitchBehindTheLauncher(t *testing.T) {
	o, _ := stubCampaign(t, nil, []string{"/usr/bin/env", "CUDAPROF_ARGS=1"})
	if err := runCampaign(o, &strings.Builder{}, &strings.Builder{}); err == nil {
		t.Fatal("campaign passed an arm that set a switch behind the launcher")
	}
	r := readCampaignReport(t, o)
	if r.Verdict == nil || r.Verdict.Verdict != diag.Fail {
		t.Fatalf("verdict %+v, want FAIL", r.Verdict)
	}
	for _, a := range r.Verdict.Arms {
		want := armWant{got: 6}
		if a.Arm == "target/profiled" {
			want = armWant{failed: 6}
		}
		if a.Got != want.got || a.Failed != want.failed || a.Errored != 0 {
			t.Errorf("arm %+v, want got %d failed %d", a, want.got, want.failed)
		}
	}
	for _, b := range r.Blocks {
		for _, run := range b.Runs {
			if !run.Profiled || run.Arm[0] != 'G' {
				continue
			}
			if !strings.Contains(run.Failure, `CUDAPROF_ARGS: exported "0", agent reports arg_capture "collected"`) {
				t.Errorf("block %d %s: failure %q, want it to name CUDAPROF_ARGS", b.Number, run.Arm, run.Failure)
			}
			// The capture's own status says so too, for a reader of the
			// capture without the campaign.
			cap, _, err := readAlignmentCapture(run.Capture, cudaprof.Limits{})
			if err != nil {
				t.Fatal(err)
			}
			var s struct {
				Status struct {
					Mismatch []string `json:"native_knob_mismatch"`
				} `json:"status"`
			}
			if err := json.Unmarshal(cap.Files["capture-status.json"], &s); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(s.Status.Mismatch, []string{`CUDAPROF_ARGS: exported "0", agent reports arg_capture "collected"`}) {
				t.Errorf("block %d %s: capture native_knob_mismatch %q", b.Number, run.Arm, s.Status.Mismatch)
			}
		}
	}
	if k := r.NativeKnobs["target"]["CUDAPROF_ARGS"]; k.Value != "0" {
		t.Errorf("receipt target ARGS %+v: the launcher exported 0", k)
	}
}

// armWant is an arm's expected passed and failed run counts.
type armWant struct{ got, failed int }

// TestCampaignPerArmArgs: -target-capture-flags --args makes args-on the
// target's own configuration. The target's captures are taken with --args
// and its agent collects arguments, the base's are taken without and its
// agent does not, the receipt says so per arm, and the verdict is
// COMPLETE.
func TestCampaignPerArmArgs(t *testing.T) {
	o, flags := stubCampaign(t, nil, nil)
	o.blocks = 6
	o.armFlags[1] = []string{"--args"}
	var stderr strings.Builder
	if err := runCampaign(o, &strings.Builder{}, &stderr); err != nil {
		t.Fatalf("%v\n%s", err, stderr.String())
	}
	r := readCampaignReport(t, o)
	if r.Verdict == nil || r.Verdict.Verdict != diag.Complete {
		t.Fatalf("verdict %+v, want COMPLETE", r.Verdict)
	}
	for arm, want := range map[string][]string{"base": {"--no-inject"}, "target": {"--no-inject", "--args"}} {
		if len(flags[arm]) != 12 {
			t.Errorf("%s: %d profiled runs, want 12", arm, len(flags[arm]))
		}
		for _, f := range flags[arm] {
			if !slices.Equal(f, want) {
				t.Errorf("%s captured with %q, want %q", arm, f, want)
			}
		}
	}
	if k := r.NativeKnobs["target"]["CUDAPROF_ARGS"]; k.Value != "1" || k.Source != "launcher" {
		t.Errorf("receipt target ARGS %+v, want 1 from the launcher", k)
	}
	if k := r.NativeKnobs["base"]["CUDAPROF_ARGS"]; k.Value != "0" {
		t.Errorf("receipt base ARGS %+v, want 0", k)
	}
	if !slices.Equal(r.ArmCaptureFlags["target"], []string{"--args"}) || len(r.ArmCaptureFlags["base"]) != 0 {
		t.Errorf("arm_capture_flags %q", r.ArmCaptureFlags)
	}
	for _, b := range r.Blocks {
		for _, run := range b.Runs {
			if !run.Profiled {
				continue
			}
			want, wantFlags := "off", []string{"--no-inject"}
			if run.Arm[0] == 'G' {
				want, wantFlags = "collected", []string{"--no-inject", "--args"}
			}
			if got := captureArgCapture(t, run.Capture); got != want {
				t.Errorf("block %d %s: agent arg_capture %q, want %q", b.Number, run.Arm, got, want)
			}
			if !slices.Equal(run.CaptureFlags, wantFlags) {
				t.Errorf("block %d %s: receipt capture_flags %q, want %q", b.Number, run.Arm, run.CaptureFlags, wantFlags)
			}
		}
	}
}

// TestParseCampaignArmFlags: each arm's flags follow the shared ones, and
// a flag campaign manages is refused there too.
func TestParseCampaignArmFlags(t *testing.T) {
	o := testCampaignOptions(t)
	args := []string{"-o", filepath.Join(t.TempDir(), "run"), "-manifest", o.manifest, "-base", "true", "-target", "true", "-expected-output", o.expected, "-stamp-file", "source=" + o.expected, "-stamp-file", "input=" + o.expected, "-iteration-marker", "boundary", "-base-expect-markers", "3", "-target-expect-markers", "3", "-skip-iterations", "0"}
	parsed, err := parseCampaignArgs(append(slices.Clone(args), "-target-capture-flags", "--args --args-queue 8", "--", "--inject", o.expected), &strings.Builder{})
	if err != nil {
		t.Fatal(err)
	}
	if parsed.shapeGate != "nvtx" {
		t.Errorf("default shape gate %q, want nvtx", parsed.shapeGate)
	}
	if parsed.domain != "launch" {
		t.Errorf("default domain %q, want launch: driver or runtime alone links only part of a PyTorch step", parsed.domain)
	}
	if !slices.Equal(parsed.captureFlags(0), []string{"--inject", o.expected}) || !slices.Equal(parsed.captureFlags(1), []string{"--inject", o.expected, "--args", "--args-queue", "8"}) {
		t.Errorf("flags base %q target %q", parsed.captureFlags(0), parsed.captureFlags(1))
	}
	for _, bad := range [][]string{
		{"-base-capture-flags", "-o x", "--", "--inject", o.expected},
		{"-target-capture-flags", "--inject " + o.self, "--", "--inject", o.expected},
		{"-target-capture-flags", "--nope", "--", "--inject", o.expected},
		{"-shape-gate", "auto", "--", "--inject", o.expected},
		{"-domain", "either", "--", "--inject", o.expected},
	} {
		if _, err := parseCampaignArgs(append(slices.Clone(args), bad...), &strings.Builder{}); err == nil {
			t.Errorf("accepted %q", bad)
		}
	}
}

// TestRunABPerArmFlags: ab captures the base and the control with the
// base's flags and the target with the target's.
func TestRunABPerArmFlags(t *testing.T) {
	dir := t.TempDir()
	var seen []string
	opts := testABOptions(t, "-o", dir, "-base", "spin 1000 2522 50", "-target", "spin 1000 2522 50", "-control", "-target-capture-flags", "--args")
	capture := fakeABCapture(t, &seen)
	got := map[string][]string{}
	opts.capture = func(flags []string, out, log string, command []string) error {
		got[strings.TrimSuffix(filepath.Base(out), ".pprof")] = flags
		return capture(flags, out, log, command)
	}
	if err := runAB(opts, &strings.Builder{}, &strings.Builder{}); err != nil {
		t.Fatal(err)
	}
	shared := opts.captureFlags
	want := map[string][]string{"base": shared, "control": shared, "target": append(slices.Clone(shared), "--args")}
	for arm, w := range want {
		if !slices.Equal(got[arm], w) {
			t.Errorf("%s captured with %q, want %q", arm, got[arm], w)
		}
	}
	data, err := os.ReadFile(filepath.Join(dir, "ab.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rep abReport
	if err := json.Unmarshal(data, &rep); err != nil {
		t.Fatal(err)
	}
	if k := rep.NativeKnobs["target"]["CUDAPROF_ARGS"]; k.Value != "1" {
		t.Errorf("receipt target ARGS %+v, want 1", k)
	}
	if k := rep.NativeKnobs["base"]["CUDAPROF_ARGS"]; k.Value != "0" {
		t.Errorf("receipt base ARGS %+v, want 0", k)
	}
	for _, r := range rep.Runs {
		if !slices.Equal(r.CaptureFlags, want[r.Arm]) {
			t.Errorf("receipt %s capture_flags %q, want %q", r.Arm, r.CaptureFlags, want[r.Arm])
		}
	}
}
