package main

import (
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestNativeKnobsMatchAgent diffs the CUDAPROF_ variables the agent's
// source names against nativeKnobs. A knob added to the agent and not to the
// table would reach the target from whatever environment the launcher was
// started in, which is what pinning exists to prevent.
func TestNativeKnobsMatchAgent(t *testing.T) {
	src := filepath.Join("..", "..", "..", "internal", "cudainject", "native")
	files, err := filepath.Glob(filepath.Join(src, "*.[ch]"))
	if err != nil || len(files) == 0 {
		t.Fatalf("agent source: %v (%d files)", err, len(files))
	}
	name := regexp.MustCompile(`"(CUDAPROF_[A-Z0-9_]+)"`)
	agent := map[string]bool{}
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range name.FindAllSubmatch(b, -1) {
			if k := string(m[1]); !strings.HasPrefix(k, "CUDAPROF_TEST_") {
				agent[k] = true
			}
		}
	}
	table := map[string]bool{}
	for _, k := range nativeKnobs {
		if table[k.Name] {
			t.Errorf("%s is listed twice", k.Name)
		}
		table[k.Name] = true
		if k.Kind != "launcher" && k.Kind != "budget" && k.Kind != "switch" && k.Kind != "ablation" {
			t.Errorf("%s has kind %q", k.Name, k.Kind)
		}
		if k.Kind == "budget" && k.Default == "" {
			t.Errorf("budget %s has no default", k.Name)
		}
		// Every switch is pinned or refused: none passes an inherited
		// value through. Only HOST_SAMPLE_ROOT may be inherited only unset.
		switch {
		case k.Kind != "switch" && k.Policy != "":
			t.Errorf("%s %s has policy %q", k.Kind, k.Name, k.Policy)
		case k.Kind == "switch" && k.Policy != "pin" && k.Policy != "refuse":
			t.Errorf("switch %s has policy %q, want pin or refuse", k.Name, k.Policy)
		case k.Kind == "switch" && k.Default == "" && k.Name != "CUDAPROF_HOST_SAMPLE_ROOT":
			t.Errorf("switch %s has no default", k.Name)
		}
	}
	for k := range agent {
		if !table[k] {
			t.Errorf("the agent reads %s, which nativeKnobs does not list", k)
		}
	}
	for k := range table {
		if !agent[k] {
			t.Errorf("nativeKnobs lists %s, which the agent does not read", k)
		}
	}
	if len(agent) < 30 {
		t.Errorf("found %d knobs in the agent's source, want 30 or more", len(agent))
	}
}

// inheritedBudgets is a caller's environment that sets every budget to a
// value no launcher default has.
func TestNativeKnobsAblationReceipt(t *testing.T) {
	const knob = "CUDAPROF_ABLATE_GRAPH_TRACE"
	base := []string{knob + "=0"}
	env := pinNativeSwitches(base, nil)
	receipt := nativeKnobReceipt(base, env, nil)
	if got := receipt[knob]; got.Value != "0" || got.Source != "inherited" {
		t.Fatalf("ablation receipt = %+v", got)
	}
	if got := checkNativeKnobs(receipt, []byte(`{"graph_trace_mode":"node"}`)); len(got) != 0 {
		t.Errorf("graph trace ablation reported as a mismatch: %v", got)
	}
}

func inheritedBudgets() []string {
	var env []string
	for _, k := range nativeKnobs {
		if k.Kind == "budget" {
			env = append(env, k.Name+"=7")
		}
	}
	return env
}

// TestLaunchersPinBudgets builds each launcher's environment from a caller's
// that sets every budget, and checks that none of those values reaches the
// target unless a flag gives it, and that the receipt says what each one is
// and where it came from.
func TestLaunchersPinBudgets(t *testing.T) {
	base := inheritedBudgets()
	flags := map[string]string{"CUDAPROF_ARGS_QUEUE": "8", "CUDAPROF_BUFFER_POOL": "4", "CUDAPROF_ARGS_LAUNCH_BYTES": "64", "CUDAPROF_ARGS_TOTAL_BYTES": "4096"}
	type built struct {
		name    string
		env     []string
		receipt map[string]nativeKnobValue
		window  string
		flags   map[string]string
	}
	var arms []built
	for _, set := range []map[string]string{nil, flags} {
		o := captureOptions{Env: base, Budgets: set}
		env := captureEnvironment(o, "session", "dir")
		arms = append(arms, built{"capture", env, nativeKnobReceipt(base, env, flagSources(captureBudgetFlags(o))), "0", set})
		for _, kind := range []string{"record", "stream"} {
			r := rawOptions{kind: kind, windowMS: 1000, modules: "off", args: "off", diagTiming: "off", budgets: set}
			l, err := r.launch(base, "/out", "/agent")
			if err != nil {
				t.Fatal(err)
			}
			env, receipt := l.env, l.knobs
			// record and stream honour an inherited CUDAPROF_WINDOW_MS, as
			// documented; it is the one budget they do.
			arms = append(arms, built{kind, env, receipt, "7", set})
		}
	}
	for _, a := range arms {
		for _, k := range nativeKnobs {
			if k.Kind != "budget" {
				continue
			}
			want, source := k.Default, "default"
			switch v, ok := a.flags[k.Name]; {
			case ok:
				want, source = v, "flag"
			case k.Name == "CUDAPROF_DEVICE_BUFFER_MB":
				want = "32"
			case k.Name == "CUDAPROF_WINDOW_MS":
				want = a.window
				if a.name != "capture" {
					source = "inherited"
				}
			case k.Name == "CUDAPROF_MODULE_FILE_BYTES" && a.name == "capture":
				want = lookupEnv(captureEnvironment(captureOptions{}, "s", "d"), k.Name)
			}
			if got := lookupEnv(a.env, k.Name); got != want {
				t.Errorf("%s: %s = %q, want %q", a.name, k.Name, got, want)
			}
			r := a.receipt[k.Name]
			if r.Value != want || !r.Set || r.Source != source {
				t.Errorf("%s: receipt %s = %+v, want %q from %s", a.name, k.Name, r, want, source)
			}
		}
		if len(a.receipt) != len(nativeKnobs) {
			t.Errorf("%s: receipt has %d knobs, want %d", a.name, len(a.receipt), len(nativeKnobs))
		}
	}
}

// TestCaptureBudgetsReachTheAgent runs the stub agent under capture with
// inherited budgets and checks the agent's own capability record: it ran
// with the defaults, or the flag's value, and the receipt agrees with it.
func TestCaptureBudgetsReachTheAgent(t *testing.T) {
	target := stubAgentTarget(t)
	for _, tc := range []struct {
		name    string
		budgets map[string]string
		queue   string
		pool    string
	}{
		{"inherited", nil, "2048", "64"},
		{"flags", map[string]string{"CUDAPROF_ARGS_QUEUE": "8", "CUDAPROF_BUFFER_POOL": "4"}, "8", "4"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result, err := runCapture(t.Context(), captureOptions{
				command:      []string{target, "args"},
				Env:          append([]string{"PATH=" + os.Getenv("PATH")}, inheritedBudgets()...),
				NoInject:     true,
				Args:         true,
				Budgets:      tc.budgets,
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			})
			if err != nil {
				t.Fatal(err)
			}
			if result.Args == nil {
				t.Fatalf("no args join (capture error %q)", result.CaptureError)
			}
			if p := result.Args.Producer; p == nil || strconv.FormatUint(p.Queue, 10) != tc.queue {
				t.Errorf("producer queue %+v, want %s", p, tc.queue)
			}
			for name, want := range map[string]string{"CUDAPROF_ARGS_QUEUE": tc.queue, "CUDAPROF_BUFFER_POOL": tc.pool} {
				if got := result.NativeKnobs[name].Value; got != want {
					t.Errorf("receipt %s = %q, want %q", name, got, want)
				}
			}
			if len(result.NativeKnobMismatch) != 0 {
				t.Errorf("receipt disagrees with the capability record: %q", result.NativeKnobMismatch)
			}
			// The cross-check is live: the capability record carries the
			// values compared.
			for _, field := range []string{"arg_queue", "buffer_count", "arg_launch_bytes", "arg_total_bytes", "flush_interval_ms", "window_ms", "pc_sampling_period"} {
				if !strings.Contains(string(result.Capability), `"`+field+`":`) {
					t.Errorf("capability record has no %s to check the receipt against", field)
				}
			}
		})
	}
}

// TestRecordBudgetsReachTheAgent runs the stub agent in record's
// environment, built from a caller's that sets every budget, and checks the
// receipt record would write against the journal's capability record.
func TestRecordBudgetsReachTheAgent(t *testing.T) {
	target := stubAgentTarget(t)
	dir := t.TempDir()
	o := rawOptions{kind: "record", windowMS: 1000, modules: "off", args: "on", diagTiming: "off"}
	l, err := o.launch(append(os.Environ(), inheritedBudgets()...), dir, "/agent")
	if err != nil {
		t.Fatal(err)
	}
	env, session, receipt := l.env, l.session, l.knobs
	cmd := exec.Command(target, "args")
	cmd.Env = env
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("stub agent: %v\n%s", err, out)
	}
	journals, _ := filepath.Glob(filepath.Join(dir, "*.journal"))
	nested, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
	journals = append(journals, nested...)
	if len(journals) != 1 {
		t.Fatalf("found journals %q, want one", journals)
	}
	_, state, _, _, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	if bad := checkNativeKnobs(receipt, state.capabilityData); len(bad) != 0 {
		t.Errorf("receipt disagrees with the capability record: %q", bad)
	}
	if !strings.Contains(string(state.capabilityData), `"arg_queue":2048`) {
		t.Errorf("capability record %s: arg_queue is not the default 2048", state.capabilityData)
	}
}

// TestCheckNativeKnobsNamesAMismatch: a budget the agent reports at another
// value than the receipt's is named; one the capability lacks is not.
func TestCheckNativeKnobsNamesAMismatch(t *testing.T) {
	receipt := nativeKnobReceipt(nil, pinNativeBudgets(nil, nil, nil), nil)
	cap := []byte(`{"kind":"capability","arg_queue":2048,"buffer_count":16,"window_ms":0}`)
	bad := checkNativeKnobs(receipt, cap)
	if !slices.Equal(bad, []string{`CUDAPROF_BUFFER_POOL: exported "64", agent reports buffer_count 16`}) {
		t.Errorf("mismatches %q, want only the buffer pool", bad)
	}
}

// TestNativeBudgetDefaultsMatchAgent runs the stub agent with no budget set
// at all and checks that each default the capability record reports is the
// one the launchers export, so that pinning a default changes nothing.
func TestNativeBudgetDefaultsMatchAgent(t *testing.T) {
	target := stubAgentTarget(t)
	dir := t.TempDir()
	const session = "00112233445566778899aabbccddeeff"
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CUDAPROF_") {
			env = append(env, kv)
		}
	}
	cmd := exec.Command(target, "args")
	cmd.Env = append(env, "CUDAPROF_TRANSPORT="+dir, "CUDAPROF_SESSION="+session, "CUDAPROF_ARGS=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("stub agent: %v\n%s", err, out)
	}
	journals, _ := filepath.Glob(filepath.Join(dir, "*.journal"))
	nested, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
	journals = append(journals, nested...)
	if len(journals) != 1 {
		t.Fatalf("found journals %q, want one", journals)
	}
	_, state, _, _, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	receipt := nativeKnobReceipt(nil, append(pinNativeBudgets(nil, nil, nil), "CUDAPROF_ARGS=1"), nil)
	if bad := checkNativeKnobs(receipt, state.capabilityData); len(bad) != 0 {
		t.Errorf("launcher defaults disagree with the agent's: %q", bad)
	}
	compared := 0
	for _, k := range nativeKnobs {
		if k.Kind == "budget" && k.Capability != "" && strings.Contains(string(state.capabilityData), `"`+k.Capability+`":`) {
			compared++
		}
	}
	if compared != 11 {
		t.Errorf("compared %d defaults with the capability record, want 11", compared)
	}
}

// inheritedSwitches is a caller's environment that sets every switch to 7,
// a value none is pinned to or may be inherited at.
func inheritedSwitches(policy string) []string {
	var env []string
	for _, k := range nativeKnobs {
		if k.Kind == "switch" && (policy == "" || k.Policy == policy) {
			env = append(env, k.Name+"=7")
		}
	}
	return env
}

// switchLaunchers builds each launcher's environment and receipt from base,
// or returns the launcher's refusal.
func switchLaunchers(base []string, capture captureOptions) map[string]func() (map[string]nativeKnobValue, []string, error) {
	capture.Env = base
	return map[string]func() (map[string]nativeKnobValue, []string, error){
		"capture": func() (map[string]nativeKnobValue, []string, error) {
			env := captureEnvironment(capture, "session", "dir")
			r := nativeKnobReceipt(base, env, captureKnobSources(capture))
			return r, env, refuseInheritedSwitches(r)
		},
		"record": func() (map[string]nativeKnobValue, []string, error) {
			o := rawOptions{kind: "record", windowMS: 1000, modules: "off", args: "off", diagTiming: "off"}
			l, err := o.launch(base, "/out", "/agent")
			return l.knobs, l.env, err
		},
		"stream": func() (map[string]nativeKnobValue, []string, error) {
			o := rawOptions{kind: "stream", windowMS: 1000, modules: "off", modulesSet: true, args: "off", diagTiming: "off"}
			l, err := o.launch(base, "/out", "/agent")
			return l.knobs, l.env, err
		},
	}
}

// TestLaunchersRefuseInheritedSwitches: with every switch inherited at 7,
// each launcher refuses, naming exactly the refused switches.
func TestLaunchersRefuseInheritedSwitches(t *testing.T) {
	var want []string
	for _, k := range nativeKnobs {
		if k.Policy == "refuse" {
			want = append(want, k.Name+`="7"`)
		}
	}
	if len(want) != 20 {
		t.Fatalf("%d refused switches, want 20", len(want))
	}
	named := regexp.MustCompile(`CUDAPROF_[A-Z_]+="7"`)
	for name, launch := range switchLaunchers(inheritedSwitches(""), captureOptions{}) {
		_, _, err := launch()
		if err == nil {
			t.Errorf("%s accepted inherited switches", name)
			continue
		}
		if got := named.FindAllString(err.Error(), -1); !slices.Equal(got, want) {
			t.Errorf("%s refused %q, want %q", name, got, want)
		}
	}
}

// TestLaunchersPinSwitches: with every pinned switch inherited at 7, each
// launcher runs and exports its own value for each, and the receipt says so.
func TestLaunchersPinSwitches(t *testing.T) {
	for name, launch := range switchLaunchers(inheritedSwitches("pin"), captureOptions{}) {
		r, env, err := launch()
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		pinned := 0
		for _, k := range nativeKnobs {
			if k.Policy != "pin" {
				continue
			}
			pinned++
			want := k.Default
			if name == "capture" && (k.Name == "CUDAPROF_MODULES" || k.Name == "CUDAPROF_SIGTERM_RECHAIN") {
				want = "1"
			}
			if got := lookupEnv(env, k.Name); got != want {
				t.Errorf("%s: %s = %q, want %q", name, k.Name, got, want)
			}
			if v := r[k.Name]; v.Value != want || v.Source != "launcher" || v.Policy != "pin" {
				t.Errorf("%s: receipt %s = %+v, want %q from the launcher, policy pin", name, k.Name, v, want)
			}
		}
		if pinned != 13 {
			t.Errorf("%d pinned switches, want 13", pinned)
		}
	}
}

// TestLaunchersAcceptSwitchDefaultsAndFlags: an inherited switch at its
// Default is accepted and recorded as inherited, and a capture flag that
// sets a refused switch overrides the inherited value.
func TestLaunchersAcceptSwitchDefaultsAndFlags(t *testing.T) {
	var base []string
	for _, k := range nativeKnobs {
		if k.Policy == "refuse" && k.Default != "" {
			base = append(base, k.Name+"="+k.Default)
		}
	}
	for name, launch := range switchLaunchers(base, captureOptions{}) {
		r, _, err := launch()
		if err != nil {
			t.Errorf("%s refused defaults: %v", name, err)
			continue
		}
		for _, k := range nativeKnobs {
			if k.Policy == "refuse" && k.Default != "" {
				if v := r[k.Name]; v.Value != k.Default || v.Source != "inherited" || v.Policy != "refuse" {
					t.Errorf("%s: receipt %s = %+v, want inherited %q", name, k.Name, v, k.Default)
				}
			}
		}
	}
	base = []string{"CUDAPROF_PCSAMPLING=7", "CUDAPROF_GRAPH_LIFECYCLE=7", "CUDAPROF_DEPENDENCIES=7"}
	o, err := parseCaptureArgs([]string{"--pcsampling", "--graph-lifecycle", "--dependencies", "--overhead-counters", "-o", "x", "--", "target"})
	if err != nil {
		t.Fatal(err)
	}
	r, env, err := switchLaunchers(base, o)["capture"]()
	if err != nil {
		t.Fatalf("capture refused switches its flags set: %v", err)
	}
	for _, k := range []string{"CUDAPROF_PCSAMPLING", "CUDAPROF_GRAPH_LIFECYCLE", "CUDAPROF_DEPENDENCIES", "CUDAPROF_OVERHEAD_COUNTERS"} {
		if lookupEnv(env, k) != "1" || r[k].Source != "flag" {
			t.Errorf("%s = %q, receipt %+v; want 1 from the flag", k, lookupEnv(env, k), r[k])
		}
	}
}

// TestNativeSwitchDefaultsMatchAgent runs the stub agent with every switch
// unset and again with every switch at its Default, and checks that the two
// capability records are identical: each Default is a value the agent
// treats as unset, so accepting or pinning it changes nothing.
func TestNativeSwitchDefaultsMatchAgent(t *testing.T) {
	target := stubAgentTarget(t)
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CUDAPROF_") {
			env = append(env, kv)
		}
	}
	var defaults []string
	for _, k := range nativeKnobs {
		if k.Kind == "switch" && k.Default != "" {
			defaults = append(defaults, k.Name+"="+k.Default)
		}
	}
	if len(defaults) != 32 {
		t.Fatalf("%d switch defaults, want 32", len(defaults))
	}
	capability := func(extra []string) map[string]any {
		dir := t.TempDir()
		const session = "00112233445566778899aabbccddeeff"
		cmd := exec.Command(target, "args")
		cmd.Env = append(append(slices.Clone(env), "CUDAPROF_TRANSPORT="+dir, "CUDAPROF_SESSION="+session), extra...)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("stub agent: %v\n%s", err, out)
		}
		journals, _ := filepath.Glob(filepath.Join(dir, "*.journal"))
		nested, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
		journals = append(journals, nested...)
		if len(journals) != 1 {
			t.Fatalf("found journals %q, want one", journals)
		}
		_, state, _, _, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(state.capabilityData, &m); err != nil {
			t.Fatal(err)
		}
		return m
	}
	unset, set := capability(nil), capability(defaults)
	if len(unset) < 40 {
		t.Fatalf("capability record has %d fields", len(unset))
	}
	for k, v := range unset {
		if !reflect.DeepEqual(set[k], v) {
			t.Errorf("capability %s: %v unset, %v with every switch at its default", k, v, set[k])
		}
	}
	for k := range set {
		if _, ok := unset[k]; !ok {
			t.Errorf("capability %s appears only with every switch at its default", k)
		}
	}
}

func TestNativeKnobsGraphActivityFlags(t *testing.T) {
	argv := []string{"--markers", "--driver-activity", "-o", "x", "--", "target"}
	o, err := parseCaptureArgs(argv)
	if err != nil {
		t.Fatal(err)
	}
	receipt, env, err := switchLaunchers(nil, o)["capture"]()
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"CUDAPROF_MARKERS", "CUDAPROF_DRIVER_ACTIVITY"} {
		if lookupEnv(env, k) != "1" || receipt[k].Source != "flag" {
			t.Errorf("capture: %s = %q with receipt %+v", k, lookupEnv(env, k), receipt[k])
		}
	}
	for _, tt := range []struct{ kind, endpoint string }{{"record", "--dir"}, {"stream", "--socket"}} {
		raw, err := parseRawArgs(tt.kind, []string{tt.endpoint, "out", "-inject", "agent.so", "--markers", "--driver-activity", "--", "target"})
		if err != nil {
			t.Fatal(err)
		}
		launch, err := raw.launch(nil, "out", "agent.so")
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range []string{"CUDAPROF_MARKERS", "CUDAPROF_DRIVER_ACTIVITY"} {
			if lookupEnv(launch.env, k) != "1" || launch.knobs[k].Source != "flag" {
				t.Errorf("%s: %s = %q with receipt %+v", tt.kind, k, lookupEnv(launch.env, k), launch.knobs[k])
			}
		}
	}
}
