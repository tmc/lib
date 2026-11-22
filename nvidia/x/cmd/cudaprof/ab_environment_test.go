package main

import (
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// fakeABObserver is a scripted armObserver. With nothing set, every arm has
// two process samples, no foreign process and five clock samples at one SM
// clock with full coverage, so the environment is clear.
type fakeABObserver struct {
	// startErr is Start's error by arm. A *telemetry.ContendedError's
	// processes are in the arm's check, and any other error leaves its
	// process list unread, as with a real observer.
	startErr map[string]error
	// mhz is the SM clock Clocks fills in, by arm.
	mhz map[string]uint64

	arm     string
	started []string
	windows map[string][2]int64 // the bounds Clocks was given, by arm
	closed  int
}

func (o *fakeABObserver) Now() int64 { return 0 }

func (o *fakeABObserver) Start(arm string) error {
	o.arm = arm
	o.started = append(o.started, arm)
	return o.startErr[arm]
}

func (o *fakeABObserver) Finish(start, end int64) telemetry.ArmCheck {
	c := telemetry.ArmCheck{
		Arm: o.arm, ProcessSamples: 2,
		ClockSamples: 5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040,
	}
	var contended *telemetry.ContendedError
	switch err := o.startErr[o.arm]; {
	case errors.As(err, &contended):
		c.Foreign = contended.Processes
	case err != nil:
		c.ProcessSamples = 1
		c.Unread = []string{"compute_processes: " + err.Error()}
	}
	return c
}

func (o *fakeABObserver) Clocks(c *telemetry.ArmCheck, start, end int64) {
	if o.windows == nil {
		o.windows = map[string][2]int64{}
	}
	o.windows[c.Arm] = [2]int64{start, end}
	if mhz := o.mhz[c.Arm]; mhz != 0 {
		c.SMClockMinMHz, c.SMClockMaxMHz, c.SMClockMeanMHz = mhz, mhz, float64(mhz)
	}
}

func (o *fakeABObserver) Close() error {
	o.closed++
	return nil
}

// runABObserved runs an A/B of a 1000 ns base and a 900 ns target under
// obs and returns its error, the captures taken and the saved report.
func runABObserved(t *testing.T, obs *fakeABObserver, edit func(*abOptions)) (error, []string, *abReport) {
	t.Helper()
	dir := t.TempDir()
	var seen []string
	opts := testABOptions(t, "-o", dir, "-base", "spin 1000 2522 50", "-target", "spin 900 2522 50")
	opts.capture = fakeABCapture(t, &seen)
	opts.observe = func() (armObserver, error) { return obs, nil }
	if edit != nil {
		edit(opts)
	}
	err := runAB(opts, io.Discard, io.Discard)
	var rep abReport
	data, rerr := os.ReadFile(filepath.Join(dir, "ab.json"))
	if rerr != nil {
		return err, seen, nil
	}
	if err := json.Unmarshal(data, &rep); err != nil {
		t.Fatalf("ab.json: %v", err)
	}
	return err, seen, &rep
}

func environmentKinds(rep *abReport) []string {
	kinds := []string{}
	for _, r := range rep.Environment.Reasons {
		kinds = append(kinds, r.Kind)
	}
	return kinds
}

func TestABEnvironmentClear(t *testing.T) {
	obs := &fakeABObserver{}
	err, seen, rep := runABObserved(t, obs, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"base.pprof", "target.pprof"}; !reflect.DeepEqual(seen, want) || !reflect.DeepEqual(obs.started, []string{armBase, armTarget}) {
		t.Errorf("captured %v after starting %v, want %v after base and target", seen, obs.started, want)
	}
	if rep.Environment == nil || rep.Environment.State != telemetry.EnvironmentClear || len(rep.Environment.Arms) != 2 {
		t.Errorf("environment = %+v, want clear over two arms", rep.Environment)
	}
	// fakeABCapture's phase receipt runs from 1000 to 1000+N+100.
	if want := map[string][2]int64{armBase: {1000, 2100}, armTarget: {1000, 2000}}; !reflect.DeepEqual(obs.windows, want) {
		t.Errorf("Clocks windows = %v, want the phase receipts' %v", obs.windows, want)
	}
	if obs.closed != 1 {
		t.Errorf("observer closed %d times, want 1", obs.closed)
	}
	text, err := os.ReadFile(filepath.Join(rep.Dir, "ab.txt"))
	if err != nil || !strings.Contains(string(text), "\nenvironment: clear\n") {
		t.Errorf("ab.txt lacks the environment line (%v):\n%s", err, text)
	}
}

func TestABRefusesContendedArm(t *testing.T) {
	contended := &telemetry.ContendedError{Arm: armTarget, Processes: []telemetry.DeviceProcess{{PID: 4242}}}
	obs := &fakeABObserver{startErr: map[string]error{armTarget: contended}}
	err, seen, rep := runABObserved(t, obs, nil)
	if err == nil || !strings.Contains(err.Error(), "ab: before target: arm target: foreign process 4242 on the device") {
		t.Errorf("err = %v, want the target refused before its capture", err)
	}
	if want := []string{"base.pprof"}; !reflect.DeepEqual(seen, want) {
		t.Errorf("captured %v, want %v: the target must not run on a contended device", seen, want)
	}
	if rep.Environment.State != telemetry.EnvironmentVoid || !reflect.DeepEqual(environmentKinds(rep), []string{telemetry.EnvForeignProcess}) {
		t.Errorf("environment = %+v, want void for the foreign process", rep.Environment)
	}
	if rep.Verdict == nil || rep.Verdict.Verdict == diag.Complete {
		t.Errorf("verdict = %+v, want anything but COMPLETE", rep.Verdict)
	}

	// Allowed, the arm runs and the A/B is judged, with the environment
	// still void in the report.
	obs = &fakeABObserver{startErr: map[string]error{armTarget: contended}}
	err, seen, rep = runABObserved(t, obs, func(opts *abOptions) { opts.allowVoid = true })
	if err != nil {
		t.Errorf("with -allow-void-environment: %v", err)
	}
	if len(seen) != 2 || rep.Environment.State != telemetry.EnvironmentVoid {
		t.Errorf("with -allow-void-environment: captured %v, environment %s; want both arms and void", seen, rep.Environment.State)
	}
}

func TestABVoidsOnClockDrift(t *testing.T) {
	drift := func() *fakeABObserver {
		return &fakeABObserver{mhz: map[string]uint64{armBase: 2040, armTarget: 1900}}
	}
	obs := drift()
	err, seen, rep := runABObserved(t, obs, nil)
	if err == nil || !strings.Contains(err.Error(), "VERDICT") {
		t.Errorf("err = %v, want the A/B failed by its verdict", err)
	}
	if len(seen) != 2 {
		t.Errorf("captured %v, want both arms", seen)
	}
	if want := map[string][2]int64{armBase: {1000, 2100}, armTarget: {1000, 2000}}; !reflect.DeepEqual(obs.windows, want) {
		t.Fatalf("Clocks windows = %v, want the phase receipts' %v", obs.windows, want)
	}
	if rep.Environment.State != telemetry.EnvironmentVoid || !reflect.DeepEqual(environmentKinds(rep), []string{telemetry.EnvClockSpread}) {
		t.Fatalf("environment = %+v, want void for the clock spread", rep.Environment)
	}
	if text := rep.Environment.Reasons[0].Text; !strings.Contains(text, "sm clock spread 7.37% exceeds 2.00%") {
		t.Errorf("reason = %q, want the 7.37%% spread against the default 2%% tolerance", text)
	}
	if got := strings.Join(rep.Verdict.Reasons, "\n"); !strings.Contains(got, "environment: ") || !strings.Contains(got, "sm clock spread 7.37%") {
		t.Errorf("verdict reasons %q do not name the environment", got)
	}

	// -clock-tolerance is a percentage; 10 admits a 7.37% spread.
	if err, _, rep := runABObserved(t, drift(), func(opts *abOptions) { opts.clockTolerance = 10 }); err != nil || rep.Environment.State != telemetry.EnvironmentClear {
		t.Errorf("at -clock-tolerance=10: err %v, environment %+v; want clear", err, rep.Environment)
	}

	err, _, rep = runABObserved(t, drift(), func(opts *abOptions) { opts.allowVoid = true })
	if err != nil {
		t.Errorf("with -allow-void-environment: %v", err)
	}
	if rep.Environment.State != telemetry.EnvironmentVoid {
		t.Errorf("with -allow-void-environment: environment %s, want void still", rep.Environment.State)
	}
}

func TestABNeedsObserver(t *testing.T) {
	err, seen, rep := runABObserved(t, nil, func(opts *abOptions) { opts.observe = nil })
	if err == nil || !strings.Contains(err.Error(), "no environment observer") {
		t.Errorf("err = %v, want no environment observer", err)
	}
	if seen != nil || rep != nil {
		t.Errorf("captured %v and wrote a report without an observer", seen)
	}
}

func TestABUnreadProcessList(t *testing.T) {
	obs := &fakeABObserver{startErr: map[string]error{armTarget: errors.New("query failed")}}
	err, seen, rep := runABObserved(t, obs, nil)
	if err != nil {
		t.Errorf("err = %v: an unread process list must not stop the A/B", err)
	}
	if want := []string{"base.pprof", "target.pprof"}; !reflect.DeepEqual(seen, want) {
		t.Errorf("captured %v, want %v", seen, want)
	}
	if rep.Environment.State != telemetry.EnvironmentUnchecked {
		t.Errorf("environment = %+v, want unchecked", rep.Environment)
	}

	obs = &fakeABObserver{startErr: map[string]error{armTarget: errors.New("query failed")}}
	err, _, rep = runABObserved(t, obs, func(opts *abOptions) { opts.requireEnvironment = true })
	if err == nil || rep.Environment.State != telemetry.EnvironmentUnchecked {
		t.Errorf("with -require-environment: err %v, environment %s; want a failure on unchecked", err, rep.Environment.State)
	}
	if got := strings.Join(rep.Verdict.Reasons, "\n"); !strings.Contains(got, "environment: arm target: fewer than two process samples; arm target: compute_processes: query failed") {
		t.Errorf("verdict reasons %q do not name the unread process list", got)
	}
}

func TestABObserverNotOpened(t *testing.T) {
	noNVML := func(opts *abOptions) {
		opts.observe = func() (armObserver, error) { return nil, errors.New("nvml init: no library") }
	}
	err, seen, rep := runABObserved(t, nil, noNVML)
	if err != nil || len(seen) != 2 {
		t.Errorf("err %v, captured %v; want both arms run without an observer", err, seen)
	}
	if rep.Environment.State != telemetry.EnvironmentUnchecked || len(rep.Environment.Arms) != 2 ||
		!reflect.DeepEqual(rep.Environment.Arms[0].Unread, []string{"observer: nvml init: no library"}) {
		t.Errorf("environment = %+v, want unchecked with each arm's observer unread", rep.Environment)
	}
	err, _, _ = runABObserved(t, nil, func(opts *abOptions) {
		noNVML(opts)
		opts.requireEnvironment = true
	})
	if err == nil {
		t.Error("with -require-environment an A/B without an observer passed")
	}
}

func TestABEnvironmentFlags(t *testing.T) {
	opts := testABOptions(t, "-o", t.TempDir(), "-base", "spin 1 1 1", "-target", "spin 1 1 1",
		"-gpu", "3", "-allow-void-environment", "-require-environment")
	if opts.gpuIndex != 3 || !opts.allowVoid || !opts.requireEnvironment {
		t.Errorf("gpu %d, allowVoid %v, requireEnvironment %v; want 3, true, true", opts.gpuIndex, opts.allowVoid, opts.requireEnvironment)
	}
	for _, flag := range []string{"[-gpu N]", "[-allow-void-environment]", "[-require-environment]"} {
		if !strings.Contains(abUsage, flag) {
			t.Errorf("abUsage lacks %s", flag)
		}
	}
}

func TestABMonotonicClock(t *testing.T) {
	want, ok := monotonicNanos()
	if !ok {
		t.Skip("no CLOCK_MONOTONIC on this platform")
	}
	// A clock in another domain, such as time since process start, is off
	// by the host's uptime.
	got := abMonotonicClock{}.NowMonotonic()
	if got < int64(want) || got-int64(want) >= 1e9 {
		t.Errorf("abMonotonicClock = %d, monotonicNanos just before = %d; want the same clock", got, want)
	}
	var _ telemetry.Clock = abMonotonicClock{}
}
