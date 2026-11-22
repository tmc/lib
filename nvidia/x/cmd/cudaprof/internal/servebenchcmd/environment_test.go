package servebenchcmd

import (
	"bytes"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// fakeArmObserver is a scripted armObserver. With nothing set every arm has
// two process samples, no foreign process and five clock samples at 2040
// MHz with full coverage.
type fakeArmObserver struct {
	startErr error  // returned by every Start
	mhz      uint64 // SM clock of every arm; 0 means 2040
	reasons  uint64 // clocks-event reason bits of every arm

	now     int64
	arm     string
	started []string
	windows [][2]int64
	closed  int
}

func (o *fakeArmObserver) Now() int64 {
	o.now++
	return o.now
}

func (o *fakeArmObserver) Start(arm string) error {
	o.arm = arm
	o.started = append(o.started, arm)
	return o.startErr
}

func (o *fakeArmObserver) Finish(start, end int64) telemetry.ArmCheck {
	o.windows = append(o.windows, [2]int64{start, end})
	mhz := o.mhz
	if mhz == 0 {
		mhz = 2040
	}
	c := telemetry.ArmCheck{
		Arm: o.arm, DeviceUUID: "GPU-00000000-0000-0000-0000-000000000001",
		ProcessSamples: 2,
		ClockSamples:   5, ClockCoverage: 1,
		SMClockMinMHz: mhz, SMClockMaxMHz: mhz, SMClockMeanMHz: float64(mhz),
		ReasonBits: o.reasons, Reasons: telemetry.ClocksEventReasonNames(o.reasons),
	}
	var contended *telemetry.ContendedError
	switch {
	case errors.As(o.startErr, &contended):
		c.Foreign = contended.Processes
	case o.startErr != nil:
		c.ProcessSamples = 1
		c.Unread = []string{"compute_processes: " + o.startErr.Error()}
	}
	return c
}

func (o *fakeArmObserver) Close() error {
	o.closed++
	return nil
}

var errContended = &telemetry.ContendedError{Arm: "c1", Processes: []telemetry.DeviceProcess{{PID: 4242, UsedMemoryBytes: 1 << 30}}}

// observe makes run treat the fixture nvidia-smi as the host's own and open
// obs in place of NVML, or fail to open it with openErr.
func observe(t *testing.T, obs armObserver, openErr error) {
	t.Helper()
	oldHost, oldOpen := realHost, openArmObserver
	t.Cleanup(func() { realHost, openArmObserver = oldHost, oldOpen })
	realHost = func(string) bool { return true }
	openArmObserver = func(index uint32, cfg telemetry.MonitorConfig, owned func(pid uint32) bool) (armObserver, error) {
		if index != 0 || owned == nil {
			t.Errorf("openArmObserver(%d, owned nil = %v), want index 0 and a predicate", index, owned == nil)
		}
		if openErr != nil {
			return nil, openErr
		}
		return obs, nil
	}
}

// engine is a fake inference server that counts the generation requests it
// receives.
type engine struct {
	*httptest.Server
	generated atomic.Int64
}

func newEngine(t *testing.T) *engine {
	t.Helper()
	e := &engine{}
	fake := fakeServer()
	e.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			e.generated.Add(1)
		}
		r.URL.Path = "/s/ttft=1ms,itl=1ms" + r.URL.Path
		fake.ServeHTTP(w, r)
	}))
	t.Cleanup(e.Close)
	return e
}

// smiFixture writes an nvidia-smi stand-in that reports one GPU and no
// compute processes, and returns its path.
func smiFixture(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "smi")
	script := "#!/bin/sh\ncase \"$*\" in\n*query-gpu*) echo 'GPU-aaaa, NVIDIA L4, 580.1, 23034, 2040, 2040, 6250, 72.00, P0' ;;\nesac\n"
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

// runRecord runs servebench run against e with the fixture nvidia-smi and
// returns its error and the record it printed, nil if it printed none.
func runRecord(t *testing.T, e *engine, args ...string) (error, *Record) {
	t.Helper()
	args = append([]string{"run", "-url", e.URL, "-engine", "ours", "-model", "test", "-dtype", "bf16",
		"-n", "2", "-warmup", "0", "-output-len", "2", "-prompt-len", "4",
		"-nvidia-smi", smiFixture(t), "-timeline-every", "0"}, args...)
	var out, errs bytes.Buffer
	err := run(args, &out, &errs)
	if out.Len() == 0 {
		return err, nil
	}
	var rec Record
	if jerr := json.Unmarshal(out.Bytes(), &rec); jerr != nil {
		t.Fatalf("record: %v\n%s", jerr, out.String())
	}
	return err, &rec
}

func reasonKinds(env *telemetry.Environment) []string {
	kinds := []string{}
	for _, r := range env.Reasons {
		kinds = append(kinds, r.Kind)
	}
	return kinds
}

func TestRunRefusesContendedPoint(t *testing.T) {
	e := newEngine(t)
	obs := &fakeArmObserver{startErr: errContended}
	observe(t, obs, nil)
	err, rec := runRecord(t, e, "-engine-pid", "1234")
	if err == nil || !strings.Contains(err.Error(), "run: arm c1: foreign process 4242 on the device") {
		t.Errorf("err = %v, want the load point refused for the foreign process", err)
	}
	if n := e.generated.Load(); n != 0 {
		t.Errorf("engine received %d requests, want none: a contended point must not be measured", n)
	}
	if rec != nil {
		t.Errorf("a refused run wrote a record")
	}
	if obs.closed != 1 {
		t.Errorf("observer closed %d times, want 1", obs.closed)
	}
}

func TestRunAllowContended(t *testing.T) {
	e := newEngine(t)
	observe(t, &fakeArmObserver{startErr: errContended}, nil)
	err, rec := runRecord(t, e, "-engine-pid", "1234", "-allow-contended")
	if err != nil {
		t.Fatal(err)
	}
	if n := e.generated.Load(); n != 2 {
		t.Errorf("engine received %d requests, want 2", n)
	}
	env := rec.RunEnvironment
	if env == nil || env.State != telemetry.EnvironmentVoid || !reflect.DeepEqual(reasonKinds(env), []string{telemetry.EnvForeignProcess}) {
		t.Errorf("run_environment = %+v, want void for the foreign process", env)
	}
}

func TestRunWithoutEnginePID(t *testing.T) {
	// Without -engine-pid the engine itself reads as foreign, so run
	// cannot refuse; the record says the engine could not be told apart.
	e := newEngine(t)
	observe(t, &fakeArmObserver{startErr: errContended}, nil)
	err, rec := runRecord(t, e)
	if err != nil {
		t.Fatal(err)
	}
	env := rec.RunEnvironment
	if env == nil || env.State != telemetry.EnvironmentVoid || !reflect.DeepEqual(reasonKinds(env), []string{telemetry.EnvForeignProcess, telemetry.EnvUnread}) {
		t.Fatalf("run_environment = %+v, want void with the foreign process and an unread reason", env)
	}
	if got, want := env.Reasons[1].Text, "arm c1: no -engine-pid: engine process cannot be told from a foreign one"; got != want {
		t.Errorf("unread reason = %q, want %q", got, want)
	}
}

func TestRunFixtureNeverOpensNVML(t *testing.T) {
	e := newEngine(t)
	old := openArmObserver
	t.Cleanup(func() { openArmObserver = old })
	openArmObserver = func(uint32, telemetry.MonitorConfig, func(uint32) bool) (armObserver, error) {
		t.Error("openArmObserver called for a fixture nvidia-smi path")
		return nil, errors.New("fixture")
	}
	err, rec := runRecord(t, e, "-engine-pid", "1234")
	if err != nil {
		t.Fatal(err)
	}
	env := rec.RunEnvironment
	if env == nil || env.State != telemetry.EnvironmentUnchecked || len(env.Reasons) != 1 ||
		env.Reasons[0].Kind != telemetry.EnvUnread || env.Reasons[0].Text != "observer not opened: nvidia-smi path is a fixture" {
		t.Errorf("run_environment = %+v, want unchecked: observer not opened: nvidia-smi path is a fixture", env)
	}
	if realHost(smiFixture(t)) || !realHost("nvidia-smi") {
		t.Error("realHost: only the bare name nvidia-smi is the host's own")
	}

	// Required, an unchecked environment fails the run after the record
	// is written.
	err, rec = runRecord(t, e, "-engine-pid", "1234", "-require-environment")
	if err == nil || !strings.Contains(err.Error(), "environment unchecked: observer not opened") || !strings.Contains(err.Error(), "record written") {
		t.Errorf("with -require-environment: err = %v, want environment unchecked after the record", err)
	}
	if rec == nil || rec.RunEnvironment == nil {
		t.Error("with -require-environment: no record written")
	}
}

func TestRunEnvironmentClear(t *testing.T) {
	e := newEngine(t)
	obs := &fakeArmObserver{}
	observe(t, obs, nil)
	err, rec := runRecord(t, e, "-engine-pid", "1234", "-concurrency", "1,2", "-require-environment")
	if err != nil {
		t.Fatal(err)
	}
	env := rec.RunEnvironment
	if env == nil || env.State != telemetry.EnvironmentClear || len(env.Arms) != 2 {
		t.Fatalf("run_environment = %+v, want clear over two arms", env)
	}
	for i, want := range []string{"c1", "c2"} {
		if a := env.Arms[i]; a.Arm != want || a.Group != want {
			t.Errorf("arm %d = %q in group %q, want %q in its own group", i, a.Arm, a.Group, want)
		}
	}
	// Each window is bounded by the observer's own clock, around the point.
	for _, w := range obs.windows {
		if w[1] <= w[0] {
			t.Errorf("Finish window %v, want end after start", w)
		}
	}
	if obs.closed != 1 {
		t.Errorf("observer closed %d times, want 1", obs.closed)
	}
}

func TestRunEnvironmentUnread(t *testing.T) {
	e := newEngine(t)
	t.Run("process list", func(t *testing.T) {
		observe(t, &fakeArmObserver{startErr: errors.New("query failed")}, nil)
		err, rec := runRecord(t, e, "-engine-pid", "1234")
		if err != nil {
			t.Fatalf("an unread process list stopped the run: %v", err)
		}
		if env := rec.RunEnvironment; env.State != telemetry.EnvironmentUnchecked {
			t.Errorf("run_environment = %+v, want unchecked", env)
		}
	})
	t.Run("observer", func(t *testing.T) {
		observe(t, nil, errors.New("nvml init: no library"))
		err, rec := runRecord(t, e, "-engine-pid", "1234")
		if err != nil {
			t.Fatalf("a failed observer stopped the run: %v", err)
		}
		env := rec.RunEnvironment
		if env.State != telemetry.EnvironmentUnchecked || len(env.Reasons) != 1 || env.Reasons[0].Text != "observer not opened: nvml init: no library" {
			t.Errorf("run_environment = %+v, want unchecked: observer not opened: nvml init: no library", env)
		}
	})
}

// writeRecords runs servebench run once per observer, at concurrency 1 and
// 8, and returns the paths of the records, named a.json, b.json and so on.
// A nil observer's record has its run_environment removed, as a record
// written before the field existed.
func writeRecords(t *testing.T, observers ...*fakeArmObserver) []string {
	t.Helper()
	e := newEngine(t)
	dir := t.TempDir()
	var paths []string
	for i, obs := range observers {
		if obs != nil {
			observe(t, obs, nil)
		}
		args := []string{"-engine-pid", "1234", "-concurrency", "1,8", "-n", "8"}
		if obs != nil && obs.startErr != nil {
			args = append(args, "-allow-contended")
		}
		err, rec := runRecord(t, e, args...)
		if err != nil {
			t.Fatal(err)
		}
		if obs == nil {
			rec.RunEnvironment = nil
		}
		paths = append(paths, saveRecord(t, dir, string(rune('a'+i))+".json", rec))
	}
	return paths
}

func saveRecord(t *testing.T, dir, name string, rec *Record) string {
	t.Helper()
	data, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func compareRecords(args ...string) (string, error) {
	var out, errs bytes.Buffer
	err := run(append([]string{"compare"}, args...), &out, &errs)
	return out.String(), err
}

func TestCompareClockDrift(t *testing.T) {
	p := writeRecords(t, &fakeArmObserver{mhz: 2040}, &fakeArmObserver{mhz: 1900})
	out, err := compareRecords(p[0], p[1])
	if err == nil || !strings.Contains(err.Error(), "compare: environment void: ") || !strings.Contains(err.Error(), "sm clock spread 7.37% exceeds 2.00%") ||
		!strings.Contains(err.Error(), "pass -allow-clock-drift") {
		t.Errorf("err = %v, want environment void for a 7.37%% spread", err)
	}
	if out != "" {
		t.Errorf("a refused compare printed:\n%s", out)
	}
	// Each level is a group: both report the spread, neither is set
	// against the other level.
	if err != nil && (!strings.Contains(err.Error(), "group c1: ") || !strings.Contains(err.Error(), "group c8: ")) {
		t.Errorf("err = %v, want one spread per concurrency level", err)
	}

	out, err = compareRecords("-allow-clock-drift", p[0], p[1])
	if err != nil {
		t.Fatal(err)
	}
	first, rest, _ := strings.Cut(out, "\n")
	if !strings.HasPrefix(first, "DRIFT: group c1: sm clock spread 7.37%") || !strings.HasPrefix(rest, "model ") {
		t.Errorf("stdout begins %q then %.20q, want the DRIFT line and then the table", first, rest)
	}

	// Two records at one clock compare with no label.
	p = writeRecords(t, &fakeArmObserver{mhz: 1900}, &fakeArmObserver{mhz: 1900})
	if out, err := compareRecords("-require-environment", p[0], p[1]); err != nil || !strings.HasPrefix(out, "model ") {
		t.Errorf("clear records: err %v, stdout begins %.40q; want the table first", err, out)
	}
}

func TestCompareClockReason(t *testing.T) {
	const thermal = 0x20 // sw_thermal_slowdown
	p := writeRecords(t, &fakeArmObserver{}, &fakeArmObserver{reasons: thermal})
	_, err := compareRecords(p[0], p[1])
	if err == nil || !strings.Contains(err.Error(), "environment void") || !strings.Contains(err.Error(), "b.json: c1: device reported sw_thermal_slowdown") {
		t.Errorf("err = %v, want environment void for the thermal slowdown in b.json", err)
	}
}

func TestCompareUnchecked(t *testing.T) {
	p := writeRecords(t, nil, nil)
	out, err := compareRecords(p[0], p[1])
	if err != nil {
		t.Fatal(err)
	}
	first, rest, _ := strings.Cut(out, "\n")
	if !strings.HasPrefix(first, "UNCHECKED: ") || !strings.Contains(first, "a.json: no run_environment") || !strings.Contains(first, "b.json: no run_environment") ||
		!strings.HasPrefix(rest, "model ") {
		t.Errorf("stdout begins %q then %.20q, want UNCHECKED naming both records and then the table", first, rest)
	}
	_, err = compareRecords("-require-environment", p[0], p[1])
	if err == nil || !strings.Contains(err.Error(), "compare: environment unchecked: ") || !strings.Contains(err.Error(), "no run_environment") {
		t.Errorf("with -require-environment: err = %v, want environment unchecked", err)
	}

	// One observed side does not make the pair clear: the other side's
	// arms are missing, not clean.
	p = writeRecords(t, &fakeArmObserver{}, nil)
	out, err = compareRecords(p[0], p[1])
	if err != nil || !strings.HasPrefix(out, "UNCHECKED: ") || !strings.Contains(out, "b.json: no run_environment") {
		t.Errorf("one side unobserved: err %v, stdout begins %.60q; want UNCHECKED naming b.json", err, out)
	}
	if _, err := compareRecords("-require-environment", p[0], p[1]); err == nil {
		t.Error("with -require-environment a pair with one unobserved side compared")
	}
}

func TestCompareUnobservedRun(t *testing.T) {
	// A record whose observer was not opened has an environment with no
	// arms; it is unchecked, with the run's own reason.
	e := newEngine(t)
	dir := t.TempDir()
	var paths []string
	for _, name := range []string{"a.json", "b.json"} {
		err, rec := runRecord(t, e)
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, saveRecord(t, dir, name, rec))
	}
	out, err := compareRecords(paths[0], paths[1])
	if err != nil {
		t.Fatal(err)
	}
	if first, _, _ := strings.Cut(out, "\n"); !strings.HasPrefix(first, "UNCHECKED: ") ||
		!strings.Contains(first, "a.json: run_environment has no arms (observer not opened: nvidia-smi path is a fixture)") {
		t.Errorf("stdout begins %q, want UNCHECKED with the run's reason", first)
	}
	if _, err := compareRecords("-require-environment", paths[0], paths[1]); err == nil {
		t.Error("with -require-environment two unobserved records compared")
	}
}

func TestCompareForeignProcess(t *testing.T) {
	p := writeRecords(t, nil, &fakeArmObserver{startErr: errContended})
	_, err := compareRecords(p[0], p[1])
	if err == nil || !strings.Contains(err.Error(), "contended records") || !strings.Contains(err.Error(), "b.json") || strings.Contains(err.Error(), "a.json") {
		t.Errorf("err = %v, want b.json refused as contended", err)
	}
	out, err := compareRecords("-allow-contended", p[0], p[1])
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.SplitN(out, "\n", 4)
	if len(lines) < 4 || !strings.HasPrefix(lines[0], "UNCHECKED: ") || lines[1] != "CONTENDED: "+p[1] || !strings.HasPrefix(lines[2], "model ") {
		t.Errorf("stdout begins %q, want UNCHECKED, then CONTENDED: %s once, then the table", lines[:min(3, len(lines))], p[1])
	}
}
