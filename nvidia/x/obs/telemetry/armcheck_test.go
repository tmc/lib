package telemetry

import (
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/fstest"

	"github.com/tmc/lib/nvidia/nvml"
)

const testArmUUID = "GPU-00000000-0000-0000-0000-000000000001"

// fakeArmDevice is a fakeDevice with a scripted compute-process list. Its
// MPS query is unsupported, as on most hosts, and its graphics query must
// never be called.
type fakeArmDevice struct {
	*fakeDevice

	pmu        sync.Mutex
	procs      []nvml.ProcessInfo
	computeErr error
	graphics   int
}

func newFakeArmDevice(pids ...uint32) *fakeArmDevice {
	d := &fakeArmDevice{fakeDevice: newFakeDevice()}
	d.setPIDs(pids...)
	return d
}

func (d *fakeArmDevice) setPIDs(pids ...uint32) {
	d.pmu.Lock()
	defer d.pmu.Unlock()
	d.procs = nil
	for _, pid := range pids {
		d.procs = append(d.procs, nvml.ProcessInfo{Pid: pid, UsedGpuMemory: uint64(pid) << 20})
	}
}

func (d *fakeArmDevice) setComputeErr(err error) {
	d.pmu.Lock()
	defer d.pmu.Unlock()
	d.computeErr = err
}

func (d *fakeArmDevice) ComputeRunningProcessesInto(buf []nvml.ProcessInfo) (int, error) {
	d.pmu.Lock()
	defer d.pmu.Unlock()
	if d.computeErr != nil {
		return 0, d.computeErr
	}
	return copy(buf, d.procs), nil
}

func (d *fakeArmDevice) GraphicsRunningProcessesInto([]nvml.ProcessInfo) (int, error) {
	d.pmu.Lock()
	defer d.pmu.Unlock()
	d.graphics++
	return 0, nil
}

func (d *fakeArmDevice) MPSComputeRunningProcessesInto([]nvml.ProcessInfo) (int, error) {
	return 0, nvml.ErrNotSupported
}

// armFixture is an ArmObserver over a fake device and clock whose samples
// the test takes by hand; no ticker fires.
type armFixture struct {
	t     *testing.T
	clock *FakeClock
	dev   *fakeArmDevice
	o     *ArmObserver
}

func newArmFixture(t *testing.T, owned func(pid uint32) bool, pids ...uint32) *armFixture {
	t.Helper()
	f := &armFixture{t: t, clock: NewFakeClock(0, 0), dev: newFakeArmDevice(pids...)}
	f.o = newArmObserver(f.dev, testArmUUID, MonitorConfig{Clock: f.clock}, owned, manualTicker(nil), manualTicker(nil))
	t.Cleanup(func() {
		f.o.Close()
		f.dev.pmu.Lock()
		defer f.dev.pmu.Unlock()
		if f.dev.graphics != 0 {
			t.Errorf("graphics process query called %d times, want 0", f.dev.graphics)
		}
	})
	return f
}

// begin starts an arm at SM clock mhz and returns its window start and
// Start's error. The clock period is DefaultMonitorPeriod.
func (f *armFixture) begin(name string, mhz uint32) (int64, error) {
	f.dev.set(func(d *fakeDevice) { d.sm = mhz })
	f.clock.Advance(DefaultMonitorPeriod) // step past the last sample taken
	start := f.o.Now()
	return start, f.o.Start(name) // process sample 1
}

// end takes the arm's five clock samples, at start+0, +20, +40, +60 and
// +80 ms, runs during, and finishes the arm over [start, start+100 ms].
func (f *armFixture) end(start int64, during func()) ArmCheck {
	for range 5 {
		f.o.monitor.sampleOnce()
		f.clock.Advance(DefaultMonitorPeriod)
	}
	if during != nil {
		during()
	}
	return f.o.Finish(start, f.o.Now()) // process sample 2
}

// runArm runs one arm at SM clock mhz and returns its check.
func (f *armFixture) runArm(name string, mhz uint32, during func()) ArmCheck {
	f.t.Helper()
	start, err := f.begin(name, mhz)
	if err != nil {
		f.t.Fatal(err)
	}
	return f.end(start, during)
}

func owns(pids ...uint32) func(uint32) bool {
	return func(pid uint32) bool { return slices.Contains(pids, pid) }
}

func kinds(env Environment) []string {
	out := []string{}
	for _, r := range env.Reasons {
		out = append(out, r.Kind)
	}
	return out
}

func TestArmObserverRefusesForeignProcess(t *testing.T) {
	f := newArmFixture(t, owns(100), 100, 4242)
	err := f.o.Start("target")
	var contended *ContendedError
	if !errors.As(err, &contended) {
		t.Fatalf("Start with a foreign process = %v, want a *ContendedError", err)
	}
	want := []DeviceProcess{{PID: 4242, UsedMemoryBytes: 4242 << 20}}
	if contended.Arm != "target" || !reflect.DeepEqual(contended.Processes, want) {
		t.Errorf("ContendedError = %+v, want arm target and processes %+v", contended, want)
	}
	if got := err.Error(); got != "arm target: foreign process 4242 on the device" {
		t.Errorf("error text = %q", got)
	}
	// The arm is open despite the error, so a caller that goes on gets
	// the process from Finish.
	if c := f.o.Finish(0, 0); !reflect.DeepEqual(c.Foreign, want) {
		t.Errorf("Finish after a refused Start: Foreign = %+v, want %+v", c.Foreign, want)
	}

	f.dev.setPIDs(100)
	if err := f.o.Start("target"); err != nil {
		t.Errorf("Start with only owned processes = %v, want nil", err)
	}
}

func TestArmObserverSeesProcessBetweenEnds(t *testing.T) {
	f := newArmFixture(t, owns(100), 100)
	c := f.runArm("a", 2040, func() {
		f.dev.setPIDs(100, 4242)
		f.o.sampleProcesses()
		f.dev.setPIDs(100)
	})
	if c.ProcessSamples != 3 {
		t.Errorf("ProcessSamples = %d, want 3", c.ProcessSamples)
	}
	if want := []DeviceProcess{{PID: 4242, UsedMemoryBytes: 4242 << 20}}; !reflect.DeepEqual(c.Foreign, want) {
		t.Errorf("Foreign = %+v, want %+v", c.Foreign, want)
	}
	env := JudgeArms([]ArmCheck{c}, 0)
	if env.State != EnvironmentVoid || !reflect.DeepEqual(kinds(env), []string{EnvForeignProcess}) {
		t.Errorf("environment = %s %v, want void with one foreign_process reason", env.State, env.Reasons)
	}

	// Outside an arm a sample is not attributed to anything.
	f.dev.setPIDs(100, 4242)
	f.o.sampleProcesses()
	f.dev.setPIDs(100)
	if c := f.runArm("b", 2040, nil); c.ProcessSamples != 2 || len(c.Foreign) != 0 {
		t.Errorf("arm after an idle sample: %d process samples, foreign %+v; want 2 and none", c.ProcessSamples, c.Foreign)
	}
}

func TestJudgeArmsClockChange(t *testing.T) {
	check := func(t *testing.T, c ArmCheck, name string, mhz uint32) {
		t.Helper()
		want := ArmCheck{
			Arm: name, DeviceUUID: testArmUUID,
			ProcessSamples: 2,
			ClockSamples:   5, ClockCoverage: 1,
			SMClockMinMHz: uint64(mhz), SMClockMaxMHz: uint64(mhz), SMClockMeanMHz: float64(mhz),
			Unread: []string{"mps_compute_processes: " + nvml.ErrNotSupported.Error()},
		}
		if !reflect.DeepEqual(c, want) {
			t.Fatalf("arm %s check:\n got %+v\nwant %+v", name, c, want)
		}
	}
	t.Run("clear", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		a := f.runArm("a", 2040, nil)
		b := f.runArm("b", 2040, nil)
		check(t, a, "a", 2040)
		check(t, b, "b", 2040)
		env := JudgeArms([]ArmCheck{a, b}, 0)
		if env.State != EnvironmentClear || len(env.Reasons) != 0 {
			t.Errorf("environment = %s %v, want clear with no reasons", env.State, env.Reasons)
		}
	})
	t.Run("void", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		a := f.runArm("a", 2040, nil)
		b := f.runArm("b", 1900, nil)
		check(t, a, "a", 2040)
		check(t, b, "b", 1900)
		env := JudgeArms([]ArmCheck{a, b}, 0)
		if env.State != EnvironmentVoid || !reflect.DeepEqual(kinds(env), []string{EnvClockSpread}) {
			t.Fatalf("environment = %s %v, want void with one clock_spread reason", env.State, env.Reasons)
		}
		if r := env.Reasons[0]; !strings.Contains(r.Text, "sm clock spread 7.37% exceeds 2.00%") || r.Arm != "" {
			t.Errorf("reason = %+v, want the 7.37%% spread and no arm", r)
		}
	})
}

func TestJudgeArms(t *testing.T) {
	arm := func(name string, mhz uint64, edit func(*ArmCheck)) ArmCheck {
		c := ArmCheck{
			Arm: name, ProcessSamples: 2, ClockSamples: 5, ClockCoverage: 1,
			SMClockMinMHz: mhz, SMClockMaxMHz: mhz, SMClockMeanMHz: float64(mhz),
			Unread: []string{"mps_compute_processes: not supported"},
		}
		if edit != nil {
			edit(&c)
		}
		return c
	}
	group := func(g string) func(*ArmCheck) { return func(c *ArmCheck) { c.Group = g } }
	tests := []struct {
		name  string
		arms  []ArmCheck
		state string
		kinds []string
		text  string // a substring of some reason's text
	}{
		{"clean", []ArmCheck{arm("a", 2040, nil), arm("b", 2040, nil)}, EnvironmentClear, []string{}, ""},
		{"no arms", nil, EnvironmentUnchecked, []string{EnvUnread}, "no arms"},
		{"one process sample", []ArmCheck{arm("a", 2040, func(c *ArmCheck) { c.ProcessSamples = 1 })},
			EnvironmentUnchecked, []string{EnvUnread}, "arm a: fewer than two process samples"},
		{"unread clock", []ArmCheck{arm("a", 2040, nil), arm("b", 1900, func(c *ArmCheck) {
			c.Unread = append(c.Unread, "clock_window: no window")
		})}, EnvironmentUnchecked, []string{EnvUnread, EnvUnread}, "arm b: clock_window: no window"},
		{"failed process query", []ArmCheck{arm("a", 2040, func(c *ArmCheck) {
			c.Unread = append(c.Unread, "compute_processes: unknown error")
		})}, EnvironmentUnchecked, []string{EnvUnread}, "arm a: compute_processes: unknown error"},
		{"thermal slowdown", []ArmCheck{arm("a", 2040, func(c *ArmCheck) {
			c.ReasonBits = nvml.ClocksEventReasonSwThermalSlowdown
		})}, EnvironmentVoid, []string{EnvClockReason}, "arm a: device reported sw_thermal_slowdown"},
		{"unnamed bit", []ArmCheck{arm("a", 2040, func(c *ArmCheck) { c.ReasonBits = 1 << 50 })},
			EnvironmentVoid, []string{EnvClockReason}, "arm a: device reported 0x4000000000000"},
		{"setting bits beside a reducing one", []ArmCheck{arm("a", 2040, func(c *ArmCheck) {
			c.ReasonBits = nvml.ClocksEventReasonGpuIdle | nvml.ClocksEventReasonSwPowerCap
		})}, EnvironmentVoid, []string{EnvClockReason}, "arm a: device reported sw_power_cap"},
		{"two groups", []ArmCheck{
			arm("a1", 2040, group("c1")), arm("b1", 2040, group("c1")),
			arm("a8", 1900, group("c8")), arm("b8", 1900, group("c8")),
		}, EnvironmentClear, []string{}, ""},
		{"one group", []ArmCheck{arm("a1", 2040, nil), arm("b1", 2040, nil), arm("a8", 1900, nil), arm("b8", 1900, nil)},
			EnvironmentVoid, []string{EnvClockSpread}, "sm clock spread 7.37% exceeds 2.00%"},
		{"named group spread", []ArmCheck{arm("a", 2040, group("c8")), arm("b", 1900, group("c8"))},
			EnvironmentVoid, []string{EnvClockSpread}, "group c8: sm clock spread 7.37% exceeds 2.00%"},
		{"setting bits only", []ArmCheck{arm("a", 2040, func(c *ArmCheck) {
			c.ReasonBits = nvml.ClocksEventReasonGpuIdle | nvml.ClocksEventReasonApplicationsClocksSetting | nvml.ClocksEventReasonDisplayClockSetting
		})}, EnvironmentClear, []string{}, ""},
		{"foreign process and missing clock", []ArmCheck{{
			Arm: "a", ProcessSamples: 2, Foreign: []DeviceProcess{{PID: 4242}},
		}}, EnvironmentVoid, []string{EnvForeignProcess, EnvUnread}, "arm a: foreign process 4242 on the device"},
		{"four clock samples", []ArmCheck{arm("a", 2040, nil), arm("b", 2040, func(c *ArmCheck) { c.ClockSamples = 4 })},
			EnvironmentUnchecked, []string{EnvUnread}, "insufficient_clock_samples"},
		{"thin coverage", []ArmCheck{arm("a", 2040, func(c *ArmCheck) { c.ClockCoverage = 0.5 })},
			EnvironmentUnchecked, []string{EnvUnread}, "insufficient_clock_coverage"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := JudgeArms(tt.arms, 0)
			if env.State != tt.state || !reflect.DeepEqual(kinds(env), tt.kinds) {
				t.Fatalf("JudgeArms = %s %v, want %s with kinds %v", env.State, env.Reasons, tt.state, tt.kinds)
			}
			if env.Reasons == nil {
				t.Error("Reasons is nil, want an empty slice")
			}
			if env.Limits == "" || len(env.Arms) != len(tt.arms) {
				t.Errorf("Limits %q, %d arms; want the limits and %d arms", env.Limits, len(env.Arms), len(tt.arms))
			}
			if !slices.ContainsFunc(env.Reasons, func(r EnvironmentReason) bool { return strings.Contains(r.Text, tt.text) }) && tt.text != "" {
				t.Errorf("no reason contains %q: %v", tt.text, env.Reasons)
			}
			for _, r := range env.Reasons {
				if strings.Contains(r.Text, "sm clock spread") != (r.Kind == EnvClockSpread) {
					t.Errorf("reason %+v: a spread text and the clock_spread kind go together", r)
				}
			}
		})
	}
}

func TestEnvironmentRequire(t *testing.T) {
	foreign := ArmCheck{Arm: "a", ProcessSamples: 2, Foreign: []DeviceProcess{{PID: 7}, {PID: 9}}, ClockSamples: 5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040}
	clean := foreign
	clean.Foreign = nil
	tests := []struct {
		name            string
		env             Environment
		lenient, strict string // error texts; empty for nil
	}{
		{"clear", JudgeArms([]ArmCheck{clean}, 0), "", ""},
		{"unchecked", JudgeArms(nil, 0), "", "environment unchecked: no arms"},
		{"void", JudgeArms([]ArmCheck{foreign}, 0),
			"environment void: arm a: foreign process 7 on the device; arm a: foreign process 9 on the device",
			"environment void: arm a: foreign process 7 on the device; arm a: foreign process 9 on the device"},
		{"zero value", Environment{}, "environment : ", "environment : "},
	}
	text := func(err error) string {
		if err == nil {
			return ""
		}
		return err.Error()
	}
	for _, tt := range tests {
		if got := text(tt.env.Require(false)); got != tt.lenient {
			t.Errorf("%s: Require(false) = %q, want %q", tt.name, got, tt.lenient)
		}
		if got := text(tt.env.Require(true)); got != tt.strict {
			t.Errorf("%s: Require(true) = %q, want %q", tt.name, got, tt.strict)
		}
	}
}

func TestArmObserverUnreadIsNotZero(t *testing.T) {
	failed := errors.New("query failed")
	t.Run("at finish", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		c := f.runArm("a", 2040, func() { f.dev.setComputeErr(failed) })
		if c.ProcessSamples != 1 || !slices.Contains(c.Unread, "compute_processes: query failed") {
			t.Fatalf("check = %+v, want one process sample and an unread compute_processes entry", c)
		}
		env := JudgeArms([]ArmCheck{c}, 0)
		if env.State != EnvironmentUnchecked || !slices.Contains(kinds(env), EnvUnread) {
			t.Errorf("environment = %s %v, want unchecked with an unread reason", env.State, env.Reasons)
		}
	})
	t.Run("at start", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		f.dev.setComputeErr(failed)
		start, err := f.begin("a", 2040)
		var contended *ContendedError
		if err == nil || !errors.Is(err, failed) || errors.As(err, &contended) {
			t.Fatalf("Start with a failing query = %v, want the query's error and no *ContendedError", err)
		}
		c := f.end(start, nil)
		if c.Arm != "a" || c.ProcessSamples != 0 || !reflect.DeepEqual(c.Unread, []string{"compute_processes: query failed"}) {
			t.Fatalf("check = %+v, want arm a, no process samples and one unread entry", c)
		}
		if env := JudgeArms([]ArmCheck{c}, 0); env.State != EnvironmentUnchecked {
			t.Errorf("environment = %s %v, want unchecked", env.State, env.Reasons)
		}
	})
	t.Run("no window", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		start, err := f.begin("a", 2040)
		if err != nil {
			t.Fatal(err)
		}
		c := f.o.Finish(0, 0)
		if c.ClockSamples != 0 || !slices.Contains(c.Unread, "clock_window: no window") {
			t.Fatalf("check = %+v, want no clock samples and clock_window: no window", c)
		}
		if env := JudgeArms([]ArmCheck{c}, 0); env.State != EnvironmentUnchecked {
			t.Errorf("environment = %s %v, want unchecked", env.State, env.Reasons)
		}
		// Clocks fills the window in later and drops the entry.
		for range 5 {
			f.o.monitor.sampleOnce()
			f.clock.Advance(DefaultMonitorPeriod)
		}
		f.o.Clocks(&c, start, f.o.Now())
		if c.ClockSamples != 5 || c.ClockCoverage != 1 || slices.ContainsFunc(c.Unread, clockUnread) {
			t.Fatalf("after Clocks: %+v, want five samples at coverage 1 and no clock entry in Unread", c)
		}
		if env := JudgeArms([]ArmCheck{c}, 0); env.State != EnvironmentClear {
			t.Errorf("environment = %s %v, want clear", env.State, env.Reasons)
		}
		// A window holding no samples is unread, not a zero clock.
		f.o.Clocks(&c, f.o.Now()+1, f.o.Now()+2)
		if c.ClockSamples != 0 || c.SMClockMinMHz != 0 || !slices.Contains(c.Unread, "clock_window: "+ReasonNoSamples) {
			t.Errorf("after an empty window: %+v, want no clock reading and clock_window: %s", c, ReasonNoSamples)
		}
	})
	t.Run("finish without start", func(t *testing.T) {
		f := newArmFixture(t, owns(100), 100)
		c := f.o.Finish(0, 0)
		if env := JudgeArms([]ArmCheck{c}, 0); c.ProcessSamples != 0 || env.State != EnvironmentUnchecked {
			t.Errorf("check %+v judged %s, want no samples and unchecked", c, env.State)
		}
	})
}

func TestArmObserverReasonBits(t *testing.T) {
	f := newArmFixture(t, owns(100), 100)
	f.dev.set(func(d *fakeDevice) { d.reasons = nvml.ClocksEventReasonGpuIdle | nvml.ClocksEventReasonSwPowerCap })
	c := f.runArm("a", 2040, nil)
	if c.ReasonBits != 5 || !reflect.DeepEqual(c.Reasons, []string{"gpu_idle", "sw_power_cap"}) {
		t.Fatalf("reasons = %#x %v, want 0x5 [gpu_idle sw_power_cap]", c.ReasonBits, c.Reasons)
	}
	env := JudgeArms([]ArmCheck{c}, 0)
	if env.State != EnvironmentVoid || !reflect.DeepEqual(kinds(env), []string{EnvClockReason}) {
		t.Errorf("environment = %s %v, want void with one clock_reason", env.State, env.Reasons)
	}
}

func TestOwnedBy(t *testing.T) {
	stat := func(comm string, ppid string) *fstest.MapFile {
		return &fstest.MapFile{Data: []byte("0 (" + comm + ") S " + ppid + " 0 0 0\n")}
	}
	fsys := fstest.MapFS{
		"10/stat": stat("engine", "5"),
		"5/stat":  stat("shell", "1"),
		"20/stat": stat("a (odd) name", "10"),
		"21/stat": stat("grandchild", "20"),
		"30/stat": stat("other", "1"),
		"40/stat": {Data: []byte("garbage")},
	}
	owned := OwnedBy(fsys, 10)
	for pid, want := range map[uint32]bool{10: true, 20: true, 21: true, 30: false, 5: false, 40: false, 99: false} {
		if got := owned(pid); got != want {
			t.Errorf("OwnedBy(10)(%d) = %v, want %v", pid, got, want)
		}
	}
	if OwnedBy(fsys)(10) {
		t.Error("OwnedBy with no roots claims a process")
	}
}

func TestArmCheckJSONRoundTrip(t *testing.T) {
	clear := JudgeArms([]ArmCheck{{Arm: "a", ProcessSamples: 2, ClockSamples: 5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040}}, 0)
	data, err := json.Marshal(clear)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"state":"clear","reasons":[]`) {
		t.Errorf("clear environment = %s, want reasons encoded as []", data)
	}

	void := JudgeArms([]ArmCheck{{
		Arm: "target", Group: "c8", DeviceUUID: testArmUUID,
		ProcessSamples: 2, Foreign: []DeviceProcess{{PID: 4242, UsedMemoryBytes: 1 << 30}},
		ClockSamples: 5, ClockCoverage: 1, SMClockMinMHz: 1900, SMClockMaxMHz: 2040, SMClockMeanMHz: 1970,
		ReasonBits: nvml.ClocksEventReasonSwPowerCap, Reasons: []string{"sw_power_cap"},
		Unread: []string{"mps_compute_processes: not supported"},
	}}, 0)
	if data, err = json.Marshal(void); err != nil {
		t.Fatal(err)
	}
	var got Environment
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, void) {
		t.Errorf("round trip:\n got %+v\nwant %+v", got, void)
	}
	if want := []string{EnvForeignProcess, EnvClockReason, EnvClockSpread}; !reflect.DeepEqual(kinds(got), want) {
		t.Errorf("kinds = %v, want %v", kinds(got), want)
	}
	if r := got.Reasons[0]; r.Arm != "target" || r.Text != "arm target: foreign process 4242 on the device" {
		t.Errorf("first reason = %+v", r)
	}
	for _, key := range []string{`"kind":"foreign_process"`, `"arm":"target"`, `"clocks_event_reason_bits":4`, `"foreign_processes":[{"pid":4242,"used_memory_bytes":1073741824}]`} {
		if !strings.Contains(string(data), key) {
			t.Errorf("encoding lacks %s: %s", key, data)
		}
	}
}
