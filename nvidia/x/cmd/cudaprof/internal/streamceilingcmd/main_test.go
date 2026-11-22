package streamceilingcmd

import (
	"bytes"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/obs/diag/streamread"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

func TestParseSMs(t *testing.T) {
	for _, tt := range []struct {
		in   string
		want []int
		ok   bool
	}{
		{"8,16, 48", []int{8, 16, 48}, true},
		{"48", []int{48}, true},
		{"8,,16", nil, false},
		{"0", nil, false},
		{"x", nil, false},
	} {
		got, err := parseSMs(tt.in)
		if (err == nil) != tt.ok || !slices.Equal(got, tt.want) {
			t.Errorf("parseSMs(%q) = %v, %v, want %v ok %v", tt.in, got, err, tt.want, tt.ok)
		}
	}
}

func TestFileName(t *testing.T) {
	for _, tt := range []struct {
		host, device, want string
	}{
		{"gpu-host", "NVIDIA GB10", "gpu-host-nvidia-gb10-device.json"},
		{"l4vm", "NVIDIA  L4", "l4vm-nvidia-l4-device.json"},
		{"h", "NVIDIA A100-SXM4/40GB", "h-nvidia-a100-sxm4-40gb-device.json"},
	} {
		if got := fileName(streamread.Host{Name: tt.host, Device: tt.device}); got != tt.want {
			t.Errorf("fileName(%q, %q) = %q, want %q", tt.host, tt.device, got, tt.want)
		}
	}
}

// fakeObserver is a scripted observer that records its calls.
type fakeObserver struct {
	startErr error
	check    telemetry.ArmCheck

	now      int64
	calls    []string
	finished [2]int64
}

func (o *fakeObserver) Now() int64 {
	o.now += 10
	return o.now
}

func (o *fakeObserver) Start(arm string) error {
	o.calls = append(o.calls, "start "+arm)
	return o.startErr
}

func (o *fakeObserver) Finish(start, end int64) telemetry.ArmCheck {
	o.calls = append(o.calls, "finish")
	o.finished = [2]int64{start, end}
	return o.check
}

func (o *fakeObserver) Close() error { return nil }

// cleanArm is the evidence of an arm nothing disturbed: two process
// samples and five clock samples at one SM clock with full coverage.
func cleanArm() telemetry.ArmCheck {
	return telemetry.ArmCheck{
		Arm: "ceiling", ProcessSamples: 2,
		ClockSamples: 5, ClockCoverage: 1,
		SMClockMinMHz: 2040, SMClockMaxMHz: 2040, SMClockMeanMHz: 2040,
	}
}

// harness counts the calls measure makes to its sweep and write functions.
type harness struct {
	obs     *fakeObserver
	sweeps  int
	written [][]byte
	order   []string
}

func (h *harness) measure() error {
	sweep := func() ([]byte, error) {
		h.sweeps++
		h.order = append(h.order, "sweep")
		return []byte("record"), nil
	}
	write := func(data []byte) error {
		h.written = append(h.written, data)
		h.order = append(h.order, "write")
		return nil
	}
	return measure(h.obs, sweep, write)
}

func TestMeasureRefusesContended(t *testing.T) {
	contended := &telemetry.ContendedError{Arm: "ceiling", Processes: []telemetry.DeviceProcess{{PID: 4242}}}
	for _, tt := range []struct {
		name string
		err  error
	}{
		{"foreign process", contended},
		{"unread process list", errors.New("query failed")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := &harness{obs: &fakeObserver{startErr: tt.err, check: cleanArm()}}
			err := h.measure()
			if !errors.Is(err, tt.err) || !strings.HasPrefix(err.Error(), "streamceiling: ") {
				t.Errorf("measure = %v, want %v wrapped", err, tt.err)
			}
			var got *telemetry.ContendedError
			if tt.err == error(contended) && !errors.As(err, &got) {
				t.Errorf("measure = %v, want a *telemetry.ContendedError", err)
			}
			if h.sweeps != 0 || len(h.written) != 0 {
				t.Errorf("swept %d times and wrote %d records on a device not shown free, want neither", h.sweeps, len(h.written))
			}
			if len(h.obs.calls) != 1 || h.obs.calls[0] != "start ceiling" {
				t.Errorf("observer calls = %v, want only start ceiling", h.obs.calls)
			}
		})
	}
}

func TestMeasureRefusesBeforeWrite(t *testing.T) {
	throttled := cleanArm()
	throttled.ReasonBits = nvml.ClocksEventReasonSwThermalSlowdown
	foreign := cleanArm()
	foreign.Foreign = []telemetry.DeviceProcess{{PID: 4242}}
	for _, tt := range []struct {
		name  string
		check telemetry.ArmCheck
		want  string
	}{
		{"clock reason", throttled, "arm ceiling: device reported sw_thermal_slowdown"},
		{"process seen during the sweep", foreign, "arm ceiling: foreign process 4242 on the device"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			h := &harness{obs: &fakeObserver{check: tt.check}}
			err := h.measure()
			if err == nil || !strings.Contains(err.Error(), "streamceiling: record not written: environment void: "+tt.want) {
				t.Errorf("measure = %v, want record not written for %s", err, tt.want)
			}
			if h.sweeps != 1 || len(h.written) != 0 {
				t.Errorf("swept %d times and wrote %d records, want one sweep and no record", h.sweeps, len(h.written))
			}
		})
	}
}

func TestMeasureSweepError(t *testing.T) {
	obs := &fakeObserver{check: cleanArm()}
	failed := errors.New("launch failed")
	wrote := false
	err := measure(obs, func() ([]byte, error) { return nil, failed }, func([]byte) error { wrote = true; return nil })
	if !errors.Is(err, failed) || wrote {
		t.Errorf("measure = %v, wrote %v; want the sweep's error and no record", err, wrote)
	}
}

func TestMeasureWrites(t *testing.T) {
	h := &harness{obs: &fakeObserver{check: cleanArm()}}
	if err := h.measure(); err != nil {
		t.Fatal(err)
	}
	if len(h.written) != 1 || !bytes.Equal(h.written[0], []byte("record")) {
		t.Errorf("wrote %q, want the sweep's bytes once", h.written)
	}
	if want := []string{"sweep", "write"}; strings.Join(h.order, " ") != strings.Join(want, " ") {
		t.Errorf("order = %v, want %v", h.order, want)
	}
	if want := []string{"start ceiling", "finish"}; strings.Join(h.obs.calls, ",") != strings.Join(want, ",") {
		t.Errorf("observer calls = %v, want %v", h.obs.calls, want)
	}
	// The window is read from the observer's clock on both sides of the
	// sweep.
	if w := h.obs.finished; w[0] != 10 || w[1] != 20 {
		t.Errorf("Finish window = %v, want [10 20]", w)
	}
}

func TestWritable(t *testing.T) {
	edit := func(f func(*telemetry.ArmCheck)) []telemetry.ArmCheck {
		c := cleanArm()
		f(&c)
		return []telemetry.ArmCheck{c}
	}
	tests := []struct {
		name  string
		arms  []telemetry.ArmCheck
		state string
		kind  string // the kind of the one reason; empty for none
		want  string // a substring of the error; empty for nil
	}{
		{"clear", edit(func(*telemetry.ArmCheck) {}), telemetry.EnvironmentClear, "", ""},
		{"foreign process", edit(func(c *telemetry.ArmCheck) { c.Foreign = []telemetry.DeviceProcess{{PID: 7}} }),
			telemetry.EnvironmentVoid, telemetry.EnvForeignProcess, "record not written: environment void: arm ceiling: foreign process 7"},
		{"clock reason", edit(func(c *telemetry.ArmCheck) { c.ReasonBits = nvml.ClocksEventReasonSwPowerCap }),
			telemetry.EnvironmentVoid, telemetry.EnvClockReason, "record not written: environment void: arm ceiling: device reported sw_power_cap"},
		// Stable rejects a mean outside the extrema as unusable evidence,
		// so the mean lies between them.
		{"clock spread", edit(func(c *telemetry.ArmCheck) { c.SMClockMinMHz, c.SMClockMaxMHz, c.SMClockMeanMHz = 1900, 2040, 1970 }),
			telemetry.EnvironmentVoid, telemetry.EnvClockSpread, ""},
		{"unchecked", edit(func(c *telemetry.ArmCheck) { c.ProcessSamples = 1 }),
			telemetry.EnvironmentUnchecked, telemetry.EnvUnread, ""},
		{"setting bits", edit(func(c *telemetry.ArmCheck) { c.ReasonBits = nvml.ClocksEventReasonApplicationsClocksSetting }),
			telemetry.EnvironmentClear, "", ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := telemetry.JudgeArms(tt.arms, 0)
			if env.State != tt.state || (tt.kind == "") != (len(env.Reasons) == 0) || tt.kind != "" && (len(env.Reasons) != 1 || env.Reasons[0].Kind != tt.kind) {
				t.Fatalf("environment = %s %v, want %s with one %q reason", env.State, env.Reasons, tt.state, tt.kind)
			}
			err := writable(env)
			switch {
			case tt.want == "" && err != nil:
				t.Errorf("writable = %v, want nil", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Errorf("writable = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}
