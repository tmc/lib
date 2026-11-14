package nvtelemetry

import (
	"errors"
	"os"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/spanschema"
)

// fakeDevice is a scripted MonitorDevice. A method listed in errs fails
// with that error; calls counts every call.
type fakeDevice struct {
	mu      sync.Mutex
	temp    uint32
	sm      uint32
	mem     uint32
	power   uint32
	util    nvml.Utilization
	used    uint64
	reasons uint64
	errs    map[string]error
	calls   map[string]int
}

func newFakeDevice() *fakeDevice {
	return &fakeDevice{
		temp: 61, sm: 2040, mem: 6251, power: 72000,
		util: nvml.Utilization{Gpu: 98, Memory: 41}, used: 9 << 30,
		errs: map[string]error{}, calls: map[string]int{},
	}
}

func (d *fakeDevice) call(name string) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.calls[name]++
	return d.errs[name]
}

func (d *fakeDevice) set(f func(d *fakeDevice)) {
	d.mu.Lock()
	defer d.mu.Unlock()
	f(d)
}

func (d *fakeDevice) count(name string) int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.calls[name]
}

func (d *fakeDevice) Temperature(nvml.TemperatureSensors) (uint32, error) {
	err := d.call("Temperature")
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.temp, err
}

func (d *fakeDevice) ClockInfo(c nvml.ClockType) (uint32, error) {
	if c == nvml.ClockSm {
		err := d.call("ClockInfo(sm)")
		d.mu.Lock()
		defer d.mu.Unlock()
		return d.sm, err
	}
	err := d.call("ClockInfo(mem)")
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.mem, err
}

func (d *fakeDevice) PowerUsage() (uint32, error) {
	err := d.call("PowerUsage")
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.power, err
}

func (d *fakeDevice) UtilizationRates() (nvml.Utilization, error) {
	err := d.call("UtilizationRates")
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.util, err
}

func (d *fakeDevice) MemoryInfoV2() (nvml.MemoryV2, error) {
	err := d.call("MemoryInfoV2")
	d.mu.Lock()
	defer d.mu.Unlock()
	return nvml.MemoryV2{Used: d.used}, err
}

func (d *fakeDevice) CurrentClocksEventReasons() (uint64, error) {
	err := d.call("CurrentClocksEventReasons")
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.reasons, err
}

// manualTicker never ticks; tests call sampleOnce themselves, as the only
// sampler.
func manualTicker(got *time.Duration) ticker {
	return func(d time.Duration) (<-chan time.Time, func()) {
		if got != nil {
			*got = d
		}
		return nil, func() {}
	}
}

func TestMonitorPeriod(t *testing.T) {
	tests := []struct {
		name   string
		period time.Duration
		want   time.Duration
	}{
		{"default", 0, 20 * time.Millisecond},
		{"floor", time.Millisecond, 5 * time.Millisecond},
		{"negative", -time.Second, 5 * time.Millisecond},
		{"at floor", 5 * time.Millisecond, 5 * time.Millisecond},
		{"explicit", 30 * time.Millisecond, 30 * time.Millisecond},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var ticked time.Duration
			m := newMonitor(newFakeDevice(), MonitorConfig{Period: tt.period}, manualTicker(&ticked))
			defer m.Close()
			if ticked != tt.want {
				t.Errorf("ticker period = %v, want %v", ticked, tt.want)
			}
			if got := m.Stats().Period; got != tt.want {
				t.Errorf("Stats().Period = %v, want %v", got, tt.want)
			}
			if got := m.Window(0, m.Now()+1).Period; got != tt.want {
				t.Errorf("Window().Period = %v, want %v", got, tt.want)
			}
		})
	}
}

// TestMonitorTicks runs the real ticker: samples arrive on the monitor's
// goroutine at about the period, and stop at Close.
func TestMonitorTicks(t *testing.T) {
	dev := newFakeDevice()
	m := NewMonitor(dev, MonitorConfig{Period: MinMonitorPeriod})
	start := time.Now()
	for m.Stats().Samples < 5 {
		if time.Since(start) > 5*time.Second {
			t.Fatalf("after %v: %d samples, want 5", time.Since(start), m.Stats().Samples)
		}
		time.Sleep(time.Millisecond)
	}
	elapsed := time.Since(start)
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	// Four ticks follow the sample NewMonitor takes.
	if elapsed < 4*MinMonitorPeriod-time.Millisecond {
		t.Errorf("5 samples in %v; a %v period needs at least %v", elapsed, MinMonitorPeriod, 4*MinMonitorPeriod)
	}
	n := m.Stats().Samples
	calls := dev.count("PowerUsage")
	time.Sleep(4 * MinMonitorPeriod)
	if m.Stats().Samples != n || dev.count("PowerUsage") != calls {
		t.Errorf("sampling continued after Close: %d -> %d samples", n, m.Stats().Samples)
	}
	if err := m.Close(); err != nil {
		t.Errorf("second Close: %v", err)
	}
}

func TestMonitorDrops(t *testing.T) {
	clock := NewFakeClock(0, 0)
	m := newMonitor(newFakeDevice(), MonitorConfig{Clock: clock, Capacity: 3}, manualTicker(nil))
	defer m.Close()
	const p = DefaultMonitorPeriod
	// t=0 is NewMonitor's sample. A 30 ms gap is within 1.5 periods; the
	// 60 ms gap holds two missed periods.
	for _, gap := range []time.Duration{p, 30 * time.Millisecond, 60 * time.Millisecond, p} {
		clock.Advance(gap)
		m.sampleOnce()
	}
	got := m.Stats()
	want := MonitorStats{Period: p, Samples: 5, Missed: 2, Overwritten: 2}
	if got != want {
		t.Errorf("Stats() = %+v, want %+v", got, want)
	}
	var starts []time.Duration
	for _, s := range m.Samples(0, clock.NowMonotonic()) {
		starts = append(starts, time.Duration(s.QueryStart))
	}
	wantStarts := []time.Duration{50 * time.Millisecond, 110 * time.Millisecond, 130 * time.Millisecond}
	if !reflect.DeepEqual(starts, wantStarts) {
		t.Errorf("retained samples at %v, want the newest three %v", starts, wantStarts)
	}
	w := m.Window(0, clock.NowMonotonic())
	if w.Samples != 3 || w.Coverage >= 1 {
		t.Errorf("window over evicted samples: %d samples, coverage %v; want 3 and below 1", w.Samples, w.Coverage)
	}
}

func TestMonitorUnsupported(t *testing.T) {
	dev := newFakeDevice()
	dev.errs["Temperature"] = nvml.ErrNotSupported
	dev.errs["MemoryInfoV2"] = &nvml.SymbolError{Symbol: "nvmlDeviceGetMemoryInfo_v2"}
	dev.errs["PowerUsage"] = nvml.ErrUnknown
	clock := NewFakeClock(0, 0)
	m := newMonitor(dev, MonitorConfig{Clock: clock}, manualTicker(nil))
	defer m.Close()
	clock.Advance(DefaultMonitorPeriod)
	m.sampleOnce()

	for i, s := range m.Samples(0, clock.NowMonotonic()) {
		for name, f := range map[string]struct {
			got  Field
			want string
		}{
			"temperature":  {s.TemperatureC, ReasonUnsupported},
			"memory used":  {s.MemoryUsedBytes, ReasonUnsupported},
			"power":        {s.PowerMW, ReasonQueryFailure},
			"sm clock":     {s.SMClockMHz, ""},
			"gpu util":     {s.GPUUtilPct, ""},
			"clock events": {s.ClocksEventReasons, ""},
		} {
			if f.got.Unavailable != f.want {
				t.Errorf("sample %d %s: Unavailable = %q, want %q", i, name, f.got.Unavailable, f.want)
			}
			if f.want != "" && f.got.Value != 0 {
				t.Errorf("sample %d %s: unavailable field holds %d", i, name, f.got.Value)
			}
		}
		if s.TemperatureC.OK() || s.MemoryUsedBytes.OK() || !s.SMClockMHz.OK() {
			t.Errorf("sample %d: OK disagrees with Unavailable: %+v", i, s)
		}
	}
	// Unsupported is final and not asked again; a failed query is retried.
	for name, want := range map[string]int{"Temperature": 1, "MemoryInfoV2": 1, "PowerUsage": 2, "ClockInfo(sm)": 2} {
		if got := dev.count(name); got != want {
			t.Errorf("%s called %d times, want %d", name, got, want)
		}
	}

	w := m.Window(0, clock.NowMonotonic())
	if w.TemperatureC.Samples != 0 || w.TemperatureC.Unavailable != ReasonUnsupported {
		t.Errorf("window temperature = %+v, want unsupported with no samples", w.TemperatureC)
	}
	a := w.Attrs()
	for _, k := range []string{"gpu.temperature_c.min", "gpu.temperature_c.max", "gpu.temperature_c.mean"} {
		if v, ok := a[k]; ok {
			t.Errorf("unsupported temperature exported %s = %v", k, v)
		}
	}
	if got, want := a["gpu.telemetry.unavailable_fields"], "temperature_c=unsupported"; got != want {
		t.Errorf("unavailable_fields = %v, want %q", got, want)
	}
	if got := a["gpu.sm_clock_mhz.max"]; got != int64(2040) {
		t.Errorf("sm_clock_mhz.max = %v, want 2040", got)
	}
}

// TestMonitorRealBinding samples through nvml.Device itself without
// initializing NVML. Each query goes through the binding's library and
// symbol lookup and must fail, so every field is recorded unavailable,
// never as a zero reading.
func TestMonitorRealBinding(t *testing.T) {
	m := NewMonitor(nvml.Device(0), MonitorConfig{})
	defer m.Close()
	samples := m.Samples(0, m.Now())
	if len(samples) == 0 {
		t.Fatal("no sample from NewMonitor")
	}
	s := samples[0]
	v := reflect.ValueOf(s)
	for i := range v.NumField() {
		f, ok := v.Field(i).Interface().(Field)
		if !ok {
			continue
		}
		name := v.Type().Field(i).Name
		if f.OK() || f.Value != 0 {
			t.Errorf("%s = %+v through an uninitialized binding; want unavailable", name, f)
		}
	}
	w := m.Window(0, m.Now())
	if w.SMClockMHz.Samples != 0 || w.Attrs()["gpu.sm_clock_mhz.min"] != nil {
		t.Errorf("window reported an SM clock with no reading: %+v", w.SMClockMHz)
	}
}

func TestMonitorNative(t *testing.T) {
	if os.Getenv("NVTELEMETRY_NATIVE_TEST") != "1" {
		t.Skip("set NVTELEMETRY_NATIVE_TEST=1 under gpu-lock to sample a real GPU")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" && os.Getenv("NVTELEMETRY_ALLOW_UNLOCKED") != "1" {
		t.Fatal("NVTELEMETRY_NATIVE_TEST=1 requires running under gpu-lock (GPU_LOCK_HELD must be set)")
	}
	m, err := OpenMonitor(0, MonitorConfig{})
	if err != nil {
		t.Fatal(err)
	}
	start := m.Now()
	time.Sleep(500 * time.Millisecond)
	end := m.Now()
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	samples := m.Samples(start, end)
	if len(samples) < 10 {
		t.Fatalf("%d samples in 500 ms at %v", len(samples), DefaultMonitorPeriod)
	}
	var cost time.Duration
	for _, s := range samples {
		cost += time.Duration(s.QueryEnd - s.QueryStart)
	}
	s := samples[len(samples)-1]
	t.Logf("stats %+v; mean sample cost %v", m.Stats(), cost/time.Duration(len(samples)))
	t.Logf("last sample %+v", s)
	if !s.SMClockMHz.OK() || s.SMClockMHz.Value == 0 {
		t.Errorf("SM clock = %+v, want a reading", s.SMClockMHz)
	}
	t.Logf("window attrs %v", m.Window(start, end).Attrs())

	if err := nvml.Init(); err != nil {
		t.Fatal(err)
	}
	defer nvml.Shutdown()
	dev, err := nvml.NewDeviceByIndex(0)
	if err != nil {
		t.Fatal(err)
	}
	pci, err := dev.PciInfo()
	if err != nil {
		t.Fatal(err)
	}
	busID := strings.TrimRight(string(pci.BusId[:]), "\x00")
	mp, err := OpenMonitorPCI(busID, MonitorConfig{})
	if err != nil {
		t.Fatalf("OpenMonitorPCI(%q): %v", busID, err)
	}
	if err := mp.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestWindowEmpty(t *testing.T) {
	clock := NewFakeClock(0, 0)
	m := newMonitor(newFakeDevice(), MonitorConfig{Clock: clock}, manualTicker(nil))
	defer m.Close()
	clock.Advance(DefaultMonitorPeriod)
	m.sampleOnce()

	ms := int64(time.Millisecond)
	tests := []struct {
		name       string
		start, end int64
		want       string
	}{
		{"between samples", 1 * ms, 19 * ms, ReasonNoSamples},
		{"after samples", 30 * ms, 40 * ms, ReasonNoSamples},
		{"reversed", 20 * ms, 0, ReasonInvalidWindow},
		{"empty interval", 20 * ms, 20 * ms, ReasonInvalidWindow},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			w := m.Window(tt.start, tt.end)
			if w.Unavailable != tt.want || w.Samples != 0 {
				t.Fatalf("Window = %q with %d samples, want %q", w.Unavailable, w.Samples, tt.want)
			}
			if w.TemperatureC.Samples != 0 || w.SMClockMHz.Samples != 0 || w.ClocksEventReasons.Value != 0 {
				t.Errorf("empty window has readings: %+v", w)
			}
			a := w.Attrs()
			if a["gpu.telemetry.unavailable"] != tt.want || a["gpu.telemetry.samples"] != int64(0) {
				t.Errorf("Attrs() = %v, want unavailable %q and 0 samples", a, tt.want)
			}
			for k := range a {
				if !strings.HasPrefix(k, "gpu.telemetry.") {
					t.Errorf("empty window exported reading %s = %v", k, a[k])
				}
			}
		})
	}
}

func TestWindowSummary(t *testing.T) {
	dev := newFakeDevice()
	clock := NewFakeClock(0, 0)
	m := newMonitor(dev, MonitorConfig{Clock: clock}, manualTicker(nil))
	defer m.Close()
	// NewMonitor sampled at t=0 with reasons 0. Samples follow at 20, 40,
	// 60 and 80 ms.
	steps := []struct {
		temp, sm uint32
		reasons  uint64
	}{
		{64, 1980, nvml.ClocksEventReasonGpuIdle},
		{66, 1950, nvml.ClocksEventReasonSwPowerCap},
		{63, 2010, 0},
		{70, 1890, nvml.ClocksThrottleReasonHwThermalSlowdown | 0x800},
	}
	for _, s := range steps {
		clock.Advance(DefaultMonitorPeriod)
		dev.set(func(d *fakeDevice) { d.temp, d.sm, d.reasons = s.temp, s.sm, s.reasons })
		m.sampleOnce()
	}
	ms := int64(time.Millisecond)
	w := m.Window(0, 100*ms)
	if w.Samples != 5 || w.Unavailable != "" || w.Coverage != 1 {
		t.Errorf("Window: %d samples, coverage %v, unavailable %q; want 5, 1, \"\"", w.Samples, w.Coverage, w.Unavailable)
	}
	wantTemp := FieldSummary{Samples: 5, Min: 61, Max: 70, Mean: (61 + 64 + 66 + 63 + 70) / 5.0}
	if w.TemperatureC != wantTemp {
		t.Errorf("TemperatureC = %+v, want %+v", w.TemperatureC, wantTemp)
	}
	if w.SMClockMHz.Min != 1890 || w.SMClockMHz.Max != 2040 {
		t.Errorf("SMClockMHz = %+v, want min 1890 max 2040", w.SMClockMHz)
	}
	wantMask := nvml.ClocksEventReasonGpuIdle | nvml.ClocksEventReasonSwPowerCap | nvml.ClocksThrottleReasonHwThermalSlowdown | 0x800
	if w.ClocksEventReasons != (Field{Value: wantMask}) {
		t.Errorf("ClocksEventReasons = %+v, want union 0x%x", w.ClocksEventReasons, wantMask)
	}
	a := w.Attrs()
	if got, want := a["gpu.clocks_event_reasons"], "gpu_idle,sw_power_cap,hw_thermal_slowdown,0x800"; got != want {
		t.Errorf("clocks_event_reasons = %v, want %q", got, want)
	}
	if got, want := a["gpu.clocks_event_reasons_mask"], "0x845"; got != want {
		t.Errorf("clocks_event_reasons_mask = %v, want %q", got, want)
	}

	// A window that excludes the reason-bearing samples has no reasons;
	// it says none rather than omitting the attribute.
	if got := m.Window(50*ms, 70*ms).Attrs()["gpu.clocks_event_reasons"]; got != "none" {
		t.Errorf("window with no reason bits: clocks_event_reasons = %v, want none", got)
	}
	// Half the window lies past the last sample's period.
	if got := m.Window(80*ms, 120*ms).Coverage; got != 0.5 {
		t.Errorf("coverage past the last sample = %v, want 0.5", got)
	}
}

func TestClocksEventReasonNames(t *testing.T) {
	tests := []struct {
		mask uint64
		want []string
	}{
		{0, nil},
		{nvml.ClocksEventReasonGpuIdle, []string{"gpu_idle"}},
		{nvml.ClocksEventReasonAll, []string{"gpu_idle", "applications_clocks_setting", "sw_power_cap", "hw_slowdown", "sync_boost", "sw_thermal_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown", "display_clocks_setting", "board_limit", "reliability"}},
		{1 << 40, []string{"0x10000000000"}},
	}
	for _, tt := range tests {
		if got := ClocksEventReasonNames(tt.mask); !reflect.DeepEqual(got, tt.want) {
			t.Errorf("ClocksEventReasonNames(0x%x) = %q, want %q", tt.mask, got, tt.want)
		}
	}
}

func clockWindow(mean float64) SpanWindow {
	return SpanWindow{Samples: 5, Coverage: 1, SMClockMHz: FieldSummary{Samples: 5, Min: uint64(mean), Max: uint64(mean), Mean: mean}}
}

func TestStable(t *testing.T) {
	tests := []struct {
		name      string
		windows   []SpanWindow
		tolerance float64
		wantErr   bool
	}{
		{"1% default", []SpanWindow{clockWindow(2000), clockWindow(2020)}, 0, false},
		{"3% default", []SpanWindow{clockWindow(2000), clockWindow(2060)}, 0, true},
		{"3% ABBA", []SpanWindow{clockWindow(2000), clockWindow(2060), clockWindow(2060), clockWindow(2000)}, 0, true},
		// These two fail if the tolerance argument is ignored.
		{"3% within 5%", []SpanWindow{clockWindow(2000), clockWindow(2060)}, 0.05, false},
		{"1% beyond 0.5%", []SpanWindow{clockWindow(2000), clockWindow(2020)}, 0.005, true},
		{"one window", []SpanWindow{clockWindow(2000)}, 0, false},
		{"no samples", []SpanWindow{clockWindow(2000), {Unavailable: ReasonNoSamples}}, 0, true},
		{"no sm clock", []SpanWindow{clockWindow(2000), {Samples: 3, SMClockMHz: FieldSummary{Unavailable: ReasonUnsupported}}}, 0, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := Stable(tt.windows, tt.tolerance)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Stable() = %v, want error %v", err, tt.wantErr)
			}
			var de *ClockDriftError
			if err != nil && !errors.As(err, &de) {
				t.Fatalf("Stable() error %T, want *ClockDriftError", err)
			}
		})
	}
	err := Stable([]SpanWindow{clockWindow(2000), clockWindow(2060), clockWindow(2010)}, 0)
	var de *ClockDriftError
	if !errors.As(err, &de) || de.Low != 0 || de.High != 1 || de.Tolerance != DefaultClockTolerance {
		t.Fatalf("Stable() = %#v, want low 0, high 1, default tolerance", err)
	}
	if want := "sm clock spread 3.00% exceeds 2.00%: window 0 at 2000 MHz, window 1 at 2060 MHz"; err.Error() != want {
		t.Errorf("Error() = %q, want %q", err, want)
	}
}

// TestAttrsRegistered checks every key Attrs can emit against the cudaotlp
// vocabulary.
func TestAttrsRegistered(t *testing.T) {
	dev := newFakeDevice()
	dev.reasons = nvml.ClocksEventReasonSwPowerCap
	m := newMonitor(dev, MonitorConfig{Clock: NewFakeClock(0, 0)}, manualTicker(nil))
	defer m.Close()
	full := m.Window(0, 1)
	bare := newFakeDevice()
	for _, k := range []string{"Temperature", "ClockInfo(sm)", "CurrentClocksEventReasons"} {
		bare.errs[k] = nvml.ErrNotSupported
	}
	mb := newMonitor(bare, MonitorConfig{Clock: NewFakeClock(0, 0)}, manualTicker(nil))
	defer mb.Close()
	windows := []SpanWindow{full, mb.Window(0, 1), m.Window(5, 6)}
	seen := map[string]bool{}
	for _, w := range windows {
		for k, v := range w.Attrs() {
			seen[k] = true
			if !spanschema.Valid(k) {
				t.Errorf("attribute %q is not registered in cudaotlp", k)
			}
			switch v.(type) {
			case int64, float64, string:
			default:
				t.Errorf("attribute %q has type %T", k, v)
			}
		}
	}
	if len(seen) != 13 {
		t.Errorf("windows emitted %d distinct keys, want all 13: %v", len(seen), seen)
	}
}

// BenchmarkMonitorSample measures one sample's own cost against a fake
// device: the bookkeeping around the seven NVML reads. On an L4 one NVML
// read cost 1.5-2.0 µs (cudaprof edge-clock read_nanos 1557-2033), so a
// real sample costs about 10-15 µs, on the monitor's goroutine.
func BenchmarkMonitorSample(b *testing.B) {
	m := newMonitor(newFakeDevice(), MonitorConfig{}, manualTicker(nil))
	defer m.Close()
	for b.Loop() {
		m.sampleOnce()
	}
}

// TestOpenMonitorPCIAbsent checks that a bus ID no GPU has, or a host
// without NVML, is an error and not a Monitor of some other device.
func TestOpenMonitorPCIAbsent(t *testing.T) {
	m, err := OpenMonitorPCI("ffff:ff:1f.7", MonitorConfig{})
	if err == nil {
		m.Close()
		t.Fatal("OpenMonitorPCI opened a monitor for a bus ID no GPU has")
	}
}
