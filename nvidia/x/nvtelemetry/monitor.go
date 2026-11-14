package nvtelemetry

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

// Monitor periods.
const (
	DefaultMonitorPeriod = 20 * time.Millisecond
	MinMonitorPeriod     = 5 * time.Millisecond
)

// DefaultMonitorCapacity is the number of samples a Monitor retains by
// default: about 82 seconds at DefaultMonitorPeriod.
const DefaultMonitorCapacity = 4096

// Window unavailable reasons.
const (
	ReasonNoSamples     = "no_samples"
	ReasonInvalidWindow = "invalid_window"
)

// MonitorDevice is the set of NVML device queries a [Monitor] makes.
// [nvml.Device] implements it; tests substitute a fake.
type MonitorDevice interface {
	Temperature(nvml.TemperatureSensors) (uint32, error)
	ClockInfo(nvml.ClockType) (uint32, error)
	PowerUsage() (uint32, error)
	UtilizationRates() (nvml.Utilization, error)
	MemoryInfoV2() (nvml.MemoryV2, error)
	CurrentClocksEventReasons() (uint64, error)
}

var _ MonitorDevice = nvml.Device(0)

// MonitorConfig configures a [Monitor]. The zero value is usable.
type MonitorConfig struct {
	// Period is the sampling period. Zero means DefaultMonitorPeriod;
	// a period below MinMonitorPeriod is raised to it.
	Period time.Duration

	// Capacity is the number of samples retained. Zero means
	// DefaultMonitorCapacity. When the ring is full the oldest sample is
	// overwritten and counted in MonitorStats.Overwritten.
	Capacity int

	// Clock stamps the samples. Nil means RealClock. Window bounds must
	// be in the same clock domain; see Monitor.Now.
	Clock Clock
}

// A Field is one sampled value. A field NVML did not return is recorded
// with the reason in Unavailable and a zero Value that is not a reading.
type Field struct {
	Value       uint64
	Unavailable string
}

// OK reports whether f holds a reading.
func (f Field) OK() bool { return f.Unavailable == "" }

// A DeviceSample is one pass over the monitored device's fields.
//
// QueryStart and QueryEnd bound the NVML calls on the monitor's host
// monotonic clock. They are query times, not sensor times: NVML does not
// say when the driver last refreshed a value, and some refresh slowly
// (a GB10 held one power value for 400-600 ms). A sample is the driver's
// most recent value at the time of the query.
type DeviceSample struct {
	QueryStart int64
	QueryEnd   int64

	TemperatureC       Field
	SMClockMHz         Field
	MemClockMHz        Field
	PowerMW            Field
	GPUUtilPct         Field
	MemUtilPct         Field
	MemoryUsedBytes    Field
	ClocksEventReasons Field
}

// MonitorStats counts a Monitor's samples and losses.
type MonitorStats struct {
	Period time.Duration

	// Samples is the number of samples taken.
	Samples uint64

	// Missed is the number of periods with no sample because the
	// previous one ran late, measured from the gaps between query starts.
	Missed uint64

	// Overwritten is the number of samples evicted from the full ring.
	Overwritten uint64
}

// A Monitor samples one GPU through NVML on its own goroutine and keeps
// the samples in a bounded ring, so that a trace span can be annotated
// with the GPU state during it (see Monitor.Window). It is safe for
// concurrent use.
//
// The cost is off the caller's thread: one sample is seven NVML reads,
// and an NVML read cost 1.5-2 µs on an L4.
type Monitor struct {
	dev     MonitorDevice
	clock   Clock
	period  time.Duration
	release func() error

	// unsupported holds the fields NVML reported unsupported; later
	// samples record them without asking again. Only the sampling
	// goroutine touches it after NewMonitor returns.
	unsupported [numMonitorFields]bool
	prevStart   int64
	sampled     bool

	mu    sync.Mutex
	ring  []DeviceSample
	head  int // index of the oldest sample
	n     int
	stats MonitorStats

	stop      chan struct{}
	done      chan struct{}
	closeOnce sync.Once
	closeErr  error
}

// OpenMonitor initializes NVML and starts a Monitor for the device at
// NVML index. Close shuts NVML down.
func OpenMonitor(index uint32, cfg MonitorConfig) (*Monitor, error) {
	if err := nvml.Init(); err != nil {
		return nil, fmt.Errorf("nvml init: %w", err)
	}
	dev, err := nvml.NewDeviceByIndex(index)
	if err != nil {
		nvml.Shutdown()
		return nil, fmt.Errorf("nvml device %d: %w", index, err)
	}
	m := newMonitor(dev, cfg, newTimeTicker)
	m.release = nvml.Shutdown
	return m, nil
}

// OpenMonitorPCI is OpenMonitor for the device at PCI bus ID busID, as
// CUDA's cuDeviceGetPCIBusId and NVML both spell it ("0000:00:04.0"). A
// bus ID names the same GPU to CUDA and NVML, while a CUDA ordinal and an
// NVML index can differ: under CUDA_VISIBLE_DEVICES=1, CUDA device 0 is
// NVML device 1.
func OpenMonitorPCI(busID string, cfg MonitorConfig) (*Monitor, error) {
	if err := nvml.Init(); err != nil {
		return nil, fmt.Errorf("nvml init: %w", err)
	}
	dev, err := nvml.NewDeviceByPciBusId(busID)
	if err != nil {
		nvml.Shutdown()
		return nil, fmt.Errorf("nvml device %s: %w", busID, err)
	}
	m := newMonitor(dev, cfg, newTimeTicker)
	m.release = nvml.Shutdown
	return m, nil
}

// NewMonitor starts a Monitor for dev. It takes the first sample before
// returning, which absorbs NVML's slow first reads. The caller keeps
// ownership of NVML; Close does not shut it down.
func NewMonitor(dev MonitorDevice, cfg MonitorConfig) *Monitor {
	return newMonitor(dev, cfg, newTimeTicker)
}

type ticker func(time.Duration) (<-chan time.Time, func())

func newTimeTicker(d time.Duration) (<-chan time.Time, func()) {
	t := time.NewTicker(d)
	return t.C, t.Stop
}

func newMonitor(dev MonitorDevice, cfg MonitorConfig, tick ticker) *Monitor {
	if cfg.Period == 0 {
		cfg.Period = DefaultMonitorPeriod
	}
	cfg.Period = max(cfg.Period, MinMonitorPeriod)
	if cfg.Capacity <= 0 {
		cfg.Capacity = DefaultMonitorCapacity
	}
	if cfg.Clock == nil {
		cfg.Clock = RealClock{}
	}
	m := &Monitor{
		dev:    dev,
		clock:  cfg.Clock,
		period: cfg.Period,
		ring:   make([]DeviceSample, cfg.Capacity),
		stats:  MonitorStats{Period: cfg.Period},
		stop:   make(chan struct{}),
		done:   make(chan struct{}),
	}
	m.sampleOnce()
	c, stopTick := tick(cfg.Period)
	go m.run(c, stopTick)
	return m
}

func (m *Monitor) run(tick <-chan time.Time, stopTick func()) {
	defer close(m.done)
	defer stopTick()
	for {
		select {
		case <-m.stop:
			return
		case <-tick:
			m.sampleOnce()
		}
	}
}

// Close stops sampling and, for a Monitor from OpenMonitor, shuts NVML
// down. Samples remain readable. Close is idempotent.
func (m *Monitor) Close() error {
	m.closeOnce.Do(func() {
		close(m.stop)
		<-m.done
		if m.release != nil {
			if err := m.release(); err != nil {
				m.closeErr = fmt.Errorf("nvml shutdown: %w", err)
			}
		}
	})
	return m.closeErr
}

// Now returns the current time in the monitor's clock domain, the domain
// of DeviceSample query times and Window bounds.
func (m *Monitor) Now() int64 { return m.clock.NowMonotonic() }

// Stats returns the sample and loss counts so far.
func (m *Monitor) Stats() MonitorStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

const (
	fieldTemperature = iota
	fieldSMClock
	fieldMemClock
	fieldPower
	fieldUtilization
	fieldMemory
	fieldReasons
	numMonitorFields
)

// monitorReason classifies err. A symbol the loaded library does not
// export is unsupported by that driver, not a failed query.
func monitorReason(err error) string {
	var se *nvml.SymbolError
	if errors.As(err, &se) && se.Err == nil {
		return ReasonUnsupported
	}
	return ClassifyNVMLError(err)
}

// read queries field i with q unless it is known to be unsupported.
func (m *Monitor) read(i int, q func() error) string {
	if m.unsupported[i] {
		return ReasonUnsupported
	}
	err := q()
	if err == nil {
		return ""
	}
	r := monitorReason(err)
	if r == ReasonUnsupported {
		m.unsupported[i] = true
	}
	return r
}

func (m *Monitor) sampleOnce() {
	var s DeviceSample
	s.QueryStart = m.clock.NowMonotonic()
	u32 := func(f *Field, i int, q func() (uint32, error)) {
		f.Unavailable = m.read(i, func() error {
			v, err := q()
			f.Value = uint64(v)
			return err
		})
		if !f.OK() {
			f.Value = 0
		}
	}
	u32(&s.TemperatureC, fieldTemperature, func() (uint32, error) { return m.dev.Temperature(nvml.TemperatureGpu) })
	u32(&s.SMClockMHz, fieldSMClock, func() (uint32, error) { return m.dev.ClockInfo(nvml.ClockSm) })
	u32(&s.MemClockMHz, fieldMemClock, func() (uint32, error) { return m.dev.ClockInfo(nvml.ClockMem) })
	u32(&s.PowerMW, fieldPower, m.dev.PowerUsage)

	var util nvml.Utilization
	r := m.read(fieldUtilization, func() (err error) { util, err = m.dev.UtilizationRates(); return err })
	s.GPUUtilPct, s.MemUtilPct = Field{Unavailable: r}, Field{Unavailable: r}
	if r == "" {
		s.GPUUtilPct.Value, s.MemUtilPct.Value = uint64(util.Gpu), uint64(util.Memory)
	}

	var mem nvml.MemoryV2
	r = m.read(fieldMemory, func() (err error) { mem, err = m.dev.MemoryInfoV2(); return err })
	s.MemoryUsedBytes = Field{Unavailable: r}
	if r == "" {
		s.MemoryUsedBytes.Value = mem.Used
	}

	var reasons uint64
	r = m.read(fieldReasons, func() (err error) { reasons, err = m.dev.CurrentClocksEventReasons(); return err })
	s.ClocksEventReasons = Field{Unavailable: r}
	if r == "" {
		s.ClocksEventReasons.Value = reasons
	}
	s.QueryEnd = m.clock.NowMonotonic()

	var missed uint64
	if m.sampled {
		if gap := time.Duration(s.QueryStart - m.prevStart); gap > m.period*3/2 {
			missed = uint64((gap+m.period/2)/m.period) - 1
		}
	}
	m.prevStart, m.sampled = s.QueryStart, true

	m.mu.Lock()
	defer m.mu.Unlock()
	m.stats.Samples++
	m.stats.Missed += missed
	if m.n == len(m.ring) {
		m.ring[m.head] = s
		m.head = (m.head + 1) % len(m.ring)
		m.stats.Overwritten++
		return
	}
	m.ring[(m.head+m.n)%len(m.ring)] = s
	m.n++
}

// Samples returns the retained samples whose queries lie within
// [start, end], oldest first.
func (m *Monitor) Samples(start, end int64) []DeviceSample {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []DeviceSample
	for i := range m.n {
		s := m.ring[(m.head+i)%len(m.ring)]
		if s.QueryStart >= start && s.QueryEnd <= end {
			out = append(out, s)
		}
	}
	return out
}

// A FieldSummary summarizes one field over a window. Samples counts the
// samples that held a reading. When it is zero, Unavailable says why and
// Min, Max and Mean are not readings.
type FieldSummary struct {
	Samples     int
	Min, Max    uint64
	Mean        float64
	Unavailable string
}

// A SpanWindow summarizes a Monitor's samples over a span's interval.
type SpanWindow struct {
	Start, End int64
	Period     time.Duration

	// Samples is the number of samples whose queries lie in the window.
	Samples int

	// Coverage is the fraction of the window within one period after a
	// sample's query start. A window shorter than the period, or one
	// whose samples were missed or overwritten, has coverage below 1.
	Coverage float64

	// Unavailable is ReasonNoSamples or ReasonInvalidWindow when the
	// window has no samples; the summaries below are then empty.
	Unavailable string

	TemperatureC FieldSummary
	SMClockMHz   FieldSummary

	// ClocksEventReasons is the union of the reason bits over the window.
	ClocksEventReasons Field
}

// Window summarizes the retained samples whose queries lie within
// [start, end], in the clock domain of Now. A window shorter than the
// period often holds no samples; it then reports ReasonNoSamples rather
// than zeros.
func (m *Monitor) Window(start, end int64) SpanWindow {
	w := SpanWindow{Start: start, End: end, Period: m.period}
	if end <= start {
		w.Unavailable = ReasonInvalidWindow
		return w
	}
	return summarize(w, m.Samples(start, end))
}

func summarize(w SpanWindow, samples []DeviceSample) SpanWindow {
	w.Samples = len(samples)
	if len(samples) == 0 {
		w.Unavailable = ReasonNoSamples
		return w
	}
	var covered int64
	cursor := w.Start
	for _, s := range samples {
		lo := max(s.QueryStart, cursor)
		hi := min(s.QueryStart+int64(w.Period), w.End)
		if hi > lo {
			covered += hi - lo
			cursor = hi
		}
	}
	w.Coverage = float64(covered) / float64(w.End-w.Start)

	w.TemperatureC = summarizeField(samples, func(s DeviceSample) Field { return s.TemperatureC })
	w.SMClockMHz = summarizeField(samples, func(s DeviceSample) Field { return s.SMClockMHz })

	reasons := &w.ClocksEventReasons
	read := false
	for _, s := range samples {
		r := s.ClocksEventReasons
		if !r.OK() {
			if !read {
				reasons.Unavailable = r.Unavailable
			}
			continue
		}
		reasons.Value |= r.Value
		reasons.Unavailable, read = "", true
	}
	return w
}

func summarizeField(samples []DeviceSample, get func(DeviceSample) Field) FieldSummary {
	var fs FieldSummary
	var sum float64
	for _, s := range samples {
		f := get(s)
		if !f.OK() {
			fs.Unavailable = f.Unavailable
			continue
		}
		if fs.Samples == 0 || f.Value < fs.Min {
			fs.Min = f.Value
		}
		fs.Max = max(fs.Max, f.Value)
		sum += float64(f.Value)
		fs.Samples++
	}
	if fs.Samples > 0 {
		fs.Mean = sum / float64(fs.Samples)
		fs.Unavailable = ""
	}
	return fs
}

// Attrs returns the window as cudaotlp span attributes. A window with no
// samples carries gpu.telemetry.unavailable and no GPU readings; a field
// with no readings is listed in gpu.telemetry.unavailable_fields as
// field=reason.
func (w SpanWindow) Attrs() map[string]any {
	a := map[string]any{
		"gpu.telemetry.samples":   int64(w.Samples),
		"gpu.telemetry.period_ms": float64(w.Period) / float64(time.Millisecond),
		"gpu.telemetry.coverage":  w.Coverage,
	}
	if w.Unavailable != "" {
		a["gpu.telemetry.unavailable"] = w.Unavailable
		return a
	}
	var missing []string
	if t := w.TemperatureC; t.Samples > 0 {
		a["gpu.temperature_c.min"] = int64(t.Min)
		a["gpu.temperature_c.max"] = int64(t.Max)
		a["gpu.temperature_c.mean"] = t.Mean
	} else {
		missing = append(missing, "temperature_c="+t.Unavailable)
	}
	if c := w.SMClockMHz; c.Samples > 0 {
		a["gpu.sm_clock_mhz.min"] = int64(c.Min)
		a["gpu.sm_clock_mhz.max"] = int64(c.Max)
		a["gpu.sm_clock_mhz.mean"] = c.Mean
	} else {
		missing = append(missing, "sm_clock_mhz="+c.Unavailable)
	}
	if r := w.ClocksEventReasons; r.OK() {
		names := ClocksEventReasonNames(r.Value)
		if len(names) == 0 {
			names = []string{"none"}
		}
		a["gpu.clocks_event_reasons"] = strings.Join(names, ",")
		a["gpu.clocks_event_reasons_mask"] = fmt.Sprintf("0x%x", r.Value)
	} else {
		missing = append(missing, "clocks_event_reasons="+r.Unavailable)
	}
	if len(missing) > 0 {
		a["gpu.telemetry.unavailable_fields"] = strings.Join(missing, ",")
	}
	return a
}

var clocksEventReasons = [...]struct {
	bit  uint64
	name string
}{
	{nvml.ClocksEventReasonGpuIdle, "gpu_idle"},
	{0x2, "applications_clocks_setting"},
	{nvml.ClocksEventReasonSwPowerCap, "sw_power_cap"},
	{nvml.ClocksThrottleReasonHwSlowdown, "hw_slowdown"},
	{nvml.ClocksEventReasonSyncBoost, "sync_boost"},
	{nvml.ClocksEventReasonSwThermalSlowdown, "sw_thermal_slowdown"},
	{nvml.ClocksThrottleReasonHwThermalSlowdown, "hw_thermal_slowdown"},
	{nvml.ClocksThrottleReasonHwPowerBrakeSlowdown, "hw_power_brake_slowdown"},
	{nvml.ClocksEventReasonDisplayClockSetting, "display_clocks_setting"},
	{nvml.ClocksEventReasonBoardLimit, "board_limit"},
	{nvml.ClocksEventReasonReliability, "reliability"},
}

// ClocksEventReasonNames returns the names of the clocks event reason bits
// set in mask, in bit order, using nvidia-smi's spellings. A bit with no
// name is spelled in hexadecimal.
func ClocksEventReasonNames(mask uint64) []string {
	var names []string
	for _, r := range clocksEventReasons {
		if mask&r.bit != 0 {
			names = append(names, r.name)
			mask &^= r.bit
		}
	}
	for bit := uint64(1); mask != 0; bit <<= 1 {
		if mask&bit != 0 {
			names = append(names, fmt.Sprintf("0x%x", bit))
			mask &^= bit
		}
	}
	return names
}

// DefaultClockTolerance is the relative SM clock spread Stable allows by
// default.
const DefaultClockTolerance = 0.02

// A ClockDriftError reports insufficient clock evidence, limiting clock
// event reasons, or observed SM clock extrema outside the tolerance.
type ClockDriftError struct {
	Low, High       int // indexes of the windows with the lowest minimum and highest maximum
	LowMHz, HighMHz float64
	Spread          float64 // (HighMHz - LowMHz) / LowMHz
	Tolerance       float64

	// Unavailable is set, with Low the window's index, when a window has
	// missing or unqualified clock evidence.
	Unavailable string
}

func (e *ClockDriftError) Error() string {
	if e.Unavailable != "" {
		return fmt.Sprintf("window %d has unusable clock evidence: %s", e.Low, e.Unavailable)
	}
	return fmt.Sprintf("sm clock spread %.2f%% exceeds %.2f%%: window %d at %.0f MHz, window %d at %.0f MHz",
		100*e.Spread, 100*e.Tolerance, e.Low, e.LowMHz, e.High, e.HighMHz)
}

// Stable reports whether observed SM clock extrema agree within tolerance,
// a fraction of the lowest reading. Zero tolerance means DefaultClockTolerance.
// Each window needs at least five samples and five finite positive SM readings,
// at least 80% effective coverage (window Coverage times the fraction of samples
// holding SM readings), and available clock event reasons with no active bits.
// All nonzero masks, including idle, application-clock settings and unknown
// bits, are conservatively refused. Missing, sparse, idle or throttled evidence does
// not establish a clock-qualified A/B comparison. A failure is a *ClockDriftError.
func Stable(windows []SpanWindow, tolerance float64) error {
	if tolerance == 0 {
		tolerance = DefaultClockTolerance
	}
	missing := func(i int, reason string) error {
		return &ClockDriftError{Low: i, Tolerance: tolerance, Unavailable: reason}
	}
	if math.IsNaN(tolerance) || math.IsInf(tolerance, 0) || tolerance < 0 {
		return missing(0, "invalid_clock_tolerance")
	}
	if len(windows) == 0 {
		return missing(0, ReasonNoSamples)
	}
	e := &ClockDriftError{Tolerance: tolerance, LowMHz: math.Inf(1), HighMHz: math.Inf(-1)}
	for i, w := range windows {
		c := w.SMClockMHz
		if w.Unavailable != "" {
			return missing(i, w.Unavailable)
		}
		if c.Samples == 0 {
			return missing(i, "no_sm_clock_samples")
		}
		if w.Samples < 5 || c.Samples < 5 || c.Samples > w.Samples {
			return missing(i, fmt.Sprintf("insufficient_clock_samples: window=%d sm=%d minimum=5", w.Samples, c.Samples))
		}
		if math.IsNaN(w.Coverage) || math.IsInf(w.Coverage, 0) || w.Coverage > 1 || w.Coverage*float64(c.Samples)/float64(w.Samples) < 0.8 {
			return missing(i, fmt.Sprintf("insufficient_clock_coverage: window=%g sm_fraction=%g effective=%g minimum=0.8", w.Coverage, float64(c.Samples)/float64(w.Samples), w.Coverage*float64(c.Samples)/float64(w.Samples)))
		}
		if c.Unavailable != "" || math.IsNaN(c.Mean) || math.IsInf(c.Mean, 0) || c.Mean <= 0 || c.Min == 0 || c.Min > c.Max || c.Mean < float64(c.Min) || c.Mean > float64(c.Max) {
			return missing(i, "invalid_sm_clock_reading")
		}
		if !w.ClocksEventReasons.OK() {
			return missing(i, "clock_event_reasons_unavailable: "+w.ClocksEventReasons.Unavailable)
		}
		if w.ClocksEventReasons.Value != 0 {
			return missing(i, "clock_event_reasons: "+strings.Join(ClocksEventReasonNames(w.ClocksEventReasons.Value), ","))
		}
		if float64(c.Min) < e.LowMHz {
			e.Low, e.LowMHz = i, float64(c.Min)
		}
		if float64(c.Max) > e.HighMHz {
			e.High, e.HighMHz = i, float64(c.Max)
		}
	}
	e.Spread = (e.HighMHz - e.LowMHz) / e.LowMHz
	if e.Spread > tolerance {
		return e
	}
	return nil
}
