package telemetry

import (
	"bytes"
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/nvml"
)

// armProcessPeriod is how often an ArmObserver samples the process list
// between Start and Finish.
const armProcessPeriod = 250 * time.Millisecond

// armProcessCapacity is the capacity of each process-list query.
const armProcessCapacity = 4096

// Prefixes of the ArmCheck.Unread entries.
const (
	unreadCompute = "compute_processes: "
	unreadMPS     = "mps_compute_processes: "
	unreadWindow  = "clock_window: "
	unreadSMClock = "sm_clock: "
	unreadReasons = "clocks_event_reasons: "
)

// A DeviceProcess is one process NVML reported holding a compute context
// on the observed device.
type DeviceProcess struct {
	PID             uint32 `json:"pid"`
	UsedMemoryBytes uint64 `json:"used_memory_bytes"`
}

// An ArmCheck is the retained evidence about the device around one timed
// arm: which foreign processes held a compute context on it, and what its
// SM clock did. It is JSON so a results file can carry it.
type ArmCheck struct {
	Arm        string `json:"arm"`
	DeviceUUID string `json:"device_uuid,omitempty"`

	// Group names the comparison the arm belongs to. SM clocks are
	// compared only among arms of one group: two concurrency levels, or
	// two shapes, are not arms of each other. Empty is a group too.
	Group string `json:"group,omitempty"`

	// ProcessSamples counts the process-list queries that succeeded.
	// Foreign lists every process seen in any of them that the caller's
	// owned predicate did not claim, by PID, once each.
	ProcessSamples int             `json:"process_samples"`
	Foreign        []DeviceProcess `json:"foreign_processes,omitempty"`

	// The clock fields summarize the SM clock over the arm's window.
	// ClockSamples counts the samples that held an SM reading.
	// ClockCoverage is the window's coverage times the fraction of its
	// samples that held an SM reading, the quantity Stable holds to 0.8.
	ClockSamples   int     `json:"clock_samples"`
	ClockCoverage  float64 `json:"clock_coverage"`
	SMClockMinMHz  uint64  `json:"sm_clock_min_mhz,omitempty"`
	SMClockMaxMHz  uint64  `json:"sm_clock_max_mhz,omitempty"`
	SMClockMeanMHz float64 `json:"sm_clock_mean_mhz,omitempty"`

	// ReasonBits is the union of the driver's clocks-event bits over the
	// window, verbatim; Reasons is ClocksEventReasonNames(ReasonBits).
	ReasonBits uint64   `json:"clocks_event_reason_bits"`
	Reasons    []string `json:"clocks_event_reasons,omitempty"`

	// Unread says why a part of the evidence is missing. A zero above
	// with an entry here was not read; it is not a zero reading.
	Unread []string `json:"unread,omitempty"`
}

// Environment states.
const (
	EnvironmentClear     = "clear"
	EnvironmentVoid      = "void"
	EnvironmentUnchecked = "unchecked"
)

// Kinds of EnvironmentReason. The first three void a comparison; EnvUnread
// leaves it unchecked.
const (
	EnvForeignProcess = "foreign_process" // a process the caller does not own held a context
	EnvClockReason    = "clock_reason"    // the driver reported a clock-reducing event
	EnvClockSpread    = "clock_spread"    // SM clocks differed between arms by more than the tolerance
	EnvUnread         = "unread"          // evidence is missing or too thin to judge
)

// An EnvironmentReason is one finding of JudgeArms. Callers decide by
// Kind; Text is for people and may be reworded.
type EnvironmentReason struct {
	Kind string `json:"kind"`
	Arm  string `json:"arm,omitempty"` // empty for a finding about a group of arms
	Text string `json:"text"`
}

// An Environment is the verdict over the arms of one comparison.
type Environment struct {
	State   string              `json:"state"`
	Reasons []EnvironmentReason `json:"reasons"` // empty, never nil, when State is clear
	Arms    []ArmCheck          `json:"arms"`
	Limits  string              `json:"limits"`
}

// environmentLimits is what no verdict of JudgeArms can say.
const environmentLimits = "sampled observations may miss brief activity; a clear verdict covers the sampled instants and windows only"

// settingReasons are the clocks-event bits that describe a state of the
// device or an operator's setting rather than a clock reduction. Pinning
// the clock is what an operator does to make a measurement repeatable.
const settingReasons = nvml.ClocksEventReasonGpuIdle |
	nvml.ClocksEventReasonApplicationsClocksSetting |
	nvml.ClocksEventReasonDisplayClockSetting

// JudgeArms judges arms together. tolerance is Stable's.
//
// A foreign process, a clock-reducing event (any clocks-event bit other
// than gpu_idle, applications_clocks_setting and display_clocks_setting,
// named or not), or SM clocks further apart than tolerance among the arms
// of one group make the environment void. Missing or thin evidence makes
// it unchecked. It is clear only when every arm has at least two process
// samples and the clock evidence Stable requires, and nothing was seen.
func JudgeArms(arms []ArmCheck, tolerance float64) Environment {
	env := Environment{State: EnvironmentUnchecked, Reasons: []EnvironmentReason{}, Arms: arms, Limits: environmentLimits}
	add := func(kind, arm, text string) {
		env.Reasons = append(env.Reasons, EnvironmentReason{Kind: kind, Arm: arm, Text: text})
	}
	if len(arms) == 0 {
		add(EnvUnread, "", "no arms")
	}
	for _, a := range arms {
		for _, p := range a.Foreign {
			add(EnvForeignProcess, a.Arm, fmt.Sprintf("arm %s: foreign process %d on the device", a.Arm, p.PID))
		}
		if bits := a.ReasonBits &^ settingReasons; bits != 0 {
			add(EnvClockReason, a.Arm, fmt.Sprintf("arm %s: device reported %s", a.Arm, strings.Join(ClocksEventReasonNames(bits), ",")))
		}
	}
	for _, a := range arms {
		if a.ProcessSamples < 2 {
			add(EnvUnread, a.Arm, fmt.Sprintf("arm %s: fewer than two process samples", a.Arm))
		}
		for _, u := range a.Unread {
			if !strings.HasPrefix(u, unreadMPS) {
				add(EnvUnread, a.Arm, fmt.Sprintf("arm %s: %s", a.Arm, u))
			}
		}
	}

	var groups []string
	for _, a := range arms {
		if !slices.Contains(groups, a.Group) {
			groups = append(groups, a.Group)
		}
	}
	for _, g := range groups {
		prefix := ""
		if g != "" {
			prefix = "group " + g + ": "
		}
		var names []string
		var windows []SpanWindow
		unread := ""
		for _, a := range arms {
			if a.Group != g {
				continue
			}
			if unread == "" && slices.ContainsFunc(a.Unread, clockUnread) {
				unread = a.Arm
			}
			names = append(names, a.Arm)
			windows = append(windows, SpanWindow{
				Samples:  a.ClockSamples,
				Coverage: a.ClockCoverage,
				SMClockMHz: FieldSummary{
					Samples: a.ClockSamples,
					Min:     a.SMClockMinMHz,
					Max:     a.SMClockMaxMHz,
					Mean:    a.SMClockMeanMHz,
				},
			})
		}
		if unread != "" {
			add(EnvUnread, "", fmt.Sprintf("%ssm clocks not compared: arm %s has unread clock evidence", prefix, unread))
			continue
		}
		err := Stable(windows, tolerance)
		if err == nil {
			continue
		}
		var drift *ClockDriftError
		if !errors.As(err, &drift) {
			add(EnvUnread, "", prefix+err.Error())
			continue
		}
		if drift.Unavailable != "" {
			add(EnvUnread, "", fmt.Sprintf("%s%v (window %d is arm %s)", prefix, err, drift.Low, names[drift.Low]))
			continue
		}
		add(EnvClockSpread, "", fmt.Sprintf("%s%v (window %d is arm %s, window %d is arm %s)",
			prefix, err, drift.Low, names[drift.Low], drift.High, names[drift.High]))
	}

	void := slices.ContainsFunc(env.Reasons, func(r EnvironmentReason) bool { return r.Kind != EnvUnread })
	switch {
	case void:
		env.State = EnvironmentVoid
	case len(env.Reasons) == 0:
		env.State = EnvironmentClear
	}
	return env
}

// clockUnread reports whether an Unread entry is about the clock evidence.
func clockUnread(entry string) bool {
	return strings.HasPrefix(entry, unreadWindow) || strings.HasPrefix(entry, unreadSMClock) || strings.HasPrefix(entry, unreadReasons)
}

// Require returns an error if e is void, or, when clear is set, if e is
// anything but clear. The error names the state and every reason's Text.
func (e Environment) Require(clear bool) error {
	if e.State == EnvironmentClear || e.State == EnvironmentUnchecked && !clear {
		return nil
	}
	texts := make([]string, len(e.Reasons))
	for i, r := range e.Reasons {
		texts[i] = r.Text
	}
	return fmt.Errorf("environment %s: %s", e.State, strings.Join(texts, "; "))
}

// ArmObserverDevice is the set of NVML queries an ArmObserver makes.
// [nvml.Device] implements it.
type ArmObserverDevice interface {
	MonitorDevice
	NVMLProcessQuery
}

var _ ArmObserverDevice = nvml.Device(0)

// An ArmObserver watches one device around timed arms: it samples the
// compute-process list at both ends of an arm and while it runs, and the
// SM clock throughout. One arm is observed at a time. An ArmObserver is
// safe for concurrent use.
type ArmObserver struct {
	dev     ArmObserverDevice
	uuid    string
	owned   func(pid uint32) bool
	monitor *Monitor
	release func() error

	mu      sync.Mutex
	buf     []nvml.ProcessInfo
	arm     string
	open    bool // between Start and Finish
	samples int
	foreign []DeviceProcess
	unread  []string

	stop      chan struct{}
	done      chan struct{}
	closeOnce sync.Once
	closeErr  error
}

// NewArmObserver starts an ArmObserver for dev. owned reports whether a
// PID belongs to the workload being timed; a nil owned claims nothing.
// The caller keeps ownership of NVML; Close does not shut it down.
func NewArmObserver(dev ArmObserverDevice, uuid string, cfg MonitorConfig, owned func(pid uint32) bool) *ArmObserver {
	return newArmObserver(dev, uuid, cfg, owned, newTimeTicker, newTimeTicker)
}

// OpenArmObserver initializes NVML and starts an ArmObserver for the
// device at NVML index. Close shuts NVML down.
func OpenArmObserver(index uint32, cfg MonitorConfig, owned func(pid uint32) bool) (*ArmObserver, error) {
	if err := nvml.Init(); err != nil {
		return nil, fmt.Errorf("nvml init: %w", err)
	}
	dev, err := nvml.NewDeviceByIndex(index)
	if err != nil {
		nvml.Shutdown()
		return nil, fmt.Errorf("nvml device %d: %w", index, err)
	}
	return openArmObserver(dev, cfg, owned)
}

// OpenArmObserverPCI is OpenArmObserver for the device at PCI bus ID
// busID, which names the same GPU to CUDA and NVML where a CUDA ordinal
// and an NVML index can differ.
func OpenArmObserverPCI(busID string, cfg MonitorConfig, owned func(pid uint32) bool) (*ArmObserver, error) {
	if err := nvml.Init(); err != nil {
		return nil, fmt.Errorf("nvml init: %w", err)
	}
	dev, err := nvml.NewDeviceByPciBusId(busID)
	if err != nil {
		nvml.Shutdown()
		return nil, fmt.Errorf("nvml device %s: %w", busID, err)
	}
	return openArmObserver(dev, cfg, owned)
}

// openArmObserver starts an ArmObserver for a device of an initialized
// NVML, which the observer then owns.
func openArmObserver(dev nvml.Device, cfg MonitorConfig, owned func(pid uint32) bool) (*ArmObserver, error) {
	uuid, err := dev.UUID()
	if err != nil {
		nvml.Shutdown()
		return nil, fmt.Errorf("nvml device uuid: %w", err)
	}
	o := newArmObserver(dev, uuid, cfg, owned, newTimeTicker, newTimeTicker)
	o.release = nvml.Shutdown
	return o, nil
}

// newArmObserver is NewArmObserver with the two sample sources as
// parameters: clockTick drives the inner Monitor, processTick the
// process sampling between Start and Finish.
func newArmObserver(dev ArmObserverDevice, uuid string, cfg MonitorConfig,
	owned func(pid uint32) bool, clockTick, processTick ticker) *ArmObserver {
	if owned == nil {
		owned = func(uint32) bool { return false }
	}
	o := &ArmObserver{
		dev:     dev,
		uuid:    uuid,
		owned:   owned,
		monitor: newMonitor(dev, cfg, clockTick),
		buf:     make([]nvml.ProcessInfo, armProcessCapacity),
		stop:    make(chan struct{}),
		done:    make(chan struct{}),
	}
	c, stopTick := processTick(armProcessPeriod)
	go o.run(c, stopTick)
	return o
}

func (o *ArmObserver) run(tick <-chan time.Time, stopTick func()) {
	defer close(o.done)
	defer stopTick()
	for {
		select {
		case <-o.stop:
			return
		case <-tick:
			o.sampleProcesses()
		}
	}
}

// Now returns the ArmObserver's clock, for bounding windows.
func (o *ArmObserver) Now() int64 { return o.monitor.Now() }

// sampleProcesses takes one sample of the device's compute-process list
// into the open arm; outside an arm it does nothing. It calls the
// NVMLProcessQuery methods directly rather than QueryNVMLProcesses, which
// needs a pinned entity snapshot and fails the whole call when one source
// (MPS, on most hosts) is unsupported.
func (o *ArmObserver) sampleProcesses() {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.open {
		o.sampleLocked()
	}
}

// sampleLocked is sampleProcesses with o.mu held and an arm open. It
// returns the compute query's error.
func (o *ArmObserver) sampleLocked() error {
	n, err := o.dev.ComputeRunningProcessesInto(o.buf)
	if err != nil {
		o.noteUnread(unreadCompute + err.Error())
		return err
	}
	o.samples++
	o.noteForeign(o.buf[:n])
	if n, err := o.dev.MPSComputeRunningProcessesInto(o.buf); err != nil {
		o.noteUnread(unreadMPS + err.Error())
	} else {
		o.noteForeign(o.buf[:n])
	}
	return nil
}

func (o *ArmObserver) noteUnread(entry string) {
	if !slices.Contains(o.unread, entry) {
		o.unread = append(o.unread, entry)
	}
}

func (o *ArmObserver) noteForeign(procs []nvml.ProcessInfo) {
	for _, p := range procs {
		if o.owned(p.Pid) || slices.ContainsFunc(o.foreign, func(f DeviceProcess) bool { return f.PID == p.Pid }) {
			continue
		}
		o.foreign = append(o.foreign, DeviceProcess{PID: p.Pid, UsedMemoryBytes: p.UsedGpuMemory})
	}
}

// Start samples the process list and returns a *ContendedError if a
// foreign process is on the device. A query failure is returned as an
// error too: a device that cannot be read cannot be shown free.
//
// The arm is open either way, so a caller that goes on despite the error
// still gets the foreign process or the failed query from Finish.
func (o *ArmObserver) Start(arm string) error {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.arm, o.open = arm, true
	o.samples, o.foreign, o.unread = 0, nil, nil
	if err := o.sampleLocked(); err != nil {
		return fmt.Errorf("arm %s: compute processes: %w", arm, err)
	}
	if len(o.foreign) > 0 {
		return &ContendedError{Arm: arm, Processes: slices.Clone(o.foreign)}
	}
	return nil
}

// Finish samples the process list again and returns the evidence for the
// arm begun by Start, with clocks summarized over [start, end] in the
// domain of Now. If end <= start the clock part is recorded as unread.
func (o *ArmObserver) Finish(start, end int64) ArmCheck {
	o.mu.Lock()
	if o.open {
		o.sampleLocked()
	} else {
		o.arm, o.samples, o.foreign = "", 0, nil
		o.unread = []string{unreadCompute + "no arm started"}
	}
	o.open = false
	c := ArmCheck{
		Arm:            o.arm,
		DeviceUUID:     o.uuid,
		ProcessSamples: o.samples,
		Foreign:        slices.Clone(o.foreign),
		Unread:         slices.Clone(o.unread),
	}
	o.mu.Unlock()
	slices.SortFunc(c.Foreign, func(a, b DeviceProcess) int { return cmp.Compare(a.PID, b.PID) })
	o.Clocks(&c, start, end)
	return c
}

// Clocks replaces the clock part of c, and its clock entries in Unread,
// with the summary over [start, end]. It serves a caller that learns an
// arm's exact window only after the arm has finished.
func (o *ArmObserver) Clocks(c *ArmCheck, start, end int64) {
	c.Unread = slices.DeleteFunc(c.Unread, clockUnread)
	c.ClockSamples, c.ClockCoverage = 0, 0
	c.SMClockMinMHz, c.SMClockMaxMHz, c.SMClockMeanMHz = 0, 0, 0
	c.ReasonBits, c.Reasons = 0, nil
	if end <= start {
		c.Unread = append(c.Unread, unreadWindow+"no window")
		return
	}
	w := o.monitor.Window(start, end)
	sm := w.SMClockMHz
	c.ClockSamples = sm.Samples
	if w.Samples > 0 {
		c.ClockCoverage = w.Coverage * float64(sm.Samples) / float64(w.Samples)
	}
	c.SMClockMinMHz, c.SMClockMaxMHz, c.SMClockMeanMHz = sm.Min, sm.Max, sm.Mean
	if w.ClocksEventReasons.OK() {
		c.ReasonBits = w.ClocksEventReasons.Value
		c.Reasons = ClocksEventReasonNames(c.ReasonBits)
	}
	for _, u := range []struct{ prefix, reason string }{
		{unreadWindow, w.Unavailable},
		{unreadSMClock, sm.Unavailable},
		{unreadReasons, w.ClocksEventReasons.Unavailable},
	} {
		if u.reason != "" {
			c.Unread = append(c.Unread, u.prefix+u.reason)
		}
	}
}

// Close stops the ArmObserver and, for one from OpenArmObserver or
// OpenArmObserverPCI, shuts NVML down. Close is idempotent.
func (o *ArmObserver) Close() error {
	o.closeOnce.Do(func() {
		close(o.stop)
		<-o.done
		o.closeErr = o.monitor.Close()
		if o.release != nil {
			if err := o.release(); err != nil && o.closeErr == nil {
				o.closeErr = fmt.Errorf("nvml shutdown: %w", err)
			}
		}
	})
	return o.closeErr
}

// A ContendedError reports foreign processes on the device.
type ContendedError struct {
	Arm       string
	Processes []DeviceProcess
}

func (e *ContendedError) Error() string {
	pids := make([]string, len(e.Processes))
	for i, p := range e.Processes {
		pids[i] = strconv.FormatUint(uint64(p.PID), 10)
	}
	noun := "process"
	if len(pids) != 1 {
		noun = "processes"
	}
	return fmt.Sprintf("arm %s: foreign %s %s on the device", e.Arm, noun, strings.Join(pids, ", "))
}

// OwnedBy returns a predicate that claims roots and their descendants,
// following parent links in the /proc-format file system fsys. A process
// whose stat file cannot be read is not claimed.
func OwnedBy(fsys fs.FS, roots ...int) func(pid uint32) bool {
	return func(pid uint32) bool {
		p := int(pid)
		for range 64 {
			if slices.Contains(roots, p) {
				return true
			}
			pp, ok := parentPID(fsys, p)
			if !ok || pp <= 1 {
				return false
			}
			p = pp
		}
		return false
	}
}

// parentPID reads pid's parent from its stat file.
func parentPID(fsys fs.FS, pid int) (int, bool) {
	data, err := fs.ReadFile(fsys, strconv.Itoa(pid)+"/stat")
	if err != nil {
		return 0, false
	}
	// The command name is parenthesized and may contain spaces and
	// parentheses; the fields after it start at the last ')'.
	i := bytes.LastIndexByte(data, ')')
	if i < 0 {
		return 0, false
	}
	f := strings.Fields(string(data[i+1:]))
	if len(f) < 2 {
		return 0, false
	}
	p, err := strconv.Atoi(f[1])
	return p, err == nil
}
