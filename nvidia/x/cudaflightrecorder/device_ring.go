package cudaflightrecorder

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
	"github.com/tmc/lib/nvidia/x/cuptipmsampling"
)

// ErrEmptyDeviceRing reports that a triggered device-ring lookback snapshot
// contained zero device activity records, PM counter samples, or IKET events
// while execution steps were observed in the lookback window.
var ErrEmptyDeviceRing = errors.New("cudaflightrecorder: empty device ring lookback")

// Default limits for DeviceRingConfig.
const (
	DefaultMaxRingActivities = 65536
	DefaultMaxRingPMSamples  = 16384
	DefaultMaxRingIKETEvents = 65536
	DefaultMaxRingSteps      = 16384
)

// DeviceRingConfig configures a bounded rolling device ring attached to a [Recorder].
type DeviceRingConfig struct {
	// Window is the rolling lookback duration to retain in memory (defaults to Recorder's Window or DefaultWindow).
	Window time.Duration

	// MaxActivityRecords bounds retained cuptiactivity.Record items (default 65536).
	MaxActivityRecords int

	// MaxPMSamples bounds retained cuptipmsampling.Sample items (default 16384).
	MaxPMSamples int

	// MaxIKETEvents bounds retained DeviceRingIKETEvent items (default 65536).
	MaxIKETEvents int

	// MaxSteps bounds retained DeviceRingStep items (default 16384).
	MaxSteps int

	// StepLatencyThreshold triggers a lookback snapshot in ObserveStep when a
	// step's duration (endNs - startNs) strictly exceeds this threshold.
	StepLatencyThreshold time.Duration

	// PollInterval, when positive, starts a background goroutine on Start() that
	// drains ActivityPoller, PMPoller, and IKETConsumer at this period.
	PollInterval time.Duration

	// ActivityPoller optionally drains newly completed CUPTI activity records.
	ActivityPoller func() ([]cuptiactivity.Record, error)

	// PMPoller optionally drains newly decoded CUPTI PM counter samples.
	PMPoller func() ([]cuptipmsampling.Sample, error)

	// IKETConsumer and IKETBuffer optionally supply a live IKET consumer and its
	// backing buffer to poll via IKETConsumer.Poll(IKETBuffer).
	IKETConsumer *iket.LiveConsumer
	IKETBuffer   []byte

	// ProcRoot overrides "/proc" when scanning loaded CUDA shared libraries.
	ProcRoot string

	// RequireNonEmpty fails Lookback and ObserveStep with ErrEmptyDeviceRing
	// when steps were recorded in the window but all three device streams
	// (Activities, PMSamples, IKETEvents) are empty.
	RequireNonEmpty bool
}

// DeviceRingStep records one execution step's timing and trigger status in the rolling ring.
type DeviceRingStep struct {
	Step       int    `json:"step"`
	Name       string `json:"name,omitempty"`
	StartNs    int64  `json:"start_ns"`
	EndNs      int64  `json:"end_ns"`
	DurationNs uint64 `json:"duration_ns"`
	Triggered  bool   `json:"triggered,omitempty"`
}

// DeviceRingIKETEvent records one decoded IKET range, marker, or warp lifetime in the rolling ring.
type DeviceRingIKETEvent struct {
	TimestampNs  int64              `json:"timestamp_ns"`
	StartTs      uint64             `json:"start_ts"`
	EndTs        uint64             `json:"end_ts"`
	DurationNs   uint64             `json:"duration_ns"`
	Name         string             `json:"name"`
	Kind         string             `json:"kind"`
	Range        *iket.Range        `json:"range,omitempty"`
	Marker       *iket.Marker       `json:"marker,omitempty"`
	WarpLifetime *iket.WarpLifetime `json:"warp_lifetime,omitempty"`
}

// DeviceRingLookback holds the rolling lookback window written to device_ring.json on a snapshot.
type DeviceRingLookback struct {
	TriggerReason      string                   `json:"trigger_reason"`
	TriggerTimestampNs int64                    `json:"trigger_timestamp_ns"`
	WindowNs           int64                    `json:"window_ns"`
	CutoffTimestampNs  int64                    `json:"cutoff_timestamp_ns"`
	Steps              []DeviceRingStep         `json:"steps"`
	Activities         []cuptiactivity.Record   `json:"activities"`
	PMSamples          []cuptipmsampling.Sample `json:"pm_samples"`
	IKETEvents         []DeviceRingIKETEvent    `json:"iket_events"`
	LoadedLibraries    []string                 `json:"loaded_libraries,omitempty"`
	EvictedSteps       uint64                   `json:"evicted_steps"`
	EvictedActivities  uint64                   `json:"evicted_activities"`
	EvictedPMSamples   uint64                   `json:"evicted_pm_samples"`
	EvictedIKETEvents  uint64                   `json:"evicted_iket_events"`
	PollErrors         uint64                   `json:"poll_errors,omitempty"`
}

// Validate checks structural and timestamp invariants on a decoded [DeviceRingLookback].
func (lb *DeviceRingLookback) Validate() error {
	if lb == nil {
		return fmt.Errorf("%w: nil device ring lookback", ErrArtifactInvalid)
	}
	if lb.WindowNs <= 0 {
		return fmt.Errorf("%w: non-positive device ring window %d", ErrArtifactInvalid, lb.WindowNs)
	}
	if lb.TriggerTimestampNs < lb.CutoffTimestampNs {
		return fmt.Errorf("%w: trigger timestamp %d precedes cutoff %d", ErrArtifactInvalid, lb.TriggerTimestampNs, lb.CutoffTimestampNs)
	}
	for i, st := range lb.Steps {
		if st.EndNs < st.StartNs {
			return fmt.Errorf("%w: step %d has end %d < start %d", ErrArtifactInvalid, i, st.EndNs, st.StartNs)
		}
		if st.EndNs < lb.CutoffTimestampNs || st.StartNs > lb.TriggerTimestampNs {
			return fmt.Errorf("%w: step %d [%d, %d] outside lookback window [%d, %d]",
				ErrArtifactInvalid, i, st.StartNs, st.EndNs, lb.CutoffTimestampNs, lb.TriggerTimestampNs)
		}
	}
	for i, a := range lb.Activities {
		ts := activityTimestampNs(a)
		if ts < lb.CutoffTimestampNs || ts > lb.TriggerTimestampNs {
			return fmt.Errorf("%w: activity %d timestamp %d outside lookback window [%d, %d]",
				ErrArtifactInvalid, i, ts, lb.CutoffTimestampNs, lb.TriggerTimestampNs)
		}
		if a.Complete && a.End < a.Start {
			return fmt.Errorf("%w: activity %d has end %d < start %d", ErrArtifactInvalid, i, a.End, a.Start)
		}
	}
	for i, pm := range lb.PMSamples {
		ts := int64(pm.StartTimestamp)
		if ts < lb.CutoffTimestampNs || ts > lb.TriggerTimestampNs {
			return fmt.Errorf("%w: pm sample %d timestamp %d outside lookback window [%d, %d]",
				ErrArtifactInvalid, i, ts, lb.CutoffTimestampNs, lb.TriggerTimestampNs)
		}
		if pm.EndTimestamp < pm.StartTimestamp {
			return fmt.Errorf("%w: pm sample %d has end %d < start %d", ErrArtifactInvalid, i, pm.EndTimestamp, pm.StartTimestamp)
		}
	}
	for i, ev := range lb.IKETEvents {
		if ev.TimestampNs < lb.CutoffTimestampNs || ev.TimestampNs > lb.TriggerTimestampNs {
			return fmt.Errorf("%w: iket event %d timestamp %d outside lookback window [%d, %d]",
				ErrArtifactInvalid, i, ev.TimestampNs, lb.CutoffTimestampNs, lb.TriggerTimestampNs)
		}
		if ev.EndTs < ev.StartTs {
			return fmt.Errorf("%w: iket event %d has end_ts %d < start_ts %d", ErrArtifactInvalid, i, ev.EndTs, ev.StartTs)
		}
	}
	return nil
}

// DeviceRing maintains a bounded rolling window of CUPTI activity records,
// CUPTI PM counter samples, and IKET live-consumer events in memory, and writes
// a lookback bundle when a step latency trigger fires.
type DeviceRing struct {
	mu                sync.Mutex
	rec               *Recorder
	cfg               DeviceRingConfig
	running           bool
	stopCh            chan struct{}
	wg                sync.WaitGroup
	snapshotTriggerNs int64

	steps      []DeviceRingStep
	activities []cuptiactivity.Record
	pmSamples  []cuptipmsampling.Sample
	iketEvents []DeviceRingIKETEvent

	evictedSteps      uint64
	evictedActivities uint64
	evictedPMSamples  uint64
	evictedIKETEvents uint64
	pollErrors        uint64
	latestTimestampNs int64

	iketCalibrated bool
	iketBaseRefNs  int64
	iketBaseDevTs  uint64
	loadedLibs     []string
}

// NewDeviceRing creates a bounded rolling [DeviceRing] and attaches it to rec.
func NewDeviceRing(rec *Recorder, cfg DeviceRingConfig) (*DeviceRing, error) {
	if rec == nil {
		return nil, errors.New("cudaflightrecorder: nil recorder for device ring")
	}
	if cfg.Window <= 0 {
		cfg.Window = rec.cfg.Window
		if cfg.Window <= 0 {
			cfg.Window = DefaultWindow
		}
	}
	if cfg.MaxActivityRecords <= 0 {
		cfg.MaxActivityRecords = DefaultMaxRingActivities
	}
	if cfg.MaxPMSamples <= 0 {
		cfg.MaxPMSamples = DefaultMaxRingPMSamples
	}
	if cfg.MaxIKETEvents <= 0 {
		cfg.MaxIKETEvents = DefaultMaxRingIKETEvents
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = DefaultMaxRingSteps
	}
	if cfg.StepLatencyThreshold < 0 {
		return nil, errors.New("cudaflightrecorder: negative step latency threshold")
	}
	if cfg.ProcRoot == "" {
		cfg.ProcRoot = "/proc"
	}

	libs, _ := ReadLoadedCUDALibraries(cfg.ProcRoot, os.Getpid())

	d := &DeviceRing{
		rec:        rec,
		cfg:        cfg,
		steps:      make([]DeviceRingStep, 0, min(cfg.MaxSteps, 1024)),
		activities: make([]cuptiactivity.Record, 0, min(cfg.MaxActivityRecords, 1024)),
		pmSamples:  make([]cuptipmsampling.Sample, 0, min(cfg.MaxPMSamples, 1024)),
		iketEvents: make([]DeviceRingIKETEvent, 0, min(cfg.MaxIKETEvents, 1024)),
		loadedLibs: libs,
	}
	rec.mu.Lock()
	rec.deviceRing = d
	rec.mu.Unlock()
	return d, nil
}

// Start begins rolling device-ring collection and starts the optional background
// poller if PollInterval > 0.
func (d *DeviceRing) Start() error {
	if d == nil {
		return errors.New("cudaflightrecorder: nil device ring")
	}
	d.mu.Lock()
	if d.running {
		d.mu.Unlock()
		return errors.New("cudaflightrecorder: device ring already running")
	}
	d.running = true
	interval := d.cfg.PollInterval
	var stopCh chan struct{}
	if interval > 0 {
		stopCh = make(chan struct{})
		d.stopCh = stopCh
		d.wg.Add(1)
	}
	d.mu.Unlock()

	if interval > 0 {
		go func() {
			defer d.wg.Done()
			ticker := time.NewTicker(interval)
			defer ticker.Stop()
			for {
				select {
				case <-stopCh:
					return
				case <-ticker.C:
					_ = d.Poll()
				}
			}
		}()
	}
	return nil
}

// Stop halts background polling on the device ring.
func (d *DeviceRing) Stop() error {
	if d == nil {
		return nil
	}
	d.mu.Lock()
	if !d.running {
		d.mu.Unlock()
		return nil
	}
	d.running = false
	stopCh := d.stopCh
	d.stopCh = nil
	d.mu.Unlock()

	if stopCh != nil {
		close(stopCh)
		d.wg.Wait()
	}
	return nil
}

func activityTimestampNs(a cuptiactivity.Record) int64 {
	if a.Start != 0 {
		return int64(a.Start)
	}
	return int64(a.Timestamp)
}

// PushActivity appends a CUPTI activity record to the rolling ring and evicts
// entries outside the configured lookback window or capacity bound.
func (d *DeviceRing) PushActivity(a cuptiactivity.Record) {
	if d == nil {
		return
	}
	ts := activityTimestampNs(a)
	var dur uint64
	if a.Complete && a.End >= a.Start {
		dur = a.End - a.Start
	}

	d.mu.Lock()
	if ts > d.latestTimestampNs {
		d.latestTimestampNs = ts
	}
	if len(d.activities) >= d.cfg.MaxActivityRecords {
		copy(d.activities, d.activities[1:])
		d.activities = d.activities[:len(d.activities)-1]
		d.evictedActivities++
	}
	d.activities = append(d.activities, a)
	d.evictLocked(d.latestTimestampNs)
	rec := d.rec
	d.mu.Unlock()

	if rec != nil {
		rec.Push(Record{
			TimestampNs:   ts,
			KernelName:    a.Name,
			CorrelationID: uint64(a.CorrelationID),
			DurationNs:    dur,
			Labels: map[string]string{
				"activity.kind": fmt.Sprintf("%d", a.Kind),
			},
		})
	}
}

// PushPMSample appends a CUPTI PM counter sample to the rolling ring and evicts
// entries outside the configured lookback window or capacity bound.
func (d *DeviceRing) PushPMSample(sample cuptipmsampling.Sample) {
	if d == nil {
		return
	}
	ts := int64(sample.StartTimestamp)
	cpVals := make(map[string]float64, len(sample.Values))
	for k, v := range sample.Values {
		cpVals[k] = v
	}
	sample.Values = cpVals
	if sample.DurationNs == 0 && sample.EndTimestamp >= sample.StartTimestamp {
		sample.DurationNs = sample.EndTimestamp - sample.StartTimestamp
	}

	d.mu.Lock()
	if ts > d.latestTimestampNs {
		d.latestTimestampNs = ts
	}
	if len(d.pmSamples) >= d.cfg.MaxPMSamples {
		copy(d.pmSamples, d.pmSamples[1:])
		d.pmSamples = d.pmSamples[:len(d.pmSamples)-1]
		d.evictedPMSamples++
	}
	d.pmSamples = append(d.pmSamples, sample)
	d.evictLocked(d.latestTimestampNs)
	rec := d.rec
	d.mu.Unlock()

	if rec != nil {
		rec.PushPMSample(sample)
	}
}

// PushIKETEvent appends a decoded IKET event to the rolling ring and evicts
// entries outside the configured lookback window or capacity bound.
func (d *DeviceRing) PushIKETEvent(ev DeviceRingIKETEvent) {
	if d == nil {
		return
	}
	if ev.TimestampNs == 0 && ev.StartTs != 0 {
		ev.TimestampNs = int64(ev.StartTs)
	}
	if ev.DurationNs == 0 && ev.EndTs >= ev.StartTs {
		ev.DurationNs = ev.EndTs - ev.StartTs
	}

	d.mu.Lock()
	if ev.TimestampNs > d.latestTimestampNs {
		d.latestTimestampNs = ev.TimestampNs
	}
	if len(d.iketEvents) >= d.cfg.MaxIKETEvents {
		copy(d.iketEvents, d.iketEvents[1:])
		d.iketEvents = d.iketEvents[:len(d.iketEvents)-1]
		d.evictedIKETEvents++
	}
	d.iketEvents = append(d.iketEvents, ev)
	d.evictLocked(d.latestTimestampNs)
	rec := d.rec
	d.mu.Unlock()

	if rec != nil {
		rec.Push(Record{
			TimestampNs: ev.TimestampNs,
			KernelName:  "iket." + ev.Name,
			DurationNs:  ev.DurationNs,
			Labels: map[string]string{
				"iket.kind": ev.Kind,
				"iket.name": ev.Name,
			},
		})
	}
}

func (d *DeviceRing) mapIKETTimestampLocked(devTs uint64, refTimestampNs int64) int64 {
	if refTimestampNs <= 0 {
		if d.iketCalibrated {
			return d.iketBaseRefNs + int64(devTs-d.iketBaseDevTs)
		}
		return int64(devTs)
	}
	diff := int64(devTs) - refTimestampNs
	if diff < 0 {
		diff = -diff
	}
	// If %globaltimer and refTimestampNs differ by more than 1 hour, anchor
	// the relative %globaltimer offsets to refTimestampNs on first observation.
	if diff > int64(time.Hour) {
		if !d.iketCalibrated {
			d.iketCalibrated = true
			d.iketBaseRefNs = refTimestampNs
			d.iketBaseDevTs = devTs
		}
		return d.iketBaseRefNs + int64(devTs-d.iketBaseDevTs)
	}
	return int64(devTs)
}

// PollIKET polls the configured [iket.LiveConsumer] against IKETBuffer and
// pushes newly sealed ranges, markers, and warp lifetimes into the rolling ring.
func (d *DeviceRing) PollIKET(refTimestampNs int64) (int, error) {
	if d == nil {
		return 0, errors.New("cudaflightrecorder: nil device ring")
	}
	d.mu.Lock()
	consumer := d.cfg.IKETConsumer
	buf := d.cfg.IKETBuffer
	if refTimestampNs == 0 {
		refTimestampNs = d.latestTimestampNs
	}
	d.mu.Unlock()

	if consumer == nil || len(buf) == 0 {
		return 0, nil
	}
	ranges, markers, lifetimes, err := consumer.Poll(buf)
	if err != nil {
		d.mu.Lock()
		d.pollErrors++
		d.mu.Unlock()
		return 0, err
	}
	tr := consumer.Trace()
	var names []string
	if tr != nil {
		names = tr.StringTable
	}
	nameAt := func(idx int, fallback string) string {
		if idx >= 0 && idx < len(names) && names[idx] != "" {
			return names[idx]
		}
		return fallback
	}

	added := 0
	for i := range ranges {
		r := ranges[i]
		d.mu.Lock()
		ts := d.mapIKETTimestampLocked(r.StartTs, refTimestampNs)
		d.mu.Unlock()
		var dur uint64
		if r.EndTs >= r.StartTs {
			dur = r.EndTs - r.StartTs
		}
		rCopy := r
		d.PushIKETEvent(DeviceRingIKETEvent{
			TimestampNs: ts,
			StartTs:     r.StartTs,
			EndTs:       r.EndTs,
			DurationNs:  dur,
			Name:        nameAt(r.RangeNameIdx, fmt.Sprintf("range_%d", r.RangeNameIdx)),
			Kind:        "range",
			Range:       &rCopy,
		})
		added++
	}
	for i := range markers {
		m := markers[i]
		d.mu.Lock()
		ts := d.mapIKETTimestampLocked(m.Timestamp, refTimestampNs)
		d.mu.Unlock()
		mCopy := m
		d.PushIKETEvent(DeviceRingIKETEvent{
			TimestampNs: ts,
			StartTs:     m.Timestamp,
			EndTs:       m.Timestamp,
			DurationNs:  0,
			Name:        nameAt(m.MarkerNameIdx, fmt.Sprintf("marker_%d", m.MarkerNameIdx)),
			Kind:        "marker",
			Marker:      &mCopy,
		})
		added++
	}
	for i := range lifetimes {
		wl := lifetimes[i]
		d.mu.Lock()
		ts := d.mapIKETTimestampLocked(wl.StartTs, refTimestampNs)
		d.mu.Unlock()
		var dur uint64
		if wl.EndTs >= wl.StartTs {
			dur = wl.EndTs - wl.StartTs
		}
		wlCopy := wl
		d.PushIKETEvent(DeviceRingIKETEvent{
			TimestampNs:  ts,
			StartTs:      wl.StartTs,
			EndTs:        wl.EndTs,
			DurationNs:   dur,
			Name:         "warp_lifetime",
			Kind:         "warp_lifetime",
			WarpLifetime: &wlCopy,
		})
		added++
	}
	return added, nil
}

// Poll invokes any configured ActivityPoller, PMPoller, and IKETConsumer once,
// pushing drained observations into the rolling ring.
func (d *DeviceRing) Poll() error {
	if d == nil {
		return errors.New("cudaflightrecorder: nil device ring")
	}
	d.mu.Lock()
	actPoller := d.cfg.ActivityPoller
	pmPoller := d.cfg.PMPoller
	refTs := d.latestTimestampNs
	d.mu.Unlock()

	var errs []error
	if actPoller != nil {
		recs, err := actPoller()
		if err != nil {
			d.mu.Lock()
			d.pollErrors++
			d.mu.Unlock()
			errs = append(errs, err)
		}
		for _, r := range recs {
			d.PushActivity(r)
		}
	}
	if pmPoller != nil {
		samples, err := pmPoller()
		if err != nil {
			d.mu.Lock()
			d.pollErrors++
			d.mu.Unlock()
			errs = append(errs, err)
		}
		for _, s := range samples {
			d.PushPMSample(s)
		}
	}
	if _, err := d.PollIKET(refTs); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

func (d *DeviceRing) evictLocked(referenceNs int64) {
	windowNs := d.cfg.Window.Nanoseconds()
	if windowNs <= 0 || referenceNs <= 0 {
		return
	}
	cutoffNs := referenceNs - windowNs

	// 1. Evict steps with EndNs < cutoffNs
	dropSteps := 0
	for dropSteps < len(d.steps) && d.steps[dropSteps].EndNs < cutoffNs {
		dropSteps++
	}
	if dropSteps > 0 {
		copy(d.steps, d.steps[dropSteps:])
		d.steps = d.steps[:len(d.steps)-dropSteps]
		d.evictedSteps += uint64(dropSteps)
	}

	// 2. Evict activities with timestamp < cutoffNs
	dropAct := 0
	for dropAct < len(d.activities) && activityTimestampNs(d.activities[dropAct]) < cutoffNs {
		dropAct++
	}
	if dropAct > 0 {
		copy(d.activities, d.activities[dropAct:])
		d.activities = d.activities[:len(d.activities)-dropAct]
		d.evictedActivities += uint64(dropAct)
	}

	// 3. Evict PM samples with StartTimestamp < cutoffNs
	dropPM := 0
	for dropPM < len(d.pmSamples) && int64(d.pmSamples[dropPM].StartTimestamp) < cutoffNs {
		dropPM++
	}
	if dropPM > 0 {
		copy(d.pmSamples, d.pmSamples[dropPM:])
		d.pmSamples = d.pmSamples[:len(d.pmSamples)-dropPM]
		d.evictedPMSamples += uint64(dropPM)
	}

	// 4. Evict IKET events with TimestampNs < cutoffNs
	dropIKET := 0
	for dropIKET < len(d.iketEvents) && d.iketEvents[dropIKET].TimestampNs < cutoffNs {
		dropIKET++
	}
	if dropIKET > 0 {
		copy(d.iketEvents, d.iketEvents[dropIKET:])
		d.iketEvents = d.iketEvents[:len(d.iketEvents)-dropIKET]
		d.evictedIKETEvents += uint64(dropIKET)
	}
}

// RecordStep records one execution step in the rolling ring, evicts records older
// than endNs - Window, and reports whether the step duration exceeded StepLatencyThreshold.
func (d *DeviceRing) RecordStep(step int, name string, startNs, endNs int64) bool {
	if d == nil {
		return false
	}
	var dur uint64
	if endNs > startNs {
		dur = uint64(endNs - startNs)
	}
	threshNs := uint64(d.cfg.StepLatencyThreshold.Nanoseconds())
	triggered := threshNs > 0 && dur > threshNs

	d.mu.Lock()
	if endNs > d.latestTimestampNs {
		d.latestTimestampNs = endNs
	}
	if len(d.steps) >= d.cfg.MaxSteps {
		copy(d.steps, d.steps[1:])
		d.steps = d.steps[:len(d.steps)-1]
		d.evictedSteps++
	}
	d.steps = append(d.steps, DeviceRingStep{
		Step:       step,
		Name:       name,
		StartNs:    startNs,
		EndNs:      endNs,
		DurationNs: dur,
		Triggered:  triggered,
	})
	d.evictLocked(d.latestTimestampNs)
	rec := d.rec
	d.mu.Unlock()

	if rec != nil {
		rec.Push(Record{
			TimestampNs: endNs,
			KernelName:  "step." + name,
			DurationNs:  dur,
			Labels: map[string]string{
				"step.index":     fmt.Sprintf("%d", step),
				"step.triggered": fmt.Sprintf("%t", triggered),
			},
		})
	}
	return triggered
}

// Lookback extracts the current rolling lookback window [triggerNs - Window, triggerNs]
// after evicting older entries.
func (d *DeviceRing) Lookback(triggerNs int64, reason string) (*DeviceRingLookback, error) {
	if d == nil {
		return nil, errors.New("cudaflightrecorder: nil device ring")
	}
	_ = d.Poll()

	d.mu.Lock()
	defer d.mu.Unlock()

	if triggerNs <= 0 {
		triggerNs = d.latestTimestampNs
		if triggerNs <= 0 {
			triggerNs = time.Now().UnixNano()
		}
	}
	if triggerNs > d.latestTimestampNs {
		d.latestTimestampNs = triggerNs
	}
	d.evictLocked(triggerNs)

	windowNs := d.cfg.Window.Nanoseconds()
	cutoffNs := triggerNs - windowNs

	steps := make([]DeviceRingStep, 0, len(d.steps))
	for _, st := range d.steps {
		if st.EndNs >= cutoffNs && st.StartNs <= triggerNs {
			steps = append(steps, st)
		}
	}
	activities := make([]cuptiactivity.Record, 0, len(d.activities))
	for _, a := range d.activities {
		ts := activityTimestampNs(a)
		if ts >= cutoffNs && ts <= triggerNs {
			activities = append(activities, a)
		}
	}
	pmSamples := make([]cuptipmsampling.Sample, 0, len(d.pmSamples))
	for _, s := range d.pmSamples {
		ts := int64(s.StartTimestamp)
		if ts >= cutoffNs && ts <= triggerNs {
			pmSamples = append(pmSamples, s)
		}
	}
	iketEvents := make([]DeviceRingIKETEvent, 0, len(d.iketEvents))
	for _, ev := range d.iketEvents {
		if ev.TimestampNs >= cutoffNs && ev.TimestampNs <= triggerNs {
			iketEvents = append(iketEvents, ev)
		}
	}

	if d.cfg.RequireNonEmpty && len(steps) > 0 && len(activities) == 0 && len(pmSamples) == 0 && len(iketEvents) == 0 {
		return nil, ErrEmptyDeviceRing
	}

	lb := &DeviceRingLookback{
		TriggerReason:      reason,
		TriggerTimestampNs: triggerNs,
		WindowNs:           windowNs,
		CutoffTimestampNs:  cutoffNs,
		Steps:              steps,
		Activities:         activities,
		PMSamples:          pmSamples,
		IKETEvents:         iketEvents,
		LoadedLibraries:    slices.Clone(d.loadedLibs),
		EvictedSteps:       d.evictedSteps,
		EvictedActivities:  d.evictedActivities,
		EvictedPMSamples:   d.evictedPMSamples,
		EvictedIKETEvents:  d.evictedIKETEvents,
		PollErrors:         d.pollErrors,
	}
	return lb, nil
}

// ObserveStep records the step [startNs, endNs], drains configured device pollers,
// and when the step duration exceeds StepLatencyThreshold writes a TAR snapshot
// bundle containing device_ring.json to w. When the step does not exceed the
// threshold, ObserveStep returns (nil, nil, nil) without writing to w.
func (d *DeviceRing) ObserveStep(
	ctx context.Context,
	w io.Writer,
	step int,
	name string,
	startNs, endNs int64,
) (*Manifest, *DeviceRingLookback, error) {
	if d == nil || d.rec == nil {
		return nil, nil, errors.New("cudaflightrecorder: nil device ring or recorder")
	}
	if endNs < startNs {
		return nil, nil, fmt.Errorf("cudaflightrecorder: step %d end %d < start %d", step, endNs, startNs)
	}
	triggered := d.RecordStep(step, name, startNs, endNs)
	if !triggered {
		return nil, nil, nil
	}
	if w == nil {
		return nil, nil, errors.New("cudaflightrecorder: nil snapshot writer")
	}
	reason := fmt.Sprintf("step_latency_exceeded:%s:step_%d", name, step)
	lb, err := d.Lookback(endNs, reason)
	if err != nil {
		return nil, nil, err
	}
	raw, err := json.MarshalIndent(lb, "", "  ")
	if err != nil {
		return nil, nil, fmt.Errorf("cudaflightrecorder: marshal device ring lookback: %w", err)
	}

	d.mu.Lock()
	d.snapshotTriggerNs = endNs
	d.mu.Unlock()
	defer func() {
		d.mu.Lock()
		d.snapshotTriggerNs = 0
		d.mu.Unlock()
	}()

	d.rec.AttachFile("device_ring.json", raw)
	defer d.rec.DetachFile("device_ring.json")

	manifest, err := d.rec.Snapshot(ctx, w, reason)
	if err != nil {
		return nil, lb, err
	}
	return manifest, lb, nil
}

// DecodeDeviceRingLookback extracts and validates device_ring.json from b.
func DecodeDeviceRingLookback(b *Bundle) (*DeviceRingLookback, error) {
	if b == nil {
		return nil, fmt.Errorf("%w: nil bundle", ErrArtifactInvalid)
	}
	data, ok := b.Files["device_ring.json"]
	if !ok {
		return nil, fmt.Errorf("%w: bundle missing device_ring.json", ErrArtifactInvalid)
	}
	var lb DeviceRingLookback
	if err := decodeStrictJSON(data, &lb); err != nil {
		return nil, fmt.Errorf("%w: decode device_ring.json: %w", ErrArtifactInvalid, err)
	}
	if err := lb.Validate(); err != nil {
		return nil, err
	}
	return &lb, nil
}

// ReadLoadedCUDALibraries scans /proc/<pid>/maps (under procRoot) and returns
// the sorted list of distinct loaded CUDA/NVIDIA shared library paths
// (such as libcublasLt.so.*, libnvrtc.so.*, libcudart.so.*, libcuda.so.*, libcupti.so.*).
func ReadLoadedCUDALibraries(procRoot string, pid int) ([]string, error) {
	if procRoot == "" {
		procRoot = "/proc"
	}
	if pid <= 0 {
		return nil, fmt.Errorf("cudaflightrecorder: invalid pid %d", pid)
	}
	mapsPath := filepath.Join(procRoot, fmt.Sprintf("%d", pid), "maps")
	f, err := os.Open(mapsPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	seen := make(map[string]bool)
	var libs []string
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 6 {
			continue
		}
		path := fields[len(fields)-1]
		if !strings.HasPrefix(path, "/") {
			continue
		}
		base := filepath.Base(path)
		if isCUDASharedLibrary(base) && !seen[path] {
			seen[path] = true
			libs = append(libs, path)
		}
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	slices.Sort(libs)
	return libs, nil
}

func isCUDASharedLibrary(base string) bool {
	prefixes := []string{
		"libcuda.so",
		"libcudart.so",
		"libcublas.so",
		"libcublasLt.so",
		"libnvrtc.so",
		"libcupti.so",
		"libcurand.so",
		"libcusolver.so",
		"libcusparse.so",
		"libcudnn.so",
		"libnccl.so",
		"libnvidia-ml.so",
	}
	for _, p := range prefixes {
		if base == p || strings.HasPrefix(base, p+".") {
			return true
		}
	}
	return false
}
