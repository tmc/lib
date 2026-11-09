package cudaotlp

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// Clock domains of host CUDA API spans.
const (
	// ClockHostMono is Linux CLOCK_MONOTONIC on the probed host, the clock
	// of BPF and tracefs uprobe timestamps.
	ClockHostMono = "host_mono"
	// ClockDeviceGlobaltimer is the device %globaltimer, the clock of raw
	// IKET timestamps.
	ClockDeviceGlobaltimer = "device_globaltimer"
)

// A HostAPICall is one CUDA host API call observed from entry to return, as
// recorded by a host uprobe collector such as
// [github.com/tmc/lib/nvidia/x/cudatracehost]. The interval measures
// submission or waiting inside the library call, not device execution.
type HostAPICall struct {
	API      string // exact symbol, such as "cuGraphLaunch"
	Layer    string // "driver" or "runtime"
	PID, TID uint32
	// EntryNs and ReturnNs are host CLOCK_MONOTONIC nanoseconds.
	EntryNs, ReturnNs uint64
	Return            int32
	ReturnKnown       bool
	Args              string // argument summary; never dereferenced memory
}

// A HostAPICapture describes the collection the calls came from: its window,
// which threads it covered and what it lost. Zero values mean unknown and
// are exported as such, not as complete coverage.
type HostAPICapture struct {
	Backend string // "bpf" or "tracefs"
	BootID  string // kernel boot ID, the epoch of CLOCK_MONOTONIC
	PID     uint32
	// StartNs and EndNs bound the collection window in host CLOCK_MONOTONIC
	// nanoseconds. Zero bounds are taken from the calls.
	StartNs, EndNs uint64
	// ThreadCoverage is the snapshot status, such as
	// "generation_verified_attachment_snapshot"; ThreadScope says which
	// threads were probed; Threads lists the probed thread IDs.
	ThreadCoverage, ThreadScope string
	Threads                     []uint32
	// ThreadSelection says how Threads were chosen from the process: "all",
	// "explicit" or "observed_calls". ProcessThreads counts the process's
	// threads at attachment and ExcludedThreads those left unprobed, whose
	// calls are unobserved. A zero ProcessThreads means unknown.
	ThreadSelection                 string
	ProcessThreads, ExcludedThreads int
	// FutureThreads says what happened to threads created after
	// attachment, normally "unobserved".
	FutureThreads string
	// BlindNs is the discovery-through-verification interval during which
	// calls were not observed.
	BlindNs int64
	// LossStatus is "measured" when the ring counters below were read, and
	// "unknown" otherwise (for example under tracefs).
	LossStatus                                 string
	Submitted, Dropped, Delivered, Undelivered uint64
	StopReason                                 string
}

// A HostStepWindow is one serving step span that host calls may nest under.
// Start and End are in the [HostClock]'s target domain.
type HostStepWindow struct {
	Index      int64
	SpanID     string
	Start, End uint64
}

// HostAPIOptions configures [HostAPISpans].
type HostAPIOptions struct {
	TraceID  string
	ParentID string // parent of the capture span; empty makes it a root
	// Clock maps host timestamps into the trace's time domain. The zero
	// value leaves them in host CLOCK_MONOTONIC, uncalibrated.
	Clock HostClock
	// Steps, if set, parent each call under the step whose window holds its
	// entry and add one host.cuda_step summary span per step. Steps require
	// a calibrated Clock.
	Steps []HostStepWindow
}

// A HostClock maps host CLOCK_MONOTONIC nanoseconds into the time domain of
// the spans they are joined with. The zero value is uncalibrated and maps
// every timestamp to itself in [ClockHostMono].
type HostClock struct {
	calibrated bool
	target     string
	cal        clockCalibration
}

// NewHostClock returns a clock calibrated by cal, an
// [github.com/tmc/lib/nvidia/x/cudaprofile/iket.ClockCalibration] (or a
// pointer to one) that maps the device %globaltimer to host CLOCK_MONOTONIC,
// such as the one the serving paths measure. target is the domain of the step
// spans to join: [ClockHostMono] for spans already mapped through cal (the
// serving IKET export), or [ClockDeviceGlobaltimer] for raw device
// timestamps, which inverts cal. A nil or zero cal is an error: use the zero
// HostClock for uncalibrated output.
func NewHostClock(cal any, target string) (HostClock, error) {
	c, ok, err := coerceClockCalibration(cal)
	if err != nil {
		return HostClock{}, err
	}
	if !ok {
		return HostClock{}, errors.New("cudaotlp: host clock needs a non-zero calibration")
	}
	if target != ClockHostMono && target != ClockDeviceGlobaltimer {
		return HostClock{}, fmt.Errorf("cudaotlp: unknown host clock target domain %q", target)
	}
	return HostClock{calibrated: true, target: target, cal: c}, nil
}

// Calibrated reports whether c maps timestamps through a measured calibration.
func (c HostClock) Calibrated() bool { return c.calibrated }

// Domain returns the domain of c's output timestamps.
func (c HostClock) Domain() string {
	if c.target == "" {
		return ClockHostMono
	}
	return c.target
}

// Map converts a host CLOCK_MONOTONIC timestamp to c's domain. Into
// [ClockDeviceGlobaltimer] it inverts the calibration's
// host = hostBase + scale*(device-deviceBase), clamping at zero.
func (c HostClock) Map(mono uint64) uint64 {
	if !c.calibrated || c.target == ClockHostMono {
		return mono
	}
	_, hostBase := c.cal.effectiveHostBaseNs()
	d := int64(math.Round(float64(int64(mono)-hostBase) / c.cal.effectiveScale()))
	base := c.cal.DeviceBaseNs
	if d >= 0 {
		return base + uint64(d)
	}
	if uint64(-d) >= base {
		return 0
	}
	return base - uint64(-d)
}

func (c HostClock) applyToAttrs(dst map[string]any) {
	dst["clock.domain"] = ClockHostMono
	dst["clock.calibrated"] = c.calibrated
	dst["clock.target_domain"] = c.Domain()
	if !c.calibrated {
		return
	}
	dst["clock.calibration"] = "iket"
	dst["clock.offset_ns"] = c.cal.effectiveOffsetNs()
	dst["clock.scale"] = c.cal.effectiveScale()
	dst["clock.uncertainty_ns"] = int64(c.cal.UncertaintyNs)
}

// HostAPIClass returns the class of a CUDA host API symbol: "launch",
// "sync", "poll", "copy", or "other".
func HostAPIClass(api string) string {
	switch api {
	case "cuLaunchKernel", "cuLaunchKernelEx", "cuLaunchCooperativeKernel", "cuGraphLaunch",
		"cudaLaunchKernel", "cudaLaunchKernelExC", "cudaLaunchCooperativeKernel", "cudaGraphLaunch":
		return "launch"
	case "cuCtxSynchronize", "cuStreamSynchronize", "cuEventSynchronize",
		"cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize":
		return "sync"
	case "cuStreamQuery", "cuEventQuery", "cudaStreamQuery", "cudaEventQuery":
		return "poll"
	}
	if strings.HasPrefix(api, "cuMemcpy") || strings.HasPrefix(api, "cudaMemcpy") {
		return "copy"
	}
	return "other"
}

// cudaErrorNotReady is CUDA_ERROR_NOT_READY and cudaErrorNotReady: the
// expected answer of a query on unfinished work, not a failure.
const cudaErrorNotReady = 600

// HostAPISpans converts host CUDA API calls into spans: one host.cuda_capture
// span for the collection, carrying thread coverage and loss accounting, and
// one host.cuda_api span per call, named after the API. Each call span keeps
// its raw host CLOCK_MONOTONIC bounds in host.start_ns and host.end_ns and
// labels its clock with clock.domain=host_mono and clock.calibrated.
//
// Calls nest under the capture span unless opts.Steps is set, in which case
// a call whose mapped entry lies in a step window nests under that step and
// each step gains a host.cuda_step summary span (see [SummarizeHostSteps]).
// It returns an error for an inverted call, a call from another process,
// malformed or overlapping steps, or steps without a calibrated clock.
func HostAPISpans(calls []HostAPICall, capture HostAPICapture, opts HostAPIOptions) ([]Span, error) {
	if opts.TraceID == "" {
		return nil, errors.New("cudaotlp: host API spans need a trace ID")
	}
	clock := opts.Clock
	if err := checkHostCalls(calls, capture.PID); err != nil {
		return nil, err
	}
	steps, err := checkHostSteps(opts.Steps, clock)
	if err != nil {
		return nil, err
	}

	start, end := capture.StartNs, capture.EndNs
	for _, c := range calls {
		if start == 0 || c.EntryNs < start {
			start = c.EntryNs
		}
		end = max(end, c.ReturnNs)
	}
	if end < start {
		return nil, fmt.Errorf("cudaotlp: host capture window [%d, %d]: %w", start, end, ErrInvertedStageSpan)
	}
	pid := strconv.FormatUint(uint64(capture.PID), 10)
	captureID := DeterministicSpanID(opts.TraceID, "host.cuda_capture", pid, strconv.FormatUint(start, 10))
	attrs := map[string]any{
		"span_kind":        "host.cuda_capture",
		"capture_complete": false,
		"process.pid":      int64(capture.PID),
		"host.calls":       int64(len(calls)),
		"host.start_ns":    int64(start),
		"host.end_ns":      int64(end),
	}
	clock.applyToAttrs(attrs)
	applyHostCapture(attrs, capture)

	spans := make([]Span, 0, 1+len(calls)+len(steps))
	spans = append(spans, Span{TraceID: opts.TraceID, SpanID: captureID, ParentID: opts.ParentID, Name: "host.cuda_capture", Start: clock.Map(start), End: clock.Map(end), Attrs: attrs})
	outside := 0
	for i, c := range calls {
		s, e := clock.Map(c.EntryNs), clock.Map(c.ReturnNs)
		parent := captureID
		if len(steps) > 0 {
			if j := stepAt(steps, s); j >= 0 {
				parent = steps[j].SpanID
			} else {
				outside++
			}
		}
		class := HostAPIClass(c.API)
		a := map[string]any{
			"span_kind":             "host.cuda_api",
			"cuda_api.name":         c.API,
			"cuda_api.class":        class,
			"cuda_api.return_known": c.ReturnKnown,
			"process.pid":           int64(c.PID),
			"thread.id":             int64(c.TID),
			"host.start_ns":         int64(c.EntryNs),
			"host.end_ns":           int64(c.ReturnNs),
			"duration_ns":           int64(c.ReturnNs - c.EntryNs),
		}
		if c.Layer != "" {
			a["cuda_api.layer"] = c.Layer
		}
		if c.Args != "" {
			a["cuda_api.args"] = c.Args
		}
		clock.applyToAttrs(a)
		sp := Span{TraceID: opts.TraceID, SpanID: DeterministicSpanID(captureID, strconv.Itoa(i)), ParentID: parent, Name: c.API, Start: s, End: e, Attrs: a}
		if c.ReturnKnown {
			a["cuda_api.return_code"] = int64(c.Return)
			if c.Return != 0 && !(class == "poll" && c.Return == cudaErrorNotReady) {
				sp.Status = 2
				sp.Message = fmt.Sprintf("%s returned %d", c.API, c.Return)
			}
		}
		spans = append(spans, sp)
	}
	if len(steps) == 0 {
		return spans, nil
	}
	attrs["host.calls_outside_steps"] = int64(outside)
	for _, sum := range summarizeHostSteps(calls, steps, clock) {
		w := steps[sum.Step]
		a := map[string]any{
			"span_kind":                   "host.cuda_step",
			"step.index":                  w.Index,
			"host.step.window_ns":         int64(sum.WindowNs),
			"host.step.calls":             int64(sum.Calls),
			"host.step.launch_count":      int64(sum.LaunchCount),
			"host.step.launch_ns":         int64(sum.LaunchNs),
			"host.step.sync_count":        int64(sum.SyncCount),
			"host.step.sync_wait_ns":      int64(sum.SyncWaitNs),
			"host.step.copy_count":        int64(sum.CopyCount),
			"host.step.copy_ns":           int64(sum.CopyNs),
			"host.step.poll_count":        int64(sum.PollCount),
			"host.step.api_ns":            int64(sum.APINs),
			"host.step.gap_ns":            int64(sum.GapNs),
			"host.step.inter_step_gap_ns": int64(sum.InterStepGapNs),
			"host.step.dominant":          sum.Dominant,
		}
		clock.applyToAttrs(a)
		spans = append(spans, Span{TraceID: opts.TraceID, SpanID: DeterministicSpanID(captureID, "step", w.SpanID), ParentID: w.SpanID, Name: "host.cuda_step", Start: w.Start, End: w.End, Attrs: a})
	}
	return spans, nil
}

func applyHostCapture(attrs map[string]any, c HostAPICapture) {
	set := func(k, v, unknown string) {
		if v == "" {
			v = unknown
		}
		attrs[k] = v
	}
	set("host.backend", c.Backend, "unknown")
	set("host.thread_coverage", c.ThreadCoverage, "unknown")
	set("host.thread_scope", c.ThreadScope, "unknown")
	set("host.future_threads", c.FutureThreads, "unobserved")
	set("host.loss_status", c.LossStatus, "unknown")
	if c.BootID != "" {
		attrs["host.boot_id"] = c.BootID
	}
	if c.StopReason != "" {
		attrs["host.stop_reason"] = c.StopReason
	}
	set("host.thread_selection", c.ThreadSelection, "unknown")
	attrs["host.threads_observed"] = int64(len(c.Threads))
	if c.ProcessThreads > 0 {
		attrs["host.threads_total"] = int64(c.ProcessThreads)
		attrs["host.threads_excluded"] = int64(c.ExcludedThreads)
	}
	if len(c.Threads) > 0 {
		ids := make([]string, len(c.Threads))
		for i, t := range c.Threads {
			ids[i] = strconv.FormatUint(uint64(t), 10)
		}
		attrs["host.thread_ids"] = strings.Join(ids, ",")
	}
	if c.BlindNs > 0 {
		attrs["host.blind_interval_ns"] = c.BlindNs
	}
	if c.LossStatus == "measured" {
		attrs["host.ring_status"] = "measured"
		attrs["host.ring_submitted"] = int64(c.Submitted)
		attrs["host.ring_dropped"] = int64(c.Dropped)
		attrs["host.ring_delivered"] = int64(c.Delivered)
		attrs["host.ring_undelivered"] = int64(c.Undelivered)
	} else {
		attrs["host.ring_status"] = "unavailable"
	}
}

func checkHostCalls(calls []HostAPICall, pid uint32) error {
	for i, c := range calls {
		if c.API == "" {
			return fmt.Errorf("cudaotlp: host call %d has no API name", i)
		}
		if c.ReturnNs < c.EntryNs {
			return fmt.Errorf("cudaotlp: host call %d %s [%d, %d]: %w", i, c.API, c.EntryNs, c.ReturnNs, ErrInvertedStageSpan)
		}
		if pid != 0 && c.PID != pid {
			return fmt.Errorf("cudaotlp: host call %d %s from pid %d in a capture of pid %d", i, c.API, c.PID, pid)
		}
	}
	return nil
}

func checkHostSteps(steps []HostStepWindow, clock HostClock) ([]HostStepWindow, error) {
	if len(steps) == 0 {
		return nil, nil
	}
	if !clock.Calibrated() {
		return nil, errors.New("cudaotlp: host steps need a calibrated host clock")
	}
	steps = slices.Clone(steps)
	slices.SortFunc(steps, func(a, b HostStepWindow) int { return cmp.Compare(a.Start, b.Start) })
	for i, s := range steps {
		if s.SpanID == "" {
			return nil, fmt.Errorf("cudaotlp: host step %d has no span ID", s.Index)
		}
		if s.End <= s.Start {
			return nil, fmt.Errorf("cudaotlp: host step %d window [%d, %d]: %w", s.Index, s.Start, s.End, ErrInvertedStageSpan)
		}
		if i > 0 && s.Start < steps[i-1].End {
			return nil, fmt.Errorf("cudaotlp: host steps %d and %d overlap", steps[i-1].Index, s.Index)
		}
	}
	return steps, nil
}

// stepAt returns the index of the sorted step whose [Start, End) holds t, or -1.
func stepAt(steps []HostStepWindow, t uint64) int {
	i, _ := slices.BinarySearchFunc(steps, t, func(s HostStepWindow, t uint64) int {
		if s.End <= t {
			return -1
		}
		if s.Start > t {
			return 1
		}
		return 0
	})
	if i < len(steps) && steps[i].Start <= t && t < steps[i].End {
		return i
	}
	return -1
}

// A HostStepSummary attributes one step window's host time. Durations are
// call intervals clipped to the window; calls on different threads may
// overlap, so the per-class sums can exceed WindowNs. APINs is the union of
// all clipped calls and GapNs = WindowNs - APINs is host time with no probed
// CUDA call in progress on any probed thread: Go scheduling, sampling,
// batching, or calls on unprobed threads.
type HostStepSummary struct {
	Step        int // index into the sorted steps
	Index       int64
	WindowNs    uint64
	Calls       int // calls whose entry lies in the window
	LaunchCount int
	LaunchNs    uint64
	SyncCount   int
	SyncWaitNs  uint64
	CopyCount   int
	CopyNs      uint64
	PollCount   int
	OtherNs     uint64
	APINs       uint64
	GapNs       uint64
	// InterStepGapNs is the time from the previous step's end to this
	// step's start, zero for the first step.
	InterStepGapNs uint64
	// Dominant names the largest of launch, sync_wait, copy and host_gap:
	// where the host spent this step. A step dominated by host_gap or
	// launch stretched inter-token latency on the host; one dominated by
	// sync_wait was waiting for the device.
	Dominant string
}

// SummarizeHostSteps groups calls into step windows, given in clock's target
// domain, and returns one summary per step in start order. It returns an
// error for malformed or overlapping steps or an uncalibrated clock.
func SummarizeHostSteps(calls []HostAPICall, steps []HostStepWindow, clock HostClock) ([]HostStepSummary, error) {
	if err := checkHostCalls(calls, 0); err != nil {
		return nil, err
	}
	sorted, err := checkHostSteps(steps, clock)
	if err != nil {
		return nil, err
	}
	return summarizeHostSteps(calls, sorted, clock), nil
}

func summarizeHostSteps(calls []HostAPICall, steps []HostStepWindow, clock HostClock) []HostStepSummary {
	type interval struct {
		s, e  uint64
		class string
	}
	ivs := make([]interval, len(calls))
	var longest uint64
	for i, c := range calls {
		ivs[i] = interval{clock.Map(c.EntryNs), clock.Map(c.ReturnNs), HostAPIClass(c.API)}
		longest = max(longest, ivs[i].e-ivs[i].s)
	}
	slices.SortFunc(ivs, func(a, b interval) int { return cmp.Compare(a.s, b.s) })
	out := make([]HostStepSummary, len(steps))
	for k, w := range steps {
		sum := HostStepSummary{Step: k, Index: w.Index, WindowNs: w.End - w.Start}
		if k > 0 {
			sum.InterStepGapNs = w.Start - steps[k-1].End
		}
		lo := uint64(0)
		if w.Start > longest {
			lo = w.Start - longest
		}
		first, _ := slices.BinarySearchFunc(ivs, lo, func(iv interval, t uint64) int { return cmp.Compare(iv.s, t) })
		var clipped [][2]uint64
		for _, iv := range ivs[first:] {
			if iv.s >= w.End {
				break
			}
			s, e := max(iv.s, w.Start), min(iv.e, w.End)
			if e < s {
				continue
			}
			in := iv.s >= w.Start
			d := e - s
			if d > 0 {
				clipped = append(clipped, [2]uint64{s, e})
			}
			if in {
				sum.Calls++
			}
			switch iv.class {
			case "launch":
				sum.LaunchNs += d
				if in {
					sum.LaunchCount++
				}
			case "sync":
				sum.SyncWaitNs += d
				if in {
					sum.SyncCount++
				}
			case "copy":
				sum.CopyNs += d
				if in {
					sum.CopyCount++
				}
			case "poll":
				sum.OtherNs += d
				if in {
					sum.PollCount++
				}
			default:
				sum.OtherNs += d
			}
		}
		if len(clipped) > 0 {
			sum.APINs = unionNs(clipped)
		}
		sum.GapNs = sum.WindowNs - min(sum.APINs, sum.WindowNs)
		sum.Dominant = "launch"
		best := sum.LaunchNs
		for _, c := range []struct {
			name string
			ns   uint64
		}{{"sync_wait", sum.SyncWaitNs}, {"copy", sum.CopyNs}, {"host_gap", sum.GapNs}} {
			if c.ns > best {
				sum.Dominant, best = c.name, c.ns
			}
		}
		out[k] = sum
	}
	return out
}
