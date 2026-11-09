package cudaotlp_test

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

const hostTraceID = "0123456789abcdef0123456789abcdef"

func hostCapture() cudaotlp.HostAPICapture {
	return cudaotlp.HostAPICapture{
		Backend: "bpf", BootID: "boot-1", PID: 40,
		ThreadCoverage: "generation_verified_attachment_snapshot",
		ThreadScope:    "attachment_snapshot_new_threads_unknown",
		Threads:        []uint32{41, 42}, FutureThreads: "unobserved", BlindNs: 900,
		ThreadSelection: "observed_calls", ProcessThreads: 40, ExcludedThreads: 38,
		LossStatus: "measured", Submitted: 10, Dropped: 1, Delivered: 9, Undelivered: 0,
		StopReason: "window elapsed",
	}
}

func hostSpanByName(t *testing.T, spans []cudaotlp.Span, name string) cudaotlp.Span {
	t.Helper()
	for _, s := range spans {
		if s.Name == name {
			return s
		}
	}
	t.Fatalf("no span %q in %d spans", name, len(spans))
	return cudaotlp.Span{}
}

func TestHostAPISpansUncalibrated(t *testing.T) {
	calls := []cudaotlp.HostAPICall{
		{API: "cuGraphLaunch", Layer: "driver", PID: 40, TID: 41, EntryNs: 1000, ReturnNs: 1300, ReturnKnown: true, Args: "exec=0x10 stream=0x20"},
		{API: "cuStreamSynchronize", Layer: "driver", PID: 40, TID: 41, EntryNs: 1400, ReturnNs: 9000, ReturnKnown: true, Return: 700},
		{API: "cuStreamQuery", Layer: "driver", PID: 40, TID: 42, EntryNs: 1500, ReturnNs: 1510, ReturnKnown: true, Return: 600},
	}
	spans, err := cudaotlp.HostAPISpans(calls, hostCapture(), cudaotlp.HostAPIOptions{TraceID: hostTraceID, ParentID: "00000000000000aa"})
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 4 {
		t.Fatalf("got %d spans, want capture + 3 calls", len(spans))
	}
	capture := spans[0]
	if capture.Name != "host.cuda_capture" || capture.ParentID != "00000000000000aa" || capture.Start != 1000 || capture.End != 9000 {
		t.Fatalf("capture span %+v", capture)
	}
	launch := hostSpanByName(t, spans, "cuGraphLaunch")
	want := map[string]any{
		"span_kind":             "host.cuda_api",
		"cuda_api.name":         "cuGraphLaunch",
		"cuda_api.class":        "launch",
		"cuda_api.layer":        "driver",
		"cuda_api.args":         "exec=0x10 stream=0x20",
		"cuda_api.return_code":  int64(0),
		"cuda_api.return_known": true,
		"thread.id":             int64(41),
		"process.pid":           int64(40),
		"host.start_ns":         int64(1000),
		"host.end_ns":           int64(1300),
		"duration_ns":           int64(300),
		"clock.domain":          cudaotlp.ClockHostMono,
		"clock.calibrated":      false,
		"clock.target_domain":   cudaotlp.ClockHostMono,
	}
	for k, v := range want {
		if launch.Attrs[k] != v {
			t.Errorf("launch %s = %#v, want %#v", k, launch.Attrs[k], v)
		}
	}
	if launch.Start != 1000 || launch.End != 1300 || launch.ParentID != capture.SpanID {
		t.Errorf("uncalibrated launch [%d, %d] parent %s; want raw host bounds under the capture", launch.Start, launch.End, launch.ParentID)
	}
	for _, k := range []string{"clock.offset_ns", "clock.scale", "clock.calibration"} {
		if _, ok := launch.Attrs[k]; ok {
			t.Errorf("uncalibrated span carries %s", k)
		}
	}
	if sync := hostSpanByName(t, spans, "cuStreamSynchronize"); sync.Status != 2 || !strings.Contains(sync.Message, "700") {
		t.Errorf("failed sync status %d %q, want error", sync.Status, sync.Message)
	}
	if poll := hostSpanByName(t, spans, "cuStreamQuery"); poll.Status != 0 {
		t.Errorf("not-ready poll marked as error: %q", poll.Message)
	}
	if _, err := cudaotlp.InspectExport(spans); err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	if _, err := cudaotlp.MarshalTracesJSON(spans, nil); err != nil {
		t.Fatalf("MarshalTracesJSON: %v", err)
	}
}

func TestHostAPICaptureCoverageAndLoss(t *testing.T) {
	for _, tt := range []struct {
		name    string
		capture cudaotlp.HostAPICapture
		want    map[string]any
		absent  []string
	}{
		{
			name:    "bpf",
			capture: hostCapture(),
			want: map[string]any{
				"host.backend": "bpf", "host.boot_id": "boot-1",
				"host.thread_coverage":  "generation_verified_attachment_snapshot",
				"host.thread_scope":     "attachment_snapshot_new_threads_unknown",
				"host.threads_observed": int64(2), "host.thread_ids": "41,42",
				"host.thread_selection": "observed_calls",
				"host.threads_total":    int64(40), "host.threads_excluded": int64(38),
				"host.future_threads": "unobserved", "host.blind_interval_ns": int64(900),
				"host.loss_status": "measured", "host.ring_status": "measured",
				"host.ring_submitted": int64(10), "host.ring_dropped": int64(1),
				"host.ring_delivered": int64(9), "host.ring_undelivered": int64(0),
				"host.stop_reason": "window elapsed", "capture_complete": false,
				"host.calls": int64(1),
			},
		},
		{
			name:    "tracefs",
			capture: cudaotlp.HostAPICapture{Backend: "tracefs", PID: 40},
			want: map[string]any{
				"host.backend": "tracefs", "host.thread_coverage": "unknown",
				"host.thread_scope": "unknown", "host.future_threads": "unobserved",
				"host.threads_observed": int64(0), "host.loss_status": "unknown",
				"host.thread_selection": "unknown",
				"host.ring_status":      "unavailable", "capture_complete": false,
			},
			absent: []string{"host.ring_dropped", "host.ring_submitted", "host.thread_ids", "host.threads_total", "host.threads_excluded"},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			calls := []cudaotlp.HostAPICall{{API: "cuLaunchKernel", PID: 40, TID: 41, EntryNs: 10, ReturnNs: 20}}
			spans, err := cudaotlp.HostAPISpans(calls, tt.capture, cudaotlp.HostAPIOptions{TraceID: hostTraceID})
			if err != nil {
				t.Fatal(err)
			}
			got := spans[0].Attrs
			for k, v := range tt.want {
				if got[k] != v {
					t.Errorf("%s = %#v, want %#v", k, got[k], v)
				}
			}
			for _, k := range tt.absent {
				if _, ok := got[k]; ok {
					t.Errorf("%s present when unknown: %#v", k, got[k])
				}
			}
			if _, err := cudaotlp.InspectExport(spans); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestHostClockMap(t *testing.T) {
	cal := iket.ClockCalibration{HostBaseNs: 1_000_000, DeviceBaseNs: 5_000, Scale: 2, UncertaintyNs: 300}
	device, err := cudaotlp.NewHostClock(cal, cudaotlp.ClockDeviceGlobaltimer)
	if err != nil {
		t.Fatal(err)
	}
	mono, err := cudaotlp.NewHostClock(&cal, cudaotlp.ClockHostMono)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		name  string
		clock cudaotlp.HostClock
		in    uint64
		want  uint64
	}{
		{"uncalibrated", cudaotlp.HostClock{}, 1_000_100, 1_000_100},
		{"host_mono", mono, 1_000_100, 1_000_100},
		{"device base", device, 1_000_000, 5_000},
		{"device scaled", device, 1_000_100, 5_050},
		{"device before base", device, 999_900, 4_950},
		{"device clamps", device, 1, 0},
	} {
		if got := tt.clock.Map(tt.in); got != tt.want {
			t.Errorf("%s: Map(%d) = %d, want %d", tt.name, tt.in, got, tt.want)
		}
	}
	// Map inverts the serving calibration's device-to-host mapping.
	for _, c := range []iket.ClockCalibration{
		{HostBaseNs: 7_000_000_000, DeviceBaseNs: 1_700_000_000_000_000_000, Scale: 1.000002},
		{HostBaseNs: 7_000_000_000, DeviceBaseNs: 3_000_000, OffsetNs: 6_000_000_000},
	} {
		clock, err := cudaotlp.NewHostClock(c, cudaotlp.ClockDeviceGlobaltimer)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range []uint64{c.DeviceBaseNs, c.DeviceBaseNs + 12_345_678, c.DeviceBaseNs + 9_000_000_000} {
			if got := clock.Map(c.MapTimestamp(d)); got+1 < d || got > d+1 {
				t.Errorf("%+v: Map(MapTimestamp(%d)) = %d", c, d, got)
			}
		}
	}
	for _, tt := range []struct {
		name   string
		cal    any
		target string
	}{
		{"nil", nil, cudaotlp.ClockHostMono},
		{"zero", iket.ClockCalibration{}, cudaotlp.ClockHostMono},
		{"negative scale", iket.ClockCalibration{HostBaseNs: 1, Scale: -1}, cudaotlp.ClockHostMono},
		{"unknown target", cal, "unix"},
		{"empty target", cal, ""},
	} {
		if _, err := cudaotlp.NewHostClock(tt.cal, tt.target); err == nil {
			t.Errorf("%s: cudaotlp.NewHostClock accepted", tt.name)
		}
	}
}

func TestHostAPISpansCalibratedInsideStep(t *testing.T) {
	// The device clock runs at host rate, 1e9 ns ahead of host CLOCK_MONOTONIC.
	cal := iket.ClockCalibration{HostBaseNs: 2_000_000, DeviceBaseNs: 1_002_000_000, Scale: 1, UncertaintyNs: 250}
	clock, err := cudaotlp.NewHostClock(cal, cudaotlp.ClockDeviceGlobaltimer)
	if err != nil {
		t.Fatal(err)
	}
	steps := []cudaotlp.HostStepWindow{
		{Index: 7, SpanID: "00000000000000b7", Start: 1_002_010_000, End: 1_002_020_000},
		{Index: 8, SpanID: "00000000000000b8", Start: 1_002_021_000, End: 1_002_031_000},
	}
	calls := []cudaotlp.HostAPICall{
		{API: "cuGraphLaunch", PID: 40, TID: 41, EntryNs: 2_011_000, ReturnNs: 2_011_400, ReturnKnown: true},
		{API: "cuLaunchKernel", PID: 40, TID: 41, EntryNs: 2_022_000, ReturnNs: 2_022_100, ReturnKnown: true},
		{API: "cuCtxSynchronize", PID: 40, TID: 41, EntryNs: 2_040_000, ReturnNs: 2_041_000, ReturnKnown: true},
	}
	spans, err := cudaotlp.HostAPISpans(calls, hostCapture(), cudaotlp.HostAPIOptions{TraceID: hostTraceID, Clock: clock, Steps: steps})
	if err != nil {
		t.Fatal(err)
	}
	launch := hostSpanByName(t, spans, "cuGraphLaunch")
	if launch.ParentID != steps[0].SpanID {
		t.Fatalf("launch parent %s, want step 7 %s", launch.ParentID, steps[0].SpanID)
	}
	if launch.Start < steps[0].Start || launch.End > steps[0].End {
		t.Fatalf("calibrated launch [%d, %d] outside its step [%d, %d]", launch.Start, launch.End, steps[0].Start, steps[0].End)
	}
	if launch.Start != 1_002_011_000 || launch.End != 1_002_011_400 {
		t.Errorf("calibrated launch [%d, %d], want [1002011000, 1002011400]", launch.Start, launch.End)
	}
	if launch.Attrs["host.start_ns"] != int64(2_011_000) {
		t.Errorf("raw host start %v lost", launch.Attrs["host.start_ns"])
	}
	for k, v := range map[string]any{
		"clock.domain": cudaotlp.ClockHostMono, "clock.calibrated": true, "clock.target_domain": cudaotlp.ClockDeviceGlobaltimer,
		"clock.calibration": "iket", "clock.offset_ns": int64(-1_000_000_000), "clock.uncertainty_ns": int64(250),
	} {
		if launch.Attrs[k] != v {
			t.Errorf("calibrated %s = %#v, want %#v", k, launch.Attrs[k], v)
		}
	}
	if k := hostSpanByName(t, spans, "cuLaunchKernel"); k.ParentID != steps[1].SpanID {
		t.Errorf("kernel launch parent %s, want step 8", k.ParentID)
	}
	capture := spans[0]
	if s := hostSpanByName(t, spans, "cuCtxSynchronize"); s.ParentID != capture.SpanID {
		t.Errorf("call after the last step nested under %s, want the capture", s.ParentID)
	}
	if capture.Attrs["host.calls_outside_steps"] != int64(1) {
		t.Errorf("host.calls_outside_steps = %v, want 1", capture.Attrs["host.calls_outside_steps"])
	}
	var summaries []cudaotlp.Span
	for _, s := range spans {
		if s.Attrs["span_kind"] == "host.cuda_step" {
			summaries = append(summaries, s)
		}
	}
	if len(summaries) != 2 || summaries[0].ParentID != steps[0].SpanID || summaries[0].Attrs["host.step.launch_count"] != int64(1) {
		t.Fatalf("step summaries %+v", summaries)
	}
	if _, err := cudaotlp.InspectExport(spans); err != nil {
		t.Fatal(err)
	}
}

func TestHostAPISpansRefuse(t *testing.T) {
	cal := iket.ClockCalibration{HostBaseNs: 1, DeviceBaseNs: 1, Scale: 1}
	clock, err := cudaotlp.NewHostClock(cal, cudaotlp.ClockHostMono)
	if err != nil {
		t.Fatal(err)
	}
	good := []cudaotlp.HostAPICall{{API: "cuLaunchKernel", PID: 40, TID: 41, EntryNs: 10, ReturnNs: 20}}
	step := []cudaotlp.HostStepWindow{{Index: 1, SpanID: "00000000000000c1", Start: 0, End: 100}}
	for _, tt := range []struct {
		name     string
		calls    []cudaotlp.HostAPICall
		opts     cudaotlp.HostAPIOptions
		inverted bool
	}{
		{"no trace", good, cudaotlp.HostAPIOptions{}, false},
		{"steps uncalibrated", good, cudaotlp.HostAPIOptions{TraceID: hostTraceID, Steps: step}, false},
		{"inverted call", []cudaotlp.HostAPICall{{API: "cuLaunchKernel", PID: 40, EntryNs: 20, ReturnNs: 10}}, cudaotlp.HostAPIOptions{TraceID: hostTraceID}, true},
		{"other process", []cudaotlp.HostAPICall{{API: "cuLaunchKernel", PID: 41, EntryNs: 10, ReturnNs: 20}}, cudaotlp.HostAPIOptions{TraceID: hostTraceID}, false},
		{"no name", []cudaotlp.HostAPICall{{PID: 40, EntryNs: 10, ReturnNs: 20}}, cudaotlp.HostAPIOptions{TraceID: hostTraceID}, false},
		{"step without span", good, cudaotlp.HostAPIOptions{TraceID: hostTraceID, Clock: clock, Steps: []cudaotlp.HostStepWindow{{Start: 0, End: 100}}}, false},
		{"inverted step", good, cudaotlp.HostAPIOptions{TraceID: hostTraceID, Clock: clock, Steps: []cudaotlp.HostStepWindow{{SpanID: "00000000000000c1", Start: 100, End: 100}}}, true},
		{"overlapping steps", good, cudaotlp.HostAPIOptions{TraceID: hostTraceID, Clock: clock, Steps: []cudaotlp.HostStepWindow{
			{Index: 1, SpanID: "00000000000000c1", Start: 0, End: 100}, {Index: 2, SpanID: "00000000000000c2", Start: 50, End: 150}}}, false},
	} {
		_, err := cudaotlp.HostAPISpans(tt.calls, cudaotlp.HostAPICapture{PID: 40}, tt.opts)
		if err == nil {
			t.Errorf("%s: cudaotlp.HostAPISpans accepted", tt.name)
			continue
		}
		if errors.Is(err, cudaotlp.ErrInvertedStageSpan) != tt.inverted {
			t.Errorf("%s: %v, inverted %v", tt.name, err, tt.inverted)
		}
	}
}

func TestSummarizeHostSteps(t *testing.T) {
	cal := iket.ClockCalibration{HostBaseNs: 1, DeviceBaseNs: 1, Scale: 1}
	clock, err := cudaotlp.NewHostClock(cal, cudaotlp.ClockHostMono)
	if err != nil {
		t.Fatal(err)
	}
	steps := []cudaotlp.HostStepWindow{
		{Index: 2, SpanID: "00000000000000d2", Start: 1100, End: 2100},
		{Index: 1, SpanID: "00000000000000d1", Start: 0, End: 1000},
		{Index: 3, SpanID: "00000000000000d3", Start: 2100, End: 3100},
	}
	calls := []cudaotlp.HostAPICall{
		{API: "cuGraphLaunch", EntryNs: 100, ReturnNs: 150},
		{API: "cuMemcpyHtoDAsync_v2", EntryNs: 160, ReturnNs: 180},
		{API: "cuStreamSynchronize", EntryNs: 200, ReturnNs: 900},
		{API: "cuEventRecord", TID: 2, EntryNs: 500, ReturnNs: 600}, // overlaps the sync on another thread
		{API: "cuMemcpyDtoHAsync_v2", EntryNs: 950, ReturnNs: 1150}, // straddles steps 1 and 2
		{API: "cuLaunchKernel", EntryNs: 1200, ReturnNs: 1220},
		{API: "cuStreamQuery", EntryNs: 1300, ReturnNs: 1301},
		{API: "cuLaunchKernel", EntryNs: 2200, ReturnNs: 2700},
		{API: "cuLaunchKernel", EntryNs: 2700, ReturnNs: 3000},
	}
	got, err := cudaotlp.SummarizeHostSteps(calls, steps, clock)
	if err != nil {
		t.Fatal(err)
	}
	want := []cudaotlp.HostStepSummary{
		{Step: 0, Index: 1, WindowNs: 1000, Calls: 5, LaunchCount: 1, LaunchNs: 50, SyncCount: 1, SyncWaitNs: 700, CopyCount: 2, CopyNs: 70, OtherNs: 100,
			APINs: 50 + 20 + 700 + 50, GapNs: 180, Dominant: "sync_wait"},
		{Step: 1, Index: 2, WindowNs: 1000, Calls: 2, LaunchCount: 1, LaunchNs: 20, CopyNs: 50, PollCount: 1, OtherNs: 1,
			APINs: 71, GapNs: 929, InterStepGapNs: 100, Dominant: "host_gap"},
		{Step: 2, Index: 3, WindowNs: 1000, Calls: 2, LaunchCount: 2, LaunchNs: 800,
			APINs: 800, GapNs: 200, Dominant: "launch"},
	}
	if len(got) != len(want) {
		t.Fatalf("got %d summaries, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("step %d:\n got %+v\nwant %+v", i, got[i], want[i])
		}
	}
	if _, err := cudaotlp.SummarizeHostSteps(calls, steps, cudaotlp.HostClock{}); err == nil {
		t.Error("SummarizeHostSteps accepted an uncalibrated clock")
	}
}
