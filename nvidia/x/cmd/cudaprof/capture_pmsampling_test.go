package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestParseCapturePMSamplingFlagsAndEnv(t *testing.T) {
	// Default: OFF (zero overhead).
	o, err := parseCaptureArgs([]string{"--", "/bin/true"})
	if err != nil {
		t.Fatalf("default parseCaptureArgs: %v", err)
	}
	if o.PMSampling {
		t.Fatal("default PMSampling = true, want false")
	}
	env := captureEnvironment(o, "sess", t.TempDir())
	if got := lookupEnv(env, "CUDAPROF_PM_SAMPLING"); got != "" && got != "0" {
		t.Fatalf("default CUDAPROF_PM_SAMPLING = %q, want empty or 0", got)
	}

	// Opt-in --pm-sampling uses default preset (SM active, tensor pipe, NVLink).
	o, err = parseCaptureArgs([]string{"--pm-sampling", "--", "/bin/true"})
	if err != nil {
		t.Fatalf("--pm-sampling parseCaptureArgs: %v", err)
	}
	if !o.PMSampling {
		t.Fatal("--pm-sampling did not set PMSampling=true")
	}
	env = captureEnvironment(o, "sess", t.TempDir())
	if got := lookupEnv(env, "CUDAPROF_PM_SAMPLING"); got != "1" {
		t.Fatalf("CUDAPROF_PM_SAMPLING = %q, want 1", got)
	}
	if got := lookupEnv(env, "CUDAPROF_PM_METRICS"); got != strings.Join(timeline.DefaultPMMetrics, ",") {
		t.Fatalf("CUDAPROF_PM_METRICS = %q, want default preset", got)
	}
	if got := lookupEnv(env, "CUDAPROF_PM_SAMPLING_INTERVAL_US"); got != "1000" {
		t.Fatalf("CUDAPROF_PM_SAMPLING_INTERVAL_US = %q, want 1000", got)
	}

	// Custom interval and metric list imply --pm-sampling.
	o, err = parseCaptureArgs([]string{
		"--pm-sampling-interval-us", "250",
		"--pm-metrics", "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
		"--", "/bin/true",
	})
	if err != nil {
		t.Fatalf("custom PM flags: %v", err)
	}
	if !o.PMSampling || o.PMSamplingIntervalUS != 250 {
		t.Fatalf("parsed opts = %+v", o)
	}
	env = captureEnvironment(o, "sess", t.TempDir())
	if got := lookupEnv(env, "CUDAPROF_PM_SAMPLING"); got != "1" {
		t.Fatalf("CUDAPROF_PM_SAMPLING = %q, want 1", got)
	}
	if got := lookupEnv(env, "CUDAPROF_PM_SAMPLING_INTERVAL_US"); got != "250" {
		t.Fatalf("CUDAPROF_PM_SAMPLING_INTERVAL_US = %q, want 250", got)
	}
	if got := lookupEnv(env, "CUDAPROF_PM_METRICS"); got != "sm__cycles_active.avg.pct_of_peak_sustained_elapsed" {
		t.Fatalf("CUDAPROF_PM_METRICS = %q", got)
	}

	// Invalid interval or empty metrics rejected.
	if _, err := parseCaptureArgs([]string{"--pm-sampling-interval-us", "0", "--", "/bin/true"}); err == nil {
		t.Fatal("expected error for --pm-sampling-interval-us=0")
	}
	if _, err := parseCaptureArgs([]string{"--pm-metrics", "  ", "--", "/bin/true"}); err == nil {
		t.Fatal("expected error for empty --pm-metrics")
	}
}

func TestObserveCaptureSessionPMSamplingAndOverview(t *testing.T) {
	dir := t.TempDir()
	pid := 4242
	journalPath := filepath.Join(dir, "capture.journal")

	appendRecords(t, journalPath, moduleSessionID(t), uint64(pid), 1, []wire.Record{
		{Kind: wire.KindBootstrap, Timestamp: 100, Payload: []byte(`{"kind":"bootstrap","state":"bootstrapped"}`)},
		{Kind: wire.KindCapability, Timestamp: 101, Payload: []byte(`{"kind":"capability","activity":true,"clocks_unified":true,"pm_sampling":"requested","pm_sampling_interval_us":500}`)},
		{Kind: wire.KindActivity, Timestamp: 1000, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"gemm_k","valid":true,"start":1000,"end":3000,"device":0,"stream":7,"correlation":1}`)},
		{Kind: wire.KindPMSample, Timestamp: 1000, Payload: []byte(`{"kind":"pmsample","device":0,"start":1000,"end":2000,"metrics":{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":70,"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed":50,"nvlrx__bytes.sum.per_second":10000000000,"nvltx__bytes.sum.per_second":15000000000}}`)},
		{Kind: wire.KindPMSample, Timestamp: 2000, Payload: []byte(`{"kind":"pmsample","device":0,"start":2000,"end":3000,"metrics":{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":90,"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed":70,"nvlrx__bytes.sum.per_second":30000000000,"nvltx__bytes.sum.per_second":25000000000}}`)},
		{Kind: wire.KindPMSample, Timestamp: 3100, Payload: []byte(`{"kind":"pmsampling","requested":true,"active":true,"interval_us":500,"samples":2,"written":2,"dropped":0,"overflows":0,"decode_calls":1,"decode_nanos":120000,"collection_nanos":2500000,"metrics":["sm__cycles_active.avg.pct_of_peak_sustained_elapsed","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed","nvlrx__bytes.sum.per_second","nvltx__bytes.sum.per_second"],"error":""}`)},
		{Kind: wire.KindFinalized, Timestamp: 3200, Payload: []byte(`{"state":"collected","trigger":"exit","activity":1,"dropped":0}`)},
	})

	_, _, metrics, activities, _, _, err := observeJournal(journalPath, moduleSession, pid, 0)
	if err != nil {
		t.Fatalf("observeJournal: %v", err)
	}
	if len(activities) != 1 {
		t.Fatalf("len(activities) = %d, want 1", len(activities))
	}
	sum := metrics.pmSummary(activities)
	if sum == nil {
		t.Fatal("PM summary = nil, want non-nil")
	}
	if sum.Samples != 2 || sum.AlignedSamples != 2 {
		t.Fatalf("Samples/AlignedSamples = %d/%d, want 2/2", sum.Samples, sum.AlignedSamples)
	}
	if sum.SMActivePct == nil || math.Abs(sum.SMActivePct.Mean-80.0) > 1e-6 {
		t.Fatalf("SMActivePct = %+v, want mean 80.0", sum.SMActivePct)
	}
	if sum.TensorPipePct == nil || math.Abs(sum.TensorPipePct.Mean-60.0) > 1e-6 {
		t.Fatalf("TensorPipePct = %+v, want mean 60.0", sum.TensorPipePct)
	}
	if sum.NVLinkThroughputGBps == nil || math.Abs(*sum.NVLinkThroughputGBps-40.0) > 1e-6 {
		t.Fatalf("NVLinkThroughputGBps = %v, want 40.0", sum.NVLinkThroughputGBps)
	}
	if sum.Overhead == nil || sum.Overhead.DecodeNanos != 120000 || sum.Overhead.CollectionNanos != 2500000 {
		t.Fatalf("Overhead = %+v", sum.Overhead)
	}

	// Verify capture-status.json serializes pm_sampling cleanly.
	statusBytes, err := json.Marshal(compactCaptureStatus(captureResult{
		CaptureSuccess: true,
		PMSampling:     sum,
	}))
	if err != nil {
		t.Fatalf("marshal compactCaptureStatus: %v", err)
	}
	if !strings.Contains(string(statusBytes), `"pm_sampling"`) {
		t.Fatalf("capture-status.json missing pm_sampling: %s", statusBytes)
	}

	// Verify overview timeline surfaces pm_sampling from decoded journal.
	rawJournal, err := os.ReadFile(journalPath)
	if err != nil {
		t.Fatalf("read journal: %v", err)
	}
	cap := &cudaprof.Capture{
		Files: map[string][]byte{
			"capture.journal": rawJournal,
		},
	}
	journals, err := timeline.Journals(cap)
	if err != nil {
		t.Fatalf("timeline.Journals: %v", err)
	}
	records, err := timeline.Decode(journals, timeline.MaxRecords, 16<<20)
	if err != nil {
		t.Fatalf("timeline.Decode: %v", err)
	}
	tl := buildOverviewTimeline(records, cudaprof.OverviewReport{}, nil)
	if tl.PMSampling == nil || tl.PMSampling.SMActivePct == nil || math.Abs(tl.PMSampling.SMActivePct.Mean-80.0) > 1e-6 {
		t.Fatalf("overviewTimeline.PMSampling = %+v, want SM active mean 80.0", tl.PMSampling)
	}
}

func TestObserveCaptureSessionPMSamplingPartialFallbackAndDegraded(t *testing.T) {
	// Case 1: Single-GPU host (e.g. GB10) drops unsupported NVLink metrics and
	// collects SM active + tensor pipe cleanly.
	dir := t.TempDir()
	pid := 5151
	journalPath := filepath.Join(dir, "capture.journal")
	appendRecords(t, journalPath, moduleSessionID(t), uint64(pid), 1, []wire.Record{
		{Kind: wire.KindBootstrap, Timestamp: 100, Payload: []byte(`{"kind":"bootstrap","state":"bootstrapped"}`)},
		{Kind: wire.KindCapability, Timestamp: 101, Payload: []byte(`{"kind":"capability","activity":true,"clocks_unified":true,"pm_sampling":"requested","pm_sampling_interval_us":1000}`)},
		{Kind: wire.KindActivity, Timestamp: 1000, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"bf16_gemm","valid":true,"start":1000,"end":3000,"device":0,"stream":7,"correlation":1}`)},
		{Kind: wire.KindPMSample, Timestamp: 1000, Payload: []byte(`{"kind":"pmsample","device":0,"start":1000,"end":2000,"metrics":{"sm__cycles_active.avg.pct_of_peak_sustained_elapsed":42.5,"sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed":35.0}}`)},
		{Kind: wire.KindPMSample, Timestamp: 3100, Payload: []byte(`{"kind":"pmsampling","requested":true,"active":true,"interval_us":1000,"samples":1,"written":1,"dropped":0,"overflows":0,"decode_calls":1,"decode_nanos":50000,"collection_nanos":2000000,"metrics":["sm__cycles_active.avg.pct_of_peak_sustained_elapsed","sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"],"error":""}`)},
		{Kind: wire.KindFinalized, Timestamp: 3200, Payload: []byte(`{"state":"collected","trigger":"exit","activity":1,"dropped":0}`)},
	})

	_, _, metrics, activities, _, _, err := observeJournal(journalPath, moduleSession, pid, 0)
	if err != nil {
		t.Fatalf("observeJournal (partial fallback): %v", err)
	}
	sum := metrics.pmSummary(activities)
	if sum == nil {
		t.Fatal("PM summary = nil, want non-nil")
	}
	if sum.Samples != 1 || sum.AlignedSamples != 1 {
		t.Fatalf("Samples/AlignedSamples = %d/%d, want 1/1", sum.Samples, sum.AlignedSamples)
	}
	if sum.SMActivePct == nil || math.Abs(sum.SMActivePct.Mean-42.5) > 1e-6 {
		t.Fatalf("SMActivePct = %+v, want mean 42.5", sum.SMActivePct)
	}
	if sum.TensorPipePct == nil || math.Abs(sum.TensorPipePct.Mean-35.0) > 1e-6 {
		t.Fatalf("TensorPipePct = %+v, want mean 35.0", sum.TensorPipePct)
	}
	if sum.NVLinkThroughputGBps != nil {
		t.Fatalf("NVLinkThroughputGBps = %v, want nil on single-GPU host", *sum.NVLinkThroughputGBps)
	}
	if sum.Overhead == nil || !sum.Overhead.Active || sum.Overhead.Error != "" {
		t.Fatalf("Overhead = %+v, want active=true and empty error", sum.Overhead)
	}

	// Case 2: Unsupported metrics or busy PM hardware degrades gracefully with
	// active=false and an error string while preserving collected kernel activity.
	dir2 := t.TempDir()
	journalPath2 := filepath.Join(dir2, "capture.journal")
	appendRecords(t, journalPath2, moduleSessionID(t), uint64(pid+1), 1, []wire.Record{
		{Kind: wire.KindBootstrap, Timestamp: 100, Payload: []byte(`{"kind":"bootstrap","state":"bootstrapped"}`)},
		{Kind: wire.KindCapability, Timestamp: 101, Payload: []byte(`{"kind":"capability","activity":true,"clocks_unified":true,"pm_sampling":"requested","pm_sampling_interval_us":1000}`)},
		{Kind: wire.KindActivity, Timestamp: 1000, Payload: []byte(`{"kind":"activity","subtype":"kernel","name":"bf16_gemm","valid":true,"start":1000,"end":3000,"device":0,"stream":7,"correlation":1}`)},
		{Kind: wire.KindPMSample, Timestamp: 3100, Payload: []byte(`{"kind":"pmsampling","requested":true,"active":false,"interval_us":1000,"samples":0,"written":0,"dropped":0,"overflows":0,"decode_calls":0,"decode_nanos":0,"collection_nanos":0,"metrics":[],"error":"cuptiProfilerHostConfigAddMetrics failed (1)"}`)},
		{Kind: wire.KindFinalized, Timestamp: 3200, Payload: []byte(`{"state":"collected","trigger":"exit","activity":1,"dropped":0}`)},
	})

	_, _, metrics2, activities2, _, _, err := observeJournal(journalPath2, moduleSession, pid+1, 0)
	if err != nil {
		t.Fatalf("observeJournal (degraded): %v", err)
	}
	sum2 := metrics2.pmSummary(activities2)
	if sum2 == nil || sum2.Overhead == nil {
		t.Fatalf("PM summary (degraded) = %+v, want overhead record", sum2)
	}
	if sum2.Overhead.Requested != true || sum2.Overhead.Active != false || sum2.Overhead.Error == "" {
		t.Fatalf("degraded Overhead = %+v, want requested=true active=false non-empty error", sum2.Overhead)
	}
	if sum2.Samples != 0 {
		t.Fatalf("degraded Samples = %d, want 0", sum2.Samples)
	}
}

func TestCapturePMSamplingWindowIgnoresHostSpans(t *testing.T) {
	samples := []timeline.PMSample{{Start: 10, End: 11}, {Start: 30, End: 31}, {Start: 50, End: 51}}
	device := []captureActivity{{Subtype: "graph_trace", Valid: true, Start: 20, End: 40}}
	host := []captureActivity{{Subtype: "marker", Start: 5, End: 5}, {Subtype: "sync", Start: 45, End: 60}}
	for _, spans := range [][]captureActivity{device, append(append([]captureActivity(nil), device...), host...)} {
		s := (journalMetrics{pmSamples: samples}).pmSummary(spans)
		if s.WindowStart != 20 || s.WindowEnd != 40 || s.AlignedSamples != 1 || s.Samples != 3 {
			t.Fatalf("PM summary = %+v, want 1 of 3 overlapping [20,40]", s)
		}
	}
}

func TestObserveCapturePMCollectionWindow(t *testing.T) {
	pid := 4242
	path := filepath.Join(t.TempDir(), "capture.journal")
	appendRecords(t, path, moduleSessionID(t), uint64(pid), 1, []wire.Record{
		{Kind: wire.KindBootstrap, Timestamp: 1, Payload: []byte(`{"kind":"bootstrap","state":"bootstrapped"}`)},
		{Kind: wire.KindCapability, Timestamp: 2, Payload: []byte(`{"kind":"capability","activity":true,"clocks_unified":true,"pm_sampling":"requested"}`)},
		{Kind: wire.KindActivity, Timestamp: 20, Payload: []byte(`{"kind":"activity","subtype":"graph_trace","valid":true,"start":40,"end":50,"device":0}`)},
		{Kind: wire.KindPMSample, Timestamp: 60, Payload: []byte(`{"kind":"pmsample","device":0,"start":8,"end":12,"collection_window_required":true,"metrics":{"metric":1}}`)},
		{Kind: wire.KindPMSample, Timestamp: 80, Payload: []byte(`{"kind":"pmsample_window","device":0,"start":10,"end":70}`)},
		{Kind: wire.KindFinalized, Timestamp: 90, Payload: []byte(`{"state":"collected","trigger":"exit","activity":1,"dropped":0}`)},
	})
	_, _, m, activities, _, _, err := observeJournal(path, moduleSession, pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	s := m.pmSummary(activities)
	if !m.pmSamples[0].CollectionWindowRequired || len(m.pmWindows) != 1 || m.pmWindows[0].Journal != path || s.AlignmentBasis != "pm_collection" ||
		s.AlignedSamples != 1 || (s.DeviceOverlapSamples == nil || *s.DeviceOverlapSamples != 0) || s.WindowStart != 10 || s.WindowEnd != 70 {
		t.Fatalf("window=%+v summary=%+v", m.pmWindows, s)
	}
}
