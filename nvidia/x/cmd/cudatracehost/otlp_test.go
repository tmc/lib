package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprobe"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudatracehost"
)

func TestPreflight(t *testing.T) {
	const bpfCaps = 1<<capBPF | 1<<capPerfmon
	for _, tt := range []struct {
		name       string
		host       hostState
		backend    string
		allowARM64 bool
		want       string // error substring; empty means accepted
	}{
		{"darwin", hostState{goos: "darwin", goarch: "arm64"}, "bpf", false, "darwin/arm64 is not supported"},
		{"windows", hostState{goos: "windows", goarch: "amd64"}, "bpf", true, "needs Linux uprobes"},
		{"linux riscv64", hostState{goos: "linux", goarch: "riscv64"}, "bpf", true, "linux/riscv64 is not supported"},
		{"arm64 unqualified", hostState{goos: "linux", goarch: "arm64", euid: 0, tracefsWritable: true}, "bpf", false, "unqualified"},
		{"arm64 allowed", hostState{goos: "linux", goarch: "arm64", euid: 0, tracefsWritable: true}, "bpf", true, ""},
		{"amd64 root", hostState{goos: "linux", goarch: "amd64", euid: 0}, "bpf", false, ""},
		{"amd64 no caps", hostState{goos: "linux", goarch: "amd64", euid: 1000, tracefsWritable: true}, "bpf", false, "CAP_BPF and CAP_PERFMON"},
		{"amd64 bpf only", hostState{goos: "linux", goarch: "amd64", euid: 1000, capEff: 1 << capBPF, tracefsWritable: true}, "bpf", false, "insufficient privileges"},
		{"amd64 caps", hostState{goos: "linux", goarch: "amd64", euid: 1000, capEff: bpfCaps, tracefsWritable: true}, "bpf", false, ""},
		{"amd64 sys_admin", hostState{goos: "linux", goarch: "amd64", euid: 1000, capEff: 1 << capSysAdmin, tracefsWritable: true}, "bpf", false, ""},
		{"amd64 caps no tracefs", hostState{goos: "linux", goarch: "amd64", euid: 1000, capEff: bpfCaps}, "bpf", false, "tracefs is not writable"},
		{"tracefs backend", hostState{goos: "linux", goarch: "amd64", euid: 1000, tracefsWritable: true}, "tracefs", false, ""},
	} {
		err := preflight(tt.host, tt.backend, tt.allowARM64)
		if tt.want == "" {
			if err != nil {
				t.Errorf("%s: %v", tt.name, err)
			}
			continue
		}
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: error %v, want %q", tt.name, err, tt.want)
		}
	}
}

func TestPrivileged(t *testing.T) {
	for _, cause := range []error{syscall.EPERM, syscall.EACCES, &fs.PathError{Op: "open", Path: "/sys/kernel/tracing/uprobe_events", Err: fs.ErrPermission}} {
		err := privileged(fmt.Errorf("attach: %w", cause))
		if !strings.Contains(err.Error(), "insufficient privileges") || !errors.Is(err, cause) {
			t.Errorf("privileged(%v) = %v", cause, err)
		}
	}
	other := errors.New("library is not mapped")
	if privileged(other) != other {
		t.Error("privileged rewrote an unrelated error")
	}
}

func TestEffectiveCapabilities(t *testing.T) {
	path := filepath.Join(t.TempDir(), "status")
	if err := os.WriteFile(path, []byte("Name:\tcudatracehost\nCapPrm:\t0000000000000000\nCapEff:\t000000c000000000\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	caps, err := effectiveCapabilities(path)
	if err != nil || caps != 1<<capBPF|1<<capPerfmon {
		t.Fatalf("effectiveCapabilities = %#x, %v", caps, err)
	}
}

// recorded returns a collector result built through the real correlator, as
// a BPF capture of symbol on tid would produce it.
func recorded(t *testing.T, symbol string, tid uint32, entry, ret uint64, status int32, args ...uint64) cudatracehost.Result {
	t.Helper()
	n, _, ok := cudatracehost.Arguments(symbol)
	if !ok {
		t.Fatalf("unsupported %s", symbol)
	}
	id := cudaprobe.Identity{Process: cudaprobe.Process{PID: 40, Generation: 9}, Provenance: "linux_bpf_uprobe", Library: "/usr/lib/libcuda.so.1", BuildID: "b", Version: "580", Symbol: symbol, ABI: "linux-amd64-sysv-v1"}
	c, err := cudatracehost.NewCorrelator([]cudatracehost.Target{{Name: "cuda0", Identity: id, Arguments: n}}, 4)
	if err != nil {
		t.Fatal(err)
	}
	in := cudatracehost.Observation{Name: "cuda0_in", TID: tid, Timestamp: entry}
	copy(in.Args[:], args)
	for i := 0; i < n; i++ {
		in.ArgsKnown[i] = true
	}
	if _, err := c.Observe(in); err != nil {
		t.Fatal(err)
	}
	capture, err := c.Observe(cudatracehost.Observation{Name: "cuda0_out", TID: tid, Timestamp: ret, Return: status, ReturnKnown: true})
	if err != nil {
		t.Fatal(err)
	}
	return cudatracehost.Result{Capture: capture, Call: &cudatracehost.CallInterval{TID: tid, EntryTimestamp: entry, ReturnTimestamp: ret, Clock: "linux_monotonic", Process: id.Process}}
}

func TestHostCall(t *testing.T) {
	for _, tt := range []struct {
		r    cudatracehost.Result
		args string
	}{
		{recorded(t, "cuGraphLaunch", 41, 100, 130, 0, 0xe0, 0x50), "exec=0xe0 stream=0x50"},
		{recorded(t, "cuLaunchKernel", 41, 100, 130, 0, 0xf0, 4, 1, 1, 256, 1, 1, 1<<32|512, 0x50), "func=0xf0 grid=4x1x1 block=256x1x1 smem=512 stream=0x50"},
		{recorded(t, "cuStreamSynchronize", 41, 100, 900, 0, 0x50), "scope=stream stream=0x50"},
		{recorded(t, "cuMemcpyHtoDAsync_v2", 41, 100, 110, 0, 0xd0, 0xa0, 64, 0x50), "dst=0xd0 src=0xa0 bytes=64 dir=host_to_device stream=0x50"},
		{recorded(t, "cuLaunchKernelEx", 41, 100, 120, 0, 0xc0, 0xf0, 0xb0, 0), "a0=0xc0 a1=0xf0 a2=0xb0 a3=0x0"},
		{recorded(t, "cuEventRecord", 42, 100, 101, 700, 0x70, 0x50), "a0=0x70 a1=0x50"},
	} {
		call := hostCall(tt.r)
		if call.Args != tt.args {
			t.Errorf("%s args %q, want %q", call.API, call.Args, tt.args)
		}
		if call.Layer != "driver" || call.PID != 40 || call.EntryNs != tt.r.Call.EntryTimestamp || call.ReturnNs != tt.r.Call.ReturnTimestamp || !call.ReturnKnown {
			t.Errorf("%s call %+v", call.API, call)
		}
	}
	if call := hostCall(recorded(t, "cuEventRecord", 42, 100, 101, 700, 0x70, 0x50)); call.Return != 700 {
		t.Errorf("return %d, want 700", call.Return)
	}
}

func TestCollection(t *testing.T) {
	c := collection{maxCalls: 2}
	launch := recorded(t, "cuGraphLaunch", 41, 100, 130, 0, 1, 2)
	if !c.add(cudatracehost.Result{Raw: "sched_switch", Scheduler: true}) || !c.add(launch) || !c.add(launch) {
		t.Fatal("collection refused calls below its limit")
	}
	if c.add(launch) || len(c.calls) != 2 || !strings.Contains(c.stopReason, "call limit 2") {
		t.Fatalf("over the limit: %d calls, reason %q", len(c.calls), c.stopReason)
	}
	for _, tt := range []struct {
		err  error
		want string
	}{
		{context.DeadlineExceeded, "window elapsed"},
		{context.Canceled, "signalled"},
		{errors.New("cudatracehost: BPF ring dropped 3 observations"), "cudatracehost: BPF ring dropped 3 observations"},
		{nil, "stopped"},
	} {
		var c collection
		c.stop(tt.err)
		if c.stopReason != tt.want {
			t.Errorf("stop(%v) = %q, want %q", tt.err, c.stopReason, tt.want)
		}
	}
}

func TestHostCapture(t *testing.T) {
	m := cudatracehost.Manifest{Backend: "bpf", Epoch: "boot", Process: cudaprobe.Process{PID: 40, Generation: 9}, ThreadScope: "attachment_snapshot_new_threads_unknown",
		ThreadCoverage: cudatracehost.SnapshotCoverage{Status: "generation_verified_attachment_snapshot", FutureThreads: "unobserved", DiscoveryEndNanos: 100, VerificationEndNanos: 700,
			Threads: []cudatracehost.ThreadSnapshot{{TID: 40, Generation: 1}, {TID: 41, Generation: 2}}}}
	c := hostCapture(m, cudatracehost.StopStats{Submitted: 8, Dropped: 2, Delivered: 6, Undelivered: 0, RingStatus: "measured"}, 10, 20, "window elapsed")
	if c.LossStatus != "measured" || c.Dropped != 2 || c.Submitted != 8 || len(c.Threads) != 2 || c.Threads[1] != 41 || c.BlindNs != 700 || c.BootID != "boot" || c.PID != 40 {
		t.Fatalf("bpf capture %+v", c)
	}
	if c.ProcessThreads != 0 || c.ExcludedThreads != 0 {
		t.Fatalf("legacy coverage claims a thread count: %+v", c)
	}
	c = hostCapture(cudatracehost.Manifest{Backend: "tracefs", Process: cudaprobe.Process{PID: 40}}, cudatracehost.StopStats{RingStatus: "unavailable"}, 10, 20, "signalled")
	if c.LossStatus != "unknown" || c.Dropped != 0 || c.Threads != nil || c.ThreadSelection != "" {
		t.Fatalf("tracefs capture %+v", c)
	}
	m.ThreadCoverage.Selection = cudatracehost.SelectObserved
	m.ThreadCoverage.ProcessThreads = 5
	m.ThreadCoverage.Excluded = []cudatracehost.ThreadSnapshot{{TID: 42, Generation: 3}, {TID: 43, Generation: 4}, {TID: 44, Generation: 5}}
	c = hostCapture(m, cudatracehost.StopStats{RingStatus: "measured"}, 10, 20, "window elapsed")
	if c.ThreadSelection != "observed_calls" || c.ProcessThreads != 5 || c.ExcludedThreads != 3 || len(c.Threads) != 2 {
		t.Fatalf("selected capture %+v", c)
	}
	spans, err := cudaotlp.HostAPISpans(nil, c, cudaotlp.HostAPIOptions{TraceID: "0123456789abcdef0123456789abcdef"})
	if err != nil {
		t.Fatal(err)
	}
	a := spans[0].Attrs
	if a["host.threads_total"] != int64(5) || a["host.threads_excluded"] != int64(3) || a["host.threads_observed"] != int64(2) || a["host.thread_selection"] != "observed_calls" {
		t.Fatalf("capture span coverage %v", a)
	}
}

// serveSpans is a serving IKET export: a session stamped with a measured
// calibration and two decode steps in host_mono.
const serveSpans = `{"trace_id":"11111111111111111111111111111111","span_id":"00000000000000a0","parent_id":"","name":"session","start_ns":1000,"end_ns":50000,"attrs":{"span_kind":"capture","clock.samples":32,"clock.host_base_ns":1000,"clock.device_base_ns":900000,"clock.scale":1.0,"clock.uncertainty_ns":300},"events":null}
{"trace_id":"11111111111111111111111111111111","span_id":"00000000000000a1","parent_id":"00000000000000a0","name":"llama_infer.step.decode","start_ns":10000,"end_ns":20000,"attrs":{"span_kind":"step","step.index":1},"events":null}
{"trace_id":"11111111111111111111111111111111","span_id":"00000000000000a2","parent_id":"00000000000000a0","name":"llama_infer.step.decode","start_ns":21000,"end_ns":30000,"attrs":{"span_kind":"step","step.index":2},"events":null}
`

func TestReadSteps(t *testing.T) {
	src, err := readSteps(strings.NewReader(serveSpans), "")
	if err != nil {
		t.Fatal(err)
	}
	if src.traceID != "11111111111111111111111111111111" || len(src.steps) != 2 || src.steps[1] != (cudaotlp.HostStepWindow{Index: 2, SpanID: "00000000000000a2", Start: 21000, End: 30000}) {
		t.Fatalf("steps %+v", src)
	}
	if c := src.calibration; c == nil || c.HostBaseNs != 1000 || c.DeviceBaseNs != 900000 || c.Samples != 32 || c.UncertaintyNs != 300 {
		t.Fatalf("calibration %+v", src.calibration)
	}
	// A default calibration has no samples and must not count as measured.
	for _, samples := range []string{"", `"clock.samples":0,`} {
		unmeasured := strings.Replace(serveSpans, `"clock.samples":32,`, samples, 1)
		if src, err := readSteps(strings.NewReader(unmeasured), ""); err != nil || src.calibration != nil {
			t.Fatalf("unmeasured calibration %q accepted: %+v, %v", samples, src.calibration, err)
		}
	}
	other := strings.Replace(serveSpans, `"trace_id":"11111111111111111111111111111111","span_id":"00000000000000a2"`, `"trace_id":"22222222222222222222222222222222","span_id":"00000000000000a2"`, 1)
	if _, err := readSteps(strings.NewReader(other), ""); err == nil || !strings.Contains(err.Error(), "2 traces") {
		t.Fatalf("two traces: %v", err)
	}
	if src, err := readSteps(strings.NewReader(other), "22222222222222222222222222222222"); err != nil || len(src.steps) != 1 {
		t.Fatalf("selected trace: %+v, %v", src, err)
	}
	if _, err := readSteps(strings.NewReader(`{"trace_id":"11111111111111111111111111111111","span_id":"00000000000000a0","name":"x","start_ns":1,"end_ns":2,"attrs":{}}`), ""); err == nil {
		t.Fatal("accepted a file with no steps")
	}
}

func TestWriteOTLP(t *testing.T) {
	src, err := readSteps(strings.NewReader(serveSpans), "")
	if err != nil {
		t.Fatal(err)
	}
	calls := []cudaotlp.HostAPICall{
		hostCall(recorded(t, "cuGraphLaunch", 41, 11000, 11200, 0, 0xe0, 0x50)),
		hostCall(recorded(t, "cuStreamSynchronize", 41, 11300, 19500, 0, 0x50)),
	}
	capture := hostCapture(cudatracehost.Manifest{Backend: "bpf", Process: cudaprobe.Process{PID: 40, Generation: 9}}, cudatracehost.StopStats{RingStatus: "measured", Submitted: 4, Delivered: 4}, 10000, 40000, "window elapsed")
	for _, tt := range []struct {
		name       string
		opts       exportOptions
		calibrated bool
		parent     string
	}{
		{"uncalibrated", exportOptions{}, false, ""},
		{"steps", exportOptions{traceID: src.traceID, calibration: src.calibration, clockTarget: cudaotlp.ClockHostMono, steps: src.steps}, true, "00000000000000a1"},
	} {
		var buf bytes.Buffer
		if err := writeOTLP(&buf, calls, capture, tt.opts); err != nil {
			t.Fatalf("%s: %v", tt.name, err)
		}
		spans, err := cudaotlp.ReadSpansJSONL(&buf)
		if err != nil {
			t.Fatal(err)
		}
		var launch cudaotlp.Span
		for _, s := range spans {
			if s.Name == "cuGraphLaunch" {
				launch = s
			}
		}
		if launch.Attrs["clock.domain"] != cudaotlp.ClockHostMono || launch.Attrs["clock.calibrated"] != tt.calibrated {
			t.Errorf("%s: clock %v calibrated %v", tt.name, launch.Attrs["clock.domain"], launch.Attrs["clock.calibrated"])
		}
		if tt.parent != "" && (launch.ParentID != tt.parent || launch.TraceID != src.traceID) {
			t.Errorf("%s: launch under %s in %s, want step %s", tt.name, launch.ParentID, launch.TraceID, tt.parent)
		}
		if launch.Attrs["cuda_api.args"] != "exec=0xe0 stream=0x50" {
			t.Errorf("%s: args %v", tt.name, launch.Attrs["cuda_api.args"])
		}
		if _, err := cudaotlp.InspectExport(spans); err != nil {
			t.Errorf("%s: %v", tt.name, err)
		}
	}
	var buf bytes.Buffer
	if err := writeOTLP(&buf, calls, capture, exportOptions{format: "json"}); err != nil || !strings.Contains(buf.String(), `"resourceSpans"`) {
		t.Fatalf("OTLP/JSON: %v", err)
	}
	bad := iket.ClockCalibration{}
	if err := writeOTLP(&buf, calls, capture, exportOptions{calibration: &bad, clockTarget: cudaotlp.ClockHostMono}); err == nil {
		t.Fatal("accepted a zero calibration")
	}
	if err := writeOTLP(&buf, calls, capture, exportOptions{format: "proto"}); err == nil {
		t.Fatal("accepted an unknown format")
	}
}

func TestAttribution(t *testing.T) {
	sums := []cudaotlp.HostStepSummary{
		{Dominant: "sync_wait", GapNs: 100, SyncWaitNs: 9000},
		{Dominant: "host_gap", GapNs: 7000, SyncWaitNs: 2000},
		{Dominant: "sync_wait", GapNs: 300, SyncWaitNs: 8000},
	}
	want := "host steps: 3; dominated by host_gap 1, launch 0, sync_wait 2, copy 0; median host gap 300 ns, median sync wait 8000 ns"
	if got := attribution(sums); got != want {
		t.Errorf("attribution =\n%s\nwant\n%s", got, want)
	}
	if got := attribution(nil); got != "host steps: 0" {
		t.Errorf("attribution(nil) = %q", got)
	}
}
