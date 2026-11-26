package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
)

func trialCapture(t *testing.T, mutate func(map[string]any, *captureMetrics)) (*cudaprof.Capture, string) {
	t.Helper()
	const process, generation = 123, 2
	b := newProcessJournalBuilder(process, generation)
	activity := map[string]any{
		"kind": "activity", "subtype": "kernel", "name": "k", "valid": true,
		"start": 150, "end": 180, "correlation": 11, "module_id": 12,
		"grid_x": 8, "grid_y": 1, "grid_z": 1, "block_x": 32, "block_y": 1, "block_z": 1,
	}
	m := &captureMetrics{Passes: 1, Sampled: 1, Sets: 1,
		Names:     []string{"smsp__issue_active.avg.pct_of_peak_sustained_active"},
		Processes: []metricsProcess{{PID: process, Generation: generation, Sampled: 1, Sets: 1, SampledCorrelationIDs: []uint64{11}}},
		Kernels:   []kernelMetrics{{Name: "k", State: "ok", Sets: []metricSet{{PID: process, Values: []float64{95}, Nanos: 9999}}}},
	}
	if mutate != nil {
		mutate(activity, m)
	}
	b.append(wire.KindActivity, activity)
	gpu := "GPU-test"
	win := cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 100, End: 200}
	bind := cudaprof.Binding{Session: "diagnostic", Process: cudaprof.Process{Host: "host", PID: process, Start: "boot:123"},
		GPUs: []string{gpu}, Window: win, CompletionKnown: true}
	receipt := cudaprof.IsolationReceipt{Version: 1, Method: "nvml-process-residency",
		Binding: bind, Window: win, Observer: "test", ObserverVersion: "1",
		OwnershipResolved: true, OwnershipMethod: "live-process-generation-ancestry",
		Samples: 2, BoundarySamples: true, RequestedInterval: 100, ObservedInterval: 100,
		Devices: []cudaprof.DeviceCoverage{{GPU: gpu, Samples: 2, First: 100, Last: 200, MaxGap: 100}}}
	raw, err := json.Marshal(receipt)
	if err != nil {
		t.Fatal(err)
	}
	cubin := []byte("fixture module explicitly tied to journal launch")
	digest := fmt.Sprintf("%x", sha256.Sum256(cubin))
	status := completeStatus()
	status["session"], status["metrics"], status["isolation_binding"] = bind.Session, m, bind
	status["modules"] = []captureModule{{ID: 12, Stored: true, SHA256: digest, File: "module.cubin"}}
	status["output_digest"] = "workload-output-witness"
	status["target_environment"] = targetEnvironment{
		Command: []string{"runner", "device.cubin"}, Executable: &executableIdentity{SHA256: digest},
	}
	cap := testCapture(map[string][]byte{
		"capture.journal": b.finalize(), "worker-module.cubin": cubin, cudaprof.Attachment: raw,
	}, status)
	cap.Modules = []cudaprof.Module{{ID: "worker-module", DriverID: 12, ImageSHA256: digest,
		Code: cudaprof.CodeFiles{CUBIN: "worker-module.cubin"}}}
	cap.SystemInfo = &cudaprof.SystemInfo{GPUName: "NVIDIA GB10", UUID: gpu, DriverVersion: "580.1", CUDADriverVersion: "13.0"}
	return cap, digest
}

func TestTrialLimiterReport(t *testing.T) {
	cap, digest := trialCapture(t, nil)
	path := filepath.Join(t.TempDir(), "diagnostic.capture")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	var out bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "trial", "-kernel", "k", "-arch", "sm_121a", "-module-sha256", digest, path}, &out); err != nil {
		t.Fatal(err)
	}
	var report KernelProfileReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	e := report.TrialEvidence
	if e == nil || e.CaptureSHA256 != fmt.Sprintf("%x", sha256.Sum256(raw)) || e.ModuleSHA256 != digest ||
		e.PID != 123 || e.Generation != 2 || e.Correlation != 11 || e.DeviceNanos != 30 ||
		e.Grid != [3]int{8, 1, 1} || e.Block != [3]int{32, 1, 1} ||
		e.Source != "eager-single-pass-range-counter" || e.OutputDigest != "workload-output-witness" ||
		report.Limiter == nil || report.Limiter.Limiter != limiter.Issue {
		t.Fatalf("invalid joined report: %s", out.String())
	}
}

func TestTrialLimiterRejectsAmbiguousEvidence(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(map[string]any, *captureMetrics)
		err    string
	}{
		{"multipass", func(_ map[string]any, m *captureMetrics) { m.Passes = 2 }, "single-pass"},
		{"truncated", func(_ map[string]any, m *captureMetrics) { m.Processes[0].SampledIDsTruncated = true }, "truncated"},
		{"different generation", func(_ map[string]any, m *captureMetrics) { m.Processes[0].Generation++ }, "lacks a sole CUDA journal"},
		{"graph", func(a map[string]any, _ *captureMetrics) { a["graph_id"] = 2 }, "eager launch"},
		{"wrong correlation", func(a map[string]any, _ *captureMetrics) { a["correlation"] = 22 }, "did not join"},
		{"wrong module", func(a map[string]any, _ *captureMetrics) { a["module_id"] = 4 }, "module census"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap, digest := trialCapture(t, tt.mutate)
			report, err := buildTrialLimiterReport(cap, digest, "k", "sm_121a", digest)
			if report != nil || err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("got %+v (%v), want %q", report, err, tt.err)
			}
		})
	}
}

func TestTrialLimiterStampDeviceFlag(t *testing.T) {
	o, err := parseCaptureArgs([]string{"--stamp-device", "--", "runner"})
	if err != nil || !o.StampDevice {
		t.Fatalf("device stamp not selected: %v", err)
	}
	o, err = parseCaptureArgs([]string{"--", "runner"})
	if err != nil || o.StampDevice {
		t.Fatalf("device stamp selected by default: %v", err)
	}
}
