package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// cotenantCapture is a complete gaps capture whose retained observer
// receipt covers its window, with the given foreign observations.
func cotenantCapture(t *testing.T, outside []cudaprof.IsolationObservation, change func(*cudaprof.IsolationReceipt)) (map[string]any, map[string][]byte) {
	t.Helper()
	b := cudaprof.Binding{Session: "capture", Process: cudaprof.Process{Host: "host", PID: 12, Start: "boot:123"}, GPUs: []string{"GPU-a"}, Window: cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 1_000_000, End: 3_000_000}}
	r := cudaprof.IsolationReceipt{Version: 1, Observer: "observer", ObserverVersion: "1", Method: "nvidia-smi-compute-residency", Binding: b, Window: b.Window, OwnershipMethod: "live-process-generation-ancestry", OwnershipResolved: true, RequestedInterval: 1_000_000, ObservedInterval: 1_000_000, Samples: 3, BoundarySamples: true, Devices: []cudaprof.DeviceCoverage{{GPU: "GPU-a", Samples: 3, First: 1_000_000, Last: 3_000_000, MaxGap: 1_000_000}}, Outside: outside}
	if change != nil {
		change(&r)
	}
	raw, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	h := sha256.Sum256(raw)
	status := completeStatus()
	status["isolation_binding"] = b
	status["gpu_isolation"] = map[string]any{"source_sha256": hex.EncodeToString(h[:])}
	return status, map[string][]byte{"capture.journal": uniformJournal(), cudaprof.Attachment: raw}
}

func TestGapsCotenants(t *testing.T) {
	neighbour := cudaprof.IsolationObservation{Process: cudaprof.Process{Host: "host", PID: 4242, Start: "boot:456"}, GPU: "GPU-a", First: 1_500_000, Last: 1_500_000, ResidentBytes: 512 << 20, Executable: "/opt/neighbour"}
	later := neighbour
	later.First, later.Last = 2_500_000, 2_500_000
	for _, tt := range []struct {
		name     string
		retained bool
		outside  []cudaprof.IsolationObservation
		change   func(*cudaprof.IsolationReceipt)
		mangle   bool
		state    string
		text     []string
	}{
		{name: "no observer", state: "unknown", text: []string{"Co-tenants: unknown", "no bound observation receipt"}},
		{name: "none", retained: true, state: "none", text: []string{"Co-tenants: none sampled"}},
		{name: "present", retained: true, outside: []cudaprof.IsolationObservation{neighbour, later}, state: "present", text: []string{"Co-tenants: present, 1 foreign compute process", "pid 4242 on GPU-a, sampled resident from 0.500 ms to 1.500 ms of the capture window (2 samples, up to 512 MiB) /opt/neighbour"}},
		{name: "unresolved ownership", retained: true, change: func(r *cudaprof.IsolationReceipt) { r.OwnershipResolved = false }, state: "unknown", text: []string{"Co-tenants: unknown", "ownership ancestry unresolved"}},
		{name: "no samples", retained: true, change: func(r *cudaprof.IsolationReceipt) { r.Samples, r.Devices = 0, nil }, state: "unknown", text: []string{"Co-tenants: unknown", "sampling coverage unavailable"}},
		{name: "receipt hash mismatch", retained: true, outside: []cudaprof.IsolationObservation{neighbour}, mangle: true, state: "unknown", text: []string{"Co-tenants: unknown", "retained observer receipt hash mismatch"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			status, files := completeStatus(), map[string][]byte{"capture.journal": uniformJournal()}
			if tt.retained {
				status, files = cotenantCapture(t, tt.outside, tt.change)
			}
			if tt.mangle {
				status["gpu_isolation"] = map[string]any{"source_sha256": strings.Repeat("0", 64)}
			}
			r, err := analyzeGaps(testCapture(files, status), gapOptions{warmupMS: 200, maxRecords: controllerMaxJournalRecords})
			if err != nil {
				t.Fatal(err)
			}
			raw, err := json.Marshal(r)
			if err != nil {
				t.Fatal(err)
			}
			var got struct {
				Cotenants *struct {
					State     string            `json:"state"`
					Processes []json.RawMessage `json:"processes"`
				} `json:"cotenants"`
			}
			if err := json.Unmarshal(raw, &got); err != nil {
				t.Fatal(err)
			}
			if got.Cotenants == nil || got.Cotenants.State != tt.state {
				t.Fatalf("JSON cotenants = %+v, want state %s", got.Cotenants, tt.state)
			}
			if (len(got.Cotenants.Processes) > 0) != (tt.state == "present") {
				t.Fatalf("JSON lists %d processes in state %s", len(got.Cotenants.Processes), tt.state)
			}
			text := r.text()
			for _, want := range tt.text {
				if !strings.Contains(text, want) {
					t.Errorf("text does not contain %q:\n%s", want, text)
				}
			}
		})
	}
}

func TestPrintIsolationCotenants(t *testing.T) {
	for _, tt := range []struct {
		name   string
		result cudaprof.Result
		want   string
	}{
		{"unknown", cudaprof.Evaluate(nil, "", cudaprof.Binding{}), "GPU isolation: unchecked\n  no bound observation receipt\nCo-tenants: unknown; the observer could not tell whether another process was resident\n"},
		{"none", cudaprof.Result{State: "unchecked", Reasons: []string{"final relevant GPU completion boundary unknown"}, Cotenants: cudaprof.Cotenants{State: cudaprof.CotenantsNone}}, "GPU isolation: unchecked\n  final relevant GPU completion boundary unknown\nCo-tenants: none sampled; residency shorter than the sampling interval cannot be ruled out\n"},
		{"present", cudaprof.Result{State: "contaminated", Reasons: []string{"outside process 7 observed on GPU-a; timing impact unknown"}, Cotenants: cudaprof.Cotenants{State: cudaprof.CotenantsPresent, Window: cudaprof.IsolationWindow{Start: 100}, Processes: []cudaprof.Cotenant{{Process: cudaprof.Process{PID: 7}, GPU: "GPU-a", First: 2_000_100, Last: 2_000_100, Samples: 1}}}}, "GPU isolation: contaminated\n  outside process 7 observed on GPU-a; timing impact unknown\nCo-tenants: present, 1 foreign compute process(es); without MPS they time-slice with the target, whose idle includes their slices\n  pid 7 on GPU-a, sampled resident from 2.000 ms to 2.000 ms of the capture window (1 samples, up to 0 MiB)\n"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var b bytes.Buffer
			printIsolation(&b, tt.result)
			if b.String() != tt.want {
				t.Fatalf("got:\n%s\nwant:\n%s", b.String(), tt.want)
			}
		})
	}
}

// TestCaptureStatusCotenants pins that capture-status.json carries the
// co-tenants under gpu_isolation, where captureIsolation reads them back.
func TestCaptureStatusCotenants(t *testing.T) {
	b := cudaprof.Binding{Session: "capture", Process: cudaprof.Process{Host: "host", PID: 1, Start: "boot:123"}, GPUs: []string{"GPU-a"}, Window: cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 100, End: 200}}
	r := &cudaprof.IsolationReceipt{Version: 1, Method: "nvml-process-residency", Binding: b, Window: b.Window, Outside: []cudaprof.IsolationObservation{{Process: cudaprof.Process{Host: "host", PID: 99, Start: "boot:456"}, GPU: "GPU-a", First: 150, Last: 150}}}
	out := cudaprof.Evaluate(r, "hash", b)
	raw, err := json.Marshal(struct {
		Status captureStatus `json:"status"`
	}{compactCaptureStatus(captureResult{Session: "capture", IsolationBinding: b, Isolation: &out})})
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Status struct {
			Isolation struct {
				Cotenants cudaprof.Cotenants `json:"cotenants"`
			} `json:"gpu_isolation"`
		} `json:"status"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	c := got.Status.Isolation.Cotenants
	if c.State != cudaprof.CotenantsPresent || len(c.Processes) != 1 || c.Processes[0].Process.PID != 99 || c.Window != b.Window {
		t.Fatalf("status cotenants = %+v", c)
	}
}
