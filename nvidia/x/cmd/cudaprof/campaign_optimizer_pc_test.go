package main

import (
	"encoding/hex"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

func TestOptimizerPCTrialReplay(t *testing.T) {
	const driver, cuda, gpu = "580.1", "13.0", "GPU-test"
	const kernel, arch = "addk", "sm_121a"
	const output = "fixture output"
	grid, block := [3]int{8, 1, 1}, [3]int{32, 1, 1}
	command := []string{"runner", "device.cubin"}
	run := campaignRun{Command: command, OutputSHA256: output}
	timing := campaignMeasurement{
		hardware: optimizerHardware{name: "NVIDIA GB10", uuid: gpu, driver: driver, cuda: cuda},
		Records:  timeline.Records{Activities: []timeline.Activity{{Name: kernel, Subtype: "kernel", Start: 150, End: 180, Grid: grid, Block: block}}},
	}
	for _, tc := range []struct {
		name, want string
		change     func(map[string]any, map[string]any, map[string]any)
	}{
		{name: "exact original replay"},
		{"hardware drops", "loss counters", func(_, summary, _ map[string]any) {
			summary["pc_hw_dropped"] = 1
		}},
		{"period mismatch", "sampling period disagree", func(_, summary, _ map[string]any) {
			summary["pc_period"] = 9
		}},
		{"foreign PC", "outside the exact CUBIN", func(row, _, _ map[string]any) {
			row["pc_offset"] = 13
		}},
		{"different grid", "geometry differs", func(_, _, activity map[string]any) {
			activity["grid_x"] = 4
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cap, cubin, digest := kernelStallmapFixture(t, nil)
			b := &journalBuilder{process: 123, generation: 2, session: [16]byte{0x21}}
			b.append(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
			caps := map[string]any{"kind": "capability", "pc_sampling": "requested", "pc_sampling_period": 8, "runtime_cupti": 130500}
			b.append(wire.KindCapability, caps)
			b.append(wire.KindModule, map[string]any{
				"kind": "module", "module_id": 12, "module_file": "module.cubin", "module_stored": true,
				"module_size": len(cubin), "module_sha256": digest,
			})
			activity := map[string]any{
				"kind": "activity", "subtype": "kernel", "name": kernel, "valid": true,
				"start": 150, "end": 180, "correlation": 11, "module_id": 12,
				"grid_x": 8, "grid_y": 1, "grid_z": 1, "block_x": 32, "block_y": 1, "block_z": 1,
			}
			row := map[string]any{
				"kind": "pcsample", "module_id": 12, "pc_function": kernel, "pc_offset": 0, "pc_samples": 4,
				"pc_reasons": map[string]uint64{"long_scoreboard": 2, "stall_selected": 1, "wait": 1},
			}
			summary := map[string]any{
				"kind": "pcsampling", "pc_period": 8, "pc_hardware_bytes": 1024, "pc_total": 4, "pc_folded": 4, "pc_distinct": 1, "pc_written": 1,
				"pc_dropped": 0, "pc_hw_dropped": 0, "pc_unkeyed": 0, "pc_overflows": 0,
			}
			if tc.change != nil {
				tc.change(row, summary, activity)
			}
			b.append(wire.KindActivity, activity)
			b.append(wire.KindPCSample, row)
			b.append(wire.KindPCSample, summary)
			b.append(wire.KindFinalized, map[string]any{"state": "collected", "dropped": 0})

			session := hex.EncodeToString(b.session[:])
			win := cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 100, End: 200}
			bind := cudaprof.Binding{Session: session, Process: cudaprof.Process{Host: "host", PID: 123, Start: "boot:123"},
				GPUs: []string{gpu}, Window: win, CompletionKnown: true}
			isolation := cudaprof.IsolationReceipt{Version: 1, Method: "nvml-process-residency", Binding: bind, Window: win,
				Observer: "test", ObserverVersion: "1", OwnershipResolved: true, OwnershipMethod: "live-process-generation-ancestry",
				Samples: 2, BoundarySamples: true, RequestedInterval: 100, ObservedInterval: 100,
				Devices: []cudaprof.DeviceCoverage{{GPU: gpu, Samples: 2, First: 100, Last: 200, MaxGap: 100}}}
			raw, err := json.Marshal(isolation)
			if err != nil {
				t.Fatal(err)
			}
			status := completeStatus()
			status["session"], status["capability"], status["isolation_binding"] = session, caps, bind
			status["target_pid"], status["collector_finalized"], status["output_digest"] = 123, true, output
			status["target_environment"] = targetEnvironment{Command: command, Executable: &executableIdentity{SHA256: digest}}
			status["metrics"] = &captureMetrics{Requested: metricsOff}
			status["modules"] = []captureModule{{ID: 12, Stored: true, SHA256: digest, File: "module.cubin"}}
			pc := testCapture(map[string][]byte{
				"capture.journal": b.unfinalized(), "module.cubin": cubin, cudaprof.Attachment: raw,
			}, status)
			pc.Modules = cap.Modules
			pc.SystemInfo = &cudaprof.SystemInfo{GPUName: "NVIDIA GB10", UUID: gpu, DriverVersion: driver, CUDADriverVersion: cuda}
			counter := &trialLimiterEvidence{Session: strings.Repeat("12", 16), BinarySHA256: digest, Grid: grid, Block: block}
			path := filepath.Join(t.TempDir(), "pc.pprof")
			writeTestCaptureFile(t, path, pc)
			sha, err := campaignHash(path)
			if err != nil {
				t.Fatal(err)
			}
			trial := optimizerTrialReport{PCCapture: filepath.Base(path), PCCaptureSHA256: sha}
			got, err := optimizerPCTrial(filepath.Dir(path), trial, kernel, arch, digest, timing, run, counter)
			if tc.want != "" {
				if err == nil || !strings.Contains(err.Error(), tc.want) {
					t.Fatalf("error=%v, want %q", err, tc.want)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			provenance := make(map[string]string)
			if err := got.addProvenance(provenance, sha); err != nil {
				t.Fatal(err)
			}
			if provenance["pc_reason_samples"] != `{"long_scoreboard":2,"selected":1,"wait":1}` ||
				provenance["pc_capture_sha256"] != sha || provenance["pc_journal_sha256"] != campaignDigest(b.unfinalized()) ||
				provenance["pc_total_samples"] != "4" || provenance["pc_stall_samples"] != "3" || provenance["pc_long_scoreboard_samples"] != "2" {
				t.Fatalf("PC provenance=%v", provenance)
			}
			journal := timeline.Journal{Name: "capture.journal", Process: 123, Generation: 2}
			if err := checkOptimizerScopeSession(pc, journal, session); err == nil || !strings.Contains(err.Error(), "contains PC or PM sampling") {
				t.Fatalf("scope scanner accepted hidden raw PC evidence: %v", err)
			}
			if err := checkOptimizerScopeSession(pc, journal, counter.Session); err == nil {
				t.Fatal("accepted a reported session that differs from the raw bootstrap")
			}
			trial.PCCaptureSHA256 = strings.Repeat("1", 64)
			if _, err := optimizerPCTrial(filepath.Dir(path), trial, kernel, arch, digest, timing, run, counter); err == nil {
				t.Fatal("changed original capture pin accepted")
			}
		})
	}
}
