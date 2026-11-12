package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/internal/testdeadline"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudadiag"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/internal/cudatest"
)

func buildValidityFixtureCapture(t *testing.T, name string, statusMap map[string]any) (string, *cudacapture.Capture) {
	t.Helper()
	prof := &profile.Profile{
		SampleType: []*profile.ValueType{
			{Type: "Unified/device_activity_count", Unit: "count"},
			{Type: "Unified/device_duration", Unit: "nanoseconds"},
		},
		TimeNanos:     1_700_000_000_000_000_000,
		DurationNanos: 10_000_000,
	}
	fn := &profile.Function{ID: 1, Name: "flash_attn_fwd_kernel", SystemName: "flash_attn_fwd_kernel"}
	loc := &profile.Location{ID: 1, Line: []profile.Line{{Function: fn, Line: 1}}}
	prof.Function = []*profile.Function{fn}
	prof.Location = []*profile.Location{loc}
	prof.Sample = []*profile.Sample{
		{
			Location: []*profile.Location{loc},
			Value:    []int64{4, 2_500_000},
			Label: map[string][]string{
				"cupti.activity": {"CONCURRENT_KERNEL"},
			},
		},
	}

	jb := newJournalBuilder()
	jb.append(wire.KindAPI, map[string]any{
		"kind": "api", "domain": "driver",
		"start": uint64(1_000), "end": uint64(1_800),
		"process_id": uint32(4242), "thread_id": uint32(100),
		"correlation": uint32(1), "callback_id": uint32(307),
	})
	jb.append(wire.KindActivity, map[string]any{
		"kind": "activity", "subtype": "kernel", "valid": true,
		"name": "flash_attn_fwd_kernel", "start": uint64(2_000), "end": uint64(5_000),
		"device": uint32(0), "stream": uint32(7), "correlation": uint32(1),
		"grid_x": uint32(128), "grid_y": uint32(1), "grid_z": uint32(1),
		"block_x": uint32(256), "block_y": uint32(1), "block_z": uint32(1),
	})

	files := map[string][]byte{
		"capture.journal": jb.finalize(),
	}
	if sysInfo, ok := statusMap["system_info"]; ok && sysInfo != nil {
		if sb, err := json.Marshal(sysInfo); err == nil {
			files["system-info.json"] = sb
		}
	}

	st := completeStatus()
	for k, v := range statusMap {
		st[k] = v
	}
	capObj := testCapture(files, st)
	capObj.Profile = prof

	path := filepath.Join(t.TempDir(), name+".cudaprof")
	writeCaptureToFile(t, path, capObj)
	rf, err := os.Open(path)
	if err != nil {
		t.Fatalf("open capture %s: %v", path, err)
	}
	defer rf.Close()
	readCap, err := cudacapture.Read(rf)
	if err != nil {
		t.Fatalf("read capture %s: %v", path, err)
	}
	return path, readCap
}

func assertValidityText(t *testing.T, surface, text string) {
	t.Helper()
	for _, token := range []string{
		"Validity",
		"LivenessControls",
		"Overhead",
		"Contention",
		"ClockThrottle",
	} {
		if !strings.Contains(text, token) {
			t.Errorf("%s text report missing %q:\n%s", surface, token, text)
		}
	}
}

func assertValidityJSON(t *testing.T, surface string, data []byte) advise.Validity {
	t.Helper()
	var root map[string]any
	if err := json.Unmarshal(data, &root); err != nil {
		t.Fatalf("%s JSON unmarshal failed: %v\n%s", surface, err, string(data))
	}
	rawVal, ok := root["validity"]
	if !ok || rawVal == nil {
		t.Fatalf("%s JSON missing top-level \"validity\" field:\n%s", surface, string(data))
	}
	vb, err := json.Marshal(rawVal)
	if err != nil {
		t.Fatalf("%s marshal validity: %v", surface, err)
	}
	var v advise.Validity
	if err := json.Unmarshal(vb, &v); err != nil {
		t.Fatalf("%s unmarshal validity struct: %v", surface, err)
	}
	if v.LivenessControls.Status == "" || (v.LivenessControls.Passed == 0 && v.LivenessControls.Failed == 0) {
		t.Errorf("%s validity LivenessControls not populated: %+v", surface, v.LivenessControls)
	}
	if v.Overhead.Mode == "" || v.Overhead.Summary == "" {
		t.Errorf("%s validity Overhead not populated: %+v", surface, v.Overhead)
	}
	if v.Contention.Status == "" || v.Contention.Summary == "" {
		t.Errorf("%s validity Contention not populated: %+v", surface, v.Contention)
	}
	if v.ClockThrottle.Status == "" {
		t.Errorf("%s validity ClockThrottle not populated: %+v", surface, v.ClockThrottle)
	}
	return v
}

func TestReportValidityBlock(t *testing.T) {
	cleanSysInfo := cudadiag.SystemInfo{
		Host:                   "gb10-host",
		OS:                     "linux",
		Arch:                   "arm64",
		GPUIndex:               0,
		GPUName:                "NVIDIA GB10",
		UUID:                   "GPU-00000000-0000-4000-8000-000000000001",
		SMArch:                 "sm_121a",
		SMCount:                48,
		StartSMClockMHz:        2400,
		EndSMClockMHz:          2400,
		MaxSMClockMHz:          2550,
		ThrottleReasonsBitmask: 0,
		HostCPUContended:       false,
	}
	contendedSysInfo := cudadiag.SystemInfo{
		Host:                   "gb10-host",
		OS:                     "linux",
		Arch:                   "arm64",
		GPUIndex:               0,
		GPUName:                "NVIDIA GB10",
		UUID:                   "GPU-00000000-0000-4000-8000-000000000001",
		SMArch:                 "sm_121a",
		SMCount:                48,
		StartSMClockMHz:        2400,
		EndSMClockMHz:          1650,
		MaxSMClockMHz:          2550,
		ThrottleReasonsBitmask: 0x04 | 0x40, // SwPowerCap | HwThermalSlowdown
		HostCPUContended:       true,
		HostTopCPUProcs:        []string{"cc1plus:92.5%"},
	}

	basePath, baseCap := buildValidityFixtureCapture(t, "baseline", map[string]any{
		"bootstrap_seen":          true,
		"collector_finalized":     true,
		"activity_records":        float64(128),
		"dropped_records":         float64(0),
		"unqualified_generations": float64(0),
		"measured_abba_pct":       1.25,
		"system_info":             cleanSysInfo,
		"gpu_isolation":           map[string]any{"foreign_pids": []uint32{}, "contended_intervals": 0},
		"unfinalized_child_pids":  []uint64{},
		"run_completeness":        "complete",
		"capture_success":         true,
	})
	_, candCap := buildValidityFixtureCapture(t, "candidate", map[string]any{
		"bootstrap_seen":          true,
		"collector_finalized":     true,
		"activity_records":        float64(128),
		"dropped_records":         float64(4),
		"unqualified_generations": float64(1),
		"system_info":             contendedSysInfo,
		"gpu_isolation": map[string]any{
			"foreign_pids":        []uint32{4242, 9001},
			"contended_intervals": 3,
		},
		"unfinalized_child_pids": []uint64{7788},
		"capture_error":          "unfinalized CUDA child process(es): pid 7788",
		"run_completeness":       "partial",
		"capture_success":        false,
	})
	candComparePath, _ := buildValidityFixtureCapture(t, "candidate-compare", map[string]any{
		"bootstrap_seen":          true,
		"collector_finalized":     true,
		"activity_records":        float64(128),
		"dropped_records":         float64(0),
		"unqualified_generations": float64(0),
		"system_info":             contendedSysInfo,
		"gpu_isolation": map[string]any{
			"foreign_pids":        []uint32{4242, 9001},
			"contended_intervals": 3,
		},
		"run_completeness": "complete",
		"capture_success":  true,
	})

	t.Run("summary", func(t *testing.T) {
		var textBuf bytes.Buffer
		if err := runTraceSummary([]string{basePath}, &textBuf); err != nil {
			t.Fatalf("runTraceSummary text: %v", err)
		}
		assertValidityText(t, "summary", textBuf.String())

		var jsonBuf bytes.Buffer
		if err := runTraceSummary([]string{"-json", basePath}, &jsonBuf); err != nil {
			t.Fatalf("runTraceSummary json: %v", err)
		}
		v := assertValidityJSON(t, "summary", jsonBuf.Bytes())
		if v.Overhead.MeasuredABBAPct == nil || *v.Overhead.MeasuredABBAPct != 1.25 {
			t.Errorf("summary validity Overhead = %+v, want 1.25%% ABBA", v.Overhead)
		}
		if v.Contention.Status != "uncontended" || !strings.Contains(v.Contention.Summary, "gb10_host_cpu=clean") {
			t.Errorf("summary validity Contention = %+v, want uncontended gb10_host_cpu=clean", v.Contention)
		}
		if v.ClockThrottle.StartSMClockMHz != 2400 || v.ClockThrottle.EndSMClockMHz != 2400 || v.ClockThrottle.SwPowerCap || v.ClockThrottle.HwThermalSlowdown {
			t.Errorf("summary validity ClockThrottle = %+v", v.ClockThrottle)
		}
	})

	t.Run("kernel", func(t *testing.T) {
		in := sampleMegakernelInput("flash_attn_fwd_kernel", 45_000, 12_000, 1.01e7, 68.0)
		kv := BuildValidity(candCap)
		in.Validity = &kv
		rep, err := BuildKernelReport(in)
		if err != nil {
			t.Fatalf("BuildKernelReport: %v", err)
		}
		var textBuf bytes.Buffer
		rep.WriteText(&textBuf)
		text := textBuf.String()
		assertValidityText(t, "kernel", text)
		if !strings.Contains(text, "7788") {
			t.Errorf("kernel text report missing unfinalized child PID 7788:\n%s", text)
		}
		jsonBytes, err := json.Marshal(rep)
		if err != nil {
			t.Fatalf("marshal KernelReport: %v", err)
		}
		v := assertValidityJSON(t, "kernel", jsonBytes)
		if !v.ClockThrottle.SwPowerCap || !v.ClockThrottle.HwThermalSlowdown {
			t.Errorf("kernel ClockThrottle = %+v, want SwPowerCap=true HwThermalSlowdown=true", v.ClockThrottle)
		}
		if v.Contention.Status != "contended" || !v.Contention.HostCPUContended || !slices.Equal(v.Contention.ForeignPIDs, []uint32{4242, 9001}) {
			t.Errorf("kernel Contention = %+v, want contended with foreign PIDs [4242, 9001] and HostCPUContended=true", v.Contention)
		}
		if !slices.Equal(v.UnfinalizedChildPIDs, []uint64{7788}) {
			t.Errorf("kernel UnfinalizedChildPIDs = %v, want [7788]", v.UnfinalizedChildPIDs)
		}
	})

	t.Run("compare", func(t *testing.T) {
		var textBuf bytes.Buffer
		if err := runCompareCommand([]string{basePath, candComparePath}, &textBuf); err != nil {
			t.Fatalf("runCompareCommand text: %v", err)
		}
		assertValidityText(t, "compare", textBuf.String())

		var jsonBuf bytes.Buffer
		if err := runCompareCommand([]string{"-json", basePath, candComparePath}, &jsonBuf); err != nil {
			t.Fatalf("runCompareCommand json: %v", err)
		}
		v := assertValidityJSON(t, "compare", jsonBuf.Bytes())
		if v.Contention.Status != "contended" || !v.Contention.HostCPUContended || !slices.Equal(v.Contention.ForeignPIDs, []uint32{4242, 9001}) {
			t.Errorf("compare validity expected contended from candidate, got %+v", v.Contention)
		}
		if !v.ClockThrottle.SwPowerCap || !v.ClockThrottle.HwThermalSlowdown {
			t.Errorf("compare validity expected SwPowerCap and HwThermalSlowdown from candidate, got %+v", v.ClockThrottle)
		}
	})

	t.Run("advise", func(t *testing.T) {
		rep, err := advise.Analyze(baseCap)
		if err != nil {
			t.Fatalf("advise.Analyze: %v", err)
		}
		assertValidityText(t, "advise", rep.Markdown())

		jb, err := rep.JSON()
		if err != nil {
			t.Fatalf("advise.Report.JSON: %v", err)
		}
		assertValidityJSON(t, "advise", []byte(jb))
	})

	t.Run("iket", func(t *testing.T) {
		tr := &iket.Trace{
			StringTable: []string{"load", "compute"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
			},
			Launches: []iket.Launch{
				{
					KernelName: "flash_attn_fwd_kernel",
					GridID:     1,
					GridDimX:   128, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 256, BlockDimY: 1, BlockDimZ: 1,
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 0, EndTs: 2000},
					},
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, RangeType: iket.RangePushPop, StartTs: 0, EndTs: 600, WarpLocIdxs: []int{0}},
						{RangeID: 1, RangeNameIdx: 1, RangeType: iket.RangeStartEnd, StartTs: 600, EndTs: 1800, WarpLocIdxs: []int{0}},
					},
				},
			},
		}
		trPath := filepath.Join(t.TempDir(), "iket.json")
		tb, err := json.Marshal(tr)
		if err != nil {
			t.Fatalf("marshal iket trace: %v", err)
		}
		if err := os.WriteFile(trPath, tb, 0o600); err != nil {
			t.Fatalf("write iket trace: %v", err)
		}

		var textBuf bytes.Buffer
		if err := runIKETCommand([]string{trPath}, &textBuf); err != nil {
			t.Fatalf("runIKETCommand text: %v", err)
		}
		assertValidityText(t, "iket", textBuf.String())

		var jsonBuf bytes.Buffer
		if err := runIKETCommand([]string{"-json", trPath}, &jsonBuf); err != nil {
			t.Fatalf("runIKETCommand json: %v", err)
		}
		assertValidityJSON(t, "iket", jsonBuf.Bytes())

		// Also verify IKET diff report carries Validity in both text and JSON.
		var diffTextBuf bytes.Buffer
		if err := runIKETCommand([]string{"-diff", trPath, trPath}, &diffTextBuf); err != nil {
			t.Fatalf("runIKETCommand diff text: %v", err)
		}
		assertValidityText(t, "iket-diff", diffTextBuf.String())

		var diffJSONBuf bytes.Buffer
		if err := runIKETCommand([]string{"-json", "-diff", trPath, trPath}, &diffJSONBuf); err != nil {
			t.Fatalf("runIKETCommand diff json: %v", err)
		}
		assertValidityJSON(t, "iket-diff", diffJSONBuf.Bytes())
	})
}

func TestCaptureSIGTERMProducesCompleteJournal(t *testing.T) {
	target := stubAgentTarget(t)

	t.Run("sigterm_target_and_child_complete", func(t *testing.T) {
		var stdout bytes.Buffer
		outPath := filepath.Join(t.TempDir(), "sigterm-complete.cudaprof")
		result, err := runCapture(context.Background(), captureOptions{
			command:        []string{target, "sigterm-rechain-child", "1", "4", "64", "0", "0"},
			Env:            []string{"PATH=" + os.Getenv("PATH"), "CUDAPROF_SIGTERM_RECHAIN=1"},
			NoInject:       true,
			FollowChildren: true,
			Stdout:         &stdout,
			DrainTimeout:   2 * time.Second,
		})
		if err != nil {
			t.Fatalf("runCapture: %v", err)
		}
		var report struct {
			ChildPID int `json:"child_pid"`
		}
		if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &report); err != nil {
			t.Fatalf("parse target stdout %q: %v", stdout.String(), err)
		}
		if !result.CollectorFinalized {
			t.Fatalf("CollectorFinalized = false, want true (outcome=%s error=%q)", result.Outcome, result.CaptureError)
		}
		if result.RunCompleteness != runComplete {
			t.Fatalf("RunCompleteness = %q, want %q (unqualified=%d unfinalized_children=%v error=%q)",
				result.RunCompleteness, runComplete, result.UnqualifiedGenerations, result.UnfinalizedChildPIDs, result.CaptureError)
		}
		if !result.CaptureSuccess {
			t.Fatalf("CaptureSuccess = false, want true (outcome=%s error=%q)", result.Outcome, result.CaptureError)
		}
		if result.FinalizeTrigger != "signal" {
			t.Errorf("FinalizeTrigger = %q, want \"signal\"", result.FinalizeTrigger)
		}
		if len(result.UnfinalizedChildPIDs) != 0 {
			t.Errorf("UnfinalizedChildPIDs = %v, want empty", result.UnfinalizedChildPIDs)
		}
		if result.ActivityRecords == 0 {
			t.Errorf("ActivityRecords = 0, want > 0")
		}
		childFinalized := false
		for _, w := range result.WorkerGenerations {
			if int(w.Process) == report.ChildPID && w.Disposition == "finalized" && w.Finalized {
				childFinalized = true
			}
		}
		if !childFinalized {
			t.Errorf("child worker PID %d not finalized in WorkerGenerations: %+v", report.ChildPID, result.WorkerGenerations)
		}
		if _, err := writeCapture(outPath, result, captureArtifactBudget{}); err != nil {
			t.Fatalf("writeCapture: %v", err)
		}
	})

	t.Run("sigkill_child_after_cuda_init_fails_and_names_pid", func(t *testing.T) {
		var stdout bytes.Buffer
		outPath := filepath.Join(t.TempDir(), "sigkill-child.cudaprof")
		result, err := runCapture(context.Background(), captureOptions{
			command:        []string{target, "sigterm-rechain-child", "1", "4", "64", "0", "1"},
			Env:            []string{"PATH=" + os.Getenv("PATH"), "CUDAPROF_SIGTERM_RECHAIN=1"},
			NoInject:       true,
			FollowChildren: true,
			Stdout:         &stdout,
			DrainTimeout:   2 * time.Second,
		})
		if err != nil {
			t.Fatalf("runCapture: %v", err)
		}
		var report struct {
			ChildPID int `json:"child_pid"`
		}
		if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &report); err != nil {
			t.Fatalf("parse target stdout %q: %v", stdout.String(), err)
		}
		if report.ChildPID <= 0 {
			t.Fatalf("expected positive child_pid in %q", stdout.String())
		}
		if result.CaptureSuccess {
			t.Fatalf("CaptureSuccess = true when CUDA child PID %d was killed by SIGKILL", report.ChildPID)
		}
		if result.RunCompleteness == runComplete {
			t.Fatalf("RunCompleteness = %q, want partial/failed when child died unfinalized", result.RunCompleteness)
		}
		pidStr := fmt.Sprintf("%d", report.ChildPID)
		if !slices.Contains(result.UnfinalizedChildPIDs, uint64(report.ChildPID)) {
			t.Errorf("UnfinalizedChildPIDs = %v, want it to contain %d", result.UnfinalizedChildPIDs, report.ChildPID)
		}
		if !strings.Contains(result.CaptureError, pidStr) {
			t.Errorf("CaptureError = %q, want it to explicitly name child PID %s", result.CaptureError, pidStr)
		}

		if _, err := writeCapture(outPath, result, captureArtifactBudget{}); err != nil {
			t.Fatalf("writeCapture: %v", err)
		}
		f, err := os.Open(outPath)
		if err != nil {
			t.Fatalf("open written capture: %v", err)
		}
		defer f.Close()
		capObj, err := cudacapture.Read(f)
		if err != nil {
			t.Fatalf("read written capture: %v", err)
		}
		v := BuildValidity(capObj)
		if !slices.Contains(v.UnfinalizedChildPIDs, uint64(report.ChildPID)) {
			t.Errorf("Validity.UnfinalizedChildPIDs = %v, want %d", v.UnfinalizedChildPIDs, report.ChildPID)
		}
		if !strings.Contains(v.CaptureError, pidStr) || !strings.Contains(v.FormatLines(""), pidStr) {
			t.Errorf("Validity did not name unfinalized child PID %s:\n%s", pidStr, v.FormatLines(""))
		}
	})

	if os.Getenv("CUDAPROF_NATIVE_TEST") == "1" && runtime.GOOS == "linux" {
		t.Run("native_gpu_sigterm_and_sigkill_child", func(t *testing.T) {
			runNativeGPUSIGTERMTest(t)
		})
	}
}

func runNativeGPUSIGTERMTest(t *testing.T) {
	t.Helper()
	nvcc, _ := cudatest.NVCC(t)
	cudaRoot := filepath.Dir(filepath.Dir(nvcc))
	cuptiInc := filepath.Join(cudaRoot, "extras", "CUPTI", "include")
	if _, err := os.Stat(cuptiInc); err != nil {
		cuptiInc = filepath.Join(cudaRoot, "include")
	}
	cuptiLibDir := filepath.Join(cudaRoot, "extras", "CUPTI", "lib64")
	if _, err := os.Stat(cuptiLibDir); err != nil {
		arch := "x86_64-linux"
		if runtime.GOARCH == "arm64" {
			arch = "sbsa-linux"
		}
		cuptiLibDir = filepath.Join(cudaRoot, "targets", arch, "lib")
	}

	tmpDir := t.TempDir()
	agentSo := filepath.Join(tmpDir, "libcupti_agent.so")
	agentSrc := filepath.Join("..", "..", "..", "internal", "cudainject", "native", "cupti_agent.c")
	if _, err := os.Stat(agentSrc); err != nil {
		if _, err2 := os.Stat("cupti_agent.c"); err2 == nil {
			agentSrc = "cupti_agent.c"
		}
	}
	cc := os.Getenv("CC")
	if cc == "" {
		cc = "gcc"
	}
	ctx := testdeadline.Context(t)
	buildAgent := testdeadline.Command(ctx, cc, "-shared", "-fPIC", "-O2",
		"-I", cuptiInc,
		"-I", filepath.Join(cudaRoot, "include"),
		agentSrc,
		"-L", cuptiLibDir,
		"-Wl,-rpath,"+cuptiLibDir,
		"-lcupti", "-ldl", "-lpthread",
		"-o", agentSo,
	)
	if out, err := buildAgent.CombinedOutput(); err != nil {
		t.Fatalf("build native libcupti_agent.so: %v\n%s", testdeadline.Err(ctx, err), string(out))
	}

	cuSrc := filepath.Join(tmpDir, "sigterm_target.cu")
	cuCode := `#include <cuda_runtime.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

__global__ void busy_add_kernel(float *out, int n) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) {
		float v = (float)idx;
		for (int i = 0; i < 64; i++) v = v * 1.0001f + 0.5f;
		out[idx] = v;
	}
}

static void custom_sigterm_handler(int signo) {
	(void)signo;
	_exit(128 + SIGTERM);
}

static void launch_work(void) {
	float *d = NULL;
	float h[256];
	for (int i = 0; i < 256; i++) h[i] = (float)i;
	if (cudaMalloc(&d, 4096 * sizeof(float)) != cudaSuccess) _exit(3);
	if (cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice) != cudaSuccess) _exit(3);
	for (int i = 0; i < 8; i++) {
		busy_add_kernel<<<16, 256>>>(d, 4096);
	}
	if (cudaGetLastError() != cudaSuccess) _exit(4);
	if (cudaDeviceSynchronize() != cudaSuccess) _exit(4);
	cudaFree(d);
}

int main(int argc, char **argv) {
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = custom_sigterm_handler;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGTERM, &sa, NULL);

	if (argc > 1 && strcmp(argv[1], "worker") == 0) {
		launch_work();
		unsigned char ready = 1;
		ssize_t w = write(3, &ready, 1);
		(void)w;
		close(3);
		for (int i = 0; i < 1000; i++) {
			struct timespec ts = {0, 10000000L};
			nanosleep(&ts, NULL);
		}
		return 0;
	}

	int kill_child = (argc > 1 && strcmp(argv[1], "sigkill-child") == 0);
	launch_work();
	int ready_pipe[2];
	if (pipe(ready_pipe) != 0) return 2;
	pid_t child = fork();
	if (child < 0) return 2;
	if (child == 0) {
		close(ready_pipe[0]);
		if (ready_pipe[1] != 3) {
			dup2(ready_pipe[1], 3);
			close(ready_pipe[1]);
		}
		char *args[] = {argv[0], (char *)"worker", NULL};
		execv(argv[0], args);
		_exit(5);
	}
	close(ready_pipe[1]);
	unsigned char ready = 0;
	read(ready_pipe[0], &ready, 1);
	close(ready_pipe[0]);
	printf("{\"child_pid\":%d}\n", (int)child);
	fflush(stdout);

	if (kill_child) {
		kill(child, SIGKILL);
		int st = 0;
		waitpid(child, &st, 0);
	} else {
		kill(child, SIGTERM);
		int st = 0;
		waitpid(child, &st, 0);
	}
	kill(getpid(), SIGTERM);
	for (int i = 0; i < 1000; i++) {
		struct timespec ts = {0, 10000000L};
		nanosleep(&ts, NULL);
	}
	return 0;
}
`
	if err := os.WriteFile(cuSrc, []byte(cuCode), 0o600); err != nil {
		t.Fatalf("write %s: %v", cuSrc, err)
	}
	targetBin := filepath.Join(tmpDir, "sigterm_target")
	if out, err := testdeadline.Command(ctx, nvcc, "-arch=native", "-O2", cuSrc, "-o", targetBin).CombinedOutput(); err != nil {
		t.Fatalf("nvcc compile sigterm_target: %v\n%s", testdeadline.Err(ctx, err), string(out))
	}

	var stdout1 bytes.Buffer
	res1, err := runCapture(context.Background(), captureOptions{
		command:        []string{targetBin, "sigterm"},
		Inject:         agentSo,
		InjectMode:     injectModePreload,
		FollowChildren: true,
		Stdout:         &stdout1,
		DrainTimeout:   5 * time.Second,
	})
	if err != nil {
		t.Fatalf("native SIGTERM runCapture: %v", err)
	}
	if !res1.CollectorFinalized || res1.RunCompleteness != runComplete || !res1.CaptureSuccess {
		t.Fatalf("native SIGTERM result incomplete: finalized=%v completeness=%q success=%v outcome=%q error=%q",
			res1.CollectorFinalized, res1.RunCompleteness, res1.CaptureSuccess, res1.Outcome, res1.CaptureError)
	}
	t.Logf("native GPU SIGTERM capture complete: %d activity records, trigger=%s, workers=%d",
		res1.ActivityRecords, res1.FinalizeTrigger, len(res1.WorkerGenerations))

	var stdout2 bytes.Buffer
	res2, err := runCapture(context.Background(), captureOptions{
		command:        []string{targetBin, "sigkill-child"},
		Inject:         agentSo,
		InjectMode:     injectModePreload,
		FollowChildren: true,
		Stdout:         &stdout2,
		DrainTimeout:   5 * time.Second,
	})
	if err != nil {
		t.Fatalf("native SIGKILL child runCapture: %v", err)
	}
	var childRep struct {
		ChildPID int `json:"child_pid"`
	}
	if err := json.Unmarshal(bytes.TrimSpace(stdout2.Bytes()), &childRep); err != nil {
		t.Fatalf("parse child_pid from %q: %v", stdout2.String(), err)
	}
	if res2.CaptureSuccess || !slices.Contains(res2.UnfinalizedChildPIDs, uint64(childRep.ChildPID)) || !strings.Contains(res2.CaptureError, fmt.Sprintf("%d", childRep.ChildPID)) {
		t.Fatalf("native SIGKILL child result did not fail naming child PID %d: success=%v unfinalized=%v err=%q",
			childRep.ChildPID, res2.CaptureSuccess, res2.UnfinalizedChildPIDs, res2.CaptureError)
	}
	t.Logf("native GPU SIGKILL child control passed: named child PID %d in CaptureError=%q", childRep.ChildPID, res2.CaptureError)
}
