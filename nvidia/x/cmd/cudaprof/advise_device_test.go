package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeTimedCaptureFile(t *testing.T, device string, arch string) string {
	t.Helper()
	var samples []*profile.Sample
	start := int64(1_000_000)
	for i := 0; i < 20; i++ {
		end := start + 200_000
		samples = append(samples, &profile.Sample{
			Value: []int64{end - start},
			Label: map[string][]string{
				"name":    {"matvec_q4"},
				"subtype": {"kernel"},
				"stream":  {"7"},
				"grid":    {"1x1x1"},
				"block":   {"128x1x1"},
			},
			NumLabel: map[string][]int64{
				"start":       {start},
				"end":         {end},
				"correlation": {int64(i + 1)},
			},
		})
		start = end + 4_000
	}
	cap := &cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		},
		Code: cudaprof.CodeFiles{
			Source: "kernels.cu",
			PTX:    "kernels.ptx",
			CUBIN:  "kernels.cubin",
			SASS:   "kernels.sass",
		},
		Files: map[string][]byte{
			"kernels.cu":    []byte("void matvec_q4() {}\n"),
			"kernels.ptx":   []byte("// PTX\n"),
			"kernels.cubin": []byte("CUBIN_MOCK"),
			"kernels.sass":  []byte(".section .text.matvec_q4\n/*0000*/ EXIT;\n"),
		},
	}
	if device != "" || arch != "" {
		meta := map[string]string{}
		if device != "" {
			meta["device"] = device
		}
		if arch != "" {
			meta["arch"] = arch
		}
		b, err := json.Marshal(meta)
		if err != nil {
			t.Fatal(err)
		}
		cap.Metadata = b
	}
	path := filepath.Join(t.TempDir(), "cap.pprof")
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
	return path
}

func TestAdviseCLI_DeviceOverrideAndFallback(t *testing.T) {
	noDevicePath := writeTimedCaptureFile(t, "", "sm_103a")

	// 1. Without -device, missing device provenance fails and suggests both
	// capture-provenance.json and -device.
	err := runAdviseCommand([]string{"-target", "b200", noDevicePath})
	if err == nil {
		t.Fatal("expected error for capture without device provenance")
	}
	if !strings.Contains(err.Error(), "capture-provenance.json") || !strings.Contains(err.Error(), "-device") {
		t.Fatalf("error = %q, want mention of capture-provenance.json and -device", err.Error())
	}

	// 2. With explicit -device override, projection and advise succeed and mark
	// override provenance explicitly.
	outJSON := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-device", "NVIDIA GB300 Max-Q", "-target", "b200", noDevicePath})
	})
	var rep advise.Report
	if err := json.Unmarshal([]byte(outJSON), &rep); err != nil {
		t.Fatalf("unmarshal json: %v\n%s", err, outJSON)
	}
	if rep.DeviceOverride != "GB300 Max-Q" || rep.DeviceProvenance != "explicit -device override" {
		t.Fatalf("report override = %q / %q, want GB300 Max-Q / explicit -device override", rep.DeviceOverride, rep.DeviceProvenance)
	}
	if rep.Target == nil || rep.Target.SourceProduct != "GB300 Max-Q" || rep.Target.SourceDeviceProvenance != "explicit -device override" {
		t.Fatalf("target = %+v, want GB300 Max-Q with explicit -device override", rep.Target)
	}

	// 3. Markdown output cites explicit -device override.
	outMD := captureStdout(t, func() error {
		return runAdviseCommand([]string{"-device=gb300", "-target=b200", noDevicePath})
	})
	if !strings.Contains(outMD, "explicit -device override") {
		t.Fatalf("markdown missing explicit -device override:\n%s", outMD)
	}

	// 4. When capture records a device and -device is unset, capture device wins.
	withDevicePath := writeTimedCaptureFile(t, "NVIDIA GB10", "sm_121a")
	outCap := captureStdout(t, func() error {
		return runAdviseCommand([]string{"--format=json", "-target", "gb300", withDevicePath})
	})
	var capRep advise.Report
	if err := json.Unmarshal([]byte(outCap), &capRep); err != nil {
		t.Fatalf("unmarshal capture json: %v", err)
	}
	if capRep.DeviceOverride != "" || capRep.DeviceProvenance != "" {
		t.Fatalf("unexpected override when -device unset: %q / %q", capRep.DeviceOverride, capRep.DeviceProvenance)
	}
	if capRep.Target == nil || capRep.Target.SourceProduct != "GB10" || capRep.Target.SourceDeviceProvenance != "" {
		t.Fatalf("target = %+v, want GB10 from capture provenance", capRep.Target)
	}

	// 5. Unknown or empty -device fails clearly.
	for _, args := range [][]string{
		{"-device", "NVIDIA Unknown 9000", noDevicePath},
		{"-device=sm_103a", noDevicePath},
		{"-device=", noDevicePath},
	} {
		if err := runAdviseCommand(args); err == nil {
			t.Errorf("runAdviseCommand(%v) succeeded, want error", args)
		}
	}
}

func TestTraceInputLimitsAlignedToMaxCaptureInputBytes(t *testing.T) {
	const wantMin = int64(2 << 30)
	if cudaprof.MaxCaptureInputBytes < wantMin {
		t.Fatalf("MaxCaptureInputBytes = %d, want >= %d", cudaprof.MaxCaptureInputBytes, wantMin)
	}
	limits := defaultTraceInputLimits()
	if limits.InputBytes != cudaprof.MaxCaptureInputBytes {
		t.Errorf("defaultTraceInputLimits().InputBytes = %d, want %d", limits.InputBytes, cudaprof.MaxCaptureInputBytes)
	}
	if limits.JournalBytes != cudaprof.MaxCaptureInputBytes {
		t.Errorf("defaultTraceInputLimits().JournalBytes = %d, want %d", limits.JournalBytes, cudaprof.MaxCaptureInputBytes)
	}

	// Verify trace check CLI defaults align with MaxCaptureInputBytes.
	status := completeStatus()
	cap := compareCapture(iterationRecs(3), status)
	file := filepath.Join(t.TempDir(), "cap.pprof")
	f, err := os.Create(file)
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
	if err := runTraceCheck([]string{"-json", file}, &out); err != nil {
		t.Fatalf("runTraceCheck: %v", err)
	}
	var report traceCheckReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal trace check: %v", err)
	}
	if got := report.Limits["journal_bytes"]; got != cudaprof.MaxCaptureInputBytes {
		t.Errorf("trace check default journal_bytes = %d, want %d", got, cudaprof.MaxCaptureInputBytes)
	}
	if got := report.Limits["input_bytes"]; got != cudaprof.MaxCaptureInputBytes {
		t.Errorf("trace check default input_bytes = %d, want %d", got, cudaprof.MaxCaptureInputBytes)
	}
}

func TestAdviseCLI_DeviceRejectedInUnsupportedModes(t *testing.T) {
	unsupported := []struct {
		name string
		args []string
	}{
		{"multi-rank", []string{"-device", "gb300", "rank0.pprof", "rank1.pprof"}},
		{"per-process", []string{"-device", "gb300", "-per-process", "cap.pprof"}},
		{"window", []string{"-device", "gb300", "-window", "decode", "cap.pprof"}},
		{"warmup-ms", []string{"-device", "gb300", "-warmup-ms", "10", "cap.pprof"}},
		{"warmup-until", []string{"-device", "gb300", "-warmup-until", "step", "cap.pprof"}},
		{"phase-window", []string{"-device", "gb300", "-phase", "0", "cap.pprof"}},
	}
	for _, tc := range unsupported {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := parseAdviseArgs(tc.args); err == nil {
				t.Errorf("parseAdviseArgs(%v) succeeded, want error", tc.args)
			}
		})
	}
	// Multi-file code-only mode (e.g. .sass + ptxas report) still accepts -device.
	opts, err := parseAdviseArgs([]string{"-device", "gb300", "kernels.sass", "kernels.ptxas.txt"})
	if err != nil {
		t.Fatalf("parseAdviseArgs(code files with -device) failed: %v", err)
	}
	if opts.device != "gb300" {
		t.Errorf("opts.device = %q, want gb300", opts.device)
	}
}
