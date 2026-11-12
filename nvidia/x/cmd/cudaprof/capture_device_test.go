package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

func TestCaptureDeviceOf(t *testing.T) {
	prov := func(s string) map[string][]byte { return map[string][]byte{"capture-provenance.json": []byte(s)} }
	tests := []struct {
		name string
		cap  *cudacapture.Capture
		want captureDevice
	}{
		{"nil", nil, captureDevice{}},
		{"empty", &cudacapture.Capture{}, captureDevice{}},
		{"provenance cc", &cudacapture.Capture{Files: prov(`{"device":"NVIDIA H200","compute_capability":"9.0"}`)}, captureDevice{"NVIDIA H200", "sm_90"}},
		{"provenance arch", &cudacapture.Capture{Files: prov(`{"device":"NVIDIA GB10","arch":"sm_121a","compute_capability":"12.1"}`)}, captureDevice{"NVIDIA GB10", "sm_121a"}},
		{"bad cc", &cudacapture.Capture{Files: prov(`{"compute_capability":"x.1"}`)}, captureDevice{}},
		{"system info", &cudacapture.Capture{SystemInfo: &cudacapture.SystemInfo{GPUName: "NVIDIA L4", SMArch: "sm_89"}}, captureDevice{"NVIDIA L4", "sm_89"}},
		{
			"provenance before system info",
			&cudacapture.Capture{Files: prov(`{"device":"NVIDIA H200"}`), SystemInfo: &cudacapture.SystemInfo{GPUName: "NVIDIA L4", SMArch: "sm_89"}},
			captureDevice{"NVIDIA H200", "sm_89"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := captureDeviceOf(tt.cap); got != tt.want {
				t.Errorf("captureDeviceOf = %+v, want %+v", got, tt.want)
			}
		})
	}
}

// TestDeltaNCUUsesCaptureDevice checks that delta -ncu scores ncu rows
// against the ceiling of the device the capture recorded (an L4 here), not
// against no device or another device.
func TestDeltaNCUUsesCaptureDevice(t *testing.T) {
	dir := t.TempDir()
	ours := writeSyntheticEngineCapture(t, dir, "ours-c1", "ours", 1, 594, 172, 287, 0)
	vllm := writeSyntheticEngineCapture(t, dir, "vllm-c1", "vllm", 1, 258, 81, 48, 0)
	ncuDir := filepath.Join(dir, "ncu")
	if err := os.MkdirAll(ncuDir, 0o755); err != nil {
		t.Fatal(err)
	}
	// 1.2 + 0.2 MB in 20 us: 70 GB/s, 26.76% of the L4's 261.6 GB/s.
	csv := strings.Join([]string{
		"ID,Kernel Name,Grid Size,Block Size,gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum",
		",,,,usecond,Mbyte,Mbyte",
		`0,ServeAttention,"(8, 1, 1)","(256, 1, 1)",20.0,1.2,0.2`,
	}, "\n") + "\n"
	if err := os.WriteFile(filepath.Join(ncuDir, "ours-c1-counters.csv"), []byte(csv), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, stderr bytes.Buffer
	if err := runDeltaCommand([]string{"-json", "-ncu", ncuDir, ours, vllm}, &out, &stderr); err != nil {
		t.Fatalf("delta: %v\n%s", err, stderr.String())
	}
	var rep struct {
		NCUJoined map[string][]DeltaNCURow `json:"ncu_joined"`
	}
	if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
		t.Fatalf("decode report: %v", err)
	}
	var rows []DeltaNCURow
	for _, rs := range rep.NCUJoined {
		rows = append(rows, rs...)
	}
	if len(rows) != 1 {
		t.Fatalf("ncu rows = %d, want 1: %+v", len(rows), rep.NCUJoined)
	}
	r := rows[0]
	if r.PctMemCeiling == nil || *r.PctMemCeiling != 26.76 {
		t.Errorf("PctMemCeiling = %v (%s), want 26.76", fmtOptFloat(r.PctMemCeiling), r.MemCeilingSource)
	}
	if want := "device table NVIDIA L4 261.6 GB/s (measured)"; r.MemCeilingSource != want {
		t.Errorf("MemCeilingSource = %q, want %q", r.MemCeilingSource, want)
	}
}

func fmtOptFloat(p *float64) string {
	if p == nil {
		return "unset"
	}
	return strconv.FormatFloat(*p, 'f', -1, 64)
}
