package nativecontrol_test

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

// TestNVTXInjectionForwardsToTheAgentsCUPTI covers the entry points NVTX
// calls in the library NVTX_INJECTION64_PATH names. The launchers name the
// agent, so whatever CUPTI the agent loaded, from the toolkit or from a pip
// wheel, is the one NVTX is handed to: each entry point must reach the
// CUPTI the agent is linked against, with the export table NVTX passed.
func TestNVTXInjectionForwardsToTheAgentsCUPTI(t *testing.T) {
	bin := controlBinary(t)
	cmd := exec.Command(bin, "nvtx-injection")
	cmd.Env = append(os.Environ(), "CUDAPROF_TRANSPORT="+t.TempDir(), "CUDAPROF_SESSION="+sessionHex)
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("run nvtx-injection: %v", err)
	}
	var got struct {
		InitRC       int  `json:"init_rc"`
		InitRCV1     int  `json:"init_rc_v1"`
		CUPTIInits   int  `json:"cupti_inits"`
		CUPTIInitsV1 int  `json:"cupti_inits_v1"`
		Forwarded    bool `json:"forwarded"`
	}
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("harness output %q: %v", out, err)
	}
	if got.InitRC != 1 || got.InitRCV1 != 1 {
		t.Errorf("InitializeInjectionNvtx2 = %d, InitializeInjectionNvtx = %d, want 1 and 1: NVTX treats 0 as a failed injection", got.InitRC, got.InitRCV1)
	}
	if got.CUPTIInits != 1 || got.CUPTIInitsV1 != 1 || !got.Forwarded {
		t.Errorf("CUPTI saw cuptiNvtxInitialize2 %d times, cuptiNvtxInitialize %d, export table forwarded %v; want 1, 1, true", got.CUPTIInits, got.CUPTIInitsV1, got.Forwarded)
	}
}

// TestCapabilityReportsNVTXInjection covers nvtx_injection, the field that
// keeps nvtx_markers honest. nvtx_markers says only that marker activity was
// enabled; it reads true when NVTX_INJECTION64_PATH is unset and every range
// the target pushes is a no-op, which is how a whole campaign once collected
// no range from a target whose CUPTI was not under /usr/local/cuda.
func TestCapabilityReportsNVTXInjection(t *testing.T) {
	bin := controlBinary(t)
	dir := t.TempDir()
	link := filepath.Join(dir, "agent-link")
	if err := os.Symlink(bin, link); err != nil {
		t.Fatal(err)
	}
	other := filepath.Join(dir, "libcupti.so.13")
	if err := os.WriteFile(other, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		env  []string
		want string
	}{
		{"unset", nil, "unset"},
		{"empty", []string{"NVTX_INJECTION64_PATH="}, "unset"},
		{"agent", []string{"NVTX_INJECTION64_PATH=" + bin}, "armed"},
		{"agent through a link", []string{"NVTX_INJECTION64_PATH=" + link}, "armed"},
		{"another libcupti", []string{"NVTX_INJECTION64_PATH=" + other}, "other"},
		{"missing file", []string{"NVTX_INJECTION64_PATH=" + filepath.Join(dir, "absent.so")}, "other"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			env := []string{}
			for _, kv := range os.Environ() {
				if len(kv) < 22 || kv[:22] != "NVTX_INJECTION64_PATH=" {
					env = append(env, kv)
				}
			}
			_, _, captures := runBuilt(t, bin, append(append(env, tt.env...), "CUDAPROF_MARKERS=1"), "sustained", "1", "1", "8", "0")
			c := only(t, captures)
			if !c.capability.NVTXMarkers {
				t.Fatal("nvtx_markers false: marker activity was never enabled, so nvtx_injection would be about nothing")
			}
			if c.capability.NVTXInjection != tt.want {
				t.Errorf("nvtx_injection = %q, want %q", c.capability.NVTXInjection, tt.want)
			}
		})
	}
}
