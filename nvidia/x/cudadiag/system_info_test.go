package cudadiag

import (
	"bytes"
	"errors"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

func completeFixtureSystemInfo() SystemInfo {
	return SystemInfo{
		Host:               "dgx-gb10",
		OS:                 "linux",
		Arch:               "arm64",
		GPUIndex:           0,
		GPUName:            "NVIDIA GB10",
		UUID:               "GPU-11111111-2222-3333-4444-555555555555",
		SMArch:             "sm_121a",
		SMCount:            48,
		L2CacheBytes:       25165824,
		DriverVersion:      "580.142",
		CUDADriverVersion:  "13.0",
		CUDARuntimeVersion: "13.0.85",
		CUDAToolkitVersion: "13.0",
		CuBLASLtVersion:    "13.7.0.27",
		NVRTCVersion:       "13.4.59",
		CUDALibs: map[string]string{
			"libcuda.so":     "580.142",
			"libcudart.so":   "13.0.85",
			"libcublasLt.so": "13.7.0.27",
			"libnvrtc.so":    "13.4.59",
		},
		NVCCVersion:            "13.0.88",
		StartSMClockMHz:        2522,
		EndSMClockMHz:          2522,
		MaxSMClockMHz:          3003,
		StartPowerMW:           48000,
		EndPowerMW:             52000,
		PowerLimitMW:           140000,
		ThrottleReasonsBitmask: 0,
		HostLoadAvgStart:       [3]float64{1.20, 0.95, 0.80},
		HostLoadAvgEnd:         [3]float64{1.40, 1.05, 0.85},
		HostTopCPUProcs:        []string{"k3s-server(pid=113):11.7%"},
		HostCPUContended:       false,
		EngineName:             "cudaprof",
		GitCommit:              "5914ec24d",
		GitDirty:               false,
	}
}

func TestSystemInfoCompleteness(t *testing.T) {
	base := completeFixtureSystemInfo()
	if err := base.Validate(); err != nil {
		t.Fatalf("complete SystemInfo failed Validate: %v", err)
	}

	var nilInfo *SystemInfo
	if err := nilInfo.Validate(); !errors.Is(err, ErrIncompleteSystemInfo) {
		t.Fatalf("nil SystemInfo Validate = %v, want ErrIncompleteSystemInfo", err)
	}

	mutations := []struct {
		name   string
		mutate func(s *SystemInfo)
	}{
		{"missing Host", func(s *SystemInfo) { s.Host = "" }},
		{"missing OS", func(s *SystemInfo) { s.OS = "" }},
		{"missing Arch", func(s *SystemInfo) { s.Arch = "" }},
		{"missing GPUName", func(s *SystemInfo) { s.GPUName = "" }},
		{"missing UUID", func(s *SystemInfo) { s.UUID = "" }},
		{"missing SMArch", func(s *SystemInfo) { s.SMArch = "" }},
		{"zero SMCount", func(s *SystemInfo) { s.SMCount = 0 }},
		{"zero L2CacheBytes", func(s *SystemInfo) { s.L2CacheBytes = 0 }},
		{"missing DriverVersion", func(s *SystemInfo) { s.DriverVersion = "" }},
		{"missing CUDADriverVersion", func(s *SystemInfo) { s.CUDADriverVersion = "" }},
		{"missing CUDARuntimeVersion", func(s *SystemInfo) { s.CUDARuntimeVersion = "" }},
		{"missing CUDAToolkitVersion", func(s *SystemInfo) { s.CUDAToolkitVersion = "" }},
		{"missing CuBLASLtVersion", func(s *SystemInfo) { s.CuBLASLtVersion = "" }},
		{"missing NVRTCVersion", func(s *SystemInfo) { s.NVRTCVersion = "" }},
		{"nil CUDALibs", func(s *SystemInfo) { s.CUDALibs = nil }},
		{"missing libcuda.so in CUDALibs", func(s *SystemInfo) { delete(s.CUDALibs, "libcuda.so") }},
		{"missing libcudart.so in CUDALibs", func(s *SystemInfo) { delete(s.CUDALibs, "libcudart.so") }},
		{"missing libcublasLt.so in CUDALibs", func(s *SystemInfo) { delete(s.CUDALibs, "libcublasLt.so") }},
		{"missing libnvrtc.so in CUDALibs", func(s *SystemInfo) { delete(s.CUDALibs, "libnvrtc.so") }},
		{"missing NVCCVersion", func(s *SystemInfo) { s.NVCCVersion = "" }},
		{"zero StartSMClockMHz", func(s *SystemInfo) { s.StartSMClockMHz = 0 }},
		{"zero EndSMClockMHz", func(s *SystemInfo) { s.EndSMClockMHz = 0 }},
		{"zero MaxSMClockMHz", func(s *SystemInfo) { s.MaxSMClockMHz = 0 }},
		{"zero StartPowerMW", func(s *SystemInfo) { s.StartPowerMW = 0 }},
		{"zero EndPowerMW", func(s *SystemInfo) { s.EndPowerMW = 0 }},
		{"zero PowerLimitMW", func(s *SystemInfo) { s.PowerLimitMW = 0 }},
		{"missing EngineName", func(s *SystemInfo) { s.EngineName = "" }},
		{"missing GitCommit", func(s *SystemInfo) { s.GitCommit = "" }},
	}

	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			cp := completeFixtureSystemInfo()
			tc.mutate(&cp)
			err := cp.Validate()
			if !errors.Is(err, ErrIncompleteSystemInfo) {
				t.Fatalf("after %s: Validate() = %v, want ErrIncompleteSystemInfo", tc.name, err)
			}
		})
	}

	t.Run("proc maps CUDA library stamping", func(t *testing.T) {
		mapsFixture := "" +
			"ffff80000000-ffff80100000 r-xp 00000000 00:00 0 /usr/local/cuda-13.0/targets/sbsa-linux/lib/libcublasLt.so.13.7.0.27\n" +
			"ffff80200000-ffff80300000 r-xp 00000000 00:00 0 /usr/local/cuda-13.0/targets/sbsa-linux/lib/libnvrtc.so.13.4.59\n" +
			"ffff80400000-ffff80500000 r-xp 00000000 00:00 0 /usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart.so.13.0.85\n" +
			"ffff80600000-ffff80700000 r-xp 00000000 00:00 0 /usr/lib/aarch64-linux-gnu/libcuda.so.580.142\n"
		libs := ParseProcMapsCUDALibs(mapsFixture, nil)
		want := map[string]string{
			"libcublasLt.so": "13.7.0.27",
			"libnvrtc.so":    "13.4.59",
			"libcudart.so":   "13.0.85",
			"libcuda.so":     "580.142",
		}
		for k, w := range want {
			if got := libs[k]; got != w {
				t.Errorf("libs[%q] = %q, want %q", k, got, w)
			}
		}
	})

	t.Run("unified memory host CPU contention threshold", func(t *testing.T) {
		if !IsUnifiedMemoryGPU("NVIDIA GB10", "sm_121a") {
			t.Fatal("expected NVIDIA GB10 / sm_121a to be classified as unified-memory GPU")
		}
		if IsUnifiedMemoryGPU("NVIDIA L4", "sm_89") {
			t.Fatal("did not expect NVIDIA L4 / sm_89 to be classified as unified-memory GPU")
		}

		hogPS := "  PID %CPU COMMAND\n 4242 98.5 llama-infer\n  901 50.0 go-build\n  112 11.7 ghostty\n"
		procs, contended := EvaluateHostCPUOutput(hogPS, "llama-infer", 1, true)
		if !contended {
			t.Fatalf("expected HostCPUContended=true on GB10 when non-engine process uses >= 50%% CPU (procs=%v)", procs)
		}
		_, contendedPCIe := EvaluateHostCPUOutput(hogPS, "llama-infer", 1, false)
		if contendedPCIe {
			t.Fatal("expected HostCPUContended=false on non-unified-memory GPU")
		}

		quietPS := "  PID %CPU COMMAND\n 4242 98.5 llama-infer\n  112 49.9 ghostty\n  113  6.7 k3s-server\n"
		_, contendedQuiet := EvaluateHostCPUOutput(quietPS, "llama-infer", 1, true)
		if contendedQuiet {
			t.Fatal("expected HostCPUContended=false on GB10 when all non-engine processes are < 50% CPU")
		}
	})

	t.Run("embedded in cudacapture and cudaflightrecorder", func(t *testing.T) {
		info := completeFixtureSystemInfo()
		cap := &cudacapture.Capture{
			Profile: &profile.Profile{
				SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "ns"}},
			},
			Files: map[string][]byte{
				"capture-status.json": []byte(`{"status":{}}`),
			},
			CodeUnavailable: map[string]string{
				"source": "unavailable",
				"ptx":    "unavailable",
				"cubin":  "unavailable",
				"sass":   "unavailable",
			},
			SystemInfo: &info,
		}
		var buf bytes.Buffer
		if err := cudacapture.Write(&buf, cap); err != nil {
			t.Fatalf("cudacapture.Write: %v", err)
		}
		gotCap, err := cudacapture.Read(&buf)
		if err != nil {
			t.Fatalf("cudacapture.Read: %v", err)
		}
		if gotCap.SystemInfo == nil {
			t.Fatal("cudacapture.Read returned nil SystemInfo")
		}
		if err := gotCap.SystemInfo.Validate(); err != nil {
			t.Fatalf("cudacapture.Read SystemInfo.Validate: %v", err)
		}
		if gotCap.SystemInfo.CuBLASLtVersion != "13.7.0.27" || gotCap.SystemInfo.GPUName != "NVIDIA GB10" {
			t.Fatalf("unexpected cudacapture SystemInfo: %+v", gotCap.SystemInfo)
		}

		dir := t.TempDir()
		if err := cudacapture.WriteDir(dir, cap); err != nil {
			t.Fatalf("cudacapture.WriteDir: %v", err)
		}
		gotDirCap, err := cudacapture.ReadDir(dir)
		if err != nil {
			t.Fatalf("cudacapture.ReadDir: %v", err)
		}
		if gotDirCap.SystemInfo == nil || gotDirCap.SystemInfo.Validate() != nil {
			t.Fatalf("cudacapture.ReadDir SystemInfo invalid: %+v", gotDirCap.SystemInfo)
		}

		bundle := cudaflightrecorder.NewBundle(cudaflightrecorder.Manifest{
			Timestamp:         time.Unix(1700000000, 0).UTC(),
			Reason:            "unit_test",
			WindowRequestedNs: int64(time.Second),
			SystemInfo:        &info,
		})
		var tarBuf bytes.Buffer
		if err := cudaflightrecorder.WriteBundle(&tarBuf, bundle); err != nil {
			t.Fatalf("cudaflightrecorder.WriteBundle: %v", err)
		}
		gotBundle, err := cudaflightrecorder.ReadBundle(&tarBuf)
		if err != nil {
			t.Fatalf("cudaflightrecorder.ReadBundle: %v", err)
		}
		if gotBundle.SystemInfo == nil || gotBundle.Manifest.SystemInfo == nil {
			t.Fatal("cudaflightrecorder.ReadBundle returned nil SystemInfo")
		}
		if err := gotBundle.SystemInfo.Validate(); err != nil {
			t.Fatalf("cudaflightrecorder.ReadBundle SystemInfo.Validate: %v", err)
		}
	})
}
