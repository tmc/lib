package main

import (
	"bytes"
	"strings"
	"testing"
)

func TestParseHardwareSnapshotAndCapabilities(t *testing.T) {
	tests := []struct {
		name      string
		inputs    RawHardwareInputs
		wantArch  string
		wantGPUs  int
		wantHBM   float64
		wantNVGen int
		wantIMEX  bool
		checkCaps map[string]CapabilityStatus
	}{
		{
			name: "sm_121a_workstation",
			inputs: RawHardwareInputs{
				NvidiaSmiQ: `
Attached GPUs : 1
GPU 00000000:01:00.0
    Product Name : NVIDIA GB10
    FB Memory Usage
        Total : 131072 MiB
`,
				NvccVersion:  "Cuda compilation tools, release 12.8, V12.8.61",
				LiveMeasured: true,
			},
			wantArch:  "sm_121a",
			wantGPUs:  1,
			wantHBM:   128.0,
			wantNVGen: 0,
			wantIMEX:  false,
			checkCaps: map[string]CapabilityStatus{
				"persistent_megakernel_grid":   CapMeasured,
				"vectorized_uint4_gemv":        CapMeasured,
				"tma_async_global_to_shared":   CapMeasured,
				"mxfp8_block_scaled_gemm":      CapMeasured,
				"wgmma_warpgroup_mma":          CapUnsupported,
				"tcgen05_tmem_mma":             CapUnsupported,
				"nvlink_p2p_allreduce":         CapUnsupported,
				"nvlink_fabric_imex_multinode": CapUnsupported,
			},
		},
		{
			name: "sm_90a_eight_gpu_node",
			inputs: RawHardwareInputs{
				NvidiaSmiQ: `
Attached GPUs : 8
GPU 00000000:01:00.0
    Product Name : NVIDIA H100 SXM
    FB Memory Usage
        Total : 81920 MiB
`,
				TopoM:        "GPU0\tX\tNV12\tNV12",
				NVLinkS:      "Link 0: 50.0 GB/s\nLink 1: 50.0 GB/s\nLink 2: 50.0 GB/s\nLink 3: 50.0 GB/s\nLink 4: 50.0 GB/s\nLink 5: 50.0 GB/s\nLink 6: 50.0 GB/s\nLink 7: 50.0 GB/s\nLink 8: 50.0 GB/s\nLink 9: 50.0 GB/s\nLink 10: 50.0 GB/s\nLink 11: 50.0 GB/s\nLink 12: 50.0 GB/s\nLink 13: 50.0 GB/s\nLink 14: 50.0 GB/s\nLink 15: 50.0 GB/s\nLink 16: 50.0 GB/s\nLink 17: 50.0 GB/s",
				NvccVersion:  "Cuda compilation tools, release 12.6, V12.6.20",
				LiveMeasured: false,
			},
			wantArch:  "sm_90a",
			wantGPUs:  8,
			wantHBM:   80.0,
			wantNVGen: 4,
			wantIMEX:  false,
			checkCaps: map[string]CapabilityStatus{
				"persistent_megakernel_grid":   CapMeasured,
				"tma_async_global_to_shared":   CapHardwarePending,
				"wgmma_warpgroup_mma":          CapHardwarePending,
				"nvlink_p2p_allreduce":         CapHardwarePending,
				"tcgen05_tmem_mma":             CapUnsupported,
				"mxfp8_block_scaled_gemm":      CapUnsupported,
				"nvlink_fabric_imex_multinode": CapUnsupported,
			},
		},
		{
			name: "sm_103a_nvl72_imex",
			inputs: RawHardwareInputs{
				NvidiaSmiQ: `
Attached GPUs : 8
GPU 00000000:01:00.0
    Product Name : NVIDIA B300 SXM
    FB Memory Usage
        Total : 294912 MiB
`,
				TopoM:        "GPU0\tX\tNV18\tNV18",
				NVLinkS:      "Link 0: 100.0 GB/s\nLink 1: 100.0 GB/s\nLink 2: 100.0 GB/s\nLink 3: 100.0 GB/s\nLink 4: 100.0 GB/s\nLink 5: 100.0 GB/s\nLink 6: 100.0 GB/s\nLink 7: 100.0 GB/s\nLink 8: 100.0 GB/s\nLink 9: 100.0 GB/s\nLink 10: 100.0 GB/s\nLink 11: 100.0 GB/s\nLink 12: 100.0 GB/s\nLink 13: 100.0 GB/s\nLink 14: 100.0 GB/s\nLink 15: 100.0 GB/s\nLink 16: 100.0 GB/s\nLink 17: 100.0 GB/s",
				NvccVersion:  "Cuda compilation tools, release 12.8, V12.8.90",
				IMEXChannels: "channel0\nchannel1\nchannel2\nchannel3\n",
				LiveMeasured: false,
			},
			wantArch:  "sm_103a",
			wantGPUs:  8,
			wantHBM:   288.0,
			wantNVGen: 5,
			wantIMEX:  true,
			checkCaps: map[string]CapabilityStatus{
				"persistent_megakernel_grid":   CapMeasured,
				"vectorized_uint4_gemv":        CapMeasured,
				"hybrid_kv_radix_cache":        CapMeasured,
				"tma_async_global_to_shared":   CapHardwarePending,
				"tcgen05_tmem_mma":             CapHardwarePending,
				"mxfp8_block_scaled_gemm":      CapHardwarePending,
				"nvlink_p2p_allreduce":         CapHardwarePending,
				"nvlink_fabric_imex_multinode": CapHardwarePending,
				"wgmma_warpgroup_mma":          CapUnsupported,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			snap, err := ParseHardwareSnapshot(tc.inputs)
			if err != nil {
				t.Fatalf("ParseHardwareSnapshot failed: %v", err)
			}
			if snap.Arch != tc.wantArch {
				t.Errorf("Arch = %q, want %q", snap.Arch, tc.wantArch)
			}
			if snap.GPUCount != tc.wantGPUs {
				t.Errorf("GPUCount = %d, want %d", snap.GPUCount, tc.wantGPUs)
			}
			if snap.HBMGiB != tc.wantHBM {
				t.Errorf("HBMGiB = %.1f, want %.1f", snap.HBMGiB, tc.wantHBM)
			}
			if snap.NVLinkGen != tc.wantNVGen {
				t.Errorf("NVLinkGen = %d, want %d", snap.NVLinkGen, tc.wantNVGen)
			}
			if snap.IMEXReady != tc.wantIMEX {
				t.Errorf("IMEXReady = %v, want %v", snap.IMEXReady, tc.wantIMEX)
			}

			caps := EvaluateCapabilities(snap)
			capMap := make(map[string]CapabilityStatus, len(caps))
			for _, c := range caps {
				capMap[c.Name] = c.Status
			}
			for name, wantStatus := range tc.checkCaps {
				got, ok := capMap[name]
				if !ok {
					t.Errorf("missing capability %q", name)
					continue
				}
				if got != wantStatus {
					t.Errorf("capability %q status = %q, want %q", name, got, wantStatus)
				}
			}
		})
	}
}

func TestNumericalQualificationAndRooflineCLI(t *testing.T) {
	report, err := RunNumericalQualification(DefaultNumericalQualConfig())
	if err != nil {
		t.Fatalf("RunNumericalQualification failed: %v", err)
	}
	if report.KLDivergence >= 0.01 {
		t.Errorf("KLDivergence = %f, want < 0.01", report.KLDivergence)
	}
	if report.Top1Agreement < 0.95 {
		t.Errorf("Top1Agreement = %f, want >= 0.95", report.Top1Agreement)
	}
	if !report.Uint4GEMVBitExact || report.Uint4GEMVMaxAbsDiff != 0 {
		t.Errorf("Uint4GEMVBitExact = %v (diff=%g), want exact parity", report.Uint4GEMVBitExact, report.Uint4GEMVMaxAbsDiff)
	}
	if !report.Passed {
		t.Errorf("NumericalQualReport.Passed = false, want true")
	}

	var stdout, stderr bytes.Buffer
	err = runQualifyCmd([]string{"-arch", "sm_103a", "-device", "NVIDIA GB300", "-hbm-gib", "288", "-nvlink-gbs", "1800"}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("runQualifyCmd failed: %v (stderr: %s)", err, stderr.String())
	}
	out := stdout.String()
	for _, wantSub := range []string{
		"sm_103a",
		"tcgen05_tmem_mma",
		"nvlink_fabric_imex_multinode",
		"uint4 GEMV BitExact: true",
		"Gate Passed:         true",
		"roofline unknown: no FP8 peak for NVIDIA GB300:",
		"Search, Sandbox & Canary Rollback Gate",
		"cand_12_fused_norm_gu_vec8_4row_t128",
		"Canary Rollback:     true",
	} {
		if !strings.Contains(out, wantSub) {
			t.Errorf("qualify CLI output missing %q in:\n%s", wantSub, out)
		}
	}
}
