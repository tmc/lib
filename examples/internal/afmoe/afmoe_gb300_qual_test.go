package afmoe

import (
	"testing"
)

func TestParseHardwareDiscoverySnapshot(t *testing.T) {
	tests := []struct {
		name             string
		snap             AfmoeDiscoverySnapshot
		wantArch         string
		wantMajor        int
		wantMinor        int
		wantGPUs         int
		wantHBMGiB       int
		wantUnified      bool
		wantNVLinkGen    int
		wantNVLinkBidir  float64
		wantFullMesh     bool
		wantIMEX         bool
		wantIMEXChannels int
		wantTcgen05      bool
	}{
		{
			name: "GB10_sm121a_single_gpu_unified",
			snap: AfmoeDiscoverySnapshot{
				NvidiaSMIQ: `
==============NVSMI LOG==============
Attached GPUs                             : 1
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GB10
    Product Architecture                  : Blackwell
    FB Memory Usage
        Total                             : 131072 MiB
`,
				NvidiaSMITopo: `
	GPU0	CPU Affinity	NUMA Affinity
GPU0	 X 	0-19		0
`,
				NvidiaSMINVLink:     ``,
				NVCCVersion:         `Cuda compilation tools, release 13.0, V13.0.48`,
				IMEXChannelsListing: `ls: cannot access '/dev/nvidia-caps-imex-channels': No such file or directory`,
			},
			wantArch:         "sm_121a",
			wantMajor:        12,
			wantMinor:        1,
			wantGPUs:         1,
			wantHBMGiB:       128,
			wantUnified:      true,
			wantNVLinkGen:    0,
			wantNVLinkBidir:  0,
			wantFullMesh:     false,
			wantIMEX:         false,
			wantIMEXChannels: 0,
			wantTcgen05:      false,
		},
		{
			name: "H100_sm90a_8gpu_nvswitch",
			snap: AfmoeDiscoverySnapshot{
				NvidiaSMIQ: `
==============NVSMI LOG==============
Attached GPUs                             : 8
GPU 00000000:18:00.0
    Product Name                          : NVIDIA H100 80GB HBM3
    Product Architecture                  : Hopper
    FB Memory Usage
        Total                             : 81920 MiB
`,
				NvidiaSMITopo: `
	GPU0	GPU1	GPU2	GPU3	GPU4	GPU5	GPU6	GPU7
GPU0	 X 	NV18	NV18	NV18	NV18	NV18	NV18	NV18
GPU1	NV18	 X 	NV18	NV18	NV18	NV18	NV18	NV18
GPU2	NV18	NV18	 X 	NV18	NV18	NV18	NV18	NV18
GPU3	NV18	NV18	NV18	 X 	NV18	NV18	NV18	NV18
`,
				NvidiaSMINVLink: `
GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1111)
	Link 0: 25.000 GB/s
	Link 1: 25.000 GB/s
	Link 2: 25.000 GB/s
	Link 3: 25.000 GB/s
	Link 4: 25.000 GB/s
	Link 5: 25.000 GB/s
	Link 6: 25.000 GB/s
	Link 7: 25.000 GB/s
	Link 8: 25.000 GB/s
	Link 9: 25.000 GB/s
	Link 10: 25.000 GB/s
	Link 11: 25.000 GB/s
	Link 12: 25.000 GB/s
	Link 13: 25.000 GB/s
	Link 14: 25.000 GB/s
	Link 15: 25.000 GB/s
	Link 16: 25.000 GB/s
	Link 17: 25.000 GB/s
`,
				NVCCVersion:         `Cuda compilation tools, release 12.8, V12.8.61`,
				IMEXChannelsListing: `ls: cannot access '/dev/nvidia-caps-imex-channels': No such file or directory`,
			},
			wantArch:         "sm_90a",
			wantMajor:        9,
			wantMinor:        0,
			wantGPUs:         8,
			wantHBMGiB:       80,
			wantUnified:      false,
			wantNVLinkGen:    4,
			wantNVLinkBidir:  900.0,
			wantFullMesh:     true,
			wantIMEX:         false,
			wantIMEXChannels: 0,
			wantTcgen05:      false,
		},
		{
			name: "GB300_NVL72_sm103a_288GiB_NVLink5_IMEX",
			snap: AfmoeDiscoverySnapshot{
				NvidiaSMIQ: `
==============NVSMI LOG==============
Attached GPUs                             : 4
GPU 00000009:01:00.0
    Product Name                          : NVIDIA GB300
    Product Architecture                  : Blackwell
    FB Memory Usage
        Total                             : 294912 MiB
`,
				NvidiaSMITopo: `
	GPU0	GPU1	GPU2	GPU3
GPU0	 X 	NV18	NV18	NV18
GPU1	NV18	 X 	NV18	NV18
GPU2	NV18	NV18	 X 	NV18
GPU3	NV18	NV18	NV18	 X 
`,
				NvidiaSMINVLink: `
GPU 0: NVIDIA GB300 (UUID: GPU-gb300-0)
	Link 0: 50.000 GB/s
	Link 1: 50.000 GB/s
	Link 2: 50.000 GB/s
	Link 3: 50.000 GB/s
	Link 4: 50.000 GB/s
	Link 5: 50.000 GB/s
	Link 6: 50.000 GB/s
	Link 7: 50.000 GB/s
	Link 8: 50.000 GB/s
	Link 9: 50.000 GB/s
	Link 10: 50.000 GB/s
	Link 11: 50.000 GB/s
	Link 12: 50.000 GB/s
	Link 13: 50.000 GB/s
	Link 14: 50.000 GB/s
	Link 15: 50.000 GB/s
	Link 16: 50.000 GB/s
	Link 17: 50.000 GB/s
`,
				NVCCVersion: `Cuda compilation tools, release 12.9, V12.9.41`,
				IMEXChannelsListing: `
total 0
crw-rw-rw- 1 root root 510, 0 Nov  1 00:00 channel0
crw-rw-rw- 1 root root 510, 1 Nov  1 00:00 channel1
`,
			},
			wantArch:         "sm_103a",
			wantMajor:        10,
			wantMinor:        3,
			wantGPUs:         4,
			wantHBMGiB:       288,
			wantUnified:      false,
			wantNVLinkGen:    5,
			wantNVLinkBidir:  1800.0,
			wantFullMesh:     true,
			wantIMEX:         true,
			wantIMEXChannels: 2,
			wantTcgen05:      true,
		},
		{
			name: "GB200_sm100a_192GiB",
			snap: AfmoeDiscoverySnapshot{
				NvidiaSMIQ: `
Attached GPUs                             : 4
GPU 00000001:01:00.0
    Product Name                          : NVIDIA GB200
    Product Architecture                  : Blackwell
    FB Memory Usage
        Total                             : 196608 MiB
`,
				NvidiaSMITopo: `
	GPU0	GPU1	GPU2	GPU3
GPU0	 X 	NV18	NV18	NV18
GPU1	NV18	 X 	NV18	NV18
`,
				NVCCVersion:         `Cuda compilation tools, release 12.8, V12.8.0`,
				IMEXChannelsListing: `crw-rw-rw- 1 root root 510, 0 Nov  1 00:00 channel0`,
			},
			wantArch:         "sm_100a",
			wantMajor:        10,
			wantMinor:        0,
			wantGPUs:         4,
			wantHBMGiB:       192,
			wantUnified:      false,
			wantNVLinkGen:    5,
			wantNVLinkBidir:  1800.0,
			wantFullMesh:     true,
			wantIMEX:         true,
			wantIMEXChannels: 1,
			wantTcgen05:      true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			probe, err := ParseHardwareDiscoverySnapshot(tc.snap)
			if err != nil {
				t.Fatalf("ParseHardwareDiscoverySnapshot failed: %v", err)
			}
			if probe.Arch != tc.wantArch {
				t.Errorf("Arch = %q, want %q", probe.Arch, tc.wantArch)
			}
			if probe.ComputeMajor != tc.wantMajor || probe.ComputeMinor != tc.wantMinor {
				t.Errorf("Compute = %d.%d, want %d.%d", probe.ComputeMajor, probe.ComputeMinor, tc.wantMajor, tc.wantMinor)
			}
			if probe.GPUCount != tc.wantGPUs {
				t.Errorf("GPUCount = %d, want %d", probe.GPUCount, tc.wantGPUs)
			}
			if probe.HBMCapacityGiB != tc.wantHBMGiB {
				t.Errorf("HBMCapacityGiB = %d, want %d", probe.HBMCapacityGiB, tc.wantHBMGiB)
			}
			if probe.UnifiedMemory != tc.wantUnified {
				t.Errorf("UnifiedMemory = %v, want %v", probe.UnifiedMemory, tc.wantUnified)
			}
			if probe.NVLinkGeneration != tc.wantNVLinkGen {
				t.Errorf("NVLinkGeneration = %d, want %d", probe.NVLinkGeneration, tc.wantNVLinkGen)
			}
			if probe.NVLinkBidirGBps != tc.wantNVLinkBidir {
				t.Errorf("NVLinkBidirGBps = %.1f, want %.1f", probe.NVLinkBidirGBps, tc.wantNVLinkBidir)
			}
			if probe.NVLinkFullMesh != tc.wantFullMesh {
				t.Errorf("NVLinkFullMesh = %v, want %v", probe.NVLinkFullMesh, tc.wantFullMesh)
			}
			if probe.IMEXAvailable != tc.wantIMEX || probe.IMEXChannelCount != tc.wantIMEXChannels {
				t.Errorf("IMEX = (%v, %d), want (%v, %d)", probe.IMEXAvailable, probe.IMEXChannelCount, tc.wantIMEX, tc.wantIMEXChannels)
			}
			if probe.PTXASTcgen05Supported != tc.wantTcgen05 {
				t.Errorf("PTXASTcgen05Supported = %v, want %v", probe.PTXASTcgen05Supported, tc.wantTcgen05)
			}
		})
	}
}

func TestEvaluateAfmoeHardwareReadiness(t *testing.T) {
	// 1. GB10 (sm_121a): single-GPU subsystems Measured; MXFP8+EP4 HardwarePending; tcgen05 Unsupported.
	gb10Probe, err := ParseHardwareDiscoverySnapshot(AfmoeDiscoverySnapshot{
		NvidiaSMIQ:  "Attached GPUs : 1\nProduct Name : NVIDIA GB10\nTotal : 131072 MiB\n",
		NVCCVersion: "release 13.0, V13.0.48",
	})
	if err != nil {
		t.Fatal(err)
	}
	gb10Rep, err := EvaluateAfmoeHardwareReadiness(gb10Probe)
	if err != nil {
		t.Fatal(err)
	}
	if len(gb10Rep.Subsystems) != 8 {
		t.Fatalf("GB10 subsystems len = %d, want 8", len(gb10Rep.Subsystems))
	}
	if got := gb10Rep.ByID[AfmoeSubsysMXFP8EP4].Status; got != AfmoeCapHardwarePending {
		t.Errorf("GB10 MXFP8+EP4 status = %q, want %q", got, AfmoeCapHardwarePending)
	}
	if got := gb10Rep.ByID[AfmoeSubsysTcgen05MMA].Status; got != AfmoeCapUnsupported {
		t.Errorf("GB10 tcgen05 status = %q, want %q", got, AfmoeCapUnsupported)
	}
	for _, sub := range []AfmoeSubsystemID{
		AfmoeSubsysMQAVerifyTaps,
		AfmoeSubsysDSparkDrafter,
		AfmoeSubsysFlashRingKV,
		AfmoeSubsysWholeStepSpecGraph,
		AfmoeSubsysContinuousBatchPrefix,
		AfmoeSubsysStreamingExporter,
	} {
		if got := gb10Rep.ByID[sub].Status; got != AfmoeCapMeasured {
			t.Errorf("GB10 subsystem %s status = %q, want %q", sub, got, AfmoeCapMeasured)
		}
	}
	if !gb10Rep.ReadyForSingleGPU || gb10Rep.ReadyForEP4NVLink {
		t.Errorf("GB10 readiness flags: single=%v ep4=%v, want true, false", gb10Rep.ReadyForSingleGPU, gb10Rep.ReadyForEP4NVLink)
	}

	// 2. A100 (sm_80): both MXFP8+EP4 and tcgen05 are Unsupported.
	a100Probe, err := ParseHardwareDiscoverySnapshot(AfmoeDiscoverySnapshot{
		NvidiaSMIQ:  "Attached GPUs : 1\nProduct Name : NVIDIA A100-SXM4-80GB\nTotal : 81920 MiB\n",
		NVCCVersion: "release 12.8, V12.8.0",
	})
	if err != nil {
		t.Fatal(err)
	}
	a100Rep, err := EvaluateAfmoeHardwareReadiness(a100Probe)
	if err != nil {
		t.Fatal(err)
	}
	if got := a100Rep.ByID[AfmoeSubsysMXFP8EP4].Status; got != AfmoeCapUnsupported {
		t.Errorf("A100 MXFP8+EP4 status = %q, want %q", got, AfmoeCapUnsupported)
	}
	if got := a100Rep.ByID[AfmoeSubsysTcgen05MMA].Status; got != AfmoeCapUnsupported {
		t.Errorf("A100 tcgen05 status = %q, want %q", got, AfmoeCapUnsupported)
	}

	// 3. H100 (sm_90a): MXFP8+EP4 HardwarePending (lacks E8M0 block scale), tcgen05 Unsupported.
	h100Probe, err := ParseHardwareDiscoverySnapshot(AfmoeDiscoverySnapshot{
		NvidiaSMIQ:    "Attached GPUs : 8\nProduct Name : NVIDIA H100 80GB HBM3\nTotal : 81920 MiB\n",
		NvidiaSMITopo: "GPU0\t X \tNV18\nGPU1\tNV18\t X \n",
		NVCCVersion:   "release 12.8, V12.8.0",
	})
	if err != nil {
		t.Fatal(err)
	}
	h100Rep, err := EvaluateAfmoeHardwareReadiness(h100Probe)
	if err != nil {
		t.Fatal(err)
	}
	if got := h100Rep.ByID[AfmoeSubsysMXFP8EP4].Status; got != AfmoeCapHardwarePending {
		t.Errorf("H100 MXFP8+EP4 status = %q, want %q", got, AfmoeCapHardwarePending)
	}
	if got := h100Rep.ByID[AfmoeSubsysTcgen05MMA].Status; got != AfmoeCapUnsupported {
		t.Errorf("H100 tcgen05 status = %q, want %q", got, AfmoeCapUnsupported)
	}

	// 4. GB300 NVL72 (sm_103a): all 8 subsystems Measured and multi-node IMEX ready.
	gb300Probe, err := ParseHardwareDiscoverySnapshot(AfmoeDiscoverySnapshot{
		NvidiaSMIQ:          "Attached GPUs : 4\nProduct Name : NVIDIA GB300\nTotal : 294912 MiB\n",
		NvidiaSMITopo:       "GPU0\t X \tNV18\tNV18\tNV18\nGPU1\tNV18\t X \tNV18\tNV18\n",
		NVCCVersion:         "release 12.9, V12.9.41",
		IMEXChannelsListing: "crw-rw-rw- 1 root root 510, 0 Nov 1 00:00 channel0\n",
	})
	if err != nil {
		t.Fatal(err)
	}
	gb300Rep, err := EvaluateAfmoeHardwareReadiness(gb300Probe)
	if err != nil {
		t.Fatal(err)
	}
	if gb300Rep.MeasuredCount != 8 || gb300Rep.HardwarePendingCount != 0 || gb300Rep.UnsupportedCount != 0 {
		t.Errorf("GB300 counts: measured=%d pending=%d unsupported=%d, want 8, 0, 0",
			gb300Rep.MeasuredCount, gb300Rep.HardwarePendingCount, gb300Rep.UnsupportedCount)
	}
	if !gb300Rep.ReadyForSingleGPU || !gb300Rep.ReadyForEP4NVLink || !gb300Rep.ReadyForMultiNodeIMEX {
		t.Errorf("GB300 readiness flags: single=%v ep4=%v imex=%v, want all true",
			gb300Rep.ReadyForSingleGPU, gb300Rep.ReadyForEP4NVLink, gb300Rep.ReadyForMultiNodeIMEX)
	}

	// 5. Unmeasured snapshot classifies all 8 subsystems as AfmoeCapUnmeasured.
	unmeasuredProbe, err := ParseHardwareDiscoverySnapshot(AfmoeDiscoverySnapshot{
		NvidiaSMIQ:  "Attached GPUs : 4\nProduct Name : NVIDIA GB300\nTotal : 294912 MiB\n",
		NVCCVersion: "release 12.9, V12.9.41",
		Unmeasured:  true,
	})
	if err != nil {
		t.Fatal(err)
	}
	unmeasuredRep, err := EvaluateAfmoeHardwareReadiness(unmeasuredProbe)
	if err != nil {
		t.Fatal(err)
	}
	if unmeasuredRep.UnmeasuredCount != 8 {
		t.Errorf("unmeasured probe UnmeasuredCount = %d, want 8", unmeasuredRep.UnmeasuredCount)
	}
}

func TestRunAfmoeNumericalQualificationAndRoofline(t *testing.T) {
	numReport, err := RunAfmoeNumericalQualification(DefaultAfmoeNumericalQualConfig())
	if err != nil {
		t.Fatalf("RunAfmoeNumericalQualification failed: %v", err)
	}
	if !numReport.Passed {
		t.Errorf("qualification gate did not pass: %+v", numReport)
	}
	if numReport.MeanKLDivergence >= 0.01 {
		t.Errorf("MeanKLDivergence = %.6f, want < 0.01", numReport.MeanKLDivergence)
	}
	if numReport.Top1AgreementRate < 0.95 {
		t.Errorf("Top1AgreementRate = %.4f, want >= 0.95", numReport.Top1AgreementRate)
	}
	if numReport.MeanCosineSimilarity < 0.995 {
		t.Errorf("MeanCosineSimilarity = %.6f, want >= 0.995", numReport.MeanCosineSimilarity)
	}
	if !numReport.Uint4GemvBitExact || numReport.Vec8GemvMismatches != 0 || numReport.FusedGateUpMismatches != 0 {
		t.Errorf("uint4 GEMV / fused GateUp not bit-exact: vec8Mismatches=%d fusedMismatches=%d",
			numReport.Vec8GemvMismatches, numReport.FusedGateUpMismatches)
	}
	if numReport.DSparkAcceptanceRate <= 0.5 || numReport.EffectiveTokensPerVerifyStep <= 1.0 {
		t.Errorf("unexpected D-Spark acceptance rate=%.3f effectiveTokens=%.3f",
			numReport.DSparkAcceptanceRate, numReport.EffectiveTokensPerVerifyStep)
	}

	// Calibrate roofline model for parameterized extended AFMoE config across B in {1, 4, 8, 16}.
	extCfg := NewAfmoeExtendedConfig(32, 2048, 6144, 1024, 32, 4, "mxfp8")
	roofIn := DefaultAfmoeGB300RooflineInput(extCfg)
	roofIn.SpecAcceptanceRate = numReport.DSparkAcceptanceRate
	roofReport, err := CalibrateAfmoeRooflineModel(roofIn)
	if err != nil {
		t.Fatalf("CalibrateAfmoeRooflineModel failed: %v", err)
	}
	if roofReport.AchievedSOLPercent < 50.0 || roofReport.AchievedSOLPercent > 100.0 {
		t.Errorf("AchievedSOLPercent = %.2f%%, want in [50, 100]", roofReport.AchievedSOLPercent)
	}
	for _, b := range []int{1, 4, 8, 16} {
		proj, ok := roofReport.BatchProjectionMap[b]
		if !ok {
			t.Fatalf("missing batch size %d projection", b)
		}
		if proj.CalibratedSpeculativeTPOTMs <= 0 || proj.CalibratedSpeculativeTPOTMs >= proj.CalibratedVerifyStepMs {
			t.Errorf("batch %d: speculative TPOT %.3f ms should be positive and < verify step %.3f ms",
				b, proj.CalibratedSpeculativeTPOTMs, proj.CalibratedVerifyStepMs)
		}
		if proj.CalibratedTTFTMs <= 0 || proj.AggregateThroughputTokPerSec <= 0 {
			t.Errorf("batch %d: invalid TTFT %.3f ms or throughput %.1f tok/s",
				b, proj.CalibratedTTFTMs, proj.AggregateThroughputTokPerSec)
		}
	}
	if roofReport.BatchProjectionMap[16].AggregateThroughputTokPerSec <= roofReport.BatchProjectionMap[1].AggregateThroughputTokPerSec {
		t.Errorf("batch 16 aggregate throughput (%.1f) should exceed batch 1 (%.1f)",
			roofReport.BatchProjectionMap[16].AggregateThroughputTokPerSec,
			roofReport.BatchProjectionMap[1].AggregateThroughputTokPerSec)
	}
}
