package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// Realistic GB10 (GB20B / sm_121a) ncu --csv --page raw fixtures where
// dram__bytes.sum is absent/zero and LPDDR5x traffic comes from 32-byte L2
// lookup miss sectors (lts__t_sectors_srcunit_tex_lookup_miss.sum * 32).
const gb10UnfusedCSV = `==PROF== Connected to process 42101 (/tmp/rmsnorm-roofline)
==PROF== Profiling "residual_add_f32" - 0: 0%....50%....100% - 2 passes
==PROF== Profiling "rmsnorm_unfused_f32" - 1: 0%....50%....100% - 2 passes
"ID","Process ID","Kernel Name","Block Size","Grid Size","device__attribute_display_name","gpu__time_duration.sum","dram__bytes.sum","lts__t_sectors_srcunit_tex_lookup_miss.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active"
"","","","","","","ns","byte","sector","%","%"
"0","42101","residual_add_f32","(256, 1, 1)","(16384, 1, 1)","NVIDIA GB10","250,000","0","1,600,000","18.5","62.4"
"1","42101","rmsnorm_unfused_f32","(256, 1, 1)","(1024, 1, 1)","NVIDIA GB10","200,000","0","1,150,000","24.0","74.2"
`

const gb10FusedCSV = `==PROF== Connected to process 42102 (/tmp/rmsnorm-roofline)
==PROF== Profiling "fused_residual_rmsnorm_f32" - 0: 0%....50%....100% - 2 passes
"ID","Process ID","Kernel Name","Block Size","Grid Size","device__attribute_display_name","gpu__time_duration.sum","lts__t_sectors_srcunit_tex_lookup_miss.sum","sm__throughput.avg.pct_of_peak_sustained_elapsed","sm__warps_active.avg.pct_of_peak_sustained_active"
"","","","","","","us","sector","%","%"
"0","42102","fused_residual_rmsnorm_f32","(256, 1, 1)","(1024, 1, 1)","NVIDIA GB10","320.0","2,100,000","29.1","81.5"
`

const gb10PyTorchCSV = `==PROF== Connected to process 42103 (/usr/bin/python3)
==PROF== Profiling "vectorized_elementwise_kernel" - 0: 0%....50%....100% - 2 passes
==PROF== Profiling "rms_norm_kernel" - 1: 0%....50%....100% - 2 passes
"ID","Process ID","Kernel Name","Block Size","Grid Size","device__attribute_display_name","gpu__time_duration.sum","lts__t_sectors_srcunit_tex_lookup_miss.sum","sm__warps_active.avg.pct_of_peak_sustained_active"
"","","","","","","us","sector","%"
"0","42103","at::native::vectorized_elementwise_kernel<AddFunctor>","(128, 1, 1)","(32768, 1, 1)","NVIDIA GB10","260.0","1,620,000","61.0"
"1","42103","at::native::rms_norm_kernel","(256, 1, 1)","(1024, 1, 1)","NVIDIA GB10","240.0","1,280,000","68.0"
`

// Discrete GPU (NVIDIA H200) fixtures exercising dram__bytes.sum and
// dram__bytes_read.sum + dram__bytes_write.sum with scaled units.
const h200UnfusedCSV = `==PROF== Connected to process 55001
"ID","Kernel Name","Block Size","Grid Size","gpu__time_duration.sum","dram__bytes_read.sum","dram__bytes_write.sum"
"","","","","us","Mbyte","Mbyte"
"0","residual_add_f32","(256, 1, 1)","(16384, 1, 1)","25.0","33.55","16.78"
"1","rmsnorm_unfused_f32","(256, 1, 1)","(1024, 1, 1)","20.0","16.79","16.78"
`

const h200FusedCSV = `==PROF== Connected to process 55002
"ID","Kernel Name","Block Size","Grid Size","gpu__time_duration.sum","dram__bytes.sum"
"","","","","ns","byte"
"0","fused_residual_rmsnorm_f32","(256, 1, 1)","(1024, 1, 1)","30,000","67,125,248"
`

func TestParseAndCompareGB10ThreeArms(t *testing.T) {
	unfused, err := ParseNCUArm(strings.NewReader(gb10UnfusedCSV), "unfused-cuda", nil, 1)
	if err != nil {
		t.Fatalf("ParseNCUArm(unfused): %v", err)
	}
	fused, err := ParseNCUArm(strings.NewReader(gb10FusedCSV), "fused-cuda", nil, 1)
	if err != nil {
		t.Fatalf("ParseNCUArm(fused): %v", err)
	}
	pytorch, err := ParseNCUArm(strings.NewReader(gb10PyTorchCSV), "pytorch", nil, 1)
	if err != nil {
		t.Fatalf("ParseNCUArm(pytorch): %v", err)
	}

	// Verify GB10 L2 sector miss * 32 fallback provenance & exact totals.
	const wantL2Src = "lts__t_sectors_srcunit_tex_lookup_miss.sum*32"
	for _, arm := range []*NCUArmMeasurement{unfused, fused, pytorch} {
		if arm.BytesSource != wantL2Src {
			t.Errorf("%s BytesSource = %q, want %q", arm.ArmName, arm.BytesSource, wantL2Src)
		}
		if arm.DeviceName != "NVIDIA GB10" {
			t.Errorf("%s DeviceName = %q, want NVIDIA GB10", arm.ArmName, arm.DeviceName)
		}
	}
	if unfused.LaunchCount != 2 || unfused.DurationNsPerIter != 450000 {
		t.Fatalf("unfused = %+v, want 2 launches, 450000 ns", unfused)
	}
	wantUnfusedBytes := float64(1600000+1150000) * 32.0 // 88,000,000 B
	if unfused.BytesPerIter != wantUnfusedBytes {
		t.Fatalf("unfused BytesPerIter = %v, want %v", unfused.BytesPerIter, wantUnfusedBytes)
	}
	if fused.LaunchCount != 1 || fused.DurationNsPerIter != 320000 {
		t.Fatalf("fused = %+v, want 1 launch, 320000 ns", fused)
	}
	wantFusedBytes := 2100000.0 * 32.0 // 67,200,000 B
	if fused.BytesPerIter != wantFusedBytes {
		t.Fatalf("fused BytesPerIter = %v, want %v", fused.BytesPerIter, wantFusedBytes)
	}

	shape := attn.ResidualRMSNormShape{Rows: 1024, Hidden: 4096, Eps: 1e-5}
	comp, err := CompareRoofline(CompareConfig{
		Shape:     shape,
		BF16Out:   false,
		Arch:      "sm_121a",
		Residency: obsmodel.DeviceResident,
	}, unfused, fused, pytorch)
	if err != nil {
		t.Fatalf("CompareRoofline: %v", err)
	}
	if comp.Ceiling.PeakMemoryGBps != 239.6 {
		t.Fatalf("Ceiling.PeakMemoryGBps = %v, want 239.6", comp.Ceiling.PeakMemoryGBps)
	}
	if len(comp.Arms) != 3 {
		t.Fatalf("len(Arms) = %d, want 3", len(comp.Arms))
	}

	// Verify exact GB/s and % of 239.6 GB/s ceiling for fused arm.
	fusedRep := comp.Arms[1]
	wantFusedGBps := 67200000.0 / 320000.0 // 210.0 GB/s
	if math.Abs(fusedRep.AchievedGBps-wantFusedGBps) > 1e-9 {
		t.Errorf("fused AchievedGBps = %v, want %v", fusedRep.AchievedGBps, wantFusedGBps)
	}
	wantFusedPct := 100.0 * wantFusedGBps / 239.6
	if math.Abs(fusedRep.CeilingPct-wantFusedPct) > 1e-9 {
		t.Errorf("fused CeilingPct = %v, want %v", fusedRep.CeilingPct, wantFusedPct)
	}
	if fusedRep.Classification != obsmodel.ClassMemoryBound {
		t.Errorf("fused Classification = %q, want %q", fusedRep.Classification, obsmodel.ClassMemoryBound)
	}
	if fusedRep.CeilingProvenance != obsmodel.Measured {
		t.Errorf("fused CeilingProvenance = %q, want %q", fusedRep.CeilingProvenance, obsmodel.Measured)
	}

	// Verify speedup verdicts.
	wantSpeedup := 450000.0 / 320000.0 // 1.40625x
	if math.Abs(comp.FusedVsUnfusedSpeedup-wantSpeedup) > 1e-9 {
		t.Errorf("FusedVsUnfusedSpeedup = %v, want %v", comp.FusedVsUnfusedSpeedup, wantSpeedup)
	}
	if !comp.FusedFasterThanUnfused {
		t.Error("FusedFasterThanUnfused = false, want true")
	}
	if comp.FusedVsPyTorchSpeedup == nil || math.Abs(*comp.FusedVsPyTorchSpeedup-500000.0/320000.0) > 1e-9 {
		t.Errorf("FusedVsPyTorchSpeedup = %v, want 1.5625", comp.FusedVsPyTorchSpeedup)
	}
	if comp.FusedFasterThanPyTorch == nil || !*comp.FusedFasterThanPyTorch {
		t.Error("FusedFasterThanPyTorch != true")
	}

	// Verify Markdown and JSON outputs carry explicit evidence tags.
	md := RenderMarkdown(comp)
	for _, want := range []string{"[MEASURED]", "[DERIVED]", "[GENERATED]", "239.6 GB/s", wantL2Src, "fused-cuda", "pytorch"} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
	js, err := RenderJSON(comp)
	if err != nil {
		t.Fatalf("RenderJSON: %v", err)
	}
	var decoded RooflineComparison
	if err := json.Unmarshal(js, &decoded); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if len(decoded.Arms) != 3 || decoded.Ceiling.PeakMemoryGBps != 239.6 {
		t.Fatalf("round-tripped JSON mismatch: %+v", decoded)
	}
}

func TestParseAndCompareDiscreteGPUH200(t *testing.T) {
	unfused, err := ParseNCUArm(strings.NewReader(h200UnfusedCSV), "unfused-cuda", nil, 1)
	if err != nil {
		t.Fatalf("ParseNCUArm(h200 unfused): %v", err)
	}
	fused, err := ParseNCUArm(strings.NewReader(h200FusedCSV), "fused-cuda", nil, 1)
	if err != nil {
		t.Fatalf("ParseNCUArm(h200 fused): %v", err)
	}
	if unfused.BytesSource != "dram__bytes_read.sum+dram__bytes_write.sum" {
		t.Errorf("h200 unfused BytesSource = %q", unfused.BytesSource)
	}
	if fused.BytesSource != "dram__bytes.sum" {
		t.Errorf("h200 fused BytesSource = %q", fused.BytesSource)
	}
	comp, err := CompareRoofline(CompareConfig{
		Shape:     attn.ResidualRMSNormShape{Rows: 1024, Hidden: 4096, Eps: 1e-5},
		Arch:      "NVIDIA H200",
		Residency: obsmodel.DeviceResident,
	}, unfused, fused, nil)
	if err != nil {
		t.Fatalf("CompareRoofline(H200): %v", err)
	}
	if comp.Ceiling.PeakMemoryGBps != 2740.48 {
		t.Errorf("H200 ceiling = %v, want 2740.48", comp.Ceiling.PeakMemoryGBps)
	}
	if math.Abs(comp.FusedVsUnfusedSpeedup-1.5) > 1e-9 {
		t.Errorf("H200 speedup = %v, want 1.5", comp.FusedVsUnfusedSpeedup)
	}
}

func TestParseNCUArmNegativeControls(t *testing.T) {
	cases := []struct {
		name    string
		csv     string
		wantSub string
	}{
		{
			name: "ERR_NVGPUCTRPERM_before_header",
			csv: "==PROF== Connected to process 1\n" +
				"==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters.\n" +
				"\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\"\n\"\",\"\",\"ns\",\"byte\"\n",
			wantSub: "ERR_NVGPUCTRPERM",
		},
		{
			name: "ERROR_after_header",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\"\n" +
				"\"\",\"\",\"ns\",\"byte\"\n" +
				"\"0\",\"fused_residual_rmsnorm_f32\",\"1000\",\"1024\"\n" +
				"==ERROR== Target application terminated before profiling completed\n",
			wantSub: "ncu reported an error",
		},
		{
			name: "empty_table_zero_launches",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\"\n" +
				"\"\",\"\",\"ns\",\"byte\"\n",
			wantSub: "0 launches",
		},
		{
			name: "zero_duration_rejected",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\"\n" +
				"\"\",\"\",\"ns\",\"byte\"\n" +
				"\"0\",\"fused_residual_rmsnorm_f32\",\"0\",\"67108864\"\n",
			wantSub: "finite and positive",
		},
		{
			name: "na_duration_rejected",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\"\n" +
				"\"\",\"\",\"ns\",\"byte\"\n" +
				"\"0\",\"fused_residual_rmsnorm_f32\",\"n/a\",\"67108864\"\n",
			wantSub: "not a number",
		},
		{
			name: "missing_byte_counters_rejected",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"sm__inst_executed.sum\"\n" +
				"\"\",\"\",\"ns\",\"inst\"\n" +
				"\"0\",\"fused_residual_rmsnorm_f32\",\"10000\",\"50000\"\n",
			wantSub: "missing or non-positive DRAM/L2-miss byte counters",
		},
		{
			name: "all_zero_byte_counters_rejected",
			csv: "\"ID\",\"Kernel Name\",\"gpu__time_duration.sum\",\"dram__bytes.sum\",\"lts__t_sectors_srcunit_tex_lookup_miss.sum\"\n" +
				"\"\",\"\",\"ns\",\"byte\",\"sector\"\n" +
				"\"0\",\"fused_residual_rmsnorm_f32\",\"10000\",\"0\",\"0\"\n",
			wantSub: "missing or non-positive DRAM/L2-miss byte counters",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ParseNCUArm(strings.NewReader(tc.csv), "test-arm", nil, 1)
			if err == nil {
				t.Fatalf("ParseNCUArm succeeded unexpectedly with %+v, want error containing %q", got, tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("ParseNCUArm error = %q, want substring %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestCompareRooflineMutantsAndUnknownArch(t *testing.T) {
	unfused, err := ParseNCUArm(strings.NewReader(gb10UnfusedCSV), "unfused-cuda", nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	fused, err := ParseNCUArm(strings.NewReader(gb10FusedCSV), "fused-cuda", nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	shape := attn.ResidualRMSNormShape{Rows: 1024, Hidden: 4096, Eps: 1e-5}

	// Mutant: swap unfused and fused durations; verdict MUST flip to slower (<1.0x).
	swappedUnfused := *unfused
	swappedFused := *fused
	swappedUnfused.DurationNsPerIter, swappedFused.DurationNsPerIter = fused.DurationNsPerIter, unfused.DurationNsPerIter

	compMut, err := CompareRoofline(CompareConfig{
		Shape:     shape,
		Arch:      "sm_121a",
		Residency: obsmodel.DeviceResident,
	}, &swappedUnfused, &swappedFused, nil)
	if err != nil {
		t.Fatalf("CompareRoofline(swapped mutant): %v", err)
	}
	if compMut.FusedFasterThanUnfused {
		t.Fatalf("swapped-duration mutant failed to flip FusedFasterThanUnfused: %+v", compMut)
	}
	if !(compMut.FusedVsUnfusedSpeedup < 1.0) {
		t.Fatalf("swapped-duration mutant speedup = %v, want < 1.0", compMut.FusedVsUnfusedSpeedup)
	}

	// Unknown architecture MUST fail cleanly when no custom ceiling is provided.
	if _, err := CompareRoofline(CompareConfig{
		Shape:     shape,
		Arch:      "sm_999",
		Residency: obsmodel.DeviceResident,
	}, unfused, fused, nil); err == nil {
		t.Fatal("CompareRoofline accepted unknown arch sm_999 without custom ceiling")
	}

	// Explicit custom ceiling override works and marks provenance Unverified.
	compCustom, err := CompareRoofline(CompareConfig{
		Shape:             shape,
		Arch:              "sm_999",
		Residency:         obsmodel.DeviceResident,
		CustomCeilingGBps: 500.0,
	}, unfused, fused, nil)
	if err != nil {
		t.Fatalf("CompareRoofline(custom ceiling): %v", err)
	}
	if compCustom.Ceiling.MemoryProvenance != obsmodel.Unverified || compCustom.Ceiling.PeakMemoryGBps != 500.0 {
		t.Errorf("custom ceiling = %+v, want 500 GB/s Unverified", compCustom.Ceiling)
	}
}

func TestCLIEndToEndAnalyzeAndBenchRefusal(t *testing.T) {
	dir := t.TempDir()
	unfusedPath := filepath.Join(dir, "unfused.csv")
	fusedPath := filepath.Join(dir, "fused.csv")
	ptPath := filepath.Join(dir, "pytorch.csv")
	if err := os.WriteFile(unfusedPath, []byte(gb10UnfusedCSV), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fusedPath, []byte(gb10FusedCSV), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(ptPath, []byte(gb10PyTorchCSV), 0o644); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	code := run([]string{
		"-mode", "analyze",
		"-ncu-unfused", unfusedPath,
		"-ncu-fused", fusedPath,
		"-ncu-pytorch", ptPath,
		"-rows", "1024",
		"-hidden", "4096",
		"-arch", "sm_121a",
		"-format", "both",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("CLI analyze exit=%d stderr=%s", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "ResidualAdd+RMSNorm Roofline Comparison") || !strings.Contains(out, `"fused_vs_unfused_speedup"`) {
		t.Fatalf("unexpected CLI analyze output:\n%s", out)
	}

	// Verify bench mode refuses cleanly on non-CUDA / unlocked hosts.
	_, err := RunBench(BenchConfig{
		Shape:  attn.ResidualRMSNormShape{Rows: 4, Hidden: 64, Eps: 1e-5},
		Arm:    "fused",
		Warmup: 0,
		Rounds: 1,
	})
	if err == nil {
		t.Fatal("RunBench succeeded unexpectedly without GPU/lock")
	}
	if !errors.Is(err, cuda.ErrHardwarePending) && !strings.Contains(err.Error(), "gpu-lock") {
		t.Fatalf("unexpected RunBench error: %v", err)
	}
}
