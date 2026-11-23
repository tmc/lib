package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func sampleMegakernelInput(name string, durationNs float64, attnDurNs uint64, dramBytes float64, smThroughputPct float64) KernelReportInput {
	trace := &iket.Trace{
		Meta:        &iket.Meta{Version: 1},
		StringTable: []string{"rmsnorm", "qkv_gemv", "rope", "gqa_attention", "swiglu_mlp"},
		LocationTable: []iket.Location{
			{SMID: 0, TPCID: 0, GPCID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
		},
		Launches: []iket.Launch{
			{
				ContextID:  1,
				GridID:     1,
				KernelName: name,
				GridDimX:   120,
				GridDimY:   1,
				GridDimZ:   1,
				BlockDimX:  256,
				BlockDimY:  1,
				BlockDimZ:  1,
				Ranges: []iket.Range{
					{RangeID: 0, RangeNameIdx: 0, RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: 0, EndTs: 4000, WarpLocIdxs: []int{0}},
					{RangeID: 1, RangeNameIdx: 1, RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: 4000, EndTs: 16000, WarpLocIdxs: []int{0}},
					{RangeID: 2, RangeNameIdx: 2, RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: 16000, EndTs: 18000, WarpLocIdxs: []int{0}},
					{RangeID: 3, RangeNameIdx: 3, RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: 18000, EndTs: 18000 + attnDurNs, WarpLocIdxs: []int{0}},
					{RangeID: 4, RangeNameIdx: 4, RangeScope: iket.ScopeIntraWarp, RangeType: iket.RangePushPop, StartTs: 18000 + attnDurNs, EndTs: 28000 + attnDurNs, WarpLocIdxs: []int{0}},
				},
			},
		},
	}
	dag, _ := iket.NewDAG("megakernel_decode")
	_ = dag.AddEdge("rmsnorm", "qkv_gemv", "norm_out", "smem")
	_ = dag.AddEdge("qkv_gemv", "rope", "qkv_proj", "reg")
	_ = dag.AddEdge("rope", "gqa_attention", "q_rot", "smem")
	_ = dag.AddEdge("gqa_attention", "swiglu_mlp", "attn_out", "smem")

	stageWork := map[string]diag.RegionWork{
		"rmsnorm":       {FLOPs: 1_600_000, Bytes: 800_000},
		"qkv_gemv":      {FLOPs: 120_000_000, Bytes: 2_500_000},
		"rope":          {FLOPs: 800_000, Bytes: 400_000},
		"gqa_attention": {FLOPs: 32_000_000, Bytes: 4_200_000},
		"swiglu_mlp":    {FLOPs: 240_000_000, Bytes: 2_100_000},
	}

	ptxWithLines := `.version 8.5
.target sm_89
.file 1 "serve.cu"
#line 42 "serve.cu"
ld.global.v4.u32 {%r1, %r2, %r3, %r4}, [%rd1];
#line 58 "serve.cu"
bar.sync 0;
#line 74 "serve.cu"
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1, %f2, %f3, %f4}, {%r5, %r6}, {%r7}, {%f1, %f2, %f3, %f4};
#line 91 "serve.cu"
ex2.approx.ftz.f32 %f5, %f1;
`

	return KernelReportInput{
		KernelName: name,
		DeviceName: "NVIDIA L4",
		Arch:       "sm_89",
		Residency:  diag.DeviceResident,
		Precision:  diag.BF16Tensor,
		FLOPs:      3.944e8,
		DurationNs: durationNs,
		RangeResults: []cuptix.RangeMetric{
			{Name: "gpu__time_duration.sum", Value: durationNs},
			{Name: "dram__bytes_read.sum", Value: dramBytes * 0.85},
			{Name: "dram__bytes_write.sum", Value: dramBytes * 0.15},
			{Name: "dram__bytes.sum", Value: dramBytes},
			{Name: "lts__t_sectors.sum", Value: (dramBytes * 1.6) / 32.0},
			{Name: "lts__t_sector_hit_rate.pct", Value: 72.5},
			{Name: "l1tex__t_bytes.sum", Value: dramBytes * 2.4},
			{Name: "sm__throughput.avg.pct_of_peak_sustained_elapsed", Value: smThroughputPct},
			{Name: "sm__warps_active.avg.pct_of_peak_sustained_active", Value: 54.0},
			{Name: "sm__maximum_warps_per_active_cycle_pct", Value: 66.67},
			{Name: "sm__inst_executed.sum", Value: 128000},
			{Name: "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct", Value: 96.5},
			{Name: "smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct", Value: 100.0},
		},
		PCSamples: []cuptix.SASSMetric{
			{
				PC:           0x0010,
				KernelName:   name,
				TotalSamples: 480,
				StallSamples: 480,
				Stalls: []cuptix.PipelineStall{
					{Name: "stall_long_scoreboard", Samples: 480},
				},
			},
			{
				PC:           0x0020,
				KernelName:   name,
				TotalSamples: 220,
				StallSamples: 220,
				Stalls: []cuptix.PipelineStall{
					{Name: "stall_barrier", Samples: 220},
				},
			},
			{
				PC:           0x0030,
				KernelName:   name,
				TotalSamples: 210,
				Selected:     50,
				StallSamples: 160,
				Stalls: []cuptix.PipelineStall{
					{Name: "stall_math_pipe_throttle", Samples: 160},
				},
			},
			{
				PC:           0x0040,
				KernelName:   name,
				TotalSamples: 90,
				StallSamples: 90,
				Stalls: []cuptix.PipelineStall{
					{Name: "stall_mio_throttle", Samples: 90},
				},
			},
		},
		RequirePCSamples: true,
		SASSRecords: []cuptix.SASSRecord{
			{
				FunctionName: name,
				PCOffset:     0x0010,
				Values: []cuptix.InstanceValue{
					{MetricID: 1, Value: 48000},
					{MetricID: 2, Value: 1536000},
					{MetricID: 3, Value: 0},
					{MetricID: 4, Value: 192000},
				},
			},
			{
				FunctionName: name,
				PCOffset:     0x0020,
				Values: []cuptix.InstanceValue{
					{MetricID: 1, Value: 16000},
					{MetricID: 2, Value: 512000},
					{MetricID: 3, Value: 0},
					{MetricID: 4, Value: 0},
				},
			},
			{
				FunctionName: name,
				PCOffset:     0x0030,
				Values: []cuptix.InstanceValue{
					{MetricID: 1, Value: 44000},
					{MetricID: 2, Value: 1408000},
					{MetricID: 3, Value: 0},
					{MetricID: 4, Value: 0},
				},
			},
			{
				FunctionName: name,
				PCOffset:     0x0040,
				Values: []cuptix.InstanceValue{
					{MetricID: 1, Value: 20000},
					{MetricID: 2, Value: 640000},
					{MetricID: 3, Value: 32000},
					{MetricID: 4, Value: 40000},
				},
			},
		},
		SourceLines: map[int]SourceLineRef{
			0x0010: {File: "serve.cu", Line: 42, PTXLine: 5, Mnemonic: "LDG.E.128"},
			0x0020: {File: "serve.cu", Line: 58, PTXLine: 7, Mnemonic: "BAR.SYNC"},
			0x0030: {File: "serve.cu", Line: 74, PTXLine: 9, Mnemonic: "HMMA.16816.F32.BF16"},
			0x0040: {File: "serve.cu", Line: 91, PTXLine: 11, Mnemonic: "MUFU.EX2"},
		},
		PTXSource: ptxWithLines,
		OccupancyConfig: &OccupancyLaunchConfig{
			BlockSize:           256,
			GridSize:            120,
			RegistersPerThread:  64,
			StaticSharedBytes:   16384,
			DynamicSharedBytes:  8192,
			MaxWarpsPerSM:       48,
			MaxBlocksPerSM:      24,
			MaxRegistersPerSM:   65536,
			MaxSharedBytesPerSM: 102400,
		},
		IKETTrace:     trace,
		IKETDAG:       dag,
		IKETStageWork: stageWork,
	}
}

func TestKernelReportSections(t *testing.T) {
	in := sampleMegakernelInput("ServeMegakernelDecode", 50000, 22000, 1.0e7, 28.5)
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatalf("BuildKernelReport failed: %v", err)
	}

	// Section 1: Speed of Light (SoL)
	if rep.SoL.DurationNs != 50000 {
		t.Fatalf("SoL.DurationNs = %v, want 50000", rep.SoL.DurationNs)
	}
	if math.Abs(rep.SoL.DRAMBandwidthGBps-200.0) > 1e-6 {
		t.Fatalf("SoL.DRAMBandwidthGBps = %v, want 200.0", rep.SoL.DRAMBandwidthGBps)
	}
	if rep.SoL.Classification != diag.ClassMemoryBound {
		t.Fatalf("SoL.Classification = %q, want %q", rep.SoL.Classification, diag.ClassMemoryBound)
	}
	if rep.SoL.CeilingPeakTFLOPS != 80.08 {
		t.Fatalf("SoL.CeilingPeakTFLOPS = %v, want 80.08 (L4 BF16Tensor ceiling)", rep.SoL.CeilingPeakTFLOPS)
	}
	if rep.SoL.L2BandwidthGBps <= rep.SoL.DRAMBandwidthGBps {
		t.Fatalf("SoL.L2BandwidthGBps (%v) should exceed DRAMBandwidthGBps (%v)", rep.SoL.L2BandwidthGBps, rep.SoL.DRAMBandwidthGBps)
	}

	// Verify compute_bound and above_ceiling classifications as well.
	computeIn := sampleMegakernelInput("TiledBF16GEMM", 50000, 22000, 1.0e6, 78.0)
	computeIn.DeviceName = "NVIDIA GB10"
	computeIn.Arch = "sm_121a"
	computeIn.FLOPs = 3.5e9 // 70 TFLOP/s vs 20 GB/s on GB10 (88.46 TFLOP/s BF16Tensor ceiling)
	computeRep, err := BuildKernelReport(computeIn)
	if err != nil {
		t.Fatalf("BuildKernelReport(compute_bound) failed: %v", err)
	}
	if computeRep.SoL.Classification != diag.ClassComputeBound {
		t.Fatalf("computeRep.SoL.Classification = %q, want %q", computeRep.SoL.Classification, diag.ClassComputeBound)
	}

	aboveIn := sampleMegakernelInput("ImpossibleKernel", 1000, 500, 5.0e5, 99.0)
	aboveRep, err := BuildKernelReport(aboveIn)
	if err != nil {
		t.Fatalf("BuildKernelReport(above_ceiling) failed: %v", err)
	}
	if aboveRep.SoL.Classification != diag.ClassAboveCeiling {
		t.Fatalf("aboveRep.SoL.Classification = %q, want %q", aboveRep.SoL.Classification, diag.ClassAboveCeiling)
	}

	// Section 2: Memory Workload Analysis
	if rep.MemoryWorkload.HBMTotalBytes != 1.0e7 {
		t.Fatalf("MemoryWorkload.HBMTotalBytes = %v, want 1.0e7", rep.MemoryWorkload.HBMTotalBytes)
	}
	if rep.MemoryWorkload.L2HitRatePct != 72.5 {
		t.Fatalf("MemoryWorkload.L2HitRatePct = %v, want 72.5", rep.MemoryWorkload.L2HitRatePct)
	}
	if rep.MemoryWorkload.GlobalLoadEfficiencyPct != 96.5 || rep.MemoryWorkload.GlobalStoreEfficiencyPct != 100.0 {
		t.Fatalf("MemoryWorkload efficiencies = (%v, %v), want (96.5, 100.0)",
			rep.MemoryWorkload.GlobalLoadEfficiencyPct, rep.MemoryWorkload.GlobalStoreEfficiencyPct)
	}

	// Section 3: Occupancy
	if rep.Occupancy.AchievedOccupancyPct != 54.0 {
		t.Fatalf("Occupancy.AchievedOccupancyPct = %v, want 54.0", rep.Occupancy.AchievedOccupancyPct)
	}
	if rep.Occupancy.Limiter != "registers" {
		t.Fatalf("Occupancy.Limiter = %q, want %q", rep.Occupancy.Limiter, "registers")
	}
	if rep.Occupancy.RegisterLimitWarps != 32 {
		t.Fatalf("Occupancy.RegisterLimitWarps = %d, want 32", rep.Occupancy.RegisterLimitWarps)
	}

	// Section 4: Warp State & Stall Reasons
	if rep.WarpStalls.TotalSamples != 1000 || rep.WarpStalls.StallSamples != 950 || rep.WarpStalls.SelectedSamples != 50 {
		t.Fatalf("WarpStalls counts = (%d, %d, %d), want (1000, 950, 50)",
			rep.WarpStalls.TotalSamples, rep.WarpStalls.StallSamples, rep.WarpStalls.SelectedSamples)
	}
	if rep.WarpStalls.DominantStall != "stall_long_scoreboard" {
		t.Fatalf("WarpStalls.DominantStall = %q, want stall_long_scoreboard", rep.WarpStalls.DominantStall)
	}
	wantReasons := []string{
		"stall_long_scoreboard",
		"stall_barrier",
		"stall_math_pipe_throttle",
		"stall_mio_throttle",
		"selected",
	}
	if len(rep.WarpStalls.Reasons) != len(wantReasons) {
		t.Fatalf("len(WarpStalls.Reasons) = %d, want %d", len(rep.WarpStalls.Reasons), len(wantReasons))
	}
	for i, want := range wantReasons {
		if rep.WarpStalls.Reasons[i].Reason != want {
			t.Fatalf("WarpStalls.Reasons[%d].Reason = %q, want %q", i, rep.WarpStalls.Reasons[i].Reason, want)
		}
	}

	// Section 5: Source / PTX / SASS Line Attribution
	if rep.SourceAttribution.AttributedPCSamples != 1000 || rep.SourceAttribution.TotalSASSInstructions != 4 {
		t.Fatalf("SourceAttribution totals = (%d samples, %d sass inst), want (1000, 4)",
			rep.SourceAttribution.AttributedPCSamples, rep.SourceAttribution.TotalSASSInstructions)
	}
	if len(rep.SourceAttribution.Hotspots) != 4 {
		t.Fatalf("len(SourceAttribution.Hotspots) = %d, want 4", len(rep.SourceAttribution.Hotspots))
	}
	topHotspot := rep.SourceAttribution.Hotspots[0]
	if topHotspot.File != "serve.cu" || topHotspot.Line != 42 || topHotspot.PCSamples != 480 || topHotspot.DominantStall != "stall_long_scoreboard" {
		t.Fatalf("topHotspot = %+v, want serve.cu:42 with 480 samples and stall_long_scoreboard", topHotspot)
	}

	// Section 6: Beyond ncu — In-Kernel IKET Stages
	if len(rep.IKETStages.Stages) != 5 {
		t.Fatalf("len(IKETStages.Stages) = %d, want 5", len(rep.IKETStages.Stages))
	}
	if rep.IKETStages.CriticalPathDurationNs != 50000 {
		t.Fatalf("IKETStages.CriticalPathDurationNs = %d, want 50000", rep.IKETStages.CriticalPathDurationNs)
	}
	if rep.IKETStages.BottleneckStageName != "gqa_attention" {
		t.Fatalf("IKETStages.BottleneckStageName = %q, want gqa_attention",
			rep.IKETStages.BottleneckStageName)
	}

	// Verify text rendering includes all 6 section headers.
	var textBuf bytes.Buffer
	if err := rep.WriteText(&textBuf); err != nil {
		t.Fatalf("rep.WriteText failed: %v", err)
	}
	rendered := textBuf.String()
	for _, wantHeader := range []string{
		"== 1. Speed of Light (SoL) ==",
		"== 2. Memory Workload Analysis ==",
		"== 3. Occupancy ==",
		"== 4. Warp State & Stall Reasons ==",
		"== 5. Source / PTX / SASS Line Attribution ==",
		"== 6. Beyond ncu: In-Kernel IKET Stages ==",
		"serve.cu:42",
		"gqa_attention",
	} {
		if !strings.Contains(rendered, wantHeader) {
			t.Fatalf("WriteText output missing %q:\n%s", wantHeader, rendered)
		}
	}

	// Blind-collector control 1: zero range counters must fail with ErrIncompleteKernelReport.
	blindRange := in
	blindRange.DurationNs = 0
	blindRange.Counters = nil
	blindRange.RangeResults = []cuptix.RangeMetric{
		{Name: "gpu__time_duration.sum", Value: 0},
		{Name: "dram__bytes.sum", Value: 0},
	}
	if _, err := BuildKernelReport(blindRange); !errors.Is(err, ErrIncompleteKernelReport) {
		t.Fatalf("BuildKernelReport(blind range counters) error = %v, want %v", err, ErrIncompleteKernelReport)
	}

	// Blind-collector control 2: zero PC samples when requested must fail with ErrIncompleteKernelReport.
	blindPC := in
	blindPC.PCSamples = []cuptix.SASSMetric{
		{
			PC:         0x0010,
			KernelName: "ServeMegakernelDecode",
			Stalls: []cuptix.PipelineStall{
				{Name: "stall_long_scoreboard", Samples: 0},
			},
		},
	}
	if _, err := BuildKernelReport(blindPC); !errors.Is(err, ErrIncompleteKernelReport) {
		t.Fatalf("BuildKernelReport(blind PC sampling) error = %v, want %v", err, ErrIncompleteKernelReport)
	}
}

func TestKernelReportDiff(t *testing.T) {
	baseIn := sampleMegakernelInput("ServeMegakernel_candA", 50000, 22000, 1.0e7, 28.5)
	candIn := sampleMegakernelInput("ServeMegakernel_candB", 38000, 10000, 7.6e6, 37.5)

	baseRep, err := BuildKernelReport(baseIn)
	if err != nil {
		t.Fatalf("BuildKernelReport(base) failed: %v", err)
	}
	candRep, err := BuildKernelReport(candIn)
	if err != nil {
		t.Fatalf("BuildKernelReport(cand) failed: %v", err)
	}

	diff, err := DiffKernelReports(baseRep, candRep, candIn.IKETDAG)
	if err != nil {
		t.Fatalf("DiffKernelReports failed: %v", err)
	}

	if diff.DurationDeltaNs != -12000 {
		t.Fatalf("diff.DurationDeltaNs = %v, want -12000", diff.DurationDeltaNs)
	}
	wantSpeedup := 50000.0 / 38000.0
	if math.Abs(diff.SpeedupX-wantSpeedup) > 1e-6 {
		t.Fatalf("diff.SpeedupX = %v, want %v", diff.SpeedupX, wantSpeedup)
	}
	if diff.CriticalPathDeltaNs != -12000 {
		t.Fatalf("diff.CriticalPathDeltaNs = %d, want -12000", diff.CriticalPathDeltaNs)
	}
	if len(diff.SectionDeltas) < 10 {
		t.Fatalf("len(diff.SectionDeltas) = %d, want >= 10", len(diff.SectionDeltas))
	}
	if len(diff.StageDeltas) != 5 {
		t.Fatalf("len(diff.StageDeltas) = %d, want 5", len(diff.StageDeltas))
	}

	// Stage "gqa_attention" shrank from 22000 ns to 10000 ns (2.20x speedup).
	var attnDelta *IKETStageDelta
	for i := range diff.StageDeltas {
		if diff.StageDeltas[i].Name == "gqa_attention" {
			attnDelta = &diff.StageDeltas[i]
			break
		}
	}
	if attnDelta == nil {
		t.Fatal("missing gqa_attention in diff.StageDeltas")
	}
	if attnDelta.DeltaDurationNs != -12000 || math.Abs(attnDelta.SpeedupX-2.2) > 1e-6 {
		t.Fatalf("gqa_attention delta = %+v, want DeltaDurationNs=-12000 and SpeedupX=2.2", *attnDelta)
	}

	// Test CLI invocation for both single-kernel report and -diff (text and JSON).
	tmpDir := t.TempDir()
	basePath := filepath.Join(tmpDir, "base.json")
	candPath := filepath.Join(tmpDir, "cand.json")

	baseBytes, err := json.MarshalIndent(baseIn, "", "  ")
	if err != nil {
		t.Fatalf("marshal baseIn: %v", err)
	}
	candBytes, err := json.MarshalIndent(candIn, "", "  ")
	if err != nil {
		t.Fatalf("marshal candIn: %v", err)
	}
	if err := os.WriteFile(basePath, baseBytes, 0600); err != nil {
		t.Fatalf("write base.json: %v", err)
	}
	if err := os.WriteFile(candPath, candBytes, 0600); err != nil {
		t.Fatalf("write cand.json: %v", err)
	}

	var singleOut bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-json", candPath}, &singleOut); err != nil {
		t.Fatalf("runKernelCLI(single -json) failed: %v", err)
	}
	var decodedRep KernelProfileReport
	if err := json.Unmarshal(singleOut.Bytes(), &decodedRep); err != nil {
		t.Fatalf("unmarshal single JSON report: %v", err)
	}
	if decodedRep.KernelName != "ServeMegakernel_candB" {
		t.Fatalf("decodedRep.KernelName = %q, want ServeMegakernel_candB", decodedRep.KernelName)
	}

	var diffTextOut bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-diff", basePath, candPath}, &diffTextOut); err != nil {
		t.Fatalf("runKernelCLI(-diff text) failed: %v", err)
	}
	if !strings.Contains(diffTextOut.String(), "== In-Kernel IKET Stage Deltas ==") ||
		!strings.Contains(diffTextOut.String(), "gqa_attention") {
		t.Fatalf("diff text output missing stage deltas:\n%s", diffTextOut.String())
	}

	var diffJSONOut bytes.Buffer
	if err := runKernelCLI([]string{"kernel", "-json", "-diff", basePath, candPath}, &diffJSONOut); err != nil {
		t.Fatalf("runKernelCLI(-json -diff) failed: %v", err)
	}
	var decodedDiff KernelCandidateDiff
	if err := json.Unmarshal(diffJSONOut.Bytes(), &decodedDiff); err != nil {
		t.Fatalf("unmarshal diff JSON: %v", err)
	}
	if decodedDiff.CriticalPathDeltaNs != -12000 {
		t.Fatalf("decodedDiff.CriticalPathDeltaNs = %d, want -12000", decodedDiff.CriticalPathDeltaNs)
	}
}

// minimalKernelInput is the smallest input BuildKernelReport accepts: a
// duration and one nonzero counter.
func minimalKernelInput(name string) KernelReportInput {
	return KernelReportInput{
		KernelName: name,
		DeviceName: "NVIDIA L4",
		Arch:       "sm_89",
		DurationNs: 10000,
		Counters:   map[string]float64{"dram__bytes.sum": 1e6},
	}
}

func TestKernelReportCacheTraffic(t *testing.T) {
	const (
		l2Bytes     = "lts__t_bytes.sum"
		l2Sectors   = "lts__t_sectors.sum"
		l1Bytes     = "l1tex__t_bytes.sum"
		l2Metric    = "memory_workload.l2_traffic_bytes"
		l2Bandwidth = "speed_of_light.l2_bandwidth_gbps"
		l1Metric    = "memory_workload.l1_shared_traffic_bytes"
	)
	record := func(values ...uint64) cuptix.SASSRecord {
		rec := cuptix.SASSRecord{FunctionName: "K"}
		for i, value := range values {
			rec.Values = append(rec.Values, cuptix.InstanceValue{MetricID: uint64(i + 1), Value: value})
		}
		return rec
	}
	for _, tt := range []struct {
		name           string
		counters       map[string]float64
		sass           []cuptix.SASSRecord
		l2, l1         float64
		haveL2, haveL1 bool
	}{
		{
			name:     "explicit_zero",
			counters: map[string]float64{l2Bytes: 0, l2Sectors: 7, l1Bytes: 0},
			sass:     []cuptix.SASSRecord{record(20, 640, 0, 4)},
			haveL2:   true, haveL1: true,
		},
		{
			name:     "derived",
			counters: map[string]float64{l2Bytes: math.NaN(), l2Sectors: 7, l1Bytes: -1},
			sass:     []cuptix.SASSRecord{record(20, 640, 0, 4), record(20, 640, 0, 2)},
			l2:       224, l1: 192, haveL2: true, haveL1: true,
		},
		{
			name:     "derived_zero",
			counters: map[string]float64{l2Sectors: 0},
			sass:     []cuptix.SASSRecord{record(20, 640, 0, 0)},
			haveL2:   true, haveL1: true,
		},
		{
			name:     "unavailable",
			counters: map[string]float64{l2Bytes: -1, l2Sectors: math.Inf(1), l1Bytes: math.NaN()},
			sass:     []cuptix.SASSRecord{record(20, 640, 0)},
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			maps.Copy(in.Counters, tt.counters)
			in.SASSRecords = tt.sass
			report, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			if got, ok := report.MemoryWorkload.L2TrafficBytes, report.Has(l2Metric); got != tt.l2 || ok != tt.haveL2 {
				t.Errorf("L2 traffic = %g, %t; want %g, %t", got, ok, tt.l2, tt.haveL2)
			}
			if got, ok := report.SoL.L2BandwidthGBps, report.Has(l2Bandwidth); got != tt.l2/in.DurationNs || ok != tt.haveL2 {
				t.Errorf("L2 bandwidth = %g, %t; want %g, %t", got, ok, tt.l2/in.DurationNs, tt.haveL2)
			}
			if got, ok := report.MemoryWorkload.L1SharedTrafficBytes, report.Has(l1Metric); got != tt.l1 || ok != tt.haveL1 {
				t.Errorf("L1/shared traffic = %g, %t; want %g, %t", got, ok, tt.l1, tt.haveL1)
			}
		})
	}
}

func TestKernelReportSourceAttributionDomains(t *testing.T) {
	// Generated line 16 of this PTX is an instruction at foo.cu:99, and 16
	// is also the SASS PC 0x10. The two numbers are in different domains.
	ptx := strings.Repeat("// pad\n", 13) + ".file 1 \"foo.cu\"\n.loc 1 99 0\nadd.s32 %r1, %r2, %r3;\nmul.lo.s32 %r4, %r1, %r1;\n"
	samples := func(pcs ...uint64) []cuptix.SASSMetric {
		var out []cuptix.SASSMetric
		for _, pc := range pcs {
			out = append(out, cuptix.SASSMetric{PC: pc, TotalSamples: 10})
		}
		return out
	}
	tests := []struct {
		name             string
		pcs              []uint64
		sourceLines      map[int]SourceLineRef
		disasm           *sass.Function
		wantAttributed   uint64
		wantUnattributed uint64
		wantSource       map[uint64]string // PC -> "file:line", "" when unattributed
	}{
		{
			name:             "ptx line is not a pc",
			pcs:              []uint64{0x10},
			wantUnattributed: 10,
			wantSource:       map[uint64]string{0x10: ""},
		},
		{
			name: "ptx joined through disassembly",
			pcs:  []uint64{0x20},
			disasm: &sass.Function{Instructions: []sass.Instruction{
				{Address: 0x20, Opcode: "IADD3", PTXLine: 17},
			}},
			wantAttributed: 10,
			wantSource:     map[uint64]string{0x20: "foo.cu:99"},
		},
		{
			name:             "unmapped pc is unattributed",
			pcs:              []uint64{0x40, 0x50},
			sourceLines:      map[int]SourceLineRef{0x50: {File: "bar.cu", Line: 7}},
			wantAttributed:   10,
			wantUnattributed: 10,
			wantSource:       map[uint64]string{0x40: "", 0x50: "bar.cu:7"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			in.PCSamples = samples(tt.pcs...)
			in.PTXSource = ptx
			in.SourceLines = tt.sourceLines
			in.Disassembly = tt.disasm
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			sa := rep.SourceAttribution
			if sa.AttributedPCSamples != tt.wantAttributed || sa.UnattributedPCSamples != tt.wantUnattributed {
				t.Errorf("attributed, unattributed = %d, %d; want %d, %d", sa.AttributedPCSamples, sa.UnattributedPCSamples, tt.wantAttributed, tt.wantUnattributed)
			}
			if sa.AttributedPCSamples+sa.UnattributedPCSamples != sa.TotalPCSamples {
				t.Errorf("attributed %d + unattributed %d != total %d", sa.AttributedPCSamples, sa.UnattributedPCSamples, sa.TotalPCSamples)
			}
			wantPct := float64(tt.wantUnattributed) / float64(sa.TotalPCSamples) * 100
			if math.Abs(sa.UnattributedSamplePct-wantPct) > 1e-9 {
				t.Errorf("UnattributedSamplePct = %v, want %v", sa.UnattributedSamplePct, wantPct)
			}
			got := make(map[uint64]string)
			for _, h := range sa.Hotspots {
				src := ""
				if h.File != "" || h.Line != 0 {
					src = fmt.Sprintf("%s:%d", h.File, h.Line)
				}
				got[h.InstOffset] = src
			}
			if !maps.Equal(got, tt.wantSource) {
				t.Errorf("hotspot sources = %v, want %v", got, tt.wantSource)
			}
			var text bytes.Buffer
			if err := rep.WriteText(&text); err != nil {
				t.Fatal(err)
			}
			if tt.wantUnattributed > 0 && !strings.Contains(text.String(), "(unattributed)") {
				t.Errorf("text report does not mark the unattributed row:\n%s", text.String())
			}
		})
	}
}

func TestParseLineDirectivesLocDoesNotAdvance(t *testing.T) {
	ptx := ".file 1 \"a.cu\"\n.loc 1 5 0\nadd.s32 %r1, %r2, %r3;\nmul.lo.s32 %r4, %r1, %r1;\n#line 20 \"b.cu\"\nld.global.u32 %r5, [%rd1];\nst.global.u32 [%rd1], %r5;\n"
	got := ParseLineDirectives(ptx)
	want := map[int]string{3: "a.cu:5", 4: "a.cu:5", 6: "b.cu:20", 7: "b.cu:21"}
	for line, w := range want {
		ref := got[line]
		if s := fmt.Sprintf("%s:%d", ref.File, ref.Line); s != w {
			t.Errorf("PTX line %d = %s, want %s", line, s, w)
		}
	}
}

func TestKernelReportIKETWithoutDAG(t *testing.T) {
	// Stages sort by name, so gqa_attention (1000 ns) comes first; the
	// largest stage is qkv_gemv (12000 ns).
	in := sampleMegakernelInput("NoDAG", 50000, 1000, 1.0e7, 28.5)
	in.IKETDAG = nil
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatal(err)
	}
	st := rep.IKETStages
	if st.HasCriticalPath || st.CriticalPathDurationNs != 0 {
		t.Errorf("HasCriticalPath, CriticalPathDurationNs = %v, %d; want false, 0 without a DAG", st.HasCriticalPath, st.CriticalPathDurationNs)
	}
	if st.BottleneckStageName != "qkv_gemv" {
		t.Errorf("BottleneckStageName = %q, want qkv_gemv, the largest stage", st.BottleneckStageName)
	}
	for _, s := range st.Stages {
		if s.OnCriticalPath || s.CriticalPathSharePct != 0 {
			t.Errorf("stage %s: OnCriticalPath, CriticalPathSharePct = %v, %v; want false, 0 without a DAG", s.Name, s.OnCriticalPath, s.CriticalPathSharePct)
		}
	}
	var text bytes.Buffer
	if err := rep.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "unavailable (no stage DAG") {
		t.Errorf("text report does not say the critical path is unavailable:\n%s", text.String())
	}

	// A diff against a report with a critical path has no critical-path delta.
	baseRep, err := BuildKernelReport(sampleMegakernelInput("WithDAG", 50000, 22000, 1.0e7, 28.5))
	if err != nil {
		t.Fatal(err)
	}
	diff, err := DiffKernelReports(baseRep, rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	if diff.CriticalPathDeltaNs != 0 || diff.CriticalPathSpeedupX != 0 {
		t.Errorf("CriticalPathDeltaNs, CriticalPathSpeedupX = %d, %v; want 0, 0 when one side has no critical path", diff.CriticalPathDeltaNs, diff.CriticalPathSpeedupX)
	}
}

func TestKernelReportSectorEfficiency(t *testing.T) {
	const ld = "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld"
	tests := []struct {
		name     string
		counters map[string]float64
		want     float64
	}{
		{"pct", map[string]float64{ld + ".pct": 75}, 75},
		{"ratio is bytes per sector", map[string]float64{ld + ".ratio": 16}, 50},
		{"pct wins", map[string]float64{ld + ".pct": 25, ld + ".ratio": 32}, 25},
		{"absent", map[string]float64{}, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			maps.Copy(in.Counters, tt.counters)
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			if got := rep.MemoryWorkload.GlobalLoadEfficiencyPct; got != tt.want {
				t.Errorf("GlobalLoadEfficiencyPct = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestKernelReportFLOPsUnavailable(t *testing.T) {
	// SM throughput is 28.5% and DRAM throughput 200 GB/s of L4's 300:
	// memory bound by the measured throughputs, with no FLOP count.
	in := sampleMegakernelInput("NoFLOPs", 50000, 22000, 1.0e7, 28.5)
	in.FLOPs = 0
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []string{"speed_of_light.achieved_tflops", "speed_of_light.roofline_compute_pct", "speed_of_light.arithmetic_intensity"} {
		if rep.Has(m) {
			t.Errorf("Has(%q) = true without a FLOP count", m)
		}
	}
	if rep.SoL.AchievedTFLOPS != 0 || rep.SoL.RooflineComputePct != 0 || rep.SoL.ArithmeticIntensity != 0 {
		t.Errorf("AchievedTFLOPS, RooflineComputePct, ArithmeticIntensity = %v, %v, %v; want 0 without a FLOP count",
			rep.SoL.AchievedTFLOPS, rep.SoL.RooflineComputePct, rep.SoL.ArithmeticIntensity)
	}
	if rep.SoL.SMThroughputPct != 28.5 || !rep.Has("speed_of_light.sm_throughput_pct") {
		t.Errorf("SMThroughputPct = %v (has %v), want the measured 28.5", rep.SoL.SMThroughputPct, rep.Has("speed_of_light.sm_throughput_pct"))
	}
	if rep.SoL.Classification != diag.ClassMemoryBound {
		t.Errorf("Classification = %q, want %q from the measured throughputs", rep.SoL.Classification, diag.ClassMemoryBound)
	}
	var text bytes.Buffer
	if err := rep.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "achieved unavailable") {
		t.Errorf("text report does not say achieved FLOP/s is unavailable:\n%s", text.String())
	}

	// The diff leaves out what either side could not determine.
	base, err := BuildKernelReport(sampleMegakernelInput("WithFLOPs", 50000, 22000, 1.0e7, 28.5))
	if err != nil {
		t.Fatal(err)
	}
	diff, err := DiffKernelReports(base, rep, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range diff.SectionDeltas {
		if d.Metric == "roofline_compute_pct" {
			t.Errorf("diff has %s.%s delta %v, but the candidate has no FLOP count", d.Section, d.Metric, d.Delta)
		}
	}

	// SM throughput absent: neither it nor the classification is known.
	noSM := minimalKernelInput("NoSM")
	rep, err = BuildKernelReport(noSM)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Has("speed_of_light.sm_throughput_pct") || rep.Has("speed_of_light.classification") || rep.SoL.Classification != "" {
		t.Errorf("without SM throughput or FLOPs: Unavailable = %v, Classification = %q; want both unavailable", rep.Unavailable, rep.SoL.Classification)
	}

	// A FLOP count gives roofline compute, which is not SM throughput.
	noSM.FLOPs = 1e9
	rep, err = BuildKernelReport(noSM)
	if err != nil {
		t.Fatal(err)
	}
	if rep.SoL.RooflineComputePct <= 0 || rep.SoL.SMThroughputPct != 0 || rep.Has("speed_of_light.sm_throughput_pct") {
		t.Errorf("FLOPs without SM throughput: RooflineComputePct, SMThroughputPct = %v, %v (Unavailable %v); want >0, unavailable",
			rep.SoL.RooflineComputePct, rep.SoL.SMThroughputPct, rep.Unavailable)
	}
}

func TestKernelReportOccupancyLimits(t *testing.T) {
	launch := &OccupancyLaunchConfig{BlockSize: 256, RegistersPerThread: 64, StaticSharedBytes: 24576}
	tests := []struct {
		name            string
		arch            string
		cfg             *OccupancyLaunchConfig
		wantMaxWarps    int
		wantTheoretical float64 // 0: unavailable
		wantLimiter     string  // "": unavailable
	}{
		// 64 registers x 256 threads allow 4 blocks of 8 warps on either
		// arch; sm_90 has 64 warps per SM, sm_89 48.
		{name: "sm_90 table", arch: "sm_90", cfg: launch, wantMaxWarps: 64, wantTheoretical: 50, wantLimiter: "registers"},
		{name: "sm_89 table", arch: "sm_89", cfg: launch, wantMaxWarps: 48, wantTheoretical: 32.0 / 48 * 100, wantLimiter: "registers"},
		{name: "device overrides table", arch: "sm_90",
			cfg:          &OccupancyLaunchConfig{BlockSize: 256, RegistersPerThread: 64, StaticSharedBytes: 24576, MaxWarpsPerSM: 32},
			wantMaxWarps: 32, wantTheoretical: 100, wantLimiter: "warps_per_sm"},
		{name: "unknown arch", arch: "sm_999", cfg: launch},
		{name: "no launch config", arch: "sm_90", wantMaxWarps: 64},
		{name: "no register count", arch: "sm_90", cfg: &OccupancyLaunchConfig{BlockSize: 256}, wantMaxWarps: 64},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			in.Arch = tt.arch
			in.OccupancyConfig = tt.cfg
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			occ := rep.Occupancy
			if occ.MaxWarpsPerSM != tt.wantMaxWarps || rep.Has("occupancy.max_warps_per_sm") != (tt.wantMaxWarps > 0) {
				t.Errorf("MaxWarpsPerSM = %d (has %v), want %d", occ.MaxWarpsPerSM, rep.Has("occupancy.max_warps_per_sm"), tt.wantMaxWarps)
			}
			if math.Abs(occ.TheoreticalOccupancyPct-tt.wantTheoretical) > 1e-9 || rep.Has("occupancy.theoretical_occupancy_pct") != (tt.wantTheoretical > 0) {
				t.Errorf("TheoreticalOccupancyPct = %v (has %v), want %v", occ.TheoreticalOccupancyPct, rep.Has("occupancy.theoretical_occupancy_pct"), tt.wantTheoretical)
			}
			if occ.Limiter != tt.wantLimiter || rep.Has("occupancy.limiter") != (tt.wantLimiter != "") {
				t.Errorf("Limiter = %q (has %v), want %q", occ.Limiter, rep.Has("occupancy.limiter"), tt.wantLimiter)
			}
			if tt.wantTheoretical == 0 {
				return
			}
			// cudaoccupancy computes the same limits with its own code.
			if tt.cfg.MaxWarpsPerSM == 0 {
				want, err := sass.KernelResource{Registers: tt.cfg.RegistersPerThread, StaticSharedMem: tt.cfg.StaticSharedBytes}.Calculate(tt.arch, tt.cfg.BlockSize, 0)
				if err != nil {
					t.Fatal(err)
				}
				if got := int(math.Round(occ.TheoreticalActiveWarps)); got != want.TheoreticalWarps || occ.ActiveBlocksPerSM != want.ActiveBlocks {
					t.Errorf("theoretical warps, active blocks = %d, %d; cudaoccupancy says %d, %d", got, occ.ActiveBlocksPerSM, want.TheoreticalWarps, want.ActiveBlocks)
				}
			}
		})
	}

	// The text report says what it could not compute.
	in := minimalKernelInput("K")
	in.Arch = ""
	rep, err := BuildKernelReport(in)
	if err != nil {
		t.Fatal(err)
	}
	var text bytes.Buffer
	if err := rep.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !regexp.MustCompile(`Theoretical Occupancy:\s+unavailable`).MatchString(text.String()) {
		t.Errorf("text report does not say theoretical occupancy is unavailable:\n%s", text.String())
	}
}

func TestKernelReportCeilingSource(t *testing.T) {
	l4, err := diag.LookupDeviceCeiling("NVIDIA L4", diag.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	measured := &diag.Ceiling{
		Architecture: "sm_89", Residency: diag.DeviceResident,
		PeakTFLOPS: 10, PeakMemoryGBps: 100,
		ComputeProvenance: diag.Measured, MemoryProvenance: diag.Measured,
	}
	tests := []struct {
		name       string
		device     string
		arch       string
		ceiling    *diag.Ceiling
		wantPeak   float64 // 0: unavailable
		wantMemory float64
		wantSource string // prefix
	}{
		{name: "no device", wantSource: ""},
		{name: "unlisted device is not L4", device: "NVIDIA L40S", wantSource: ""},
		// sm_89 is the L4's, the L40S's and the RTX 4090's, so it names no
		// one ceiling: an unlisted sm_89 device is unknown.
		{name: "unlisted device is unknown", device: "NVIDIA L40S", arch: "sm_89", wantSource: ""},
		{name: "listed device", device: "NVIDIA L4", arch: "sm_89",
			wantPeak: l4.PeakTFLOPS, wantMemory: l4.PeakMemoryGBps, wantSource: "device table NVIDIA L4"},
		{name: "measured ceiling wins", device: "NVIDIA L4", arch: "sm_89", ceiling: measured,
			wantPeak: 10, wantMemory: 100, wantSource: "input (compute measured, memory measured)"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			in.DeviceName, in.Arch, in.Ceiling = tt.device, tt.arch, tt.ceiling
			in.Counters["sm__throughput.avg.pct_of_peak_sustained_elapsed"] = 40
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			sol := rep.SoL
			if sol.CeilingPeakTFLOPS != tt.wantPeak || sol.CeilingPeakMemoryGBps != tt.wantMemory {
				t.Errorf("ceiling = %v TFLOP/s, %v GB/s; want %v, %v", sol.CeilingPeakTFLOPS, sol.CeilingPeakMemoryGBps, tt.wantPeak, tt.wantMemory)
			}
			if !strings.HasPrefix(sol.CeilingSource, tt.wantSource) || (tt.wantSource == "") != (sol.CeilingSource == "") {
				t.Errorf("CeilingSource = %q, want prefix %q", sol.CeilingSource, tt.wantSource)
			}
			for _, m := range []string{"speed_of_light.ceiling_peak_tflops", "speed_of_light.ceiling_peak_memory_gbps", "speed_of_light.dram_throughput_pct", "speed_of_light.classification"} {
				if rep.Has(m) != (tt.wantPeak > 0) {
					t.Errorf("Has(%q) = %v, want %v", m, rep.Has(m), tt.wantPeak > 0)
				}
			}
		})
	}

	in := minimalKernelInput("K")
	in.Ceiling = &diag.Ceiling{Residency: diag.DeviceResident}
	if _, err := BuildKernelReport(in); err == nil {
		t.Error("BuildKernelReport accepted a ceiling with no peaks")
	}
}

func TestKernelReportMissingCounters(t *testing.T) {
	// The full sample measures everything the report shows.
	full, err := BuildKernelReport(sampleMegakernelInput("Full", 50000, 22000, 1.0e7, 28.5))
	if err != nil {
		t.Fatal(err)
	}
	if len(full.Unavailable) != 0 {
		t.Errorf("full sample: Unavailable = %v, want none", full.Unavailable)
	}

	tests := []struct {
		name     string
		counters map[string]float64
		noPC     bool
		noSASS   bool
		want     []string // unavailable
		notWant  []string // available
	}{
		{
			name:     "total only",
			counters: map[string]float64{"dram__bytes.sum": 1e6},
			want: []string{"memory_workload.hbm_read_bytes", "memory_workload.hbm_write_bytes",
				"memory_workload.l2_traffic_bytes", "speed_of_light.l2_bandwidth_gbps", "memory_workload.l2_hit_rate_pct",
				"memory_workload.global_load_efficiency_pct", "memory_workload.global_store_efficiency_pct"},
			notWant: []string{"memory_workload.hbm_total_bytes", "speed_of_light.dram_bandwidth_gbps", "memory_workload.l1_shared_traffic_bytes", "warp_stalls.executed_instructions"},
		},
		{
			name:     "read and write make total",
			counters: map[string]float64{"dram__bytes_read.sum": 6e5, "dram__bytes_write.sum": 0},
			notWant:  []string{"memory_workload.hbm_read_bytes", "memory_workload.hbm_write_bytes", "memory_workload.hbm_total_bytes"},
		},
		{
			name:     "no dram",
			counters: map[string]float64{"lts__t_sectors.sum": 1000},
			want:     []string{"memory_workload.hbm_total_bytes", "speed_of_light.dram_bandwidth_gbps", "speed_of_light.dram_throughput_pct", "speed_of_light.classification"},
			notWant:  []string{"memory_workload.l2_traffic_bytes"},
		},
		{
			name:     "no sass records",
			counters: map[string]float64{"dram__bytes.sum": 1e6},
			noSASS:   true,
			want:     []string{"source_attribution.total_sass_instructions", "source_attribution.total_executed_instructions"},
			notWant:  []string{"warp_stalls.total_samples"},
		},
		{
			name:     "no pc samples or sass records",
			counters: map[string]float64{"dram__bytes.sum": 1e6},
			noPC:     true,
			noSASS:   true,
			want: []string{"warp_stalls.total_samples", "source_attribution.total_pc_samples",
				"source_attribution.total_sass_instructions", "memory_workload.l1_shared_traffic_bytes", "warp_stalls.executed_instructions"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := sampleMegakernelInput("K", 50000, 22000, 1.0e7, 28.5)
			in.RangeResults = nil
			in.Counters = maps.Clone(tt.counters)
			in.Counters["sm__throughput.avg.pct_of_peak_sustained_elapsed"] = 28.5
			if tt.noPC {
				in.PCSamples, in.RequirePCSamples = nil, false
			}
			if tt.noSASS {
				in.SASSRecords = nil
			}
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range tt.want {
				if rep.Has(m) {
					t.Errorf("Has(%q) = true, want unavailable", m)
				}
			}
			for _, m := range tt.notWant {
				if !rep.Has(m) {
					t.Errorf("Has(%q) = false, want available", m)
				}
			}
			if !rep.Has("memory_workload.hbm_read_bytes") && rep.MemoryWorkload.HBMReadBytes != 0 {
				t.Errorf("HBMReadBytes = %v with no read counter", rep.MemoryWorkload.HBMReadBytes)
			}
			if tt.noSASS && rep.SourceAttribution.TotalSASSInstructions != 0 {
				t.Errorf("TotalSASSInstructions = %d with no SASS records", rep.SourceAttribution.TotalSASSInstructions)
			}
		})
	}
}

func TestKernelReportBackingTrafficEvidence(t *testing.T) {
	const (
		dramTotal = "dram__bytes.sum"
		dramRead  = "dram__bytes_read.sum"
		dramWrite = "dram__bytes_write.sum"
		missTotal = "lts__t_sectors_srcunit_tex_lookup_miss.sum"
		missRead  = "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"
		missWrite = "lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum"
	)
	tests := []struct {
		name     string
		counters map[string]float64
		bytes    float64
		proxy    bool
		metrics  []string
	}{
		{
			name:     "measured zero wins",
			counters: map[string]float64{dramTotal: 0, missTotal: 900},
			metrics:  []string{dramTotal},
		},
		{
			name:     "measured read and write win",
			counters: map[string]float64{dramRead: 0, dramWrite: 0, missTotal: 900},
			metrics:  []string{dramRead, dramWrite},
		},
		{
			name:     "partial measurement keeps total unavailable",
			counters: map[string]float64{dramRead: 0, missTotal: 900},
		},
		{
			name:     "L2 proxy without a DRAM measurement",
			counters: map[string]float64{dramTotal: math.NaN(), missTotal: 900},
			bytes:    28800,
			proxy:    true,
			metrics:  []string{missTotal},
		},
		{
			name:     "separate L2 read and write proxy",
			counters: map[string]float64{missRead: 20, missWrite: 10},
			bytes:    960,
			proxy:    true,
			metrics:  []string{missRead, missWrite},
		},
		{
			name:     "L2 read only keeps total unavailable",
			counters: map[string]float64{missRead: 20},
			proxy:    true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := minimalKernelInput("K")
			in.Arch, in.DeviceName = "sm_121", "NVIDIA GB10"
			in.Counters = maps.Clone(tt.counters)
			in.Counters["gpu__time_duration.sum"] = in.DurationNs
			report, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			work := report.MemoryWorkload
			if work.HBMTotalBytes != tt.bytes || report.Has("memory_workload.hbm_total_bytes") != (tt.metrics != nil) {
				t.Errorf("total = %g (available %t), want %g (available %t)",
					work.HBMTotalBytes, report.Has("memory_workload.hbm_total_bytes"), tt.bytes, tt.metrics != nil)
			}
			if (work.BackingTrafficSource == "l2_sector_miss_proxy") != tt.proxy {
				t.Errorf("backing traffic source = %q, proxy want %t", work.BackingTrafficSource, tt.proxy)
			}
			var got []string
			for _, evidence := range report.Limiter.Evidence {
				if evidence.Name == "dram_bandwidth" {
					got = evidence.Metrics
				}
			}
			if !slices.Equal(got, tt.metrics) {
				t.Errorf("limiter used %v, want %v", got, tt.metrics)
			}
		})
	}
}

func TestKernelReportBackingTrafficComparison(t *testing.T) {
	direct := "dram__bytes.sum"
	proxy := "lts__t_sectors_srcunit_tex_lookup_miss.sum"
	report := func(counter string, value float64) *KernelProfileReport {
		t.Helper()
		in := minimalKernelInput("K")
		in.Arch, in.DeviceName = "sm_121", "NVIDIA GB10"
		in.Counters = map[string]float64{counter: value, "gpu__time_duration.sum": 10000}
		got, err := BuildKernelReport(in)
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	for _, tt := range []struct {
		name, base, cand, source string
		count                    int
	}{
		{"direct to proxy", direct, proxy, "", 0},
		{"proxy to direct", proxy, direct, "", 0},
		{"both direct", direct, direct, "", 3},
		{"both proxy", proxy, proxy, l2TrafficProxy, 3},
	} {
		t.Run(tt.name, func(t *testing.T) {
			diff, err := DiffKernelReports(report(tt.base, 64000), report(tt.cand, 32000), nil)
			if err != nil {
				t.Fatal(err)
			}
			count := 0
			for _, d := range diff.SectionDeltas {
				switch d.Metric {
				case "dram_bandwidth_gbps", "dram_throughput_pct", "hbm_total_bytes":
					count++
					if d.TrafficSource != tt.source {
						t.Errorf("%s source = %q, want %q", d.Metric, d.TrafficSource, tt.source)
					}
				}
			}
			if count != tt.count {
				t.Errorf("got %d memory deltas, want %d", count, tt.count)
			}
			if diff.SpeedupX != 1 {
				t.Errorf("duration speedup was affected: %g", diff.SpeedupX)
			}
		})
	}

	var text bytes.Buffer
	if err := report(proxy, 1000).WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "Backing Memory Bandwidth (L2 miss proxy)") ||
		strings.Contains(text.String(), "DRAM Bandwidth") {
		t.Errorf("proxy bandwidth is mislabelled:\n%s", text.String())
	}
}
