package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
	"github.com/tmc/lib/nvidia/x/obs/diag"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

// ErrIncompleteKernelReport is returned by BuildKernelReport when required
// hardware counter data is missing or zero (blind-collector control), or when
// PC sampling was requested/supplied with zero collected samples.
var ErrIncompleteKernelReport = errors.New("cudaprof: incomplete kernel report")

const kernelUsage = `usage: cudaprof kernel [-json] [-diff <base.json> | -hierarchy] <input.json>
       cudaprof kernel trial -kernel NAME -arch ARCH -module-sha256 DIGEST DIAGNOSTIC_CAPTURE
       cudaprof kernel stallmap -kernel NAME -arch ARCH -module-sha256 DIGEST [-expect MAP] PC_CAPTURE

Use kernel stallmap to rebuild a map from complete retained PC samples. It
uses the exact archived CUBIN and fresh nvdisasm line info. These are run-wide
PC counts and cannot identify a particular launch.

Use kernel trial to produce a JSON limiter report from a separate, isolated
capture with exactly one eager single-pass range-counter sample. Its device
interval is diagnostic evidence and cannot serve as clean campaign timing.
PC sampling is excluded because this capture folds samples over the run.

Render a 6-section Nsight Compute-depth report for a single CUDA kernel
(Speed of Light, Memory Workload Analysis, Occupancy, Warp State & Stall
Reasons, Source / PTX / SASS Line Attribution, and In-Kernel IKET Stages),
or compare two egraph candidate kernels with -diff.

With -hierarchy, print instead how the kernel uses each memory level --
registers, shared memory, Tensor Memory, L2 and device memory -- with the
basis of every value: measured, probed, compiled, planned, table, or
unavailable. The input's "cubin" and "sass" files supply the compiled
values and "counters" the measured ones.
`

// KernelReportMetricNames lists the canonical Nsight Compute / CUPTI Range
// hardware counter names evaluated by BuildKernelReport and compared by the
// native ncu golden oracle.
var KernelReportMetricNames = []string{
	"gpu__time_duration.sum",
	"dram__bytes_read.sum",
	"dram__bytes_write.sum",
	"dram__bytes.sum",
	"lts__t_sectors.sum",
	"lts__t_sector_hit_rate.pct",
	"lts__t_sectors_srcunit_tex_lookup_miss.sum",
	"lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
	"lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum",
	"l1tex__t_bytes.sum",
	"sm__throughput.avg.pct_of_peak_sustained_elapsed",
	"sm__warps_active.avg.pct_of_peak_sustained_active",
	"sm__maximum_warps_per_active_cycle_pct",
	"sm__inst_executed.sum",
	"smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
	"smsp__sass_average_data_bytes_per_sector_mem_global_op_st.pct",
}

// SourceLineRef is a source location (for example from a #line or .loc
// directive) with optional PTX line and instruction mnemonic.
type SourceLineRef struct {
	File     string `json:"file"`
	Line     int    `json:"line"`
	PTXLine  int    `json:"ptx_line,omitempty"`
	Mnemonic string `json:"mnemonic,omitempty"`
}

// OccupancyLaunchConfig describes a kernel's launch configuration and hardware
// resource usage for theoretical occupancy and limiter analysis.
type OccupancyLaunchConfig struct {
	BlockSize              int `json:"block_size"`
	GridSize               int `json:"grid_size,omitempty"`
	RegistersPerThread     int `json:"registers_per_thread"`
	StaticSharedBytes      int `json:"static_shared_bytes,omitempty"`
	DynamicSharedBytes     int `json:"dynamic_shared_bytes,omitempty"`
	MaxWarpsPerSM          int `json:"max_warps_per_sm,omitempty"`
	MaxBlocksPerSM         int `json:"max_blocks_per_sm,omitempty"`
	MaxRegistersPerSM      int `json:"max_registers_per_sm,omitempty"`
	MaxSharedBytesPerSM    int `json:"max_shared_bytes_per_sm,omitempty"`
	RegisterAllocationGran int `json:"register_allocation_granularity,omitempty"`
	SharedAllocationGran   int `json:"shared_allocation_granularity,omitempty"`
}

// KernelReportInput supplies the raw or pre-evaluated telemetry for a single
// CUDA kernel execution to BuildKernelReport.
//
// Ceiling, when set, is a ceiling measured on the device the kernel ran on;
// it is preferred over cudaroofline's tables, which BuildKernelReport
// otherwise consults by DeviceName and then by Arch. With neither, the
// roofline ceilings are unavailable.
//
// SourceLines maps a SASS PC offset to its source location. The line
// directives in PTXSource are keyed by PTX line, not PC, so they attribute
// a PC only through the PTX line Disassembly records for it.
type KernelReportInput struct {
	KernelName       string                     `json:"kernel_name"`
	DeviceName       string                     `json:"device_name"`
	Arch             string                     `json:"arch,omitempty"`
	Residency        diag.Residency             `json:"residency,omitempty"`
	Precision        diag.Precision             `json:"precision,omitempty"`
	Ceiling          *diag.Ceiling              `json:"ceiling,omitempty"`
	FLOPs            float64                    `json:"flops,omitempty"`
	DurationNs       float64                    `json:"duration_ns,omitempty"`
	Counters         map[string]float64         `json:"counters,omitempty"`
	RangeResults     []cuptix.RangeMetric       `json:"range_results,omitempty"`
	PCSamples        []cuptix.SASSMetric        `json:"pc_samples,omitempty"`
	RequirePCSamples bool                       `json:"require_pc_samples,omitempty"`
	SASSRecords      []cuptix.SASSRecord        `json:"sass_records,omitempty"`
	Disassembly      *sass.Function             `json:"-"`
	SourceLines      map[int]SourceLineRef      `json:"source_lines,omitempty"`
	PTXSource        string                     `json:"ptx_source,omitempty"`
	OccupancyConfig  *OccupancyLaunchConfig     `json:"occupancy_config,omitempty"`
	IKETTrace        *iket.Trace                `json:"iket_trace,omitempty"`
	IKETDAG          *iket.DAG                  `json:"iket_dag,omitempty"`
	IKETStageWork    map[string]diag.RegionWork `json:"iket_stage_work,omitempty"`
	Validity         *Validity                  `json:"validity,omitempty"`

	// CUBIN and SASS name the kernel's CUBIN (raw or hex) and its
	// disassembly, relative to the input file, for the memory-hierarchy
	// record of -hierarchy. TMEMAllocations and SharedPlan are the Tensor
	// Memory and shared memory one CTA was planned to hold.
	CUBIN           string            `json:"cubin,omitempty"`
	SASS            string            `json:"sass,omitempty"`
	TMEMAllocations []sass.TMEMRegion `json:"tmem_allocations,omitempty"`
	SharedPlan      *SharedPlanInput  `json:"shared_plan,omitempty"`
}

// KernelProfileReport is the structured 6-section Nsight Compute-depth report
// produced by BuildKernelReport.
//
// Unavailable lists the metrics the input could not determine, each named
// "section.metric" by its JSON names, such as
// "speed_of_light.achieved_tflops". A listed metric reads as zero and is
// not a measurement.
type KernelProfileReport struct {
	Validity          Validity                 `json:"validity"`
	KernelName        string                   `json:"kernel_name"`
	DeviceName        string                   `json:"device_name"`
	Arch              string                   `json:"arch,omitempty"`
	Precision         diag.Precision           `json:"precision"`
	SoL               SpeedOfLightSection      `json:"speed_of_light"`
	MemoryWorkload    MemoryWorkloadSection    `json:"memory_workload"`
	Occupancy         OccupancySection         `json:"occupancy"`
	WarpStalls        WarpStallSection         `json:"warp_stalls"`
	SourceAttribution SourceAttributionSection `json:"source_attribution"`
	IKETStages        IKETStageSection         `json:"iket_stages"`

	// Limiter is the limiter verdict on the same counters and samples:
	// what bounds the kernel and the changes that could move it.
	Limiter       *limiter.Verdict      `json:"limiter,omitempty"`
	TrialEvidence *trialLimiterEvidence `json:"trial_evidence,omitempty"`

	Unavailable []string `json:"unavailable,omitempty"`
}

// Has reports whether the report determined metric, named as in
// Unavailable.
func (r *KernelProfileReport) Has(metric string) bool {
	return !slices.Contains(r.Unavailable, metric)
}

// SpeedOfLightSection is Section 1 of KernelProfileReport (Nsight Compute SoL).
type SpeedOfLightSection struct {
	DurationNs            float64 `json:"duration_ns"`
	SMThroughputPct       float64 `json:"sm_throughput_pct"`
	RooflineComputePct    float64 `json:"roofline_compute_pct"`
	AchievedTFLOPS        float64 `json:"achieved_tflops"`
	CeilingPeakTFLOPS     float64 `json:"ceiling_peak_tflops"`
	DRAMBandwidthGBps     float64 `json:"dram_bandwidth_gbps"`
	DRAMThroughputPct     float64 `json:"dram_throughput_pct"`
	CeilingPeakMemoryGBps float64 `json:"ceiling_peak_memory_gbps"`
	L2BandwidthGBps       float64 `json:"l2_bandwidth_gbps"`
	ArithmeticIntensity   float64 `json:"arithmetic_intensity"`
	RidgeFLOPPerByte      float64 `json:"ridge_flop_per_byte"`
	Classification        string  `json:"classification"`
	Bottleneck            string  `json:"bottleneck"`
	CeilingSource         string  `json:"ceiling_source,omitempty"`
}

const l2TrafficProxy = "l2_sector_miss_proxy"

// MemoryWorkloadSection is Section 2 of KernelProfileReport.
type MemoryWorkloadSection struct {
	HBMReadBytes             float64 `json:"hbm_read_bytes"`
	HBMWriteBytes            float64 `json:"hbm_write_bytes"`
	HBMTotalBytes            float64 `json:"hbm_total_bytes"`
	BackingTrafficSource     string  `json:"backing_traffic_source,omitempty"`
	L2TrafficBytes           float64 `json:"l2_traffic_bytes"`
	L2HitRatePct             float64 `json:"l2_hit_rate_pct"`
	L1SharedTrafficBytes     float64 `json:"l1_shared_traffic_bytes"`
	GlobalLoadEfficiencyPct  float64 `json:"global_load_efficiency_pct"`
	GlobalStoreEfficiencyPct float64 `json:"global_store_efficiency_pct"`
}

// OccupancySection is Section 3 of KernelProfileReport. LimitsSource names
// where the per-SM limits came from: the launch configuration, the
// cudaoccupancy arch table, or both.
type OccupancySection struct {
	TheoreticalOccupancyPct float64 `json:"theoretical_occupancy_pct"`
	AchievedOccupancyPct    float64 `json:"achieved_occupancy_pct"`
	TheoreticalActiveWarps  float64 `json:"theoretical_active_warps_per_sm"`
	AchievedActiveWarps     float64 `json:"achieved_active_warps_per_sm"`
	MaxWarpsPerSM           int     `json:"max_warps_per_sm"`
	ActiveBlocksPerSM       int     `json:"active_blocks_per_sm"`
	BlockLimitWarps         int     `json:"block_limit_warps"`
	RegisterLimitWarps      int     `json:"register_limit_warps"`
	SharedMemLimitWarps     int     `json:"shared_mem_limit_warps"`
	Limiter                 string  `json:"limiter"`
	LimitsSource            string  `json:"limits_source,omitempty"`
}

// StallReasonEntry is one row of WarpStallSection.
type StallReasonEntry struct {
	Reason       string  `json:"reason"`
	Samples      uint64  `json:"samples"`
	PctOfSamples float64 `json:"pct_of_samples"`
	PctOfStalls  float64 `json:"pct_of_stalls"`
}

// WarpStallSection is Section 4 of KernelProfileReport.
type WarpStallSection struct {
	ExecutedInstructions float64            `json:"executed_instructions"`
	TotalSamples         uint64             `json:"total_samples"`
	StallSamples         uint64             `json:"stall_samples"`
	SelectedSamples      uint64             `json:"selected_samples"`
	DominantStall        string             `json:"dominant_stall,omitempty"`
	Reasons              []StallReasonEntry `json:"reasons"`
}

// SourceHotspotLine is one attributed line in SourceAttributionSection.
type SourceHotspotLine struct {
	File                 string  `json:"file"`
	Line                 int     `json:"line"`
	PTXLine              int     `json:"ptx_line,omitempty"`
	InstOffset           uint64  `json:"inst_offset"`
	Mnemonic             string  `json:"mnemonic,omitempty"`
	PCSamples            uint64  `json:"pc_samples"`
	SamplePct            float64 `json:"sample_pct"`
	SASSInstCount        int     `json:"sass_inst_count"`
	ExecutedInstructions uint64  `json:"executed_instructions"`
	ActiveThreads        uint64  `json:"active_threads"`
	PredOffThreads       uint64  `json:"pred_off_threads"`
	MemorySectors        uint64  `json:"memory_sectors"`
	DominantStall        string  `json:"dominant_stall,omitempty"`
}

// SourceAttributionSection is Section 5 of KernelProfileReport.
// A PC no line table maps is unattributed: its hotspot row has an empty
// File and zero Line, and its samples count in UnattributedPCSamples.
type SourceAttributionSection struct {
	TotalPCSamples            uint64              `json:"total_pc_samples"`
	AttributedPCSamples       uint64              `json:"attributed_pc_samples"`
	UnattributedPCSamples     uint64              `json:"unattributed_pc_samples"`
	UnattributedSamplePct     float64             `json:"unattributed_sample_pct"`
	TotalSASSInstructions     int                 `json:"total_sass_instructions"`
	TotalExecutedInstructions uint64              `json:"total_executed_instructions"`
	Hotspots                  []SourceHotspotLine `json:"hotspots"`
}

// IKETStageEntry is one in-kernel stage row in IKETStageSection.
type IKETStageEntry struct {
	Name                 string  `json:"name"`
	Count                int     `json:"count"`
	TotalDurationNs      uint64  `json:"total_duration_ns"`
	MeanDurationNs       uint64  `json:"mean_duration_ns"`
	P50DurationNs        uint64  `json:"p50_duration_ns"`
	ShareOfStageTotalPct float64 `json:"share_of_stage_total_pct"`
	CriticalPathSharePct float64 `json:"critical_path_share_pct"`
	SlackNs              uint64  `json:"slack_ns"`
	OnCriticalPath       bool    `json:"on_critical_path"`
	Classification       string  `json:"classification,omitempty"`
	ComputeCeilingPct    float64 `json:"compute_ceiling_pct,omitempty"`
	MemoryCeilingPct     float64 `json:"memory_ceiling_pct,omitempty"`
}

// IKETStageSection is Section 6 of KernelProfileReport (Beyond ncu).
//
// The critical path comes from a stage DAG. Without one HasCriticalPath is
// false, CriticalPathDurationNs and every stage's critical-path fields are
// zero, and BottleneckStageName is the stage with the largest total
// duration.
type IKETStageSection struct {
	TotalStageDurationNs   uint64           `json:"total_stage_duration_ns"`
	HasCriticalPath        bool             `json:"has_critical_path"`
	CriticalPathDurationNs uint64           `json:"critical_path_duration_ns"`
	BottleneckStageName    string           `json:"bottleneck_stage_name,omitempty"`
	Stages                 []IKETStageEntry `json:"stages"`
}

// SectionMetricDelta compares a single scalar metric between baseline and
// candidate KernelProfileReports.
type SectionMetricDelta struct {
	Section       string  `json:"section"`
	Metric        string  `json:"metric"`
	Unit          string  `json:"unit"`
	Base          float64 `json:"base"`
	Candidate     float64 `json:"candidate"`
	Delta         float64 `json:"delta"`
	TrafficSource string  `json:"traffic_source,omitempty"`
	DeltaPct      float64 `json:"delta_pct"`
}

// IKETStageDelta compares a single in-kernel IKET stage between baseline and
// candidate KernelProfileReports.
type IKETStageDelta struct {
	Name                  string  `json:"name"`
	BaseDurationNs        uint64  `json:"base_duration_ns"`
	CandidateDurationNs   uint64  `json:"candidate_duration_ns"`
	DeltaDurationNs       int64   `json:"delta_duration_ns"`
	SpeedupX              float64 `json:"speedup_x"`
	BaseCritSharePct      float64 `json:"base_crit_share_pct"`
	CandidateCritSharePct float64 `json:"candidate_crit_share_pct"`
	BaseOnCritPath        bool    `json:"base_on_critical_path"`
	CandidateOnCritPath   bool    `json:"candidate_on_critical_path"`
}

// KernelCandidateDiff is the side-by-side comparison of two candidate kernels
// across all 6 sections and in-kernel IKET stages.
type KernelCandidateDiff struct {
	Validity                Validity             `json:"validity"`
	BaseKernel              string               `json:"base_kernel"`
	CandidateKernel         string               `json:"candidate_kernel"`
	DeviceName              string               `json:"device_name"`
	DurationDeltaNs         float64              `json:"duration_delta_ns"`
	SpeedupX                float64              `json:"speedup_x"`
	BaseClassification      string               `json:"base_classification"`
	CandidateClassification string               `json:"candidate_classification"`
	CriticalPathDeltaNs     int64                `json:"critical_path_delta_ns"`
	CriticalPathSpeedupX    float64              `json:"critical_path_speedup_x"`
	SectionDeltas           []SectionMetricDelta `json:"section_deltas"`
	StageDeltas             []IKETStageDelta     `json:"stage_deltas,omitempty"`

	// Limiter says which limiter moved. With one report per side its
	// noise is unknown; compare repeated verdicts with limiter.Compare.
	Limiter *limiter.Comparison `json:"limiter,omitempty"`
}

// BuildKernelReport combines cuptirange counters, cuptipcsampling warp stall
// samples, cuptisass instruction metrics, cudaroofline ceilings, and iket.Trace
// in-kernel stages into a 6-section KernelProfileReport.
func BuildKernelReport(in KernelReportInput) (*KernelProfileReport, error) {
	if strings.TrimSpace(in.KernelName) == "" {
		return nil, fmt.Errorf("%w: kernel name is empty", ErrIncompleteKernelReport)
	}
	counters := mergeCounters(in.Counters, in.RangeResults)
	durationNs := in.DurationNs
	if durationNs <= 0 {
		durationNs = firstPositive(counters,
			"gpu__time_duration.sum",
			"gpu__time_duration.avg",
		)
	}

	// Blind-collector control 1: range counters must not be empty or all zero.
	var nonZeroCounters int
	for _, v := range counters {
		if v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0) {
			nonZeroCounters++
		}
	}
	if durationNs <= 0 || nonZeroCounters == 0 {
		return nil, fmt.Errorf("%w: range counters or kernel duration are missing or zero", ErrIncompleteKernelReport)
	}

	// Blind-collector control 2: when PC sampling is requested (either via
	// RequirePCSamples or a non-nil PCSamples slice), zero total samples fails
	// closed with ErrIncompleteKernelReport.
	var totalPCSamples uint64
	for _, sm := range in.PCSamples {
		totalPCSamples += sampleTotalFor(sm)
	}
	if (in.RequirePCSamples || in.PCSamples != nil) && totalPCSamples == 0 {
		return nil, fmt.Errorf("%w: pc sampling requested for %q but collected zero samples", ErrIncompleteKernelReport, in.KernelName)
	}

	residency := in.Residency
	if residency == "" {
		residency = diag.DeviceResident
	}
	precision := in.Precision
	if precision == "" {
		precision = diag.FP32
	}

	model, peakTFLOPS, ceilingSource, err := resolveRooflineModel(in, residency, precision)
	if err != nil {
		return nil, err
	}
	var ceil diag.Ceiling
	var unavailable []string
	if model != nil {
		ceil = model.Ceiling
		if peakTFLOPS <= 0 {
			// The ceiling has no peak for this precision; judging the
			// kernel against another precision's peak would be wrong
			// by up to an order of magnitude.
			unavailable = append(unavailable,
				"speed_of_light.ceiling_peak_tflops",
				"speed_of_light.ridge_flop_per_byte",
				"speed_of_light.roofline_compute_pct",
			)
		}
	} else {
		unavailable = append(unavailable,
			"speed_of_light.ceiling_peak_tflops",
			"speed_of_light.ceiling_peak_memory_gbps",
			"speed_of_light.ridge_flop_per_byte",
			"speed_of_light.dram_throughput_pct",
			"speed_of_light.roofline_compute_pct",
		)
	}

	// Section 2: Memory Workload Analysis (computed first so HBMTotalBytes
	// feeds Section 1 roofline classification). A counter that is absent
	// leaves its metric unavailable; one present and zero is a measured zero.
	nonnegativeCounter := func(name string) (float64, bool) {
		if v, ok := counters[name]; ok && !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0 {
			return v, true
		}
		return 0, false
	}
	has := func(names ...string) bool {
		for _, n := range names {
			if _, ok := nonnegativeCounter(n); ok {
				return true
			}
		}
		return false
	}
	const (
		dramRead     = "dram__bytes_read.sum"
		dramWrite    = "dram__bytes_write.sum"
		dramTotal    = "dram__bytes.sum"
		missRead     = "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"
		missWrite    = "lts__t_sectors_srcunit_tex_op_write_lookup_miss.sum"
		missTotal    = "lts__t_sectors_srcunit_tex_lookup_miss.sum"
		effLoad      = "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld"
		effStore     = "smsp__sass_average_data_bytes_per_sector_mem_global_op_st"
		l2HitCounter = "lts__t_sector_hit_rate.pct"
	)
	readBytes, haveRead := nonnegativeCounter(dramRead)
	writeBytes, haveWrite := nonnegativeCounter(dramWrite)
	totalHBMBytes, haveTotal := nonnegativeCounter(dramTotal)
	var backingTrafficSource string
	if !haveTotal && !haveRead && !haveWrite {
		// Coherent unified-memory SoCs can report L2 misses in place of
		// direct memory traffic. Keep the estimate's original provenance.
		readBytes, haveRead = nonnegativeCounter(missRead)
		writeBytes, haveWrite = nonnegativeCounter(missWrite)
		totalHBMBytes, haveTotal = nonnegativeCounter(missTotal)
		readBytes *= 32
		writeBytes *= 32
		totalHBMBytes *= 32
		if haveTotal || haveRead || haveWrite {
			backingTrafficSource = l2TrafficProxy
		}
	}
	if !haveTotal && haveRead && haveWrite {
		totalHBMBytes, haveTotal = readBytes+writeBytes, true
	}
	l2Bytes, haveL2 := nonnegativeCounter("lts__t_bytes.sum")
	if !haveL2 {
		if sectors, ok := nonnegativeCounter("lts__t_sectors.sum"); ok {
			l2Bytes, haveL2 = sectors*32, true
		}
	}
	l2HitRate := counters[l2HitCounter]
	l1Bytes, haveL1 := nonnegativeCounter("l1tex__t_bytes.sum")
	if !haveL1 {
		for _, rec := range in.SASSRecords {
			if len(rec.Values) > 3 {
				_, _, _, sectors := unpackSASSRecordValues(rec.Values)
				l1Bytes += float64(sectors) * 32
				haveL1 = true
			}
		}
	}
	loadEff := sectorEfficiencyPct(counters, effLoad)
	storeEff := sectorEfficiencyPct(counters, effStore)
	for _, m := range []struct {
		metric string
		ok     bool
	}{
		{"memory_workload.hbm_read_bytes", haveRead},
		{"memory_workload.hbm_write_bytes", haveWrite},
		{"memory_workload.hbm_total_bytes", haveTotal},
		{"speed_of_light.dram_bandwidth_gbps", haveTotal},
		{"speed_of_light.dram_throughput_pct", haveTotal},
		{"speed_of_light.arithmetic_intensity", haveTotal},
		{"memory_workload.l2_traffic_bytes", haveL2},
		{"speed_of_light.l2_bandwidth_gbps", haveL2},
		{"memory_workload.l2_hit_rate_pct", has(l2HitCounter)},
		{"memory_workload.l1_shared_traffic_bytes", haveL1},
		{"memory_workload.global_load_efficiency_pct", has(effLoad+".pct", effLoad+".ratio")},
		{"memory_workload.global_store_efficiency_pct", has(effStore+".pct", effStore+".ratio")},
		{"warp_stalls.executed_instructions", has("sm__inst_executed.sum") || len(in.SASSRecords) > 0},
		{"source_attribution.total_sass_instructions", len(in.SASSRecords) > 0},
		{"source_attribution.total_executed_instructions", len(in.SASSRecords) > 0},
	} {
		if !m.ok {
			unavailable = append(unavailable, m.metric)
		}
	}
	if len(in.PCSamples) == 0 {
		unavailable = append(unavailable,
			"warp_stalls.total_samples",
			"warp_stalls.stall_samples",
			"warp_stalls.selected_samples",
			"warp_stalls.dominant_stall",
			"source_attribution.total_pc_samples",
			"source_attribution.attributed_pc_samples",
			"source_attribution.unattributed_pc_samples",
			"source_attribution.unattributed_sample_pct",
		)
	}
	memSection := MemoryWorkloadSection{
		HBMReadBytes:             readBytes,
		HBMWriteBytes:            writeBytes,
		HBMTotalBytes:            totalHBMBytes,
		BackingTrafficSource:     backingTrafficSource,
		L2TrafficBytes:           l2Bytes,
		L2HitRatePct:             l2HitRate,
		L1SharedTrafficBytes:     l1Bytes,
		GlobalLoadEfficiencyPct:  loadEff,
		GlobalStoreEfficiencyPct: storeEff,
	}

	// Section 1: Speed of Light (SoL) + cudaroofline classification.
	smThroughputPct := firstPositive(counters,
		"sm__throughput.avg.pct_of_peak_sustained_elapsed",
		"sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
	)
	sec := durationNs / 1e9
	dramGBps := 0.0
	l2GBps := 0.0
	if sec > 0 {
		dramGBps = (totalHBMBytes / sec) / 1e9
		l2GBps = (l2Bytes / sec) / 1e9
	}
	dramPct := 0.0
	if ceil.PeakMemoryGBps > 0 {
		dramPct = (dramGBps / ceil.PeakMemoryGBps) * 100.0
	}

	if smThroughputPct <= 0 {
		unavailable = append(unavailable, "speed_of_light.sm_throughput_pct")
	}

	// Achieved FLOP/s needs a FLOP count; SM throughput is not one.
	flops := in.FLOPs
	if flops <= 0 {
		unavailable = append(unavailable, "speed_of_light.achieved_tflops", "speed_of_light.roofline_compute_pct")
	}
	if flops <= 0 || totalHBMBytes <= 0 {
		unavailable = append(unavailable, "speed_of_light.arithmetic_intensity")
	}

	var (
		achievedTFLOPS float64
		roofComputePct float64
		ai             float64
		ridge          float64
		boundClass     string
	)
	if ceil.PeakMemoryGBps > 0 && peakTFLOPS > 0 {
		ridge = (peakTFLOPS * 1e3) / ceil.PeakMemoryGBps
	}
	durUint := uint64(math.Round(durationNs))
	if durUint == 0 {
		durUint = 1
	}
	if flops > 0 && totalHBMBytes > 0 && model != nil && peakTFLOPS > 0 {
		pt, err := model.EvaluatePrecision(in.KernelName, precision, uint64(math.Round(flops)), uint64(math.Round(totalHBMBytes)), durUint)
		if err != nil {
			return nil, fmt.Errorf("kernel report roofline: %w", err)
		}
		achievedTFLOPS = pt.AttainedTFLOPS
		if peakTFLOPS > 0 {
			roofComputePct = (achievedTFLOPS / peakTFLOPS) * 100.0
		}
		if ceil.PeakMemoryGBps > 0 {
			dramPct = (pt.AttainedGBps / ceil.PeakMemoryGBps) * 100.0
		}
		ai = pt.Intensity
		boundClass = pt.Classification
	} else {
		if sec > 0 && flops > 0 {
			achievedTFLOPS = (flops / sec) / 1e12
		}
		if flops > 0 && totalHBMBytes > 0 {
			ai = flops / totalHBMBytes
		}
		// Without a FLOP count, compare the measured SM and DRAM
		// throughputs, as Nsight Compute's Speed of Light does.
		computePct := smThroughputPct
		if peakTFLOPS > 0 && achievedTFLOPS > 0 {
			roofComputePct = (achievedTFLOPS / peakTFLOPS) * 100.0
			computePct = roofComputePct
		}
		switch {
		case computePct <= 0 || model == nil || !haveTotal:
			unavailable = append(unavailable, "speed_of_light.classification")
		case computePct > 100.0 || dramPct > 100.0:
			boundClass = diag.ClassAboveCeiling
		case dramPct >= computePct:
			boundClass = diag.ClassMemoryBound
		default:
			boundClass = diag.ClassComputeBound
		}
	}
	var bottleneck string
	switch boundClass {
	case "":
	case diag.ClassComputeBound:
		bottleneck = "compute"
	case diag.ClassAboveCeiling:
		bottleneck = "above_ceiling"
	default:
		bottleneck = "memory"
	}
	solSection := SpeedOfLightSection{
		DurationNs:            durationNs,
		SMThroughputPct:       smThroughputPct,
		RooflineComputePct:    roofComputePct,
		AchievedTFLOPS:        achievedTFLOPS,
		CeilingPeakTFLOPS:     peakTFLOPS,
		DRAMBandwidthGBps:     dramGBps,
		DRAMThroughputPct:     dramPct,
		CeilingPeakMemoryGBps: ceil.PeakMemoryGBps,
		L2BandwidthGBps:       l2GBps,
		ArithmeticIntensity:   ai,
		RidgeFLOPPerByte:      ridge,
		Classification:        boundClass,
		Bottleneck:            bottleneck,
		CeilingSource:         ceilingSource,
	}

	// Section 3: Occupancy.
	occSection, occUnavailable := buildOccupancySection(counters, in.Arch, in.OccupancyConfig)
	unavailable = append(unavailable, occUnavailable...)

	// Section 4: Warp State & Stall Reasons.
	instExec := counters["sm__inst_executed.sum"]
	if instExec <= 0 && len(in.SASSRecords) > 0 {
		for _, rec := range in.SASSRecords {
			execInst, _, _, _ := unpackSASSRecordValues(rec.Values)
			instExec += float64(execInst)
		}
	}
	stallSection := buildWarpStallSection(in.PCSamples, instExec)

	// Section 5: Source / PTX / SASS Line Attribution.
	var ptxLines map[int]SourceLineRef
	if in.PTXSource != "" {
		ptxLines = ParseLineDirectives(in.PTXSource)
	}
	srcSection := buildSourceAttributionSection(in.PCSamples, in.SASSRecords, in.Disassembly, in.SourceLines, ptxLines)

	// Section 6: Beyond ncu — In-Kernel IKET Stages.
	iketSection, err := buildIKETStageSection(in.IKETTrace, in.IKETDAG, in.IKETStageWork, iketModel(model, precision, peakTFLOPS))
	if err != nil {
		return nil, err
	}

	devName := ceil.Device
	if devName == "" {
		devName = ceil.DeviceName
	}
	if devName == "" {
		devName = in.DeviceName
	}

	var val Validity
	if in.Validity != nil {
		val = in.Validity.Normalized()
	} else {
		val = defaultKernelValidity(in, totalPCSamples)
	}

	verdict, err := limiter.Diagnose(limiterInput(in, devName, counters))
	if err != nil {
		return nil, fmt.Errorf("kernel report limiter: %w", err)
	}

	return &KernelProfileReport{
		Limiter:           verdict,
		Validity:          val,
		KernelName:        in.KernelName,
		DeviceName:        devName,
		Arch:              in.Arch,
		Precision:         precision,
		SoL:               solSection,
		MemoryWorkload:    memSection,
		Occupancy:         occSection,
		WarpStalls:        stallSection,
		SourceAttribution: srcSection,
		IKETStages:        iketSection,
		Unavailable:       dedupe(unavailable),
	}, nil
}

// limiterInput is the limiter's view of a kernel report input. Residency
// stays as given: the limiter notes an unknown one rather than assuming
// device memory.
func limiterInput(in KernelReportInput, device string, counters map[string]float64) limiter.Input {
	li := limiter.Input{
		Kernel:    in.KernelName,
		Device:    device,
		Arch:      in.Arch,
		Residency: in.Residency,
		Ceiling:   in.Ceiling,
		Metrics:   counters,
	}
	if c := in.OccupancyConfig; c != nil {
		li.Launch = limiter.Launch{
			Grid:               [3]int{c.GridSize, 1, 1},
			Block:              [3]int{c.BlockSize, 1, 1},
			RegistersPerThread: c.RegistersPerThread,
			SharedBytes:        c.StaticSharedBytes + c.DynamicSharedBytes,
		}
	}
	for _, sm := range in.PCSamples {
		if li.Stalls == nil {
			li.Stalls = map[string]uint64{}
		}
		li.Stalls["selected"] += sm.Selected
		for _, st := range sm.Stalls {
			name := st.RawName
			if name == "" {
				name = st.Name
			}
			li.Stalls[name] += st.Samples
		}
	}
	return li
}

func sampleTotalFor(sm cuptix.SASSMetric) uint64 {
	if sm.TotalSamples > 0 {
		return sm.TotalSamples
	}
	var sum uint64
	sum += sm.Selected
	for _, st := range sm.Stalls {
		sum += st.Samples
	}
	return sum
}

func unpackSASSRecordValues(vals []cuptix.InstanceValue) (execInst, activeThreads, predOffThreads, memorySectors uint64) {
	if len(vals) > 0 {
		execInst = vals[0].Value
	}
	if len(vals) > 1 {
		activeThreads = vals[1].Value
	}
	if len(vals) > 2 {
		predOffThreads = vals[2].Value
	}
	if len(vals) > 3 {
		memorySectors = vals[3].Value
	}
	return execInst, activeThreads, predOffThreads, memorySectors
}

func mergeCounters(raw map[string]float64, results []cuptix.RangeMetric) map[string]float64 {
	out := make(map[string]float64, len(raw)+len(results))
	for k, v := range raw {
		out[k] = v
	}
	for _, r := range results {
		if r.Name != "" {
			out[r.Name] = r.Value
		}
	}
	return out
}

func firstPositive(m map[string]float64, keys ...string) float64 {
	for _, k := range keys {
		if v, ok := m[k]; ok && v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0) {
			return v
		}
	}
	return 0
}

// sectorEfficiencyPct returns the percent of each 32-byte sector a global
// op uses: the metric's .pct counter, or its .ratio counter, which counts
// bytes used per sector (0-32), as a percent.
func sectorEfficiencyPct(counters map[string]float64, metric string) float64 {
	if v := firstPositive(counters, metric+".pct"); v > 0 {
		return v
	}
	return firstPositive(counters, metric+".ratio") / 32 * 100
}

// dedupe returns list without repeats, in first-seen order.
func dedupe(list []string) []string {
	seen := make(map[string]bool, len(list))
	return slices.DeleteFunc(list, func(s string) bool {
		dup := seen[s]
		seen[s] = true
		return dup
	})
}

// resolveRooflineModel returns the roofline model for the kernel's device,
// its peak TFLOP/s at precision, and where the ceiling came from: in.Ceiling,
// else the cudaroofline entry measured on in.DeviceName, else the
// architecture-wide entry for in.Arch. It returns a nil model when none
// applies; it does not substitute another device. A peak of zero means the
// ceiling has none for precision, and the source says so; it does not
// substitute another precision's peak.
func resolveRooflineModel(in KernelReportInput, residency diag.Residency, precision diag.Precision) (*diag.Model, float64, string, error) {
	var ceil diag.Ceiling
	var source string
	switch {
	case in.Ceiling != nil:
		if err := diag.ValidateCeiling(*in.Ceiling); err != nil {
			return nil, 0, "", fmt.Errorf("kernel report ceiling: %w", err)
		}
		if in.Ceiling.Residency != residency {
			return nil, 0, "", fmt.Errorf("kernel report ceiling: residency %q, kernel %q", in.Ceiling.Residency, residency)
		}
		ceil, source = *in.Ceiling, "input"
	default:
		if dev := strings.TrimSpace(in.DeviceName); dev != "" {
			if c, err := diag.LookupDeviceCeiling(dev, residency); err == nil {
				ceil, source = c, "device table "+c.Device
			}
		}
		if source == "" && in.Arch != "" {
			if c, err := diag.LookupCeiling(in.Arch, residency); err == nil {
				ceil, source = c, "arch table "+c.Architecture
			}
		}
		if source == "" {
			return nil, 0, "", nil
		}
	}
	source += fmt.Sprintf(" (compute %s, memory %s)", ceil.ComputeProvenance, ceil.MemoryProvenance)
	m := diag.NewModelWithCeiling(ceil)
	peakTFLOPS, _, err := m.PeakTFLOPSFor(precision)
	if err != nil {
		// Report the memory ceiling and leave the compute ceiling
		// unknown rather than substituting the FP32 peak.
		return m, 0, source + "; compute ceiling unknown: " + err.Error(), nil
	}
	return m, peakTFLOPS, source, nil
}

// smLimits are the per-SM resource limits occupancy is computed from. A
// zero field is unknown.
type smLimits struct {
	warps, blocks, regs, shared int
	regGran, sharedGran         int
}

// occupancyLimits returns the per-SM limits of arch from the cudaoccupancy
// table, each overridden by the launch configuration's device-reported
// value, and names where they came from.
func occupancyLimits(arch string, cfg *OccupancyLaunchConfig) (smLimits, string) {
	var lim smLimits
	var sources []string
	if dev, err := sass.LookupDevice(arch); err == nil {
		lim = smLimits{
			warps:      dev.MaxWarpsPerSM,
			blocks:     dev.MaxBlocksPerSM,
			regs:       dev.MaxRegistersPerSM,
			shared:     dev.MaxSharedMemoryPerSM,
			regGran:    dev.RegAllocationUnit,
			sharedGran: dev.SmemAllocationUnit,
		}
		src := "arch table " + dev.Architecture + " (datasheet)"
		if dev.Source != "" {
			src = "arch table " + dev.Architecture + " (probed on " + dev.Source + ")"
		}
		sources = append(sources, src)
	}
	if cfg != nil {
		set := func(dst *int, v int) bool {
			if v > 0 {
				*dst = v
				return true
			}
			return false
		}
		// Every set call must run, so none may short-circuit.
		overridden := set(&lim.warps, cfg.MaxWarpsPerSM)
		overridden = set(&lim.blocks, cfg.MaxBlocksPerSM) || overridden
		overridden = set(&lim.regs, cfg.MaxRegistersPerSM) || overridden
		overridden = set(&lim.shared, cfg.MaxSharedBytesPerSM) || overridden
		overridden = set(&lim.regGran, cfg.RegisterAllocationGran) || overridden
		overridden = set(&lim.sharedGran, cfg.SharedAllocationGran) || overridden
		if overridden {
			sources = append([]string{"launch config"}, sources...)
		}
	}
	return lim, strings.Join(sources, " over ")
}

// buildOccupancySection computes theoretical occupancy and its limiters
// from the launch configuration and the per-SM limits of arch. What it
// cannot compute, because a limit or the launch configuration is unknown,
// it returns in unavailable rather than assuming.
func buildOccupancySection(counters map[string]float64, arch string, cfg *OccupancyLaunchConfig) (sec OccupancySection, unavailable []string) {
	lim, source := occupancyLimits(arch, cfg)
	missing := func(metric string) { unavailable = append(unavailable, "occupancy."+metric) }

	achievedPct := firstPositive(counters,
		"sm__warps_active.avg.pct_of_peak_sustained_active",
		"sm__warps_active.avg.pct_of_peak_sustained_elapsed",
	)
	theoreticalPct := firstPositive(counters,
		"sm__maximum_warps_per_active_cycle_pct",
		"sm__maximum_warps_avg_per_active_cycle_pct",
	)

	var blockLimitWarps, regLimitWarps, sharedLimitWarps, activeBlocks int
	occLimiter := ""
	known := cfg != nil && cfg.BlockSize > 0 && lim.warps > 0
	if known {
		warpsPerBlock := (cfg.BlockSize + 31) / 32
		blocksByWarps := lim.warps / warpsPerBlock

		blocksBySlot := lim.blocks
		if blocksBySlot > 0 {
			blockLimitWarps = min(blocksByWarps, blocksBySlot) * warpsPerBlock
		} else {
			missing("block_limit_warps")
			known = false
		}

		blocksByRegs := 0
		if cfg.RegistersPerThread > 0 && lim.regs > 0 && lim.regGran > 0 {
			regsPerWarp := roundUp(cfg.RegistersPerThread*32, lim.regGran)
			blocksByRegs = (lim.regs / regsPerWarp) / warpsPerBlock
			regLimitWarps = min(blocksByRegs*warpsPerBlock, lim.warps)
		} else {
			missing("register_limit_warps")
			known = false
		}

		blocksByShared := blocksByWarps
		sharedLimitWarps = lim.warps
		if total := cfg.StaticSharedBytes + cfg.DynamicSharedBytes; total > 0 {
			if lim.shared > 0 && lim.sharedGran > 0 {
				blocksByShared = lim.shared / roundUp(total, lim.sharedGran)
				sharedLimitWarps = min(blocksByShared*warpsPerBlock, lim.warps)
			} else {
				sharedLimitWarps = 0
				missing("shared_mem_limit_warps")
				known = false
			}
		}

		if known {
			activeBlocks = max(0, min(blocksByWarps, blocksBySlot, blocksByRegs, blocksByShared))
			if theoreticalPct <= 0 {
				theoWarps := min(activeBlocks*warpsPerBlock, lim.warps)
				theoreticalPct = float64(theoWarps) / float64(lim.warps) * 100.0
			}
			minLimit := min(blockLimitWarps, regLimitWarps, sharedLimitWarps)
			switch {
			case regLimitWarps == minLimit && regLimitWarps < lim.warps:
				occLimiter = "registers"
			case sharedLimitWarps == minLimit && sharedLimitWarps < lim.warps:
				occLimiter = "shared_memory"
			case blockLimitWarps == minLimit && blockLimitWarps < lim.warps:
				occLimiter = "block_size"
			default:
				occLimiter = "warps_per_sm"
			}
		}
	} else {
		missing("block_limit_warps")
		missing("register_limit_warps")
		missing("shared_mem_limit_warps")
	}
	if !known {
		missing("active_blocks_per_sm")
		missing("limiter")
	}
	if lim.warps <= 0 {
		missing("max_warps_per_sm")
	}

	var theoWarps, achWarps float64
	if theoreticalPct > 0 {
		if lim.warps > 0 {
			theoWarps = theoreticalPct / 100.0 * float64(lim.warps)
		} else {
			missing("theoretical_active_warps_per_sm")
		}
	} else {
		missing("theoretical_occupancy_pct")
		missing("theoretical_active_warps_per_sm")
	}
	if achievedPct > 0 {
		if lim.warps > 0 {
			achWarps = achievedPct / 100.0 * float64(lim.warps)
		} else {
			missing("achieved_active_warps_per_sm")
		}
	} else {
		missing("achieved_occupancy_pct")
		missing("achieved_active_warps_per_sm")
	}

	return OccupancySection{
		TheoreticalOccupancyPct: theoreticalPct,
		AchievedOccupancyPct:    achievedPct,
		TheoreticalActiveWarps:  theoWarps,
		AchievedActiveWarps:     achWarps,
		MaxWarpsPerSM:           lim.warps,
		ActiveBlocksPerSM:       activeBlocks,
		BlockLimitWarps:         blockLimitWarps,
		RegisterLimitWarps:      regLimitWarps,
		SharedMemLimitWarps:     sharedLimitWarps,
		Limiter:                 occLimiter,
		LimitsSource:            source,
	}, unavailable
}

func roundUp(n, gran int) int {
	if gran <= 1 {
		return n
	}
	return ((n + gran - 1) / gran) * gran
}

func isSelectedReason(reason string) bool {
	r := strings.ToLower(strings.TrimSpace(reason))
	return (strings.Contains(r, "selected") && !strings.Contains(r, "not_selected")) ||
		strings.HasSuffix(r, "_active") ||
		r == "active"
}

func normalizeStallReason(reason string) string {
	r := strings.TrimSpace(reason)
	r = strings.TrimPrefix(r, "smsp__pcsamp_warps_issue_stalled_")
	r = strings.TrimPrefix(r, "pcsamp_warps_issue_stalled_")
	if !strings.HasPrefix(r, "stall_") && !isSelectedReason(r) && r != "no_stall" {
		return "stall_" + r
	}
	return r
}

func buildWarpStallSection(samples []cuptix.SASSMetric, executedInst float64) WarpStallSection {
	byReason := make(map[string]uint64)
	var total uint64
	var stallTotal uint64
	var selectedTotal uint64

	for _, sm := range samples {
		if sm.Selected > 0 {
			selectedTotal += sm.Selected
			total += sm.Selected
			byReason["selected"] += sm.Selected
		}
		for _, st := range sm.Stalls {
			if st.Samples == 0 {
				continue
			}
			raw := st.Name
			if raw == "" {
				raw = st.RawName
			}
			total += st.Samples
			norm := normalizeStallReason(raw)
			byReason[norm] += st.Samples
			if isSelectedReason(norm) {
				selectedTotal += st.Samples
			} else if norm != "no_stall" && !strings.Contains(strings.ToLower(norm), "stall_none") {
				stallTotal += st.Samples
			}
		}
	}

	reasons := make([]StallReasonEntry, 0, len(byReason))
	for reason, count := range byReason {
		pctAll := 0.0
		if total > 0 {
			pctAll = (float64(count) / float64(total)) * 100.0
		}
		pctStall := 0.0
		if stallTotal > 0 && !isSelectedReason(reason) && reason != "no_stall" {
			pctStall = (float64(count) / float64(stallTotal)) * 100.0
		}
		reasons = append(reasons, StallReasonEntry{
			Reason:       reason,
			Samples:      count,
			PctOfSamples: pctAll,
			PctOfStalls:  pctStall,
		})
	}
	sort.Slice(reasons, func(i, j int) bool {
		if reasons[i].Samples != reasons[j].Samples {
			return reasons[i].Samples > reasons[j].Samples
		}
		return reasons[i].Reason < reasons[j].Reason
	})

	dominant := ""
	for _, r := range reasons {
		if !isSelectedReason(r.Reason) && r.Reason != "no_stall" {
			dominant = r.Reason
			break
		}
	}

	return WarpStallSection{
		ExecutedInstructions: executedInst,
		TotalSamples:         total,
		StallSamples:         stallTotal,
		SelectedSamples:      selectedTotal,
		DominantStall:        dominant,
		Reasons:              reasons,
	}
}

// ParseLineDirectives parses #line directives and .loc directives in CUDA C++
// or PTX text into a 1-based generated line -> SourceLineRef table.
// A #line directive numbers the lines after it consecutively; a .loc
// directive gives every instruction up to the next directive its line.
func ParseLineDirectives(src string) map[int]SourceLineRef {
	out := make(map[int]SourceLineRef)
	files := make(map[int]string)
	curFile := ""
	curLine := 0
	fromLoc := false

	lines := strings.Split(src, "\n")
	for idx, raw := range lines {
		genLine := idx + 1
		trimmed := strings.TrimSpace(raw)
		if strings.HasPrefix(trimmed, "#line ") || strings.HasPrefix(trimmed, "# ") {
			fields := strings.Fields(trimmed)
			if len(fields) >= 3 {
				if n, err := strconv.Atoi(fields[1]); err == nil && n > 0 {
					curLine = n
					curFile = strings.Trim(fields[2], "\"")
					fromLoc = false
					continue
				}
			}
		}
		if strings.HasPrefix(trimmed, ".file ") {
			fields := strings.Fields(trimmed)
			if len(fields) >= 3 {
				if fIdx, err := strconv.Atoi(fields[1]); err == nil {
					files[fIdx] = strings.Trim(fields[2], "\",")
				}
			}
			continue
		}
		if strings.HasPrefix(trimmed, ".loc ") {
			fields := strings.Fields(trimmed)
			if len(fields) >= 3 {
				fIdx, err1 := strconv.Atoi(fields[1])
				lineNo, err2 := strconv.Atoi(fields[2])
				if err1 == nil && err2 == nil && lineNo > 0 {
					if f, ok := files[fIdx]; ok {
						curFile = f
					}
					curLine = lineNo
					fromLoc = true
				}
			}
			continue
		}
		if curFile != "" && curLine > 0 && trimmed != "" && !strings.HasPrefix(trimmed, "//") {
			mnemonic := ""
			if fields := strings.Fields(trimmed); len(fields) > 0 {
				mnemonic = strings.TrimSuffix(fields[0], ":")
			}
			out[genLine] = SourceLineRef{
				File:     curFile,
				Line:     curLine,
				PTXLine:  genLine,
				Mnemonic: mnemonic,
			}
			if !fromLoc {
				curLine++
			}
		}
	}
	return out
}

// buildSourceAttributionSection attributes PC samples and SASS records to
// source lines. sourceLines is keyed by SASS PC offset and ptxLines by PTX
// line; a PC reaches ptxLines only through the PTX line disasm records for
// it. A PC that resolves to no file and line is unattributed.
func buildSourceAttributionSection(
	samples []cuptix.SASSMetric,
	sassRecords []cuptix.SASSRecord, disasm *sass.Function,
	sourceLines map[int]SourceLineRef,
	ptxLines map[int]SourceLineRef,
) SourceAttributionSection {
	type lineAgg struct {
		file            string
		line            int
		ptxLine         int
		instOffset      uint64
		mnemonic        string
		pcSamples       uint64
		sassInstOffsets map[uint64]struct{}
		execInst        uint64
		activeThreads   uint64
		predOffThreads  uint64
		memorySectors   uint64
		stallCounts     map[string]uint64
	}

	type lineKey struct {
		file string
		line int
		off  uint64
	}

	attributed := func(ref SourceLineRef) bool { return ref.File != "" && ref.Line > 0 }
	resolveOffset := func(offset uint64) (SourceLineRef, bool) {
		if ref, ok := sourceLines[int(offset)]; ok && attributed(ref) {
			return ref, true
		}
		if disasm == nil {
			return SourceLineRef{}, false
		}
		for _, inst := range disasm.Instructions {
			if inst.Address != offset {
				continue
			}
			ref := SourceLineRef{
				File:     inst.SourceFile,
				Line:     inst.SourceLine,
				PTXLine:  inst.PTXLine,
				Mnemonic: inst.Opcode,
			}
			if !attributed(ref) && inst.PTXLine > 0 {
				if p, ok := ptxLines[inst.PTXLine]; ok {
					ref.File, ref.Line = p.File, p.Line
				}
			}
			if !attributed(ref) {
				return SourceLineRef{PTXLine: ref.PTXLine, Mnemonic: ref.Mnemonic}, false
			}
			return ref, true
		}
		return SourceLineRef{}, false
	}

	aggs := make(map[lineKey]*lineAgg)
	getAgg := func(offset uint64) (*lineAgg, bool) {
		ref, mapped := resolveOffset(offset)
		key := lineKey{file: ref.File, line: ref.Line}
		if !mapped {
			key = lineKey{off: offset}
		}
		a, ok := aggs[key]
		if !ok {
			a = &lineAgg{
				file:            ref.File,
				line:            ref.Line,
				ptxLine:         ref.PTXLine,
				instOffset:      offset,
				mnemonic:        ref.Mnemonic,
				sassInstOffsets: make(map[uint64]struct{}),
				stallCounts:     make(map[string]uint64),
			}
			aggs[key] = a
		}
		if offset < a.instOffset {
			a.instOffset = offset
		}
		if a.mnemonic == "" && ref.Mnemonic != "" {
			a.mnemonic = ref.Mnemonic
		}
		if a.ptxLine == 0 && ref.PTXLine > 0 {
			a.ptxLine = ref.PTXLine
		}
		return a, mapped
	}

	var totalPCSamples, attributedPCSamples, unattributedPCSamples uint64
	for _, sm := range samples {
		count := sampleTotalFor(sm)
		if count == 0 {
			continue
		}
		totalPCSamples += count
		a, ok := getAgg(sm.PC)
		if ok {
			attributedPCSamples += count
		} else {
			unattributedPCSamples += count
		}
		a.pcSamples += count
		a.sassInstOffsets[sm.PC] = struct{}{}
		for _, st := range sm.Stalls {
			if st.Samples == 0 {
				continue
			}
			raw := st.Name
			if raw == "" {
				raw = st.RawName
			}
			norm := normalizeStallReason(raw)
			if !isSelectedReason(norm) && norm != "no_stall" {
				a.stallCounts[norm] += st.Samples
			}
		}
	}

	totalSASSInst := 0
	var totalExecInst uint64
	for _, rec := range sassRecords {
		totalSASSInst++
		execInst, activeThreads, predOff, sectors := unpackSASSRecordValues(rec.Values)
		totalExecInst += execInst
		a, _ := getAgg(uint64(rec.PCOffset))
		a.sassInstOffsets[uint64(rec.PCOffset)] = struct{}{}
		a.execInst += execInst
		a.activeThreads += activeThreads
		a.predOffThreads += predOff
		a.memorySectors += sectors
	}

	hotspots := make([]SourceHotspotLine, 0, len(aggs))
	for _, a := range aggs {
		domStall := ""
		var domCount uint64
		for reason, count := range a.stallCounts {
			if count > domCount || (count == domCount && reason < domStall) {
				domCount = count
				domStall = reason
			}
		}
		samplePct := 0.0
		if totalPCSamples > 0 {
			samplePct = (float64(a.pcSamples) / float64(totalPCSamples)) * 100.0
		}
		hotspots = append(hotspots, SourceHotspotLine{
			File:                 a.file,
			Line:                 a.line,
			PTXLine:              a.ptxLine,
			InstOffset:           a.instOffset,
			Mnemonic:             a.mnemonic,
			PCSamples:            a.pcSamples,
			SamplePct:            samplePct,
			SASSInstCount:        len(a.sassInstOffsets),
			ExecutedInstructions: a.execInst,
			ActiveThreads:        a.activeThreads,
			PredOffThreads:       a.predOffThreads,
			MemorySectors:        a.memorySectors,
			DominantStall:        domStall,
		})
	}

	sort.Slice(hotspots, func(i, j int) bool {
		if hotspots[i].PCSamples != hotspots[j].PCSamples {
			return hotspots[i].PCSamples > hotspots[j].PCSamples
		}
		if hotspots[i].ExecutedInstructions != hotspots[j].ExecutedInstructions {
			return hotspots[i].ExecutedInstructions > hotspots[j].ExecutedInstructions
		}
		if hotspots[i].File != hotspots[j].File {
			return hotspots[i].File < hotspots[j].File
		}
		return hotspots[i].Line < hotspots[j].Line
	})

	unattributedPct := 0.0
	if totalPCSamples > 0 {
		unattributedPct = float64(unattributedPCSamples) / float64(totalPCSamples) * 100.0
	}
	return SourceAttributionSection{
		TotalPCSamples:            totalPCSamples,
		AttributedPCSamples:       attributedPCSamples,
		UnattributedPCSamples:     unattributedPCSamples,
		UnattributedSamplePct:     unattributedPct,
		TotalSASSInstructions:     totalSASSInst,
		TotalExecutedInstructions: totalExecInst,
		Hotspots:                  hotspots,
	}
}

// iketModel returns the model IKET stages are judged against: model with its
// compute ceiling set to peak, the report precision's peak. IKET evaluation
// reads Ceiling.PeakTFLOPS, the FP32 peak, so for any other precision the
// ceiling is rewritten; with no peak for the precision it is zero, and stages
// get a memory percentage but no classification or compute percentage.
func iketModel(model *diag.Model, precision diag.Precision, peak float64) *diag.Model {
	if model == nil || precision == diag.FP32 {
		return model
	}
	c := model.Ceiling
	c.PrecisionPeaks = nil
	c.PeakTFLOPS = peak
	if peak > 0 {
		_, prov, _ := model.PeakTFLOPSFor(precision)
		c.ComputeProvenance = prov
	}
	return diag.NewModelWithCeiling(c)
}

func buildIKETStageSection(
	trace *iket.Trace,
	dag *iket.DAG,
	stageWork map[string]diag.RegionWork,
	model *diag.Model,
) (IKETStageSection, error) {
	if trace == nil {
		return IKETStageSection{}, nil
	}
	summaries, err := trace.SummarizeRegions()
	if err != nil {
		return IKETStageSection{}, err
	}
	if len(summaries) == 0 {
		return IKETStageSection{}, nil
	}

	var cpReport *iket.CriticalPathReport
	if dag != nil {
		cpReport, err = dag.CriticalPath(trace)
		if err != nil {
			return IKETStageSection{}, err
		}
	}

	var roofByRegion map[string]diag.IKETRegionPoint
	if len(stageWork) > 0 && model != nil {
		pts, err := model.EvaluateIKETTrace(trace, stageWork)
		if err != nil {
			return IKETStageSection{}, err
		}
		roofByRegion = make(map[string]diag.IKETRegionPoint, len(pts))
		for _, p := range pts {
			roofByRegion[p.Summary.Name] = p
		}
	}

	var totalStageDurNs uint64
	for _, s := range summaries {
		totalStageDurNs += s.TotalDurNs
	}

	cpNodes := make(map[string]iket.CriticalPathNode)
	var critMakespanNs uint64
	var bottleneckName string
	if cpReport != nil {
		critMakespanNs = cpReport.MakespanNs
		bottleneckName = cpReport.BottleneckRegion
		for _, n := range cpReport.Nodes {
			cpNodes[n.Region] = n
		}
	}

	// Without a DAG naming the bottleneck, it is the critical-path stage
	// with the largest mean, or, with no critical path, the stage with the
	// largest total.
	var maxDur uint64
	var maxName string
	stages := make([]IKETStageEntry, 0, len(summaries))
	for _, s := range summaries {
		count := s.Ranges
		if count == 0 {
			count = s.Markers
		}
		var meanNs uint64
		if count > 0 {
			meanNs = s.TotalDurNs / uint64(count)
		}
		sharePct := 0.0
		if totalStageDurNs > 0 {
			sharePct = (float64(s.TotalDurNs) / float64(totalStageDurNs)) * 100.0
		}
		onCrit := false
		var slackNs uint64
		if node, ok := cpNodes[s.Name]; ok {
			onCrit = node.OnCriticalPath
			slackNs = node.SlackNs
			if node.MeanDurNs > 0 {
				meanNs = node.MeanDurNs
			}
		}
		critSharePct := 0.0
		if onCrit && critMakespanNs > 0 {
			critSharePct = (float64(meanNs) / float64(critMakespanNs)) * 100.0
		}
		dur, candidate := s.TotalDurNs, true
		if cpReport != nil {
			dur, candidate = meanNs, onCrit
		}
		if candidate && (maxName == "" || dur > maxDur) {
			maxDur, maxName = dur, s.Name
		}

		entry := IKETStageEntry{
			Name:                 s.Name,
			Count:                count,
			TotalDurationNs:      s.TotalDurNs,
			MeanDurationNs:       meanNs,
			P50DurationNs:        s.P50DurNs,
			ShareOfStageTotalPct: sharePct,
			CriticalPathSharePct: critSharePct,
			SlackNs:              slackNs,
			OnCriticalPath:       onCrit,
		}
		if rp, ok := roofByRegion[s.Name]; ok {
			if model.Ceiling.PeakTFLOPS > 0 {
				entry.Classification = rp.Point.Classification
				entry.ComputeCeilingPct = (rp.Point.AttainedTFLOPS / model.Ceiling.PeakTFLOPS) * 100.0
			}
			if model.Ceiling.PeakMemoryGBps > 0 {
				entry.MemoryCeilingPct = (rp.Point.AttainedGBps / model.Ceiling.PeakMemoryGBps) * 100.0
			}
		}
		stages = append(stages, entry)
	}

	if bottleneckName == "" {
		bottleneckName = maxName
	}
	return IKETStageSection{
		TotalStageDurationNs:   totalStageDurNs,
		HasCriticalPath:        cpReport != nil,
		CriticalPathDurationNs: critMakespanNs,
		BottleneckStageName:    bottleneckName,
		Stages:                 stages,
	}, nil
}

// DiffKernelReports compares two KernelProfileReports across all 6 sections and
// their in-kernel IKET stages.
func DiffKernelReports(base, cand *KernelProfileReport, _ *iket.DAG) (*KernelCandidateDiff, error) {
	if base == nil || cand == nil {
		return nil, fmt.Errorf("%w: cannot diff nil kernel report", ErrIncompleteKernelReport)
	}
	if base.SoL.DurationNs <= 0 || cand.SoL.DurationNs <= 0 {
		return nil, fmt.Errorf("%w: kernel report has non-positive duration", ErrIncompleteKernelReport)
	}

	addDelta := func(section, metric, unit string, b, c float64) SectionMetricDelta {
		d := c - b
		pct := 0.0
		if b != 0 {
			pct = (d / b) * 100.0
		}
		return SectionMetricDelta{
			Section:   section,
			Metric:    metric,
			Unit:      unit,
			Base:      b,
			Candidate: c,
			Delta:     d,
			DeltaPct:  pct,
		}
	}

	sectionDeltas := []SectionMetricDelta{
		addDelta("speed_of_light", "duration_ns", "ns", base.SoL.DurationNs, cand.SoL.DurationNs),
		addDelta("speed_of_light", "sm_throughput_pct", "%", base.SoL.SMThroughputPct, cand.SoL.SMThroughputPct),
		addDelta("speed_of_light", "roofline_compute_pct", "%", base.SoL.RooflineComputePct, cand.SoL.RooflineComputePct),
		addDelta("speed_of_light", "dram_bandwidth_gbps", "GB/s", base.SoL.DRAMBandwidthGBps, cand.SoL.DRAMBandwidthGBps),
		addDelta("speed_of_light", "dram_throughput_pct", "%", base.SoL.DRAMThroughputPct, cand.SoL.DRAMThroughputPct),
		addDelta("speed_of_light", "l2_bandwidth_gbps", "GB/s", base.SoL.L2BandwidthGBps, cand.SoL.L2BandwidthGBps),
		addDelta("memory_workload", "hbm_total_bytes", "bytes", base.MemoryWorkload.HBMTotalBytes, cand.MemoryWorkload.HBMTotalBytes),
		addDelta("memory_workload", "l2_hit_rate_pct", "%", base.MemoryWorkload.L2HitRatePct, cand.MemoryWorkload.L2HitRatePct),
		addDelta("memory_workload", "global_load_efficiency_pct", "%", base.MemoryWorkload.GlobalLoadEfficiencyPct, cand.MemoryWorkload.GlobalLoadEfficiencyPct),
		addDelta("memory_workload", "global_store_efficiency_pct", "%", base.MemoryWorkload.GlobalStoreEfficiencyPct, cand.MemoryWorkload.GlobalStoreEfficiencyPct),
		addDelta("occupancy", "theoretical_occupancy_pct", "%", base.Occupancy.TheoreticalOccupancyPct, cand.Occupancy.TheoreticalOccupancyPct),
		addDelta("occupancy", "achieved_occupancy_pct", "%", base.Occupancy.AchievedOccupancyPct, cand.Occupancy.AchievedOccupancyPct),
		addDelta("warp_stalls", "executed_instructions", "inst", base.WarpStalls.ExecutedInstructions, cand.WarpStalls.ExecutedInstructions),
		addDelta("warp_stalls", "stall_samples", "samples", float64(base.WarpStalls.StallSamples), float64(cand.WarpStalls.StallSamples)),
		addDelta("source_attribution", "total_sass_instructions", "inst", float64(base.SourceAttribution.TotalSASSInstructions), float64(cand.SourceAttribution.TotalSASSInstructions)),
	}

	availableDeltas := sectionDeltas[:0]
	for _, d := range sectionDeltas {
		key := d.Section + "." + d.Metric
		if !base.Has(key) || !cand.Has(key) {
			continue
		}
		switch key {
		case "speed_of_light.dram_bandwidth_gbps", "speed_of_light.dram_throughput_pct", "memory_workload.hbm_total_bytes":
			source := base.MemoryWorkload.BackingTrafficSource
			if source != cand.MemoryWorkload.BackingTrafficSource {
				continue
			}
			d.TrafficSource = source
		}
		availableDeltas = append(availableDeltas, d)
	}
	sectionDeltas = availableDeltas

	baseByStage := make(map[string]IKETStageEntry, len(base.IKETStages.Stages))
	candByStage := make(map[string]IKETStageEntry, len(cand.IKETStages.Stages))
	stageNameSet := make(map[string]struct{})
	for _, s := range base.IKETStages.Stages {
		baseByStage[s.Name] = s
		stageNameSet[s.Name] = struct{}{}
	}
	for _, s := range cand.IKETStages.Stages {
		candByStage[s.Name] = s
		stageNameSet[s.Name] = struct{}{}
	}

	stageNames := make([]string, 0, len(stageNameSet))
	for name := range stageNameSet {
		stageNames = append(stageNames, name)
	}
	sort.Strings(stageNames)

	stageDeltas := make([]IKETStageDelta, 0, len(stageNames))
	for _, name := range stageNames {
		bs := baseByStage[name]
		cs := candByStage[name]
		speedup := 0.0
		if cs.MeanDurationNs > 0 {
			speedup = float64(bs.MeanDurationNs) / float64(cs.MeanDurationNs)
		}
		stageDeltas = append(stageDeltas, IKETStageDelta{
			Name:                  name,
			BaseDurationNs:        bs.MeanDurationNs,
			CandidateDurationNs:   cs.MeanDurationNs,
			DeltaDurationNs:       int64(cs.MeanDurationNs) - int64(bs.MeanDurationNs),
			SpeedupX:              speedup,
			BaseCritSharePct:      bs.CriticalPathSharePct,
			CandidateCritSharePct: cs.CriticalPathSharePct,
			BaseOnCritPath:        bs.OnCriticalPath,
			CandidateOnCritPath:   cs.OnCriticalPath,
		})
	}

	var critDelta int64
	critSpeedup := 0.0
	if base.IKETStages.HasCriticalPath && cand.IKETStages.HasCriticalPath {
		critDelta = int64(cand.IKETStages.CriticalPathDurationNs) - int64(base.IKETStages.CriticalPathDurationNs)
		if cand.IKETStages.CriticalPathDurationNs > 0 {
			critSpeedup = float64(base.IKETStages.CriticalPathDurationNs) / float64(cand.IKETStages.CriticalPathDurationNs)
		}
	}

	var lim *limiter.Comparison
	if base.Limiter != nil && cand.Limiter != nil {
		var err error
		if lim, err = limiter.Compare([]*limiter.Verdict{base.Limiter}, []*limiter.Verdict{cand.Limiter}); err != nil {
			return nil, err
		}
	}
	return &KernelCandidateDiff{
		Limiter:                 lim,
		Validity:                mergeValidities(base.Validity, cand.Validity),
		BaseKernel:              base.KernelName,
		CandidateKernel:         cand.KernelName,
		DeviceName:              cand.DeviceName,
		DurationDeltaNs:         cand.SoL.DurationNs - base.SoL.DurationNs,
		SpeedupX:                base.SoL.DurationNs / cand.SoL.DurationNs,
		BaseClassification:      base.SoL.Classification,
		CandidateClassification: cand.SoL.Classification,
		CriticalPathDeltaNs:     critDelta,
		CriticalPathSpeedupX:    critSpeedup,
		SectionDeltas:           sectionDeltas,
		StageDeltas:             stageDeltas,
	}, nil
}

// WriteText renders the 6-section KernelProfileReport as human-readable tables.
func (r *KernelProfileReport) WriteText(w io.Writer) error {
	var buf bytes.Buffer
	tw := tabwriter.NewWriter(&buf, 0, 4, 2, ' ', 0)

	fmt.Fprintf(tw, "Kernel Report: %s (%s", r.KernelName, r.DeviceName)
	if r.Arch != "" {
		fmt.Fprintf(tw, ", %s", r.Arch)
	}
	fmt.Fprintf(tw, ", precision=%s)\n\n", r.Precision)
	fmt.Fprintf(tw, "== Validity ==\n")
	fmt.Fprint(tw, r.Validity.FormatLines("  "))
	fmt.Fprintln(tw)

	// metric formats v, or says the report could not determine it.
	metric := func(name, format string, v float64) string {
		if !r.Has(name) {
			return "unavailable"
		}
		return fmt.Sprintf(format, v)
	}

	usesProxy := r.MemoryWorkload.BackingTrafficSource == l2TrafficProxy
	if v := r.Limiter; v != nil {
		fmt.Fprintf(tw, "== Limiter ==\n")
		fmt.Fprintf(tw, "Limiter:\t%s (confidence %.2f)\n", v.Limiter, v.Confidence)
		for _, e := range v.Evidence {
			if e.Fraction == 0 || strings.HasPrefix(e.Name, "stall.") && e.Fraction < 0.05 {
				continue
			}
			name := e.Name
			if usesProxy && name == "dram_bandwidth" && e.Unit == "GB/s" {
				name = "backing_memory_bandwidth (L2 miss proxy)"
			}
			fmt.Fprintf(tw, "  %s:\t%.2f %s (%.0f%% %s)\n", name, e.Value, e.Unit, 100*e.Fraction, e.Basis)
		}
		for i, a := range v.Actions {
			fmt.Fprintf(tw, "Action %d:\t%s: %s\n", i+1, a.ID, a.Text)
		}
		for _, n := range v.Notes {
			fmt.Fprintf(tw, "Note:\t%s\n", n)
		}
		fmt.Fprintln(tw)
	}

	fmt.Fprintf(tw, "== 1. Speed of Light (SoL) ==\n")
	fmt.Fprintf(tw, "Duration:\t%.1f ns\n", r.SoL.DurationNs)
	ceilingSource := r.SoL.CeilingSource
	if ceilingSource == "" {
		ceilingSource = "unavailable"
	}
	fmt.Fprintf(tw, "Roofline Ceiling:\t%s\n", ceilingSource)
	fmt.Fprintf(tw, "SM Compute Throughput:\t%s (roofline ceiling: %s of %s, achieved %s)\n",
		metric("speed_of_light.sm_throughput_pct", "%.2f%%", r.SoL.SMThroughputPct),
		metric("speed_of_light.roofline_compute_pct", "%.2f%%", r.SoL.RooflineComputePct),
		metric("speed_of_light.ceiling_peak_tflops", "%.2f TFLOP/s", r.SoL.CeilingPeakTFLOPS),
		metric("speed_of_light.achieved_tflops", "%.2f TFLOP/s", r.SoL.AchievedTFLOPS))
	bandwidthLabel := "DRAM Bandwidth"
	if usesProxy {
		bandwidthLabel = "Backing Memory Bandwidth (L2 miss proxy)"
	}
	fmt.Fprintf(tw, "%s:\t%s (%s of %s ceiling)\n", bandwidthLabel,
		metric("speed_of_light.dram_bandwidth_gbps", "%.2f GB/s", r.SoL.DRAMBandwidthGBps),
		metric("speed_of_light.dram_throughput_pct", "%.2f%%", r.SoL.DRAMThroughputPct),
		metric("speed_of_light.ceiling_peak_memory_gbps", "%.1f GB/s", r.SoL.CeilingPeakMemoryGBps))
	fmt.Fprintf(tw, "L2 Bandwidth:\t%s\n", metric("speed_of_light.l2_bandwidth_gbps", "%.2f GB/s", r.SoL.L2BandwidthGBps))
	class, bottleneck := r.SoL.Classification, r.SoL.Bottleneck
	if !r.Has("speed_of_light.classification") {
		class, bottleneck = "unavailable", "unavailable"
	}
	fmt.Fprintf(tw, "Roofline Classification:\t%s (AI=%s, ridge=%s, bottleneck=%s)\n\n",
		class, metric("speed_of_light.arithmetic_intensity", "%.2f FLOP/B", r.SoL.ArithmeticIntensity),
		metric("speed_of_light.ridge_flop_per_byte", "%.2f FLOP/B", r.SoL.RidgeFLOPPerByte), bottleneck)

	fmt.Fprintf(tw, "== 2. Memory Workload Analysis ==\n")
	mw := r.MemoryWorkload
	trafficLabel := "HBM Traffic"
	if usesProxy {
		trafficLabel = "Backing Memory Traffic (L2 miss proxy)"
	}
	fmt.Fprintf(tw, "%s:\t%s total (read=%s, write=%s)\n", trafficLabel,
		metric("memory_workload.hbm_total_bytes", "%.0f B", mw.HBMTotalBytes),
		metric("memory_workload.hbm_read_bytes", "%.0f B", mw.HBMReadBytes),
		metric("memory_workload.hbm_write_bytes", "%.0f B", mw.HBMWriteBytes))
	fmt.Fprintf(tw, "L2 Cache:\t%s traffic, %s hit rate\n",
		metric("memory_workload.l2_traffic_bytes", "%.0f B", mw.L2TrafficBytes),
		metric("memory_workload.l2_hit_rate_pct", "%.2f%%", mw.L2HitRatePct))
	fmt.Fprintf(tw, "L1/Shared Traffic:\t%s\n", metric("memory_workload.l1_shared_traffic_bytes", "%.0f B", mw.L1SharedTrafficBytes))
	fmt.Fprintf(tw, "Global Efficiency:\tload=%s, store=%s\n\n",
		metric("memory_workload.global_load_efficiency_pct", "%.2f%%", mw.GlobalLoadEfficiencyPct),
		metric("memory_workload.global_store_efficiency_pct", "%.2f%%", mw.GlobalStoreEfficiencyPct))

	occ := r.Occupancy
	maxWarps := metric("occupancy.max_warps_per_sm", "%.0f", float64(occ.MaxWarpsPerSM))
	occLimiter := occ.Limiter
	if !r.Has("occupancy.limiter") {
		occLimiter = "unavailable"
	}
	limitsSource := occ.LimitsSource
	if limitsSource == "" {
		limitsSource = "unavailable"
	}
	fmt.Fprintf(tw, "== 3. Occupancy ==\n")
	fmt.Fprintf(tw, "Theoretical Occupancy:\t%s (%s / %s warps/SM)\n",
		metric("occupancy.theoretical_occupancy_pct", "%.2f%%", occ.TheoreticalOccupancyPct),
		metric("occupancy.theoretical_active_warps_per_sm", "%.1f", occ.TheoreticalActiveWarps), maxWarps)
	fmt.Fprintf(tw, "Achieved Occupancy:\t%s (%s / %s warps/SM)\n",
		metric("occupancy.achieved_occupancy_pct", "%.2f%%", occ.AchievedOccupancyPct),
		metric("occupancy.achieved_active_warps_per_sm", "%.1f", occ.AchievedActiveWarps), maxWarps)
	fmt.Fprintf(tw, "Warp Limiters:\tlimiter=%s (block=%s, registers=%s, shared=%s warps/SM, active_blocks=%s)\n",
		occLimiter,
		metric("occupancy.block_limit_warps", "%.0f", float64(occ.BlockLimitWarps)),
		metric("occupancy.register_limit_warps", "%.0f", float64(occ.RegisterLimitWarps)),
		metric("occupancy.shared_mem_limit_warps", "%.0f", float64(occ.SharedMemLimitWarps)),
		metric("occupancy.active_blocks_per_sm", "%.0f", float64(occ.ActiveBlocksPerSM)))
	fmt.Fprintf(tw, "SM Limits:\t%s\n\n", limitsSource)

	fmt.Fprintf(tw, "== 4. Warp State & Stall Reasons ==\n")
	fmt.Fprintf(tw, "Executed Instructions:\t%s\n", metric("warp_stalls.executed_instructions", "%.0f", r.WarpStalls.ExecutedInstructions))
	if r.Has("warp_stalls.total_samples") {
		fmt.Fprintf(tw, "PC Samples:\t%d total (%d stall, %d selected, dominant=%s)\n",
			r.WarpStalls.TotalSamples, r.WarpStalls.StallSamples, r.WarpStalls.SelectedSamples, r.WarpStalls.DominantStall)
	} else {
		fmt.Fprintf(tw, "PC Samples:\tunavailable (no PC sampling)\n")
	}
	if len(r.WarpStalls.Reasons) > 0 {
		fmt.Fprintf(tw, "REASON\tSAMPLES\t%%SAMPLES\t%%STALLS\n")
		for _, sr := range r.WarpStalls.Reasons {
			fmt.Fprintf(tw, "%s\t%d\t%.2f%%\t%.2f%%\n",
				sr.Reason, sr.Samples, sr.PctOfSamples, sr.PctOfStalls)
		}
	}
	fmt.Fprintln(tw)

	fmt.Fprintf(tw, "== 5. Source / PTX / SASS Line Attribution ==\n")
	sa := r.SourceAttribution
	attributed := "unavailable (no PC sampling)"
	if r.Has("source_attribution.total_pc_samples") {
		attributed = fmt.Sprintf("%d / %d (unattributed=%d, %.2f%%)", sa.AttributedPCSamples, sa.TotalPCSamples, sa.UnattributedPCSamples, sa.UnattributedSamplePct)
	}
	fmt.Fprintf(tw, "Attributed Samples:\t%s\n", attributed)
	fmt.Fprintf(tw, "SASS Instructions:\t%s (executed=%s)\n",
		metric("source_attribution.total_sass_instructions", "%.0f", float64(sa.TotalSASSInstructions)),
		metric("source_attribution.total_executed_instructions", "%.0f", float64(sa.TotalExecutedInstructions)))
	if len(r.SourceAttribution.Hotspots) > 0 {
		fmt.Fprintf(tw, "SOURCE\tPTX\tPC\tSAMPLES\t%%SAMPLES\tSASS_INST\tEXEC_INST\tDOMINANT_STALL\n")
		for _, h := range r.SourceAttribution.Hotspots {
			src := "(unattributed)"
			if h.File != "" && h.Line > 0 {
				src = fmt.Sprintf("%s:%d", h.File, h.Line)
			}
			fmt.Fprintf(tw, "%s\t%d\t0x%x\t%d\t%.2f%%\t%d\t%d\t%s\n",
				src, h.PTXLine, h.InstOffset, h.PCSamples, h.SamplePct,
				h.SASSInstCount, h.ExecutedInstructions, h.DominantStall)
		}
	}
	fmt.Fprintln(tw)

	fmt.Fprintf(tw, "== 6. Beyond ncu: In-Kernel IKET Stages ==\n")
	if r.IKETStages.HasCriticalPath {
		fmt.Fprintf(tw, "Critical Path:\t%d ns (total stage sum=%d ns, bottleneck=%s)\n",
			r.IKETStages.CriticalPathDurationNs, r.IKETStages.TotalStageDurationNs, r.IKETStages.BottleneckStageName)
	} else if len(r.IKETStages.Stages) > 0 {
		fmt.Fprintf(tw, "Critical Path:\tunavailable (no stage DAG; total stage sum=%d ns, largest stage=%s)\n",
			r.IKETStages.TotalStageDurationNs, r.IKETStages.BottleneckStageName)
	}
	if len(r.IKETStages.Stages) > 0 {
		fmt.Fprintf(tw, "STAGE\tMEAN_NS\tSHARE%%\tCRIT_SHARE%%\tSLACK_NS\tCRIT_PATH\tBOUND\n")
		for _, s := range r.IKETStages.Stages {
			fmt.Fprintf(tw, "%s\t%d\t%.2f%%\t%.2f%%\t%d\t%t\t%s\n",
				s.Name, s.MeanDurationNs, s.ShareOfStageTotalPct,
				s.CriticalPathSharePct, s.SlackNs, s.OnCriticalPath, s.Classification)
		}
	}

	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

// WriteText renders the two-kernel candidate diff as human-readable tables.
func (d *KernelCandidateDiff) WriteText(w io.Writer) error {
	var buf bytes.Buffer
	tw := tabwriter.NewWriter(&buf, 0, 4, 2, ' ', 0)

	fmt.Fprintf(tw, "Kernel Candidate Diff: %s -> %s (%s)\n", d.BaseKernel, d.CandidateKernel, d.DeviceName)
	fmt.Fprintf(tw, "Duration Delta:\t%+.1f ns (%.2fx speedup, %s -> %s)\n",
		d.DurationDeltaNs, d.SpeedupX, d.BaseClassification, d.CandidateClassification)
	if d.CriticalPathSpeedupX > 0 {
		fmt.Fprintf(tw, "IKET Critical Path Delta:\t%+d ns (%.2fx speedup)\n",
			d.CriticalPathDeltaNs, d.CriticalPathSpeedupX)
	}
	fmt.Fprintln(tw)
	fmt.Fprintf(tw, "== Validity ==\n")
	fmt.Fprint(tw, d.Validity.FormatLines("  "))
	fmt.Fprintln(tw)

	fmt.Fprintf(tw, "== Per-Section Metric Deltas ==\n")
	fmt.Fprintf(tw, "SECTION\tMETRIC\tBASE\tCANDIDATE\tDELTA\tDELTA%%\n")
	for _, m := range d.SectionDeltas {
		name := m.Metric
		if m.TrafficSource == l2TrafficProxy {
			name += " [L2 miss proxy]"
		}
		fmt.Fprintf(tw, "%s\t%s (%s)\t%.2f\t%.2f\t%+.2f\t%+.2f%%\n",
			m.Section, name, m.Unit, m.Base, m.Candidate, m.Delta, m.DeltaPct)
	}

	if len(d.StageDeltas) > 0 {
		fmt.Fprintln(tw)
		fmt.Fprintf(tw, "== In-Kernel IKET Stage Deltas ==\n")
		fmt.Fprintf(tw, "STAGE\tBASE_NS\tCAND_NS\tDELTA_NS\tSPEEDUP\tBASE_CRIT%%\tCAND_CRIT%%\n")
		for _, s := range d.StageDeltas {
			fmt.Fprintf(tw, "%s\t%d\t%d\t%+d\t%.2fx\t%.2f%%\t%.2f%%\n",
				s.Name, s.BaseDurationNs, s.CandidateDurationNs,
				s.DeltaDurationNs, s.SpeedupX, s.BaseCritSharePct, s.CandidateCritSharePct)
		}
	}

	if err := tw.Flush(); err != nil {
		return err
	}
	_, err := w.Write(buf.Bytes())
	return err
}

func isKernelInvocation(args []string) bool {
	if len(args) == 0 {
		return false
	}
	if args[0] == "kernel" {
		return true
	}
	return len(args) == 2 && args[0] == "help" && args[1] == "kernel"
}

func runKernelCLI(args []string, stdout io.Writer) error {
	if len(args) == 2 && args[0] == "help" && args[1] == "kernel" {
		_, err := io.WriteString(stdout, kernelUsage)
		return err
	}
	if len(args) > 0 && args[0] == "kernel" {
		args = args[1:]
	}
	if len(args) == 0 || (len(args) == 1 && isHelpFlag(args[0])) {
		_, err := io.WriteString(stdout, kernelUsage)
		return err
	}

	switch args[0] {
	case "trial":
		return runTrialLimiter(args[1:], stdout)
	case "stallmap":
		return runKernelStallmap(args[1:], stdout)
	}

	fs := flag.NewFlagSet("cudaprof kernel", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	jsonOut := fs.Bool("json", false, "emit JSON output")
	diffBase := fs.String("diff", "", "baseline kernel report input JSON to diff against")
	hierarchy := fs.Bool("hierarchy", false, "print the kernel's memory-hierarchy record")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *hierarchy && *diffBase != "" {
		return fmt.Errorf("%s", strings.TrimSpace(kernelUsage))
	}

	targetInput, err := loadKernelReportInputFile(fs.Arg(0))
	if err != nil {
		return err
	}
	if *hierarchy {
		h, err := buildKernelHierarchy(targetInput, filepath.Dir(fs.Arg(0)))
		if err != nil {
			return err
		}
		if *jsonOut {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(h)
		}
		return h.WriteText(stdout)
	}
	targetReport, err := BuildKernelReport(targetInput)
	if err != nil {
		return err
	}

	if *diffBase != "" {
		baseInput, err := loadKernelReportInputFile(*diffBase)
		if err != nil {
			return err
		}
		baseReport, err := BuildKernelReport(baseInput)
		if err != nil {
			return err
		}
		dag := targetInput.IKETDAG
		if dag == nil {
			dag = baseInput.IKETDAG
		}
		diff, err := DiffKernelReports(baseReport, targetReport, dag)
		if err != nil {
			return err
		}
		if *jsonOut {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(diff)
		}
		return diff.WriteText(stdout)
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(targetReport)
	}
	return targetReport.WriteText(stdout)
}

func loadKernelReportInputFile(path string) (KernelReportInput, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return KernelReportInput{}, fmt.Errorf("read kernel report input %s: %w", path, err)
	}
	var in KernelReportInput
	if err := json.Unmarshal(data, &in); err != nil {
		return KernelReportInput{}, fmt.Errorf("decode kernel report input %s: %w", path, err)
	}
	return in, nil
}
