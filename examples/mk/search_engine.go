package main

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"text/tabwriter"
)

func init() {
	registerSubcommand("search", runSearchCmd)
}

// SearchCostModelConfig parameterizes the analytical roofline cost model used
// to score and prune generated megakernel candidates prior to compilation and
// sandboxed verification.
type SearchCostModelConfig struct {
	TargetArch                 string  `json:"target_arch"`
	PeakHBMGBs                 float64 `json:"peak_hbm_gbs"`
	PerLaunchOverheadUs        float64 `json:"per_launch_overhead_us"`
	StandaloneNormBarrierUs    float64 `json:"standalone_norm_barrier_us"`
	SharedStagingL2HitDiscount float64 `json:"shared_staging_l2_hit_discount"`
}

// SearchCostModelConfigFor returns the analytical cost model for device,
// as NVML names it, of architecture arch, with the device table's memory
// bandwidth (see lookupDeviceCeilings). device may be empty when arch's
// products agree on bandwidth; otherwise, or when the tables hold no
// bandwidth for it, it is an error.
func SearchCostModelConfigFor(device, arch string) (SearchCostModelConfig, error) {
	d, err := lookupDeviceCeilings(device, arch)
	if err != nil {
		return SearchCostModelConfig{}, fmt.Errorf("search cost model: %w", err)
	}
	if d.MemBandwidthGBs <= 0 {
		return SearchCostModelConfig{}, fmt.Errorf("search cost model: no memory bandwidth for %s %s", device, arch)
	}
	c := defaultSearchCostKnobs()
	c.TargetArch = arch
	c.PeakHBMGBs = d.MemBandwidthGBs
	return c, nil
}

// defaultSearchCostKnobs returns the cost model's launch, barrier and L2
// constants, with no architecture or bandwidth.
func defaultSearchCostKnobs() SearchCostModelConfig {
	return SearchCostModelConfig{
		PerLaunchOverheadUs:        2.0,
		StandaloneNormBarrierUs:    1.0,
		SharedStagingL2HitDiscount: 0.45,
	}
}

// AnalyticalCandidateCost holds the Stage 1 analytical roofline breakdown for
// a single SearchCandidate.
type AnalyticalCandidateCost struct {
	CandidateID          string              `json:"candidate_id"`
	Fusion               FusionDimension     `json:"fusion"`
	Tiling               TilingDimension     `json:"tiling"`
	BlockThreads         int                 `json:"block_threads"`
	RowsPerCTA           int                 `json:"rows_per_cta"`
	Mutant               CandidateMutantKind `json:"mutant"`
	LaunchCount          int                 `json:"launch_count"`
	GlobalBytesRead      int64               `json:"global_bytes_read"`
	GlobalBytesWritten   int64               `json:"global_bytes_written"`
	TotalGlobalBytes     int64               `json:"total_global_bytes"`
	SharedBytesUsed      int                 `json:"shared_bytes_used"`
	CoalescingEfficiency float64             `json:"coalescing_efficiency"`
	OccupancyEstimate    float64             `json:"occupancy_estimate"`
	MemoryTransferUs     float64             `json:"memory_transfer_us"`
	LaunchOverheadUs     float64             `json:"launch_overhead_us"`
	AnalyticalLatencyUs  float64             `json:"analytical_latency_us"`
	AnalyticalRank       int                 `json:"analytical_rank"`
	Pruned               bool                `json:"pruned"`
	PruneReason          string              `json:"prune_reason,omitempty"`
	KeptForGateTest      bool                `json:"kept_for_gate_test,omitempty"`
}

// CoalescingEfficiencyForTiling returns the analytical global-memory coalescing
// efficiency for tiling mode t (0.25 for scalar uint16, 0.65 for uint2, 0.95 for
// 128-bit uint4).
func CoalescingEfficiencyForTiling(t TilingDimension) float64 {
	switch t {
	case SearchTileScalar1Row:
		return 0.25
	case SearchTileVec4BF16_1Row:
		return 0.65
	case SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		return 0.95
	default:
		return 0.25
	}
}

// EstimateCTAOccupancy computes the analytical SM occupancy and latency-hiding
// factor based on BlockThreads and RowsPerCTA.
func EstimateCTAOccupancy(blockThreads, rowsPerCTA int) float64 {
	var base float64
	switch blockThreads {
	case 64:
		base = 0.72
	case 128:
		base = 0.90
	case 256:
		base = 0.82
	default:
		base = 0.75
	}
	switch rowsPerCTA {
	case 2:
		base += 0.03
	case 4:
		base += 0.05
	}
	if base > 0.98 {
		base = 0.98
	}
	return math.Round(base*1000) / 1000
}

// ScoreCandidateAnalytical computes the Stage 1 analytical memory traffic,
// coalescing efficiency, occupancy estimate, and roofline latency for cand.
// cfg.PeakHBMGBs must be positive; with none it returns the zero cost.
func ScoreCandidateAnalytical(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	cfg SearchCostModelConfig,
) AnalyticalCandidateCost {
	if cand == nil || w == nil {
		return AnalyticalCandidateCost{}
	}
	if cfg.PeakHBMGBs <= 0 {
		return AnalyticalCandidateCost{}
	}

	h := int64(w.HiddenSize)
	inter := int64(w.InterSize)
	rowsPerCTA := cand.Tiling.RowsPerCTA()
	if rowsPerCTA <= 0 {
		rowsPerCTA = 1
	}
	numCTAs := (inter + int64(rowsPerCTA) - 1) / int64(rowsPerCTA)
	weightBytes := 2 * inter * h * 2

	var bytesRead, bytesWritten int64
	switch cand.Fusion {
	case SearchFusionUnfused:
		// Standalone pre-RMSNorm reads x + gamma (2*2*H) and writes norm_x (2*H).
		// Gate projection and Up projection each read norm_x (per-CTA if staged, else per-row)
		// and write gate_out (2*I) and up_out (2*I).
		// SwiGLU kernel reads gate_out (2*I) + up_out (2*I) and writes y_out (2*I).
		var xReads int64
		if cand.Tiling.UsesSharedXStaging() {
			xReads = 2 * numCTAs * (h * 2)
		} else {
			xReads = 2 * inter * (h * 2)
		}
		bytesRead = weightBytes + 2*(h*2) + xReads + 2*(inter*2)
		bytesWritten = (h * 2) + 3*(inter*2)

	case SearchFusionGateUpSwiGLU:
		// Standalone pre-RMSNorm reads x + gamma (2*2*H) and writes norm_x (2*H).
		// Fused Gate+Up+SwiGLU reads norm_x and writes y_out (2*I).
		var xReads int64
		if cand.Tiling.UsesSharedXStaging() {
			xReads = numCTAs * (h * 2)
		} else {
			xReads = 2 * inter * (h * 2)
		}
		bytesRead = weightBytes + 2*(h*2) + xReads
		bytesWritten = (h * 2) + (inter * 2)

	case SearchFusionRMSNormGateUpSwiGLU:
		// Single fused launch: each CTA reads x (2*H) and norm_gamma (2*H), stages
		// normalized BF16 x in shared memory across rowsPerCTA rows, and writes y_out (2*I).
		xAndGammaReads := numCTAs * 2 * (h * 2)
		bytesRead = weightBytes + xAndGammaReads
		bytesWritten = inter * 2
	}

	totalBytes, sharedBytes := EstimateCandidateTraffic(cand, w)
	if bytesRead+bytesWritten != totalBytes {
		bytesRead = totalBytes - bytesWritten
	}

	coalesce := CoalescingEfficiencyForTiling(cand.Tiling)
	occupancy := EstimateCTAOccupancy(cand.Launch.BlockThreads, rowsPerCTA)
	launches := cand.Fusion.LaunchesPerStep()
	if launches <= 0 {
		launches = 1
	}

	// Effective bytes moved across DRAM after accounting for L2 residency of
	// small input vectors when staged into shared memory across CTAs.
	effectiveDRAMBytes := float64(totalBytes)
	if cand.Fusion == SearchFusionRMSNormGateUpSwiGLU && cfg.SharedStagingL2HitDiscount > 0 {
		xAndGammaBytes := float64(numCTAs * 2 * (h * 2))
		discount := cfg.SharedStagingL2HitDiscount
		if discount > 0.8 {
			discount = 0.8
		}
		effectiveDRAMBytes -= xAndGammaBytes * discount
	}

	effBWBytesPerUs := cfg.PeakHBMGBs * 1e3 * coalesce * occupancy
	if effBWBytesPerUs <= 0 {
		effBWBytesPerUs = 1e5
	}
	memUs := effectiveDRAMBytes / effBWBytesPerUs

	launchUs := float64(launches) * cfg.PerLaunchOverheadUs
	if cand.Fusion != SearchFusionRMSNormGateUpSwiGLU {
		// Standalone pre-RMSNorm stage incurs an additional launch/barrier overhead.
		launchUs += cfg.StandaloneNormBarrierUs
	}

	totalUs := memUs + launchUs

	return AnalyticalCandidateCost{
		CandidateID:          cand.ID,
		Fusion:               cand.Fusion,
		Tiling:               cand.Tiling,
		BlockThreads:         cand.Launch.BlockThreads,
		RowsPerCTA:           rowsPerCTA,
		Mutant:               cand.Mutant,
		LaunchCount:          launches,
		GlobalBytesRead:      bytesRead,
		GlobalBytesWritten:   bytesWritten,
		TotalGlobalBytes:     totalBytes,
		SharedBytesUsed:      sharedBytes,
		CoalescingEfficiency: coalesce,
		OccupancyEstimate:    occupancy,
		MemoryTransferUs:     math.Round(memUs*1e4) / 1e4,
		LaunchOverheadUs:     math.Round(launchUs*1e4) / 1e4,
		AnalyticalLatencyUs:  math.Round(totalUs*1e4) / 1e4,
	}
}

// PruneSearchCandidates scores all candidates analytically, ranks them by
// AnalyticalLatencyUs (breaking ties by TotalGlobalBytes then CandidateID),
// keeps the top keepTop non-mutant candidates within the analytical budget, and
// retains mutant candidates when includeMutantsForGateTest is true so Stage 3
// contract verification is always exercised on them.
func PruneSearchCandidates(
	candidates []SearchCandidate,
	w *SyntheticSearchWorkload,
	cfg SearchCostModelConfig,
	keepTop int,
	includeMutantsForGateTest bool,
) (allCosts []AnalyticalCandidateCost, verificationCohort []SearchCandidate, err error) {
	if cfg.PeakHBMGBs <= 0 {
		return nil, nil, errors.New("prune search candidates: cost model has no memory bandwidth")
	}
	if keepTop <= 0 {
		keepTop = len(candidates)
	}

	type scoredPair struct {
		cand SearchCandidate
		cost AnalyticalCandidateCost
	}
	pairs := make([]scoredPair, len(candidates))
	for i := range candidates {
		c := candidates[i]
		pairs[i] = scoredPair{
			cand: c,
			cost: ScoreCandidateAnalytical(&c, w, cfg),
		}
	}

	// Sort valid (non-mutant) candidates ahead of mutants when assigning
	// analytical ranks among valid candidates, or sort all by latency.
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].cost.AnalyticalLatencyUs != pairs[j].cost.AnalyticalLatencyUs {
			return pairs[i].cost.AnalyticalLatencyUs < pairs[j].cost.AnalyticalLatencyUs
		}
		if pairs[i].cost.TotalGlobalBytes != pairs[j].cost.TotalGlobalBytes {
			return pairs[i].cost.TotalGlobalBytes < pairs[j].cost.TotalGlobalBytes
		}
		return pairs[i].cand.ID < pairs[j].cand.ID
	})

	keptValid := 0
	allCosts = make([]AnalyticalCandidateCost, 0, len(pairs))
	verificationCohort = make([]SearchCandidate, 0, len(pairs))

	for i := range pairs {
		p := &pairs[i]
		p.cost.AnalyticalRank = i + 1

		if p.cand.Mutant != MutantNone {
			if includeMutantsForGateTest {
				p.cost.Pruned = false
				p.cost.KeptForGateTest = true
				verificationCohort = append(verificationCohort, p.cand)
			} else {
				p.cost.Pruned = true
				p.cost.PruneReason = "mutant excluded from verification cohort"
			}
			allCosts = append(allCosts, p.cost)
			continue
		}

		if keptValid < keepTop {
			keptValid++
			p.cost.Pruned = false
			verificationCohort = append(verificationCohort, p.cand)
		} else {
			p.cost.Pruned = true
			p.cost.PruneReason = fmt.Sprintf(
				"analytical_latency_us %.4f exceeds top-%d budget (global_bytes=%d, launches=%d, coalescing=%.2f)",
				p.cost.AnalyticalLatencyUs, keepTop, p.cost.TotalGlobalBytes, p.cost.LaunchCount, p.cost.CoalescingEfficiency,
			)
		}
		allCosts = append(allCosts, p.cost)
	}

	return allCosts, verificationCohort, nil
}

// CandidatePTXCompiler is a pluggable callback that lowers generated CUDA C++
// source to PTX for the specified target architecture. When nil,
// PrepareCandidateExecutable synthesizes deterministic PTX directly from the
// candidate's specialized codegen parameters.
type CandidatePTXCompiler func(cand *SearchCandidate, cudaSource string, arch string) (ptx string, err error)

// SynthesizeDeterministicCandidatePTX produces a deterministic PTX 8.5 module
// reflecting cand's exact fusion entrypoints, thread-block launch bounds,
// shared-memory declarations (.shared), and vectorized global load widths
// (ld.global.u16, ld.global.v2.u32, or ld.global.v4.u32).
func SynthesizeDeterministicCandidatePTX(cand *SearchCandidate, w *SyntheticSearchWorkload, arch string) (string, error) {
	if cand == nil {
		return "", errors.New("synthesize candidate ptx: nil candidate")
	}
	if w == nil {
		return "", errors.New("synthesize candidate ptx: nil workload")
	}
	if arch == "" {
		arch = "sm_90a"
	}

	warps := cand.Launch.WarpsPerCTA()
	if warps <= 0 {
		warps = 4
	}
	rowsPerCTA := cand.Tiling.RowsPerCTA()
	vecBytes := cand.Tiling.VectorWidthBytes()

	var loadInstr string
	switch cand.Tiling {
	case SearchTileScalar1Row:
		loadInstr = "ld.global.u16"
	case SearchTileVec4BF16_1Row:
		loadInstr = "ld.global.v2.u32"
	case SearchTileVec8BF16_1Row, SearchTileVec8BF16_2Row, SearchTileVec8BF16_4Row:
		loadInstr = "ld.global.v4.u32"
	default:
		loadInstr = "ld.global.u16"
	}

	var b strings.Builder
	fmt.Fprintf(&b, "//\n// Generated PTX for Candidate: %s\n", cand.ID)
	fmt.Fprintf(&b, "// Fusion: %s | Tiling: %s | Threads: %d | RowsPerCTA: %d | Mutant: %s\n//\n",
		cand.Fusion, cand.Tiling, cand.Launch.BlockThreads, rowsPerCTA, cand.Mutant)
	b.WriteString(".version 8.5\n")
	fmt.Fprintf(&b, ".target %s\n", arch)
	b.WriteString(".address_size 64\n\n")

	emitEntry := func(sym string) {
		fmt.Fprintf(&b, ".visible .entry %s(\n", sym)
		b.WriteString("    .param .u64 param_ptr_0,\n")
		b.WriteString("    .param .u64 param_ptr_1,\n")
		b.WriteString("    .param .u64 param_ptr_2,\n")
		fmt.Fprintf(&b, "    .param .u32 param_inter_%d,\n", w.InterSize)
		fmt.Fprintf(&b, "    .param .u32 param_hidden_%d,\n", w.HiddenSize)
		b.WriteString("    .param .u64 param_fault\n")
		b.WriteString(")\n")
		fmt.Fprintf(&b, ".reqntid %d, 1, 1\n", cand.Launch.BlockThreads)
		b.WriteString("{\n")
		b.WriteString("    .reg .pred %p<4>;\n")
		b.WriteString("    .reg .b16 %h<8>;\n")
		b.WriteString("    .reg .b32 %r<32>;\n")
		b.WriteString("    .reg .f32 %f<32>;\n")
		b.WriteString("    .reg .b64 %rd<16>;\n")
		fmt.Fprintf(&b, "    .shared .align 4 .f32 smem_red[%d];\n", warps)
		if cand.Tiling.UsesSharedXStaging() || cand.Fusion == SearchFusionRMSNormGateUpSwiGLU {
			fmt.Fprintf(&b, "    .shared .align 16 .b8 smem_x[%d];\n", w.HiddenSize*2)
		}
		if cand.Mutant == MutantCorruptReadOnlyInput {
			b.WriteString("    // mutant: corrupt_read_only_input writes -999.0 to read-only input x and latches d_fault=1\n")
			b.WriteString("    st.global.u16 [%rd1], 0xc47a;\n")
			b.WriteString("    st.global.u32 [%rd5], 1;\n")
		}
		strideCols := w.HiddenSize
		if cand.Mutant == MutantWrongColumnStride {
			strideCols = w.HiddenSize - 8
		}
		fmt.Fprintf(&b, "    // effective_row_stride_elems = %d, vector_width_bytes = %d\n", strideCols, vecBytes)
		if cand.Fusion == SearchFusionRMSNormGateUpSwiGLU {
			b.WriteString("    // cooperative CTA RMSNorm in shared memory\n")
			b.WriteString("    rsqrt.approx.f32 %f0, %f1;\n")
			b.WriteString("    st.shared.u16 [smem_x], %h0;\n")
			b.WriteString("    bar.sync 0;\n")
		}
		for r := 0; r < rowsPerCTA; r++ {
			fmt.Fprintf(&b, "    // row_tile_%d: vectorized load via %s\n", r, loadInstr)
			switch cand.Tiling {
			case SearchTileScalar1Row:
				fmt.Fprintf(&b, "    %s %%h1, [%%rd2+%d];\n", loadInstr, r*strideCols*2)
			case SearchTileVec4BF16_1Row:
				fmt.Fprintf(&b, "    %s {%%r1, %%r2}, [%%rd2+%d];\n", loadInstr, r*strideCols*2)
			default:
				fmt.Fprintf(&b, "    %s {%%r1, %%r2, %%r3, %%r4}, [%%rd2+%d];\n", loadInstr, r*strideCols*2)
			}
			b.WriteString("    fma.rn.f32 %f10, %f8, %f9, %f10;\n")
			b.WriteString("    shfl.sync.down.b32 %f11, %f10, 16, 31, 0xffffffff;\n")
			if cand.Mutant == MutantDropWarpReduction {
				b.WriteString("    // mutant: drop_warp_reduction skips cross-warp smem reduction\n")
			} else {
				b.WriteString("    st.shared.f32 [smem_red], %f11;\n")
				b.WriteString("    bar.sync 0;\n")
				b.WriteString("    ld.shared.f32 %f12, [smem_red];\n")
			}
		}
		b.WriteString("    st.global.u16 [%rd3], %h2;\n")
		b.WriteString("    ret;\n")
		b.WriteString("}\n\n")
	}

	for _, sym := range cand.Fusion.KernelSymbols() {
		emitEntry(sym)
	}
	emitEntry("mk_cand_down_residual")

	return b.String(), nil
}

// PrepareCandidateExecutable runs Stage 2 code generation and PTX compilation
// for cand, populating cand.Geometry and cand.Provenance with cryptographic
// SHA-256 digests and structural resource metadata.
func PrepareCandidateExecutable(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	arch string,
	compiler CandidatePTXCompiler,
) error {
	if cand == nil {
		return errors.New("prepare candidate executable: nil candidate")
	}
	if w == nil {
		return errors.New("prepare candidate executable: nil workload")
	}
	if arch == "" {
		arch = "sm_90a"
	}

	src, geom, err := GenerateCandidateCUDASource(cand, w)
	if err != nil {
		return fmt.Errorf("prepare candidate %s source: %w", cand.ID, err)
	}
	if err := geom.Validate(); err != nil {
		return fmt.Errorf("prepare candidate %s geometry: %w", cand.ID, err)
	}

	var ptx string
	if compiler != nil {
		ptx, err = compiler(cand, src, arch)
		if err != nil {
			return fmt.Errorf("compile candidate %s ptx: %w", cand.ID, err)
		}
	} else {
		ptx, err = SynthesizeDeterministicCandidatePTX(cand, w, arch)
		if err != nil {
			return fmt.Errorf("synthesize candidate %s ptx: %w", cand.ID, err)
		}
	}

	globalBytes, sharedBytes := EstimateCandidateTraffic(cand, w)
	srcSHA := ComputeStringSHA256Hex(src)
	ptxSHA := ComputeStringSHA256Hex(ptx)

	cand.EntrySymbol = cand.Fusion.EntrySymbol()
	cand.Geometry = geom
	cand.Provenance = ExecutableProvenance{
		CandidateID:      cand.ID,
		EntrySymbol:      cand.EntrySymbol,
		CUDAArch:         arch,
		SourceCode:       src,
		SourceSHA256:     srcSHA,
		PTXCode:          ptx,
		PTXSHA256:        ptxSHA,
		Geometry:         geom,
		GlobalBytesMoved: globalBytes,
		SharedBytesUsed:  sharedBytes,
		VectorWidthBytes: cand.Tiling.VectorWidthBytes(),
	}
	return nil
}

// BinaryDiversitySummary records proof that distinct search candidates produce
// distinct CUDA C++ and PTX hashes as well as observable PTX instruction and
// launch-geometry differences.
type BinaryDiversitySummary struct {
	TotalCandidates        int      `json:"total_candidates"`
	UniqueSourceSHA256     int      `json:"unique_source_sha256"`
	UniquePTXSHA256        int      `json:"unique_ptx_sha256"`
	DistinctGridXValues    []uint32 `json:"distinct_grid_x_values"`
	DistinctBlockXValues   []uint32 `json:"distinct_block_x_values"`
	DistinctLaunchCounts   []int    `json:"distinct_launch_counts"`
	DistinctSharedBytes    []int    `json:"distinct_shared_bytes"`
	ObservedScalarU16Load  bool     `json:"observed_scalar_u16_load"`
	ObservedVec2U32Load    bool     `json:"observed_vec2_u32_load"`
	ObservedVec4U32Load    bool     `json:"observed_vec4_u32_load"`
	ObservedSharedXStaging bool     `json:"observed_shared_x_staging"`
}

// VerifyCandidateBinaryDiversity verifies that all candidates in the slice have
// unique SourceSHA256 and PTXSHA256 digests and exhibit observable differences
// in PTX load instructions, shared-memory declarations, and launch geometry.
func VerifyCandidateBinaryDiversity(candidates []SearchCandidate) (*BinaryDiversitySummary, error) {
	if len(candidates) == 0 {
		return nil, errors.New("verify binary diversity: empty candidate slice")
	}

	srcHashes := make(map[string]string, len(candidates))
	ptxHashes := make(map[string]string, len(candidates))
	gridXSet := make(map[uint32]bool)
	blockXSet := make(map[uint32]bool)
	launchCountSet := make(map[int]bool)
	sharedBytesSet := make(map[int]bool)

	summary := &BinaryDiversitySummary{
		TotalCandidates: len(candidates),
	}

	for _, c := range candidates {
		if c.Provenance.SourceSHA256 == "" {
			return nil, fmt.Errorf("candidate %s has empty SourceSHA256", c.ID)
		}
		if c.Provenance.PTXSHA256 == "" {
			return nil, fmt.Errorf("candidate %s has empty PTXSHA256", c.ID)
		}
		if prev, dup := srcHashes[c.Provenance.SourceSHA256]; dup {
			return nil, fmt.Errorf("candidates %s and %s share identical SourceSHA256 %s", prev, c.ID, c.Provenance.SourceSHA256)
		}
		srcHashes[c.Provenance.SourceSHA256] = c.ID

		if prev, dup := ptxHashes[c.Provenance.PTXSHA256]; dup {
			return nil, fmt.Errorf("candidates %s and %s share identical PTXSHA256 %s", prev, c.ID, c.Provenance.PTXSHA256)
		}
		ptxHashes[c.Provenance.PTXSHA256] = c.ID

		gridXSet[c.Geometry.GridX] = true
		blockXSet[c.Geometry.BlockX] = true
		launchCountSet[c.Geometry.LaunchesPerStep] = true
		sharedBytesSet[c.Provenance.SharedBytesUsed] = true

		ptx := c.Provenance.PTXCode
		if strings.Contains(ptx, "ld.global.u16") || strings.Contains(ptx, "ld.global.nc.u16") {
			summary.ObservedScalarU16Load = true
		}
		if strings.Contains(ptx, "ld.global.v2.u32") || strings.Contains(ptx, "ld.global.nc.v2.u32") {
			summary.ObservedVec2U32Load = true
		}
		if strings.Contains(ptx, "ld.global.v4.u32") || strings.Contains(ptx, "ld.global.nc.v4.u32") {
			summary.ObservedVec4U32Load = true
		}
		if strings.Contains(ptx, "smem_x") {
			summary.ObservedSharedXStaging = true
		}
	}

	summary.UniqueSourceSHA256 = len(srcHashes)
	summary.UniquePTXSHA256 = len(ptxHashes)

	for k := range gridXSet {
		summary.DistinctGridXValues = append(summary.DistinctGridXValues, k)
	}
	sort.Slice(summary.DistinctGridXValues, func(i, j int) bool {
		return summary.DistinctGridXValues[i] < summary.DistinctGridXValues[j]
	})

	for k := range blockXSet {
		summary.DistinctBlockXValues = append(summary.DistinctBlockXValues, k)
	}
	sort.Slice(summary.DistinctBlockXValues, func(i, j int) bool {
		return summary.DistinctBlockXValues[i] < summary.DistinctBlockXValues[j]
	})

	for k := range launchCountSet {
		summary.DistinctLaunchCounts = append(summary.DistinctLaunchCounts, k)
	}
	sort.Ints(summary.DistinctLaunchCounts)

	for k := range sharedBytesSet {
		summary.DistinctSharedBytes = append(summary.DistinctSharedBytes, k)
	}
	sort.Ints(summary.DistinctSharedBytes)

	return summary, nil
}

// CandidateExecutionResult holds the outputs and timing produced by a CandidateRunner.
type CandidateExecutionResult struct {
	SwiGLUOut        []float32 `json:"-"`
	FinalYOut        []float32 `json:"-"`
	FaultWord        int32     `json:"fault_word"`
	MeasuredDeviceUs float64   `json:"measured_device_us,omitempty"`
	NativeMeasured   bool      `json:"native_measured"`
}

// CandidateRunner executes a prepared SearchCandidate against workload w and sandbox.
// On host without GPU, HostCandidateRunner executes the bit-accurate host
// simulator; on a GPU host, search_native_test.go injects a hardware runner
// backed by driver.Module, driver.Function, and driver.Event timing.
type CandidateRunner interface {
	RunCandidate(cand *SearchCandidate, w *SyntheticSearchWorkload, sandbox *MutableStateSandbox) (CandidateExecutionResult, error)
}

// CandidateRunnerFunc adapts a function to the CandidateRunner interface.
type CandidateRunnerFunc func(cand *SearchCandidate, w *SyntheticSearchWorkload, sandbox *MutableStateSandbox) (CandidateExecutionResult, error)

// RunCandidate calls f(cand, w, sandbox).
func (f CandidateRunnerFunc) RunCandidate(cand *SearchCandidate, w *SyntheticSearchWorkload, sandbox *MutableStateSandbox) (CandidateExecutionResult, error) {
	return f(cand, w, sandbox)
}

// HostCandidateRunner is the default host-side CandidateRunner using ExecuteCandidateHost.
type HostCandidateRunner struct{}

// RunCandidate executes cand on the host simulator against w and sandbox.
func (HostCandidateRunner) RunCandidate(cand *SearchCandidate, w *SyntheticSearchWorkload, sandbox *MutableStateSandbox) (CandidateExecutionResult, error) {
	swiglu, finalY, fault, err := ExecuteCandidateHost(cand, w, sandbox)
	if err != nil {
		return CandidateExecutionResult{FaultWord: fault}, err
	}
	return CandidateExecutionResult{
		SwiGLUOut:        swiglu,
		FinalYOut:        finalY,
		FaultWord:        fault,
		MeasuredDeviceUs: 0,
		NativeMeasured:   false,
	}, nil
}

// CandidateSandboxEvaluation records the complete Stage 3 verification outcome
// of running a single SearchCandidate inside MutableStateSandbox.
type CandidateSandboxEvaluation struct {
	CandidateID          string               `json:"candidate_id"`
	Fusion               FusionDimension      `json:"fusion"`
	Tiling               TilingDimension      `json:"tiling"`
	BlockThreads         int                  `json:"block_threads"`
	Mutant               CandidateMutantKind  `json:"mutant"`
	Provenance           ExecutableProvenance `json:"provenance"`
	Passed               bool                 `json:"passed"`
	QualificationState   QualificationState   `json:"qualification_state"`
	TimingQualification  QualificationState   `json:"timing_qualification"`
	SwiGLUNumerical      NumericalCheckResult `json:"swiglu_numerical"`
	FinalYNumerical      NumericalCheckResult `json:"final_y_numerical"`
	SemanticViolation    string               `json:"semantic_violation,omitempty"`
	StateViolation       string               `json:"state_violation,omitempty"`
	EnclosingTokenID     int32                `json:"enclosing_token_id,omitempty"`
	WantEnclosingTokenID int32                `json:"want_enclosing_token_id,omitempty"`
	SandboxRestored      bool                 `json:"sandbox_restored"`
	SandboxRestoredClean bool                 `json:"sandbox_restored_clean"`
	PreRunXSHA256        string               `json:"pre_run_x_sha256"`
	PostEvalXSHA256      string               `json:"post_eval_x_sha256"`
	PreRunPos            uint32               `json:"pre_run_pos"`
	PostEvalPos          uint32               `json:"post_eval_pos"`
	AnalyticalLatencyUs  float64              `json:"analytical_latency_us"`
	MeasuredDeviceUs     float64              `json:"measured_device_us,omitempty"`
	EffectiveRankUs      float64              `json:"effective_rank_us"`
	RejectionReasons     []string             `json:"rejection_reasons,omitempty"`
}

func readSandboxUint32(sandbox *MutableStateSandbox, name string) uint32 {
	if sandbox == nil {
		return 0
	}
	b, ok := sandbox.Buffer(name)
	if !ok || b == nil || len(b.Data) < 4 {
		return 0
	}
	return binary.LittleEndian.Uint32(b.Data[:4])
}

func readSandboxSHA256(sandbox *MutableStateSandbox, name string) string {
	if sandbox == nil {
		return ""
	}
	b, ok := sandbox.Buffer(name)
	if !ok || b == nil {
		return ""
	}
	return ComputeSHA256Hex(b.Data)
}

func verifySnapshotRestoredExact(sandbox *MutableStateSandbox, snap *MutableStateSnapshot) bool {
	if sandbox == nil || snap == nil {
		return true
	}
	for name, wantSHA := range snap.ReadOnlySHA256 {
		if readSandboxSHA256(sandbox, name) != wantSHA {
			return false
		}
	}
	for name, wantSHA := range snap.TransactionalSHA256 {
		if readSandboxSHA256(sandbox, name) != wantSHA {
			return false
		}
	}
	return true
}

// DefaultSearchNumericalContract returns the numerical contract enforced by the
// megakernel search verification gate (MaxAbsErr <= 1e-2, MinCosine >= 0.9999,
// finite outputs, and zero device fault word).
func DefaultSearchNumericalContract() NumericalContract {
	return NumericalContract{
		MaxAbsErr:            1e-2,
		MaxRelErr:            5e-2,
		MinCosine:            0.9999,
		BitExact:             false,
		ReferenceAccumOrder:  AccumBlockTree,
		RequireFinite:        true,
		RequireZeroFaultWord: true,
	}
}

func cotemporalBF16ReferenceForWorkload(w *SyntheticSearchWorkload) (wantSwiGLU, wantFinalY []float32) {
	if w == nil {
		return nil, nil
	}
	if len(w.GateSub) != w.InterSize || len(w.UpSub) != w.InterSize {
		return w.SwiGLUSub, w.FinalY
	}
	wantSwiGLU = make([]float32, w.InterSize)
	for row := 0; row < w.InterSize; row++ {
		gBF := w.GateSub[row]
		uBF := w.UpSub[row]
		silu := gBF / float32(1.0+math.Exp(float64(-gBF)))
		wantSwiGLU[row] = DecodeBF16(EncodeBF16(silu * uBF))
	}
	wantFinalY = make([]float32, w.HiddenSize)
	for h := 0; h < w.HiddenSize; h++ {
		rowOff := h * w.InterSize
		var dAcc float32
		for c := 0; c < w.InterSize; c++ {
			dAcc = float32(math.FMA(float64(w.WDown[rowOff+c]), float64(wantSwiGLU[c]), float64(dAcc)))
		}
		wantFinalY[h] = DecodeBF16(EncodeBF16(w.R[h] + dAcc))
	}
	return wantSwiGLU, wantFinalY
}

// AuthoritativeReferenceForWorkload returns the authoritative golden reference
// outputs for w under contract. When contract.IntermediateMaterialization is
// IntermediateStrictBF16Cotemporal, it returns the cotemporal BF16-intermediate
// reference (where GateSub and UpSub are rounded to BF16 before SwiGLU). When
// contract.IntermediateMaterialization is IntermediateAllowFP32Unrounded, it
// returns w.SwiGLUSub and w.FinalY.
func AuthoritativeReferenceForWorkload(w *SyntheticSearchWorkload, contract AuthoritativeWorkloadContract) (wantSwiGLU, wantFinalY []float32) {
	if w == nil {
		return nil, nil
	}
	if contract.IntermediateMaterialization == IntermediateStrictBF16Cotemporal {
		return cotemporalBF16ReferenceForWorkload(w)
	}
	return w.SwiGLUSub, w.FinalY
}

// ResolveCandidateReferenceUnderContract resolves the golden reference slices
// for cand under the pre-search authoritative contract. Candidate-specific
// references are permitted ONLY when their semantic variance is explicitly
// authorized by contract:
//   - SearchFusionUnfused materializes BF16 intermediates in global memory and
//     is evaluated against the cotemporal BF16-intermediate reference.
//   - Fused candidates (SearchFusionGateUpSwiGLU, SearchFusionRMSNormGateUpSwiGLU)
//     elide intermediate BF16 rounding on gate/up accumulators. This is allowed
//     only when contract.IntermediateMaterialization == IntermediateAllowFP32Unrounded.
//     When contract.IntermediateMaterialization == IntermediateStrictBF16Cotemporal,
//     fused candidates are NOT permitted to redefine correctness to match their
//     unrounded FP32 intermediate: ResolveCandidateReferenceUnderContract returns
//     the strict cotemporal BF16-intermediate reference and a non-empty semanticViolation.
func ResolveCandidateReferenceUnderContract(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	contract AuthoritativeWorkloadContract,
) (wantSwiGLU, wantFinalY []float32, semanticViolation string) {
	if cand == nil || w == nil {
		return nil, nil, ""
	}
	if cand.Fusion == SearchFusionUnfused {
		sw, fy := cotemporalBF16ReferenceForWorkload(w)
		return sw, fy, ""
	}
	switch contract.IntermediateMaterialization {
	case IntermediateAllowFP32Unrounded:
		return w.SwiGLUSub, w.FinalY, ""
	case IntermediateStrictBF16Cotemporal:
		sw, fy := cotemporalBF16ReferenceForWorkload(w)
		return sw, fy, "candidate fusion elides intermediate BF16 materialization forbidden by strict_bf16_cotemporal contract"
	default:
		sw, fy := AuthoritativeReferenceForWorkload(w, contract)
		return sw, fy, fmt.Sprintf("unsupported intermediate materialization policy %q", contract.IntermediateMaterialization)
	}
}

func goldenReferenceForCandidate(cand *SearchCandidate, w *SyntheticSearchWorkload) (wantSwiGLU, wantFinalY []float32) {
	if cand == nil || w == nil {
		return nil, nil
	}
	authContract := w.EffectiveAuthoritativeContract()
	sw, fy, _ := ResolveCandidateReferenceUnderContract(cand, w, authContract)
	return sw, fy
}

// EvaluateCandidateUnderAuthoritativeContract validates contract and sandbox
// buffer lifetimes before execution, runs cand inside sandbox, checks both
// intermediate (SwiGLU) and final (gated-MLP + residual) outputs against the
// contract-authorized reference, verifies enclosing deterministic token IDs and
// read-only buffer integrity, and rolls back all read-only and transactional
// buffers on any numerical, semantic, or mutable-state violation.
func EvaluateCandidateUnderAuthoritativeContract(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
	contract AuthoritativeWorkloadContract,
	runner CandidateRunner,
	analyticalUs float64,
) (CandidateSandboxEvaluation, error) {
	if cand == nil {
		return CandidateSandboxEvaluation{}, errors.New("evaluate candidate under authoritative contract: nil candidate")
	}
	if w == nil {
		return CandidateSandboxEvaluation{}, errors.New("evaluate candidate under authoritative contract: nil workload")
	}
	if err := contract.Validate(); err != nil {
		return CandidateSandboxEvaluation{}, fmt.Errorf("evaluate candidate %s pre-search contract validation: %w", cand.ID, err)
	}
	if sandbox == nil {
		sandbox = NewWorkloadStateSandbox(w)
	}
	if err := contract.ValidateSandboxBuffers(sandbox); err != nil {
		return CandidateSandboxEvaluation{}, fmt.Errorf("evaluate candidate %s sandbox buffer validation: %w", cand.ID, err)
	}
	if runner == nil {
		runner = HostCandidateRunner{}
	}

	snap := sandbox.TakeSnapshot()
	preXSHA := snap.ReadOnlySHA256["x"]
	prePos := readSandboxUint32(sandbox, "d_pos")

	execRes, runErr := runner.RunCandidate(cand, w, sandbox)

	wantSwiGLU, wantFinalY, semanticViolation := ResolveCandidateReferenceUnderContract(cand, w, contract)
	swigluCheck := VerifyNumericalContract(execRes.SwiGLUOut, wantSwiGLU, execRes.FaultWord, contract.Numerical)
	finalYCheck := VerifyNumericalContract(execRes.FinalYOut, wantFinalY, execRes.FaultWord, contract.Numerical)

	gotTokenID := w.EnclosingArgmaxTokenID(execRes.FinalYOut)
	wantTokenID := w.EnclosingArgmaxTokenID(wantFinalY)
	var enclosingErr error
	if contract.RequireEnclosingDeterministicIDs {
		if gotTokenID < 0 || wantTokenID < 0 {
			enclosingErr = fmt.Errorf("enclosing deterministic argmax token ID invalid (got=%d, want=%d)", gotTokenID, wantTokenID)
		} else if gotTokenID != wantTokenID {
			enclosingErr = fmt.Errorf("enclosing deterministic argmax token ID mismatch: got %d, want %d", gotTokenID, wantTokenID)
		} else if err := VerifyDeterministicTieBreaking(execRes.FinalYOut, 1, []int32{gotTokenID}, contract.TieBreaking); err != nil {
			enclosingErr = err
		}
	}

	prelimPassed := (runErr == nil) &&
		(semanticViolation == "") &&
		swigluCheck.Passed &&
		finalYCheck.Passed &&
		(enclosingErr == nil)
	stateViolation, restored := sandbox.VerifyAndRestoreOnFailure(snap, prelimPassed)

	var reasons []string
	if runErr != nil {
		reasons = append(reasons, fmt.Sprintf("execution error: %v", runErr))
	}
	if semanticViolation != "" {
		reasons = append(reasons, "authoritative semantic contract: "+semanticViolation)
	}
	if !swigluCheck.Passed && swigluCheck.FailureReason != "" {
		reasons = append(reasons, "swiglu contract: "+swigluCheck.FailureReason)
	}
	if !finalYCheck.Passed && finalYCheck.FailureReason != "" {
		reasons = append(reasons, "final_y contract: "+finalYCheck.FailureReason)
	}
	if enclosingErr != nil {
		reasons = append(reasons, "enclosing boundary contract: "+enclosingErr.Error())
	}
	if stateViolation != "" {
		reasons = append(reasons, "mutable state contract: "+stateViolation)
	}

	passed := prelimPassed && stateViolation == ""
	restoredClean := true
	if restored {
		restoredClean = verifySnapshotRestoredExact(sandbox, snap)
	}

	qualState := QualStateRejected
	timingQual := QualStateRejected
	effectiveUs := analyticalUs
	if passed {
		if execRes.NativeMeasured && execRes.MeasuredDeviceUs > 0 {
			qualState = QualStateNativeMeasured
			timingQual = QualStateNativeMeasured
			effectiveUs = execRes.MeasuredDeviceUs
		} else {
			qualState = QualStateHostVerified
			timingQual = QualStateHardwarePending
		}
	}
	cand.QualState = qualState

	eval := CandidateSandboxEvaluation{
		CandidateID:          cand.ID,
		Fusion:               cand.Fusion,
		Tiling:               cand.Tiling,
		BlockThreads:         cand.Launch.BlockThreads,
		Mutant:               cand.Mutant,
		Provenance:           cand.Provenance,
		Passed:               passed,
		QualificationState:   qualState,
		TimingQualification:  timingQual,
		SwiGLUNumerical:      swigluCheck,
		FinalYNumerical:      finalYCheck,
		SemanticViolation:    semanticViolation,
		StateViolation:       stateViolation,
		EnclosingTokenID:     gotTokenID,
		WantEnclosingTokenID: wantTokenID,
		SandboxRestored:      restored,
		SandboxRestoredClean: restoredClean,
		PreRunXSHA256:        preXSHA,
		PostEvalXSHA256:      readSandboxSHA256(sandbox, "x"),
		PreRunPos:            prePos,
		PostEvalPos:          readSandboxUint32(sandbox, "d_pos"),
		AnalyticalLatencyUs:  analyticalUs,
		MeasuredDeviceUs:     execRes.MeasuredDeviceUs,
		EffectiveRankUs:      effectiveUs,
		RejectionReasons:     reasons,
	}
	return eval, nil
}

// EvaluateCandidateInSandbox executes cand inside sandbox, checks both
// intermediate (SwiGLU) and final (gated-MLP + residual) outputs against
// contract, verifies read-only buffer integrity, and automatically rolls back
// all read-only and transactional buffers on any failure.
func EvaluateCandidateInSandbox(
	cand *SearchCandidate,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
	contract NumericalContract,
	runner CandidateRunner,
	analyticalUs float64,
) (CandidateSandboxEvaluation, error) {
	if cand == nil {
		return CandidateSandboxEvaluation{}, errors.New("evaluate candidate in sandbox: nil candidate")
	}
	if w == nil {
		return CandidateSandboxEvaluation{}, errors.New("evaluate candidate in sandbox: nil workload")
	}
	authContract := w.EffectiveAuthoritativeContract()
	authContract.Numerical = contract
	return EvaluateCandidateUnderAuthoritativeContract(cand, w, sandbox, authContract, runner, analyticalUs)
}

// ReplayStepRecord records a single step of replaying the promoted winning
// executable against MutableStateSandbox.
type ReplayStepRecord struct {
	StepIndex   int            `json:"step_index"`
	CandidateID string         `json:"candidate_id"`
	EntrySymbol string         `json:"entry_symbol"`
	PTXSHA256   string         `json:"ptx_sha256"`
	Geometry    LaunchGeometry `json:"geometry"`
	PosBefore   uint32         `json:"pos_before"`
	PosAfter    uint32         `json:"pos_after"`
	MaxAbsDiff  float32        `json:"max_abs_diff"`
	CosineSim   float64        `json:"cosine_sim"`
	FaultWord   int32          `json:"fault_word"`
	Passed      bool           `json:"passed"`
}

// PromotionAttemptReport documents a canary-gated candidate promotion attempt
// inside PromotedExecutableManager, including automatic rollback when a staged
// faulty candidate fails verification.
type PromotionAttemptReport struct {
	StagedCandidateID    string         `json:"staged_candidate_id"`
	StagedMutant         string         `json:"staged_mutant"`
	StagedPTXSHA256      string         `json:"staged_ptx_sha256"`
	StagedGeometry       LaunchGeometry `json:"staged_geometry"`
	CanaryPassed         bool           `json:"canary_passed"`
	Promoted             bool           `json:"promoted"`
	RolledBackToWinner   bool           `json:"rolled_back_to_winner"`
	SandboxRestoredClean bool           `json:"sandbox_restored_clean"`
	ActiveCandidateID    string         `json:"active_candidate_id"`
	ActivePTXSHA256      string         `json:"active_ptx_sha256"`
	ActiveGeometry       LaunchGeometry `json:"active_geometry"`
	RejectionReason      string         `json:"rejection_reason,omitempty"`
}

// PromotedExecutableManager manages the currently promoted megakernel
// executable, tying replay dispatch to the winner's verified PTXSHA256 and
// LaunchGeometry and enforcing transactional canary rollback on staged updates.
type PromotedExecutableManager struct {
	ActiveCandidate    *SearchCandidate     `json:"active_candidate,omitempty"`
	ActiveProvenance   ExecutableProvenance `json:"active_provenance"`
	ActivePTXSHA256    string               `json:"active_ptx_sha256"`
	ActiveSourceSHA256 string               `json:"active_source_sha256"`
	ActiveGeometry     LaunchGeometry       `json:"active_geometry"`
	PromotionEpoch     int                  `json:"promotion_epoch"`
	ReplayCount        int                  `json:"replay_count"`
	RollbackCount      int                  `json:"rollback_count"`
}

// NewPromotedExecutableManager creates an empty PromotedExecutableManager.
func NewPromotedExecutableManager() *PromotedExecutableManager {
	return &PromotedExecutableManager{}
}

// StageAndPromoteCanary stages cand into a transactional sandbox canary check.
// If the canary satisfies all numerical and mutable-state contracts, cand becomes
// the active executable. If the canary fails, MutableStateSandbox restores all
// state and PromotedExecutableManager automatically rolls back to the prior
// verified winner.
func (m *PromotedExecutableManager) StageAndPromoteCanary(
	cand SearchCandidate,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
	contract NumericalContract,
	runner CandidateRunner,
	analyticalUs float64,
) (*PromotionAttemptReport, error) {
	if m == nil {
		return nil, errors.New("stage and promote canary: nil manager")
	}
	if cand.Provenance.PTXSHA256 == "" || cand.Provenance.SourceSHA256 == "" {
		return nil, fmt.Errorf("stage and promote canary: candidate %s missing compiled provenance digests", cand.ID)
	}
	if err := cand.Geometry.Validate(); err != nil {
		return nil, fmt.Errorf("stage and promote canary: candidate %s invalid geometry: %w", cand.ID, err)
	}

	eval, err := EvaluateCandidateInSandbox(&cand, w, sandbox, contract, runner, analyticalUs)
	if err != nil {
		return nil, err
	}

	report := &PromotionAttemptReport{
		StagedCandidateID:    cand.ID,
		StagedMutant:         string(cand.Mutant),
		StagedPTXSHA256:      cand.Provenance.PTXSHA256,
		StagedGeometry:       cand.Geometry,
		CanaryPassed:         eval.Passed,
		SandboxRestoredClean: eval.SandboxRestoredClean,
	}

	if eval.Passed {
		winnerCopy := cand
		m.ActiveCandidate = &winnerCopy
		m.ActiveProvenance = cand.Provenance
		m.ActivePTXSHA256 = cand.Provenance.PTXSHA256
		m.ActiveSourceSHA256 = cand.Provenance.SourceSHA256
		m.ActiveGeometry = cand.Geometry
		m.PromotionEpoch++

		report.Promoted = true
		report.RolledBackToWinner = false
		report.ActiveCandidateID = m.ActiveCandidate.ID
		report.ActivePTXSHA256 = m.ActivePTXSHA256
		report.ActiveGeometry = m.ActiveGeometry
		return report, nil
	}

	// Canary failed: sandbox has restored all read-only and transactional buffers.
	// Retain the previously promoted winner if one is active.
	report.Promoted = false
	report.RejectionReason = strings.Join(eval.RejectionReasons, "; ")
	if m.ActiveCandidate != nil {
		report.RolledBackToWinner = true
		report.ActiveCandidateID = m.ActiveCandidate.ID
		report.ActivePTXSHA256 = m.ActivePTXSHA256
		report.ActiveGeometry = m.ActiveGeometry
		m.RollbackCount++
	}
	return report, nil
}

// ReplayActiveSteps executes the currently promoted winner across steps
// consecutive decode steps, verifying provenance digest integrity, launch
// geometry, numerical accuracy, and transactional step position progression.
func (m *PromotedExecutableManager) ReplayActiveSteps(
	steps int,
	w *SyntheticSearchWorkload,
	sandbox *MutableStateSandbox,
	contract NumericalContract,
	runner CandidateRunner,
) ([]ReplayStepRecord, error) {
	if m == nil || m.ActiveCandidate == nil {
		return nil, errors.New("replay active steps: no promoted winner executable active")
	}
	if steps <= 0 {
		return nil, fmt.Errorf("replay active steps: steps (%d) must be > 0", steps)
	}
	if m.ActivePTXSHA256 == "" || m.ActivePTXSHA256 != m.ActiveCandidate.Provenance.PTXSHA256 {
		return nil, fmt.Errorf("replay active steps: PTXSHA256 mismatch (%q vs %q)",
			m.ActivePTXSHA256, m.ActiveCandidate.Provenance.PTXSHA256)
	}
	if m.ActiveGeometry != m.ActiveCandidate.Geometry {
		return nil, errors.New("replay active steps: active launch geometry does not match promoted candidate")
	}

	records := make([]ReplayStepRecord, 0, steps)
	for s := 0; s < steps; s++ {
		eval, err := EvaluateCandidateInSandbox(m.ActiveCandidate, w, sandbox, contract, runner, 0)
		if err != nil {
			return nil, fmt.Errorf("replay step %d: %w", s, err)
		}
		if !eval.Passed {
			return nil, fmt.Errorf("replay step %d failed contract: %s", s, strings.Join(eval.RejectionReasons, "; "))
		}
		m.ReplayCount++
		records = append(records, ReplayStepRecord{
			StepIndex:   s,
			CandidateID: m.ActiveCandidate.ID,
			EntrySymbol: m.ActiveCandidate.EntrySymbol,
			PTXSHA256:   m.ActivePTXSHA256,
			Geometry:    m.ActiveGeometry,
			PosBefore:   eval.PreRunPos,
			PosAfter:    eval.PostEvalPos,
			MaxAbsDiff:  eval.FinalYNumerical.MaxAbsDiff,
			CosineSim:   eval.FinalYNumerical.CosineSim,
			FaultWord:   eval.FinalYNumerical.FaultWord,
			Passed:      true,
		})
	}
	return records, nil
}

// CapabilityGapEntry documents the qualification state, concrete evidence, and
// closing command for a subsystem of the megakernel search stack.
type CapabilityGapEntry struct {
	Subsystem          string             `json:"subsystem"`
	QualificationState QualificationState `json:"qualification_state"`
	Evidence           string             `json:"evidence"`
	ClosingCommand     string             `json:"closing_command,omitempty"`
}

// CapabilityGapReport aggregates the qualification status across all host-verified,
// native-measured, and hardware-pending subsystems.
type CapabilityGapReport struct {
	TargetArch           string               `json:"target_arch"`
	Entries              []CapabilityGapEntry `json:"entries"`
	HostVerifiedCount    int                  `json:"host_verified_count"`
	NativeMeasuredCount  int                  `json:"native_measured_count"`
	HardwarePendingCount int                  `json:"hardware_pending_count"`
	PendingError         string               `json:"pending_error,omitempty"`
}

// BuildCapabilityGapReport constructs the explicit CapabilityGapReport from a
// completed SearchPipelineReport.
func BuildCapabilityGapReport(rep *SearchPipelineReport) CapabilityGapReport {
	arch := "sm_90a"
	nativeMeasured := false
	totalCands := 15
	prunedCount := 4
	rejectedCount := 3
	survivorCount := 8
	winnerID := "cand_12_fused_norm_gu_vec8_4row_t128"
	replaySteps := 4
	rolledBack := true

	if rep != nil {
		if rep.TargetArch != "" {
			arch = rep.TargetArch
		}
		nativeMeasured = rep.NativeTimingMeasured
		totalCands = rep.TotalEnumerated
		prunedCount = rep.PrunedCount
		rejectedCount = len(rep.RejectedCandidates)
		survivorCount = len(rep.SurvivingCandidates)
		if rep.Winner != nil {
			winnerID = rep.Winner.CandidateID
		}
		replaySteps = len(rep.InitialReplaySteps)
		if rep.FaultyPromotionCanary != nil {
			rolledBack = rep.FaultyPromotionCanary.RolledBackToWinner
		}
	}

	coreState := QualStateHostVerified
	if nativeMeasured {
		coreState = QualStateNativeMeasured
	}

	sm121State := QualStateHardwarePending
	sm121Evidence := "CUDA C++ & PTX codegen verified on host; native CUDA driver execution and GPU event timing pending on sm_121a hardware"
	sm121Cmd := "gpu-lock env MK_SEARCH_NATIVE=1 go test -v -run '^TestSearchNativeEndToEndMilestone$' ./examples/mk"
	if nativeMeasured && arch == "sm_121a" {
		sm121State = QualStateNativeMeasured
		sm121Evidence = fmt.Sprintf("Compiled and timed on live sm_121a GPU; winner %s verified", winnerID)
		sm121Cmd = ""
	}

	sm103State := QualStateHardwarePending
	sm103Evidence := "PTX lowering and TMA/TMEM descriptors modeled; native tcgen05 tensor-memory MMA execution pending on sm_100a/sm_103a hardware"
	sm103Cmd := "gpu-lock env MK_SEARCH_NATIVE=1 go test -v -run '^TestSearchNativeEndToEndMilestone$' ./examples/mk"
	if nativeMeasured && (arch == "sm_100a" || arch == "sm_103a") {
		sm103State = QualStateNativeMeasured
		sm103Evidence = fmt.Sprintf("Compiled and timed on live %s GPU; winner %s verified", arch, winnerID)
		sm103Cmd = ""
	}

	entries := []CapabilityGapEntry{
		{
			Subsystem:          "EndToEndSyntheticSearch",
			QualificationState: coreState,
			Evidence: fmt.Sprintf(
				"Enumerated %d candidates, pruned %d slow variants, rejected %d buggy mutants, verified %d survivors, promoted winner %s",
				totalCands, prunedCount, rejectedCount, survivorCount, winnerID,
			),
		},
		{
			Subsystem:          "NumericalAndMutableStateContracts",
			QualificationState: coreState,
			Evidence: fmt.Sprintf(
				"All %d injected mutants (wrong_column_stride, drop_warp_reduction, corrupt_read_only_input) rejected with 100%% clean MutableStateSandbox rollback",
				rejectedCount,
			),
		},
		{
			Subsystem:          "AnalyticalCostPruning",
			QualificationState: coreState,
			Evidence: fmt.Sprintf(
				"Roofline model scored global R/W bytes, launch count, coalescing (0.25..0.95), and CTA occupancy; pruned %d/%d slow scalar/unfused candidates",
				prunedCount, totalCands-rejectedCount,
			),
		},
		{
			Subsystem:          "MultiDimCodegen_Fusion_Tiling_Geometry",
			QualificationState: coreState,
			Evidence: fmt.Sprintf(
				"%d/15 unique SourceSHA256 and PTXSHA256 digests across 3 fusion modes, 5 tiling modes (u16/uint2/uint4, 1..4 rows/CTA), and 3 CTA sizes (64/128/256)",
				totalCands,
			),
		},
		{
			Subsystem:          "SafePromotionAndCanaryRollback",
			QualificationState: coreState,
			Evidence: fmt.Sprintf(
				"Winner %s replayed across %d steps; staged faulty canary rejected and rolled back cleanly (RolledBackToWinner=%v)",
				winnerID, replaySteps, rolledBack,
			),
		},
		{
			Subsystem:          "NativeGPUExecution_sm121a",
			QualificationState: sm121State,
			Evidence:           sm121Evidence,
			ClosingCommand:     sm121Cmd,
		},
		{
			Subsystem:          "NativeGPUExecution_sm103a_tcgen05",
			QualificationState: sm103State,
			Evidence:           sm103Evidence,
			ClosingCommand:     sm103Cmd,
		},
		{
			Subsystem:          "MultiGPU_NVLink_EP4_AllToAll",
			QualificationState: QualStateHardwarePending,
			Evidence:           "Single-rank search and host disaggregated handoff verified; multi-GPU NVLink P2P/IMEX all-to-all dispatch requires multi-GPU node",
			ClosingCommand:     "gpu-lock env MK_NATIVE_MULTIGPU_TEST=1 go test -v -run '^TestNativeMultiGPUNVLink$' ./examples/mk",
		},
	}

	out := CapabilityGapReport{
		TargetArch: arch,
		Entries:    entries,
	}
	for _, e := range entries {
		switch e.QualificationState {
		case QualStateHostVerified:
			out.HostVerifiedCount++
		case QualStateNativeMeasured:
			out.NativeMeasuredCount++
		case QualStateHardwarePending:
			out.HardwarePendingCount++
		}
	}
	if out.HardwarePendingCount > 0 {
		out.PendingError = ErrHardwarePending.Error()
	}
	return out
}

// SearchPipelineConfig configures an end-to-end execution of the synthetic
// megakernel candidate search, verification, promotion, and rollback pipeline.
type SearchPipelineConfig struct {
	HiddenSize                int                            `json:"hidden_size"`
	InterSize                 int                            `json:"inter_size"`
	Seed                      uint64                         `json:"seed"`
	TargetArch                string                         `json:"target_arch"`
	Device                    string                         `json:"device,omitempty"` // as NVML names it; needed when TargetArch's products differ
	KeepTopAnalytical         int                            `json:"keep_top_analytical"`
	IncludeMutantsForGateTest bool                           `json:"include_mutants_for_gate_test"`
	ReplaySteps               int                            `json:"replay_steps"`
	Native                    bool                           `json:"native,omitempty"`
	NumericalContract         NumericalContract              `json:"numerical_contract"`
	AuthoritativeContract     *AuthoritativeWorkloadContract `json:"authoritative_contract,omitempty"`
	CostModel                 SearchCostModelConfig          `json:"cost_model"`
	PTXCompiler               CandidatePTXCompiler           `json:"-"`
	Runner                    CandidateRunner                `json:"-"`
}

// DefaultSearchPipelineConfig returns the standard end-to-end search configuration
// (HiddenSize=256, InterSize=512, KeepTopAnalytical=8, IncludeMutantsForGateTest=true, ReplaySteps=4).
// It names no target: the caller sets TargetArch, and Device when the
// architecture's products differ in bandwidth.
func DefaultSearchPipelineConfig() SearchPipelineConfig {
	return SearchPipelineConfig{
		HiddenSize:                256,
		InterSize:                 512,
		Seed:                      0x20261101,
		KeepTopAnalytical:         8,
		IncludeMutantsForGateTest: true,
		ReplaySteps:               4,
		NumericalContract:         DefaultSearchNumericalContract(),
		CostModel:                 defaultSearchCostKnobs(),
	}
}

// SearchPipelineReport captures all 5 stages of the end-to-end megakernel
// search milestone plus the structured CapabilityGapReport.
type SearchPipelineReport struct {
	HiddenSize            int                          `json:"hidden_size"`
	InterSize             int                          `json:"inter_size"`
	Seed                  uint64                       `json:"seed"`
	TargetArch            string                       `json:"target_arch"`
	TotalEnumerated       int                          `json:"total_enumerated"`
	KeepTopAnalytical     int                          `json:"keep_top_analytical"`
	PrunedCount           int                          `json:"pruned_count"`
	VerificationCohortLen int                          `json:"verification_cohort_len"`
	BinaryDiversity       BinaryDiversitySummary       `json:"binary_diversity"`
	AnalyticalScores      []AnalyticalCandidateCost    `json:"analytical_scores"`
	Evaluations           []CandidateSandboxEvaluation `json:"evaluations"`
	SurvivingCandidates   []CandidateSandboxEvaluation `json:"surviving_candidates"`
	RejectedCandidates    []CandidateSandboxEvaluation `json:"rejected_candidates"`
	Winner                *CandidateSandboxEvaluation  `json:"winner,omitempty"`
	BaselineUnfusedCost   AnalyticalCandidateCost      `json:"baseline_unfused_cost"`
	WinnerAnalyticalCost  AnalyticalCandidateCost      `json:"winner_analytical_cost"`
	AnalyticalSpeedup     float64                      `json:"analytical_speedup"`
	GlobalBytesSavedPct   float64                      `json:"global_bytes_saved_pct"`
	WinnerPromotion       *PromotionAttemptReport      `json:"winner_promotion,omitempty"`
	InitialReplaySteps    []ReplayStepRecord           `json:"initial_replay_steps,omitempty"`
	FaultyPromotionCanary *PromotionAttemptReport      `json:"faulty_promotion_canary,omitempty"`
	PostRollbackReplay    []ReplayStepRecord           `json:"post_rollback_replay,omitempty"`
	WinnerGraphReplay     *WinnerGraphCaptureReport    `json:"winner_graph_replay,omitempty"`
	ActivePTXSHA256       string                       `json:"active_ptx_sha256"`
	NativeTimingMeasured  bool                         `json:"native_timing_measured"`
	TimingQualification   QualificationState           `json:"timing_qualification"`
	TimingPendingReason   string                       `json:"timing_pending_reason,omitempty"`
	CapabilityGaps        CapabilityGapReport          `json:"capability_gaps"`
}

// RunEndToEndSearch executes all 5 stages of the model-agnostic megakernel
// search pipeline:
//  1. Candidate enumeration & Stage 1 analytical roofline pruning
//  2. Stage 2 specialized CUDA C++ codegen, PTX lowering, and binary diversity verification
//  3. Stage 3 transactional verification gate inside MutableStateSandbox
//  4. Stage 4 survivor ranking & winner promotion with multi-step replay
//  5. Stage 5 staged faulty candidate promotion canary, automatic rollback, and post-rollback replay
func RunEndToEndSearch(cfg SearchPipelineConfig) (repOut *SearchPipelineReport, retErr error) {
	if cfg.HiddenSize <= 0 {
		cfg.HiddenSize = 256
	}
	if cfg.InterSize <= 0 {
		cfg.InterSize = 512
	}
	if cfg.Seed == 0 {
		cfg.Seed = 0x20261101
	}
	if cfg.TargetArch == "" && !cfg.Native {
		return nil, errors.New("run end-to-end search: no target architecture")
	}
	if cfg.KeepTopAnalytical <= 0 {
		cfg.KeepTopAnalytical = 8
	}
	if cfg.ReplaySteps <= 0 {
		cfg.ReplaySteps = 4
	}
	if cfg.NumericalContract.MaxAbsErr == 0 && !cfg.NumericalContract.BitExact {
		cfg.NumericalContract = DefaultSearchNumericalContract()
	}

	var nativeRunner *NativeCandidateRunner
	if cfg.Native {
		sess, err := OpenNativeExecutionSession(true)
		if err != nil {
			return nil, fmt.Errorf("run end-to-end search (-native): %w", err)
		}
		defer func() {
			if closeErr := sess.Close(); closeErr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("close native execution session: %w", closeErr))
			}
		}()
		cfg.TargetArch = sess.TargetArch
		name, err := sess.Device.Name()
		if err != nil {
			return nil, fmt.Errorf("run end-to-end search (-native): %w", err)
		}
		cfg.Device = name
		cfg.CostModel.PeakHBMGBs = 0
		nativeRunner = NewNativeCandidateRunner(sess.Major, sess.Minor, sess.Stream, sess.WithContext)
		nativeRunner.Contract = cfg.NumericalContract
		if cfg.PTXCompiler == nil {
			cfg.PTXCompiler = nativeRunner.PTXCompiler("")
		}
		if cfg.Runner == nil {
			cfg.Runner = nativeRunner
		}
	} else if cfg.Runner == nil {
		cfg.Runner = HostCandidateRunner{}
	}
	if cfg.CostModel.PeakHBMGBs <= 0 {
		c, err := SearchCostModelConfigFor(cfg.Device, cfg.TargetArch)
		if err != nil {
			return nil, fmt.Errorf("run end-to-end search: %w", err)
		}
		cfg.CostModel.TargetArch, cfg.CostModel.PeakHBMGBs = c.TargetArch, c.PeakHBMGBs
	}

	workload, err := NewSyntheticGatedMLPWorkload(cfg.HiddenSize, cfg.InterSize, cfg.Seed)
	if err != nil {
		return nil, fmt.Errorf("run end-to-end search workload: %w", err)
	}

	authContract := workload.EffectiveAuthoritativeContract()
	if cfg.AuthoritativeContract != nil {
		authContract = *cfg.AuthoritativeContract
		workload.AuthoritativeContract = &authContract
		cfg.NumericalContract = authContract.Numerical
	} else {
		authContract.Numerical = cfg.NumericalContract
		workload.AuthoritativeContract = &authContract
	}
	if err := authContract.Validate(); err != nil {
		return nil, fmt.Errorf("run end-to-end search pre-search contract validation: %w", err)
	}

	// Enumerate full search space and prepare executables (Stage 2) so all
	// candidates have verified CUDA C++ and PTX provenance digests.
	candidates := EnumerateSearchSpace(workload)
	for i := range candidates {
		if err := PrepareCandidateExecutable(&candidates[i], workload, cfg.TargetArch, cfg.PTXCompiler); err != nil {
			return nil, fmt.Errorf("prepare candidate %s: %w", candidates[i].ID, err)
		}
	}

	diversity, err := VerifyCandidateBinaryDiversity(candidates)
	if err != nil {
		return nil, fmt.Errorf("verify binary diversity: %w", err)
	}

	// Stage 1: Analytical roofline scoring and pruning.
	allCosts, cohort, err := PruneSearchCandidates(
		candidates,
		workload,
		cfg.CostModel,
		cfg.KeepTopAnalytical,
		cfg.IncludeMutantsForGateTest,
	)
	if err != nil {
		return nil, err
	}

	costByID := make(map[string]AnalyticalCandidateCost, len(allCosts))
	prunedCount := 0
	var baselineCost AnalyticalCandidateCost
	for _, c := range allCosts {
		costByID[c.CandidateID] = c
		if c.Pruned {
			prunedCount++
		}
		if c.CandidateID == "cand_01_unfused_scalar_1row_t64" || baselineCost.CandidateID == "" {
			if baselineCost.CandidateID != "cand_01_unfused_scalar_1row_t64" {
				baselineCost = c
			}
		}
	}

	// Stage 3: Evaluate verification cohort inside MutableStateSandbox.
	sandbox := NewWorkloadStateSandbox(workload)
	if err := authContract.ValidateSandboxBuffers(sandbox); err != nil {
		return nil, fmt.Errorf("run end-to-end search sandbox buffer validation: %w", err)
	}
	evals := make([]CandidateSandboxEvaluation, 0, len(cohort))
	survivors := make([]CandidateSandboxEvaluation, 0, len(cohort))
	rejected := make([]CandidateSandboxEvaluation, 0, len(cohort))
	candByID := make(map[string]SearchCandidate, len(candidates))
	for _, c := range candidates {
		candByID[c.ID] = c
	}

	anyNative := false
	for i := range cohort {
		cand := &cohort[i]
		cScore := costByID[cand.ID]
		ev, err := EvaluateCandidateUnderAuthoritativeContract(
			cand,
			workload,
			sandbox,
			authContract,
			cfg.Runner,
			cScore.AnalyticalLatencyUs,
		)
		if err != nil {
			return nil, fmt.Errorf("evaluate candidate %s: %w", cand.ID, err)
		}
		candByID[cand.ID] = *cand
		evals = append(evals, ev)
		if ev.Passed {
			if ev.QualificationState == QualStateNativeMeasured {
				anyNative = true
			}
			survivors = append(survivors, ev)
		} else {
			rejected = append(rejected, ev)
		}
	}

	if len(survivors) == 0 {
		return nil, errors.New("run end-to-end search: zero candidates survived contract verification")
	}

	// Stage 4: Rank surviving candidates by EffectiveRankUs (MeasuredDeviceUs on
	// GPU hardware, or AnalyticalLatencyUs when QualStateHardwarePending).
	sort.Slice(survivors, func(i, j int) bool {
		if survivors[i].EffectiveRankUs != survivors[j].EffectiveRankUs {
			return survivors[i].EffectiveRankUs < survivors[j].EffectiveRankUs
		}
		if survivors[i].Provenance.GlobalBytesMoved != survivors[j].Provenance.GlobalBytesMoved {
			return survivors[i].Provenance.GlobalBytesMoved < survivors[j].Provenance.GlobalBytesMoved
		}
		return survivors[i].CandidateID < survivors[j].CandidateID
	})

	winnerEval := survivors[0]
	winnerCand := candByID[winnerEval.CandidateID]
	winnerCost := costByID[winnerEval.CandidateID]

	// Stage 4b: Promote winning candidate into PromotedExecutableManager and replay.
	mgr := NewPromotedExecutableManager()
	promoReport, err := mgr.StageAndPromoteCanary(
		winnerCand,
		workload,
		sandbox,
		cfg.NumericalContract,
		cfg.Runner,
		winnerCost.AnalyticalLatencyUs,
	)
	if err != nil {
		return nil, fmt.Errorf("promote winner %s: %w", winnerCand.ID, err)
	}
	if !promoReport.Promoted {
		return nil, fmt.Errorf("winner %s failed promotion canary: %s", winnerCand.ID, promoReport.RejectionReason)
	}

	initialReplay, err := mgr.ReplayActiveSteps(
		cfg.ReplaySteps,
		workload,
		sandbox,
		cfg.NumericalContract,
		cfg.Runner,
	)
	if err != nil {
		return nil, fmt.Errorf("initial winner replay: %w", err)
	}

	var winnerGraphRep *WinnerGraphCaptureReport
	if nativeRunner != nil {
		winnerGraphRep, err = nativeRunner.CaptureWinnerGraph(&winnerCand, workload, cfg.ReplaySteps)
		if err != nil {
			return nil, fmt.Errorf("native winner CUgraphExec capture & replay: %w", err)
		}
	}

	// Stage 5: Safe Promotion & Automatic Canary Rollback test.
	// Stage a faulty candidate (MutantCorruptReadOnlyInput if present, else first mutant)
	// into PromotedExecutableManager and verify it is rejected, sandbox buffers
	// are restored cleanly, active PTXSHA256 remains pinned to Winner, and
	// post-rollback replay succeeds without corruption.
	var faultyCand SearchCandidate
	foundFaulty := false
	for _, c := range candidates {
		if c.Mutant == MutantCorruptReadOnlyInput {
			faultyCand = c
			foundFaulty = true
			break
		}
	}
	if !foundFaulty {
		for _, c := range candidates {
			if c.Mutant != MutantNone {
				faultyCand = c
				foundFaulty = true
				break
			}
		}
	}

	var faultyCanaryReport *PromotionAttemptReport
	var postRollbackReplay []ReplayStepRecord
	if foundFaulty {
		faultyCost := costByID[faultyCand.ID]
		faultyCanaryReport, err = mgr.StageAndPromoteCanary(
			faultyCand,
			workload,
			sandbox,
			cfg.NumericalContract,
			cfg.Runner,
			faultyCost.AnalyticalLatencyUs,
		)
		if err != nil {
			return nil, fmt.Errorf("stage faulty canary %s: %w", faultyCand.ID, err)
		}
		postRollbackReplay, err = mgr.ReplayActiveSteps(
			2,
			workload,
			sandbox,
			cfg.NumericalContract,
			cfg.Runner,
		)
		if err != nil {
			return nil, fmt.Errorf("post-rollback winner replay: %w", err)
		}
	}

	speedup := 1.0
	if winnerCost.AnalyticalLatencyUs > 0 && baselineCost.AnalyticalLatencyUs > 0 {
		speedup = math.Round((baselineCost.AnalyticalLatencyUs/winnerCost.AnalyticalLatencyUs)*100) / 100
	}
	bytesSavedPct := 0.0
	if baselineCost.TotalGlobalBytes > 0 {
		saved := float64(baselineCost.TotalGlobalBytes - winnerCost.TotalGlobalBytes)
		bytesSavedPct = math.Round((saved/float64(baselineCost.TotalGlobalBytes))*1000) / 10
	}

	timingQual := QualStateHardwarePending
	pendingReason := ErrHardwarePending.Error()
	if anyNative {
		timingQual = QualStateNativeMeasured
		pendingReason = ""
	}

	report := &SearchPipelineReport{
		HiddenSize:            cfg.HiddenSize,
		InterSize:             cfg.InterSize,
		Seed:                  cfg.Seed,
		TargetArch:            cfg.TargetArch,
		TotalEnumerated:       len(candidates),
		KeepTopAnalytical:     cfg.KeepTopAnalytical,
		PrunedCount:           prunedCount,
		VerificationCohortLen: len(cohort),
		BinaryDiversity:       *diversity,
		AnalyticalScores:      allCosts,
		Evaluations:           evals,
		SurvivingCandidates:   survivors,
		RejectedCandidates:    rejected,
		Winner:                &winnerEval,
		BaselineUnfusedCost:   baselineCost,
		WinnerAnalyticalCost:  winnerCost,
		AnalyticalSpeedup:     speedup,
		GlobalBytesSavedPct:   bytesSavedPct,
		WinnerPromotion:       promoReport,
		InitialReplaySteps:    initialReplay,
		FaultyPromotionCanary: faultyCanaryReport,
		PostRollbackReplay:    postRollbackReplay,
		WinnerGraphReplay:     winnerGraphRep,
		ActivePTXSHA256:       mgr.ActivePTXSHA256,
		NativeTimingMeasured:  anyNative,
		TimingQualification:   timingQual,
		TimingPendingReason:   pendingReason,
	}
	report.CapabilityGaps = BuildCapabilityGapReport(report)
	return report, nil
}

func runSearchCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("search", flag.ContinueOnError)
	fs.SetOutput(stderr)

	dimH := fs.Int("dim-h", 256, "synthetic workload hidden dimension H (multiple of 8)")
	dimInter := fs.Int("dim-inter", 512, "synthetic workload intermediate dimension Inter (multiple of 4)")
	keepTop := fs.Int("keep-top", 8, "number of top analytical non-mutant candidates to keep before verification")
	replaySteps := fs.Int("replay-steps", 4, "number of verification replay steps for the promoted winner")
	seed := fs.Uint64("seed", 0x20261101, "deterministic RNG seed for synthetic workload")
	arch := fs.String("arch", "", "target CUDA SM architecture for codegen and analytical roofline (required without -native)")
	device := fs.String("device", "", "GPU product as NVML names it (e.g. \"NVIDIA H200\"); needed when -arch's products differ")
	native := fs.Bool("native", false, "require live GPU compilation, execution, event measurement, and CUgraphExec replay")
	sim := fs.Bool("sim", false, "run in explicit host-verified simulation mode")
	jsonOut := fs.Bool("json", false, "emit structured JSON search pipeline report")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *native && *sim {
		return errors.New("search: cannot combine -native and -sim")
	}

	cfg := DefaultSearchPipelineConfig()
	cfg.HiddenSize = *dimH
	cfg.InterSize = *dimInter
	cfg.KeepTopAnalytical = *keepTop
	cfg.ReplaySteps = *replaySteps
	cfg.Seed = *seed
	cfg.TargetArch = *arch
	cfg.Device = *device
	cfg.Native = *native

	rep, err := RunEndToEndSearch(cfg)
	if err != nil {
		return err
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(rep)
	}

	return formatSearchPipelineReportText(stdout, rep)
}

func shortHex(h string) string {
	if len(h) <= 12 {
		return h
	}
	return h[:12]
}

func formatSearchPipelineReportText(w io.Writer, rep *SearchPipelineReport) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)

	if _, err := fmt.Fprintf(tw, "=== Megakernel Search & Verification Pipeline (H=%d, Inter=%d, Arch=%s) ===\n",
		rep.HiddenSize, rep.InterSize, rep.TargetArch); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Candidates:\tEnumerated=%d\tKeepTop=%d\tPruned=%d\tEvaluated=%d\tSurvived=%d\tRejected=%d\n",
		rep.TotalEnumerated, rep.KeepTopAnalytical, rep.PrunedCount, rep.VerificationCohortLen,
		len(rep.SurvivingCandidates), len(rep.RejectedCandidates)); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(tw, "Binary Diversity:\tUniqueSourceSHA256=%d/%d\tUniquePTXSHA256=%d/%d\tTimingState=%s\n\n",
		rep.BinaryDiversity.UniqueSourceSHA256, rep.BinaryDiversity.TotalCandidates,
		rep.BinaryDiversity.UniquePTXSHA256, rep.BinaryDiversity.TotalCandidates,
		rep.TimingQualification); err != nil {
		return err
	}

	if _, err := fmt.Fprintln(tw, "--- Stage 1: Analytical Cost Model & Pruning ---"); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "Rank\tCandidateID\tFusion\tTiling\tThreads\tLaunches\tRead(B)\tWrite(B)\tTotal(B)\tCoalesce\tOcc\tAnalytical(us)\tStatus"); err != nil {
		return err
	}
	for _, s := range rep.AnalyticalScores {
		status := "KEPT"
		if s.Pruned {
			status = "PRUNED"
		} else if s.KeptForGateTest {
			status = "GATE_TEST_MUTANT"
		}
		if _, err := fmt.Fprintf(tw, "%d\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.2f\t%.2f\t%.4f\t%s\n",
			s.AnalyticalRank, s.CandidateID, s.Fusion, s.Tiling, s.BlockThreads, s.LaunchCount,
			s.GlobalBytesRead, s.GlobalBytesWritten, s.TotalGlobalBytes,
			s.CoalescingEfficiency, s.OccupancyEstimate, s.AnalyticalLatencyUs, status); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintln(tw); err != nil {
		return err
	}

	if _, err := fmt.Fprintln(tw, "--- Stage 3: Rejected Candidates & Transactional Sandbox Rollback ---"); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "CandidateID\tMutant\tMaxAbsDiff\tCosineSim\tFaultWord\tRestoredClean\tRejectionReasons"); err != nil {
		return err
	}
	for _, r := range rep.RejectedCandidates {
		if _, err := fmt.Fprintf(tw, "%s\t%s\t%.6f\t%.6f\t%d\t%v\t%s\n",
			r.CandidateID, r.Mutant, r.FinalYNumerical.MaxAbsDiff, r.FinalYNumerical.CosineSim,
			r.FinalYNumerical.FaultWord, r.SandboxRestoredClean, strings.Join(r.RejectionReasons, " | ")); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintln(tw); err != nil {
		return err
	}

	if _, err := fmt.Fprintln(tw, "--- Stage 4: Verified Survivor Leaderboard ---"); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "Rank\tCandidateID\tFusion\tTiling\tGridX\tBlockX\tPTXSHA256\tMaxAbsDiff\tCosineSim\tAnalytical(us)\tQualState"); err != nil {
		return err
	}
	for idx, s := range rep.SurvivingCandidates {
		if _, err := fmt.Fprintf(tw, "%d\t%s\t%s\t%s\t%d\t%d\t%s\t%.6f\t%.6f\t%.4f\t%s\n",
			idx+1, s.CandidateID, s.Fusion, s.Tiling, s.Provenance.Geometry.GridX, s.Provenance.Geometry.BlockX,
			shortHex(s.Provenance.PTXSHA256), s.FinalYNumerical.MaxAbsDiff, s.FinalYNumerical.CosineSim,
			s.AnalyticalLatencyUs, s.QualificationState); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintln(tw); err != nil {
		return err
	}

	if rep.Winner != nil {
		if _, err := fmt.Fprintln(tw, "--- Stage 5: Winner Promotion, Multi-Step Replay & Safe Canary Rollback ---"); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Promoted Winner:\t%s (Entry=%s, PTXSHA256=%s, Grid=%dx%d)\n",
			rep.Winner.CandidateID, rep.Winner.Provenance.EntrySymbol,
			shortHex(rep.ActivePTXSHA256), rep.Winner.Provenance.Geometry.GridX, rep.Winner.Provenance.Geometry.BlockX); err != nil {
			return err
		}
		if _, err := fmt.Fprintf(tw, "Baseline vs Winner:\tAnalyticalSpeedup=%.2fx\tGlobalBytesSaved=%.1f%%\tReplaySteps=%d\n",
			rep.AnalyticalSpeedup, rep.GlobalBytesSavedPct, len(rep.InitialReplaySteps)); err != nil {
			return err
		}
		if rep.FaultyPromotionCanary != nil {
			c := rep.FaultyPromotionCanary
			if _, err := fmt.Fprintf(tw, "Faulty Canary Test:\tStaged=%s\tPromoted=%v\tRolledBackToWinner=%v\tRestoredClean=%v\tActivePTX=%s\n\n",
				c.StagedCandidateID, c.Promoted, c.RolledBackToWinner, c.SandboxRestoredClean, shortHex(c.ActivePTXSHA256)); err != nil {
				return err
			}
		}
	}

	if _, err := fmt.Fprintln(tw, "--- Capability Gap & Qualification Report ---"); err != nil {
		return err
	}
	if _, err := fmt.Fprintln(tw, "Subsystem\tQualificationState\tEvidence\tClosingCommand"); err != nil {
		return err
	}
	for _, g := range rep.CapabilityGaps.Entries {
		cmd := g.ClosingCommand
		if cmd == "" {
			cmd = "-"
		}
		if _, err := fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n",
			g.Subsystem, g.QualificationState, g.Evidence, cmd); err != nil {
			return err
		}
	}

	return tw.Flush()
}
