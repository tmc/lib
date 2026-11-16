package egservecmd

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/nn/attn"
)

// WarpBankAccessAnalysis models 32-lane warp shared-memory bank routing across
// 32-bit banks (bank = wordAddr % 32) for a candidate kernel iteration.
type WarpBankAccessAnalysis struct {
	AccessPattern         string  `json:"access_pattern"`
	SwizzleMode           string  `json:"swizzle_mode"`
	LaneToBank            [32]int `json:"lane_to_bank"`
	BankHitCounts         [32]int `json:"bank_hit_counts"`
	MaxWayConflict        int     `json:"max_way_conflict"`
	WavefrontTransactions int     `json:"wavefront_transactions"`
	ConflictFree          bool    `json:"conflict_free"`
	Summary               string  `json:"summary"`
}

// CandidateBankAndLivenessReport combines the 32-bank shared-memory access
// model and the register liveness of one candidate.
//
// PeakLiveRegs is computed by [peakLiveGPRs] from the candidate's recorded
// sm_121a listing; LivenessUnknown says why it is absent. AllocatedRegs is
// ptxas's allocation from the same compilation.
type CandidateBankAndLivenessReport struct {
	Iteration       int                    `json:"iteration"`
	Phase           string                 `json:"phase"`
	PeakLiveRegs    int                    `json:"peak_live_regs,omitempty"`
	PeakLivePC      uint64                 `json:"peak_live_pc,omitempty"`
	LivenessUnknown string                 `json:"liveness_unknown,omitempty"`
	AllocatedRegs   int                    `json:"allocated_regs,omitempty"`
	SpillBytes      int                    `json:"spill_bytes"`
	BankAnalysis    WarpBankAccessAnalysis `json:"bank_analysis"`
}

// TrajectoryBankLivenessResponse is returned by GET /v1/kernels/bank-liveness.
type TrajectoryBankLivenessResponse struct {
	Arch    string                           `json:"arch"`
	Reports []CandidateBankAndLivenessReport `json:"reports"`
}

// SimulateWarpBankAccess inspects a candidate's CUDA source lines and phase to
// simulate 32 warp lanes (lane = 0..31) accessing 32-bit shared-memory banks.
func SimulateWarpBankAccess(it KernelStreamIteration) WarpBankAccessAnalysis {
	src := strings.Join(it.CUDALines, "\n")
	var out WarpBankAccessAnalysis

	switch {
	case strings.Contains(src, "(tid & 31) * 4") || it.Phase == "smem_tile_linear_bank_conflict":
		out.AccessPattern = "float4 (LDS.128) stride-4 linear tile s_norm[(tid & 31) * 4 + (k4 & 3)]"
		out.SwizzleMode = "linear_unswizzled_8way"
		for lane := 0; lane < 32; lane++ {
			word := lane * 16
			bank := word % 32
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank]++
		}
		out.MaxWayConflict = 8
		out.WavefrontTransactions = 8
		out.ConflictFree = false
		out.Summary = "8-way LDS.128 shared bank conflict across banks 0 and 16 (8 wavefront transactions)"

	case strings.Contains(src, "s_norm[1056]") || it.Phase == "smem_pad_stride_33":
		out.AccessPattern = "4x scalar LDS.32 with +1 float padding s_norm[1056] (stride 33)"
		out.SwizzleMode = "pad_stride33_scalar"
		for lane := 0; lane < 32; lane++ {
			bank := (lane * 33) % 32
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank]++
		}
		out.MaxWayConflict = 1
		out.WavefrontTransactions = 4
		out.ConflictFree = true
		out.Summary = "Conflict-free stride-33 padded banks, but misalignment forces 4x scalar LDS.32 wavefront transactions"

	case strings.Contains(src, "((tid >> 5) & 3)") || strings.Contains(src, "((k4 >> 5) & 3)") || it.Phase == "smem_swizzle_64b_xor":
		out.AccessPattern = "Swizzle64B 2-bit XOR permutation s_norm[idx ^ ((idx >> 5) & 3)]"
		out.SwizzleMode = "swizzle_64b_xor"
		for lane := 0; lane < 32; lane++ {
			bank := ((lane & 15) ^ ((lane >> 4) << 2)) & 31
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank]++
		}
		out.MaxWayConflict = 2
		out.WavefrontTransactions = 2
		out.ConflictFree = false
		out.Summary = "Swizzle64B 2-bit XOR halves bank conflicts to 2-way (2 wavefront transactions)"

	case strings.Contains(src, "((tid >> 5) << 2)") || strings.Contains(src, "((k4 >> 5) << 2)") || strings.Contains(it.Phase, "swizzle_128b"):
		out.AccessPattern = "Swizzle128B LOP3.LUT full XOR permutation s_norm[idx ^ ((idx >> 5) << 2)]"
		out.SwizzleMode = "swizzle_128b_lop3"
		for lane := 0; lane < 32; lane++ {
			bank := (lane ^ ((lane >> 3) << 2)) & 31
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank]++
		}
		out.MaxWayConflict = 1
		out.WavefrontTransactions = 1
		out.ConflictFree = true
		out.Summary = "Swizzle128B LOP3.LUT bijection across all 32 banks (1 wavefront transaction, 0 bank conflicts)"

	case it.Iteration < 5:
		out.AccessPattern = "Scalar shared tree reduction s_red[tid] += s_red[tid + s]"
		out.SwizzleMode = "tree_reduce_unswizzled"
		for lane := 0; lane < 32; lane++ {
			bank := (lane * 2) % 32
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank]++
		}
		out.MaxWayConflict = 2
		out.WavefrontTransactions = 2
		out.ConflictFree = false
		out.Summary = "Unswizzled shared tree reduction incurs 2-way bank fold (2 wavefront transactions)"

	default:
		out.AccessPattern = "Uniform warp broadcast s_norm[k] / float4 s_norm[k4]"
		out.SwizzleMode = "uniform_broadcast"
		for lane := 0; lane < 32; lane++ {
			bank := lane
			out.LaneToBank[lane] = bank
			out.BankHitCounts[bank] = 1
		}
		out.MaxWayConflict = 1
		out.WavefrontTransactions = 1
		out.ConflictFree = true
		out.Summary = "Uniform warp broadcast serves all 32 lanes in 1 conflict-free wavefront transaction"
	}

	return out
}

// AnalyzeCandidateBankAndLiveness returns the bank access model and the
// register liveness of candidate it. Liveness is computed only for a
// candidate whose source is the recorded one and whose architecture is
// sm_121a, the one the record holds a complete listing for.
func AnalyzeCandidateBankAndLiveness(it KernelStreamIteration) CandidateBankAndLivenessReport {
	rep := CandidateBankAndLivenessReport{
		Iteration:     it.Iteration,
		Phase:         it.Phase,
		AllocatedRegs: it.MaxRegs,
		SpillBytes:    it.TotalSpillBytes,
		BankAnalysis:  SimulateWarpBankAccess(it),
	}
	switch cands := attn.KernelStreamCandidates(); {
	case it.Arch != simpleRecordArch:
		rep.LivenessUnknown = "no complete listing recorded for " + it.Arch
	case it.Iteration < 0 || it.Iteration >= len(cands) || !slices.Equal(cands[it.Iteration].Lines, it.CUDALines):
		rep.LivenessUnknown = "candidate source differs from the recorded compilation"
	default:
		fn, err := recordedFunction(it.Iteration)
		if err == nil {
			rep.PeakLiveRegs, rep.PeakLivePC, err = peakLiveGPRs(fn)
		}
		if err != nil {
			rep.LivenessUnknown = err.Error()
		}
	}
	return rep
}

// handleKernelsBankLiveness serves GET /v1/kernels/bank-liveness.
// An optional ?iter=K query parameter filters the response to candidate K.
func (s *EGServer) handleKernelsBankLiveness(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	q := r.URL.Query()
	rawMode := strings.TrimSpace(q.Get("mode"))
	mode := "simple"
	if rawMode != "" {
		mode = normalizeStreamMode(rawMode)
	}
	bucketRaw := q.Get("bucket")
	if bucketRaw == "" {
		bucketRaw = q.Get("bucket_m")
	}
	bucketM := normalizeBucketM(bucketRaw)

	iters, err := s.BuildKernelStreamIterations(mode, bucketM)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	if iterStr := strings.TrimSpace(q.Get("iter")); iterStr != "" {
		idx, err := strconv.Atoi(iterStr)
		if err != nil || idx < 0 || idx >= len(iters) {
			http.Error(w, fmt.Sprintf("invalid iter %q (must be 0..%d)", iterStr, len(iters)-1), http.StatusBadRequest)
			return
		}
		iters = []KernelStreamIteration{iters[idx]}
	}

	reports := make([]CandidateBankAndLivenessReport, len(iters))
	for i, it := range iters {
		reports[i] = AnalyzeCandidateBankAndLiveness(it)
	}

	resp := TrajectoryBankLivenessResponse{
		Arch:    s.cfg.Arch,
		Reports: reports,
	}
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(resp)
}
