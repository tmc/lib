package egservecmd

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
)

// EGraphCandidateDerivation names the rewrite that produced one candidate of
// the trajectory and whether the record rejected it.
type EGraphCandidateDerivation struct {
	Iteration    int    `json:"iteration"`
	Phase        string `json:"phase"`
	RuleName     string `json:"rule_name,omitempty"`
	RuleCategory string `json:"rule_category,omitempty"`
	PatternLHS   string `json:"pattern_lhs,omitempty"`
	PatternRHS   string `json:"pattern_rhs,omitempty"`
	Pruned       bool   `json:"pruned"`
	PruneReason  string `json:"prune_reason,omitempty"`
}

// EGraphSaturationReport lists the rewrite behind each candidate. Costs,
// calibration and the selected candidate need measured latencies; without
// them Measurement is [MeasurementUnknown].
type EGraphSaturationReport struct {
	Arch        string                      `json:"arch"`
	KernelName  string                      `json:"kernel_name"`
	Measurement string                      `json:"measurement"`
	Derivations []EGraphCandidateDerivation `json:"derivations"`
}

type egraphRuleSpec struct {
	ruleName     string
	ruleCategory string
	patternLHS   string
	patternRHS   string
}

// canonicalEGraphRuleSpecs names the source change behind each candidate of
// the simple trajectory, indexed by candidate iteration.
var canonicalEGraphRuleSpecs = []egraphRuleSpec{
	{
		ruleName:     "init-scalar-graph",
		ruleCategory: "fusion",
		patternLHS:   "rms(x, w) * silu(gemv(W_up))",
		patternRHS:   "fused_stage0_stage1_scalar",
	},
	{
		ruleName:     "loop-unroll-2x",
		ruleCategory: "loop_unroll",
		patternLHS:   "loop(k, 1, body)",
		patternRHS:   "unroll(k, 2, body)",
	},
	{
		ruleName:     "loop-unroll-8x",
		ruleCategory: "loop_unroll",
		patternLHS:   "unroll(k, 2, body)",
		patternRHS:   "unroll(k, 8, body)",
	},
	{
		ruleName:     "loop-unroll-16x-spill",
		ruleCategory: "loop_unroll",
		patternLHS:   "unroll(k, 8, body)",
		patternRHS:   "unroll(k, 16, body)",
	},
	{
		ruleName:     "vectorize-ldg-float2",
		ruleCategory: "vectorization",
		patternLHS:   "ld.f32(x, 2*i) + ld.f32(x, 2*i+1)",
		patternRHS:   "ld.v2.f32(x, i)",
	},
	{
		ruleName:     "vectorize-ldg-float4",
		ruleCategory: "vectorization",
		patternLHS:   "ld.v2.f32(x, 2*i)",
		patternRHS:   "ld.v4.f32(x, i)",
	},
	{
		ruleName:     "transpose-weight-strided",
		ruleCategory: "memory_layout",
		patternLHS:   "W_up[tid*K + k]",
		patternRHS:   "W_up[k*N + tid]",
	},
	{
		ruleName:     "reduce-tree-to-warp-shfl",
		ruleCategory: "warp_collective",
		patternLHS:   "smem_tree_reduce(sq, 256)",
		patternRHS:   "warp_shfl_bfly(sq, 0x1f) + smem_warp8(sq)",
	},
	{
		ruleName:     "elide-cross-warp-sum",
		ruleCategory: "warp_collective",
		patternLHS:   "smem_warp8(sq)",
		patternRHS:   "lane0_only(sq)",
	},
	{
		ruleName:     "vectorize-gemv-float4",
		ruleCategory: "vectorization",
		patternLHS:   "ld.f32(W_up, k)",
		patternRHS:   "ld.v4.f32(W_up, k4)",
	},
	{
		ruleName:     "smem-tile-lane-striped",
		ruleCategory: "smem_layout",
		patternLHS:   "s_norm[k4]",
		patternRHS:   "s_norm[(lane*4) + (k4&3)]",
	},
	{
		ruleName:     "smem-pad-stride33",
		ruleCategory: "smem_layout",
		patternLHS:   "s_norm[1024]",
		patternRHS:   "s_norm_pad33[1056]",
	},
	{
		ruleName:     "smem-swizzle-64b-xor",
		ruleCategory: "smem_swizzle",
		patternLHS:   "s_norm[idx]",
		patternRHS:   "s_norm[idx ^ ((idx>>5)&3)]",
	},
	{
		ruleName:     "smem-swizzle-128b-lop3",
		ruleCategory: "smem_swizzle",
		patternLHS:   "s_norm[idx]",
		patternRHS:   "s_norm[idx ^ ((idx>>5)<<2)]",
	},
	{
		ruleName:     "elide-stage-bar-sync",
		ruleCategory: "barrier_safety",
		patternLHS:   "bar.sync(0, s0, s1)",
		patternRHS:   "nop",
	},
	{
		ruleName:     "predicate-bar-sync-halfcta",
		ruleCategory: "barrier_safety",
		patternLHS:   "bar.sync(0)",
		patternRHS:   "if(tid<128) bar.sync(0)",
	},
	{
		ruleName:     "register-tile-2x4",
		ruleCategory: "register_tiling",
		patternLHS:   "gemv_tile(1x4)",
		patternRHS:   "gemv_tile(2x4)",
	},
	{
		ruleName:     "register-tile-4x4-overreg",
		ruleCategory: "register_tiling",
		patternLHS:   "gemv_tile(2x4)",
		patternRHS:   "gemv_tile(4x4)",
	},
	{
		ruleName:     "launch-bounds-256-4cta",
		ruleCategory: "occupancy",
		patternLHS:   "bounds(256, 3)",
		patternRHS:   "bounds(256, 4)",
	},
	{
		ruleName:     "silu-mufu-ex2-rcp",
		ruleCategory: "fast_math",
		patternLHS:   "u / (1 + expf(-u))",
		patternRHS:   "u * frcp_rn(1 + exp2f(-u * log2e))",
	},
	{
		ruleName:     "cp-async-unawaited",
		ruleCategory: "async_pipeline",
		patternLHS:   "ld.v4(W_up)",
		patternRHS:   "cp.async.cg(W_up)",
	},
	{
		ruleName:     "cp-async-2stage-pipeline",
		ruleCategory: "async_pipeline",
		patternLHS:   "ld.v4(W_up)",
		patternRHS:   "cp.async.cg(W_up) + wait_group(1)",
	},
	{
		ruleName:     "l2-evict-last-residency",
		ruleCategory: "cache_residency",
		patternLHS:   "ld.global.v4(x)",
		patternRHS:   "ld.global.ca.L2::evict_last.v4(x)",
	},
	{
		ruleName:     "cugraphexec-zero-host-hotswap",
		ruleCategory: "graph_dispatch",
		patternLHS:   "stream_launch(kernel)",
		patternRHS:   "cuGraphExecKernelNodeSetParams(epoch_atomic)",
	},
}

// BuildEGraphDerivationTrace returns the rewrite behind each candidate in
// iters. A candidate the record rejected (see [KernelStreamIteration.RejectReason])
// is reported as pruned with that reason.
func BuildEGraphDerivationTrace(arch string, iters []KernelStreamIteration) (*EGraphSaturationReport, error) {
	if len(iters) == 0 {
		return nil, errors.New("build egraph derivation trace: empty iterations")
	}
	arch = strings.TrimSpace(arch)
	if arch == "" {
		arch = strings.TrimSpace(iters[0].Arch)
	}
	derivations := make([]EGraphCandidateDerivation, len(iters))
	for i, it := range iters {
		d := EGraphCandidateDerivation{
			Iteration:   it.Iteration,
			Phase:       it.Phase,
			PruneReason: strings.TrimSpace(it.RejectReason),
		}
		d.Pruned = d.PruneReason != ""
		if it.Iteration >= 0 && it.Iteration < len(canonicalEGraphRuleSpecs) {
			spec := canonicalEGraphRuleSpecs[it.Iteration]
			d.RuleName, d.RuleCategory = spec.ruleName, spec.ruleCategory
			d.PatternLHS, d.PatternRHS = spec.patternLHS, spec.patternRHS
		}
		derivations[i] = d
	}
	return &EGraphSaturationReport{
		Arch:        arch,
		KernelName:  strings.TrimSpace(iters[0].KernelName),
		Measurement: MeasurementUnknown,
		Derivations: derivations,
	}, nil
}

// handleEGraphTrace serves GET /v1/egraph/trace, returning the
// [EGraphSaturationReport] for the active optimization trajectory.
func (s *EGServer) handleEGraphTrace(w http.ResponseWriter, r *http.Request) {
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
	report, err := BuildEGraphDerivationTrace(s.cfg.Arch, iters)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(report)
}
