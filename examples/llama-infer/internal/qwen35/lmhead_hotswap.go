package qwen35

import (
	"fmt"
	"math"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptxsync"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

// LMHeadCandidate describes a candidate CUDA kernel for Qwen's LM-head
// projection graph node.
type LMHeadCandidate struct {
	Name           string
	KernelName     string
	CUDASource     string
	BlockDim       uint32
	MaxAbsTol      float32
	RequireSpeedup bool
	CanaryWarmup   int
	CanaryIters    int
}

// LMHeadPTXProof records the formal pre-swap PTX synchronization proof
// established by both ptxsync.CheckReduction and layout.CheckSync.
type LMHeadPTXProof struct {
	KernelName       string
	ReductionChecked bool
	Barriers         int
	WarpSyncs        int
	SharedSync       bool
	LayoutEventsCTA0 int
	LayoutEventsLast int
}

// LMHeadSwapResult records the verified outcome of one LM-head hot-swap.
type LMHeadSwapResult struct {
	Generation        uint64
	CandidateName     string
	Proof             LMHeadPTXProof
	CanaryMaxAbsDiff  float32
	CanaryRefArgmax   int
	CanaryGotArgmax   int
	IncumbentDuration time.Duration
	CandidateDuration time.Duration
}

// VerifyLMHeadPTX runs both ptxsync.CheckReduction and layout.CheckSync on
// compiled PTX for kernelName. Neither checker converts UNKNOWN or unsupported
// outcomes to a pass.
func VerifyLMHeadPTX(ptxSource []byte, kernelName string, rows, cols, gridX, blockX int) (LMHeadPTXProof, error) {
	return verifyProjectionPTX(ptxSource, kernelName, gridX, blockX, 3, []int{rows, cols})
}

func verifyProjectionPTX(ptxSource []byte, kernelName string, gridX, blockX, firstScalar int, scalars []int) (LMHeadPTXProof, error) {
	if len(ptxSource) == 0 {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: empty PTX for %s", kernelName)
	}
	if gridX <= 0 || blockX <= 0 {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: invalid launch geometry grid=%d block=%d", gridX, blockX)
	}
	if blockX%32 != 0 {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: blockX %d must be a multiple of 32 for warp-uniformity proof", blockX)
	}

	reports, err := ptxsync.CheckReduction(ptxSource)
	if err != nil {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: ptxsync parse %s: %w", kernelName, err)
	}
	var rep *ptxsync.ReductionReport
	for i := range reports {
		if reports[i].Entry == kernelName {
			rep = &reports[i]
			break
		}
	}
	if rep == nil {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: ptxsync entry %q not found", kernelName)
	}
	if rep.Status != ptxsync.Checked {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: ptxsync %s %s: %+v", kernelName, rep.Status, rep.Findings)
	}

	mod, err := ptx.ParseBytes(ptxSource)
	if err != nil {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: ptx parse %s: %w", kernelName, err)
	}
	var kern *ptx.Kernel
	for _, k := range mod.Kernels {
		if k.Name == kernelName {
			kern = k
			break
		}
	}
	if kern == nil {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: ptx kernel %q not found", kernelName)
	}

	if firstScalar != 3 && len(kern.Params) != firstScalar+len(scalars) {
		return LMHeadPTXProof{}, fmt.Errorf("qwen35: PTX entry %s has only %d parameters", kernelName, len(kern.Params))
	}
	args := make(map[string]int64, len(scalars))
	for i, value := range scalars {
		if firstScalar+i < len(kern.Params) {
			args[kern.Params[firstScalar+i].Name] = int64(value)
		}
	}

	ctas := []int{0, gridX - 1}
	events := make([]int, len(ctas))
	for i, cta := range ctas {
		res, err := layout.CheckSync(kern, layout.SyncLaunch{
			Block: [3]int{blockX, 1, 1},
			Grid:  [3]int{gridX, 1, 1},
			CTA:   [3]int{cta, 0, 0},
			Args:  args,
		})
		if err != nil {
			return LMHeadPTXProof{}, fmt.Errorf("qwen35: CheckSync %s cta=%d: %w", kernelName, cta, err)
		}
		if res.Verdict != layout.SyncAccepted {
			return LMHeadPTXProof{}, fmt.Errorf("qwen35: CheckSync %s cta=%d verdict=%s witness=%+v", kernelName, cta, res.Verdict, res.Witness)
		}
		events[i] = len(res.Events)
	}

	return LMHeadPTXProof{
		KernelName:       kernelName,
		ReductionChecked: true,
		Barriers:         len(rep.Barriers),
		WarpSyncs:        len(rep.WarpSyncs),
		SharedSync:       rep.SharedSync,
		LayoutEventsCTA0: events[0],
		LayoutEventsLast: events[1],
	}, nil
}

// ValidateLMHeadCanaryInput rejects empty, non-finite, or degenerate (all-zero
// or near-zero norm) canary input activations so a zero-writing candidate
// cannot pass canary validation.
func ValidateLMHeadCanaryInput(activations []float32) error {
	if len(activations) == 0 {
		return fmt.Errorf("qwen35: empty canary input activations")
	}
	var sumSq float64
	for i, v := range activations {
		fv := float64(v)
		if math.IsNaN(fv) || math.IsInf(fv, 0) {
			return fmt.Errorf("qwen35: canary input activation[%d] is non-finite (%v)", i, v)
		}
		sumSq += fv * fv
	}
	norm := math.Sqrt(sumSq)
	if norm <= 1e-6 {
		return fmt.Errorf("qwen35: degenerate canary input activations (L2 norm=%g <= 1e-6)", norm)
	}
	return nil
}

// ValidateLMHeadCanary compares candidate logits against incumbent reference
// logits from a detached canary run. It rejects NaN/Inf, degenerate all-zero
// reference logits, tolerance violations, and argmax mismatches.
func ValidateLMHeadCanary(ref, got []float32, maxAbsTol float32) (maxAbsDiff float32, refArgmax, gotArgmax int, err error) {
	if len(ref) == 0 || len(ref) != len(got) {
		return 0, -1, -1, fmt.Errorf("qwen35: canary length mismatch ref=%d got=%d", len(ref), len(got))
	}
	if maxAbsTol <= 0 {
		maxAbsTol = 1e-3
	}
	refBest := float32(math.Inf(-1))
	gotBest := float32(math.Inf(-1))
	var refMaxAbs float32
	refArgmax, gotArgmax = -1, -1
	for i := range ref {
		rv, gv := ref[i], got[i]
		if math.IsNaN(float64(rv)) || math.IsInf(float64(rv), 0) {
			return 0, -1, -1, fmt.Errorf("qwen35: canary reference logit[%d] is non-finite (%v)", i, rv)
		}
		if math.IsNaN(float64(gv)) || math.IsInf(float64(gv), 0) {
			return 0, -1, -1, fmt.Errorf("qwen35: canary candidate logit[%d] is non-finite (%v)", i, gv)
		}
		if ar := float32(math.Abs(float64(rv))); ar > refMaxAbs {
			refMaxAbs = ar
		}
		if rv > refBest {
			refBest = rv
			refArgmax = i
		}
		if gv > gotBest {
			gotBest = gv
			gotArgmax = i
		}
		diff := float32(math.Abs(float64(rv - gv)))
		if diff > maxAbsDiff {
			maxAbsDiff = diff
		}
	}
	if refMaxAbs <= 1e-6 {
		return maxAbsDiff, refArgmax, gotArgmax, fmt.Errorf("qwen35: degenerate canary reference logits (maxAbs=%g <= 1e-6)", refMaxAbs)
	}
	if refArgmax != gotArgmax {
		return maxAbsDiff, refArgmax, gotArgmax, fmt.Errorf("qwen35: canary argmax mismatch ref=%d got=%d (maxAbsDiff=%g)", refArgmax, gotArgmax, maxAbsDiff)
	}
	if maxAbsDiff > maxAbsTol {
		return maxAbsDiff, refArgmax, gotArgmax, fmt.Errorf("qwen35: canary maxAbsDiff=%g exceeds tol=%g", maxAbsDiff, maxAbsTol)
	}
	return maxAbsDiff, refArgmax, gotArgmax, nil
}
