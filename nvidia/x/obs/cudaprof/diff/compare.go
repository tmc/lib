package diff

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

const (
	maxSingleOps, maxUnmatchedOps = 12, 8
	minActionableMS               = 0.25
	relocationMinMS               = 1.0
	smuggleRatio, smuggleExcessMS = 1.5, 50.0
)

// Compare computes a pure, stateless 1-way (base==nil), 2-way (base, cand),
// or 3-way (base, prev, cand) factual diff.
func Compare(base, prev, cand *Snapshot) *Diff {
	if cand == nil {
		return &Diff{
			Mode: "single", ExitCode: ExitUsage, BlockedBy: "input",
			Gates: []Gate{{Name: "input", Status: GateFail, ValueStatus: StatusUnmeasured, Reason: "nil_candidate", Detail: "candidate snapshot is required"}},
		}
	}
	mode := "single"
	if base != nil && prev != nil {
		mode = "3way"
	} else if base != nil || prev != nil {
		mode = "2way"
	}
	phases, maxAbsPhasePct := comparePhases(base, prev, cand)
	gates, blockedBy := evalGates(base, cand, maxAbsPhasePct)
	ops, unmatched := alignOps(base, cand)
	cfs := buildCounterfactuals(base != nil, phases, ops)

	d := &Diff{
		Mode: mode, ExitCode: ExitOK, BlockedBy: blockedBy,
		GitSHA: cand.GitSHA, GitDirty: cand.GitDirty, OverrideFlags: slices.Clone(cand.OverrideFlags),
		Gates: gates, Phases: phases, WorkRelocation: detectWorkRelocation(base, prev, cand),
		Ops: ops, UnmatchedOps: unmatched, Memory: buildMemorySnapshot(cand),
	}
	if blockedBy != "" {
		d.ExitCode, d.WithheldCount = ExitBlocked, len(cfs)
	} else {
		d.Counterfactuals = cfs
	}
	return d
}

func normalizePhase(p PhaseInput) PhaseInput {
	if sum := p.BusyMS + p.IdleMS + p.MemcpyMS + p.LaunchTaxMS; p.WallMS == 0 && sum > 0 {
		p.WallMS = sum
	} else if p.WallMS > 0 && sum != p.WallMS {
		p.IdleMS += p.WallMS - sum
	}
	return p
}

func comparePhases(base, prev, cand *Snapshot) ([]PhaseDelta, float64) {
	baseMap, prevMap, candMap := indexPhases(base), indexPhases(prev), indexPhases(cand)
	var names []string
	seen := make(map[string]bool)
	for _, s := range []*Snapshot{cand, base} {
		if s != nil {
			for _, p := range s.Phases {
				if !seen[p.Name] {
					seen[p.Name], names = true, append(names, p.Name)
				}
			}
		}
	}
	ref := cmp.Or(prev, base)
	out := make([]PhaseDelta, 0, len(names))
	var maxAbsPct float64
	for _, name := range names {
		cp, bp, pp := normalizePhase(candMap[name]), normalizePhase(baseMap[name]), normalizePhase(prevMap[name])
		pd := PhaseDelta{
			Phase: name, CandWallMS: cp.WallMS, CandLaunches: cp.Launches, CandGraphCoverage: cp.GraphCoverage,
			WholeWallMS: cloneFloatPtr(cand.WholeWallMS), ProcessWallMS: cloneFloatPtr(cand.ProcessWallMS),
			DeltaBusyMS: cp.BusyMS, DeltaIdleMS: cp.IdleMS, DeltaMemcpyMS: cp.MemcpyMS, DeltaLaunchTaxMS: cp.LaunchTaxMS, DeltaLaunches: cp.Launches,
		}
		if base != nil {
			pd.BaseWallMS = bp.WallMS
			pd.DeltaBusyMS, pd.DeltaIdleMS, pd.DeltaMemcpyMS, pd.DeltaLaunchTaxMS, pd.DeltaLaunches = cp.BusyMS-bp.BusyMS, cp.IdleMS-bp.IdleMS, cp.MemcpyMS-bp.MemcpyMS, cp.LaunchTaxMS-bp.LaunchTaxMS, cp.Launches-bp.Launches
		}
		pd.DeltaWallMS = pd.DeltaBusyMS + pd.DeltaIdleMS + pd.DeltaMemcpyMS + pd.DeltaLaunchTaxMS
		if base != nil && bp.WallMS > 0 {
			pd.DeltaWallPct = (pd.DeltaWallMS / bp.WallMS) * 100
			maxAbsPct = max(maxAbsPct, math.Abs(pd.DeltaWallPct))
		}
		if prev != nil {
			pd.PrevWallMS, pd.PrevDeltaWallMS = pp.WallMS, cp.WallMS-pp.WallMS
		}
		if ref != nil {
			pd.DeltaWholeWallMS, pd.DeltaProcessWallMS = diffFloatPtr(ref.WholeWallMS, cand.WholeWallMS), diffFloatPtr(ref.ProcessWallMS, cand.ProcessWallMS)
		}
		out = append(out, pd)
	}
	return out, maxAbsPct
}

func indexPhases(s *Snapshot) map[string]PhaseInput {
	m := make(map[string]PhaseInput)
	if s != nil {
		for _, p := range s.Phases {
			m[p.Name] = p
		}
	}
	return m
}

func sumPhaseWall(s *Snapshot) float64 {
	var total float64
	for _, p := range s.Phases {
		total += normalizePhase(p).WallMS
	}
	return total
}

func detectWorkRelocation(base, prev, cand *Snapshot) *WorkRelocation {
	ref := cmp.Or(prev, base)
	if ref == nil {
		if cand.ProcessWallMS != nil && cand.WholeWallMS != nil && *cand.WholeWallMS > 0 {
			if excess := *cand.ProcessWallMS - *cand.WholeWallMS; *cand.ProcessWallMS > *cand.WholeWallMS*smuggleRatio && excess > smuggleExcessMS {
				return &WorkRelocation{Detected: true, Detail: fmt.Sprintf("process_wall_ms=%.1f exceeds whole_wall_ms=%.1f by %.1f ms (pre/post-capture work)", *cand.ProcessWallMS, *cand.WholeWallMS, excess)}
			}
		}
		return nil
	}
	wholeDelta, procDelta := diffFloatPtr(ref.WholeWallMS, cand.WholeWallMS), diffFloatPtr(ref.ProcessWallMS, cand.ProcessWallMS)
	if wholeDelta == nil && procDelta == nil {
		return nil
	}
	r := &WorkRelocation{WindowDeltaMS: sumPhaseWall(cand) - sumPhaseWall(ref), WholeWallDeltaMS: wholeDelta, ProcessWallDeltaMS: procDelta}
	if r.WindowDeltaMS < -0.5 {
		if procDelta != nil && *procDelta > relocationMinMS {
			r.Detected, r.Detail = true, fmt.Sprintf("window improved %.2f ms while process_wall regressed +%.2f ms", r.WindowDeltaMS, *procDelta)
		} else if wholeDelta != nil && *wholeDelta > relocationMinMS {
			r.Detected, r.Detail = true, fmt.Sprintf("window improved %.2f ms while whole_wall regressed +%.2f ms", r.WindowDeltaMS, *wholeDelta)
		}
	}
	return r
}

type opAgg struct {
	phase, key, kernel, source string
	maxKernelMS, wallMS        float64
	launches                   int
	gemm                       *GEMMShape
	sass                       SASSProfile
}

func addOp(agg *opAgg, op OpInput) {
	if agg.kernel == "" || op.WallMS > agg.maxKernelMS {
		agg.kernel, agg.maxKernelMS, agg.source = op.Kernel, op.WallMS, cmp.Or(op.Source, agg.source)
	}
	agg.phase = cmp.Or(agg.phase, op.Phase)
	if agg.gemm == nil {
		agg.gemm = op.GEMM
	}
	if op.SASS.Status == StatusMeasured {
		if agg.sass.Status != StatusMeasured {
			agg.sass = op.SASS
		} else {
			agg.sass.MMA, agg.sass.DP4A, agg.sass.FFMA = agg.sass.MMA+op.SASS.MMA, agg.sass.DP4A+op.SASS.DP4A, agg.sass.FFMA+op.SASS.FFMA
			agg.sass.HFMA2, agg.sass.FastMath, agg.sass.Atomics = agg.sass.HFMA2+op.SASS.HFMA2, agg.sass.FastMath+op.SASS.FastMath, agg.sass.Atomics+op.SASS.Atomics
			agg.sass.Instructions += op.SASS.Instructions
			if pipeRank(op.SASS.MathPipe) > pipeRank(agg.sass.MathPipe) {
				agg.sass.MathPipe = op.SASS.MathPipe
			}
		}
	}
	agg.wallMS, agg.launches = agg.wallMS+op.WallMS, agg.launches+op.Launches
}

func groupOps(ops []OpInput, used []bool, keyFn func(OpInput) string) map[string]*opAgg {
	m := make(map[string]*opAgg)
	for i, op := range ops {
		if used[i] {
			continue
		}
		if key := keyFn(op); key != "" {
			pk := op.Phase + "\x00" + key
			if m[pk] == nil {
				m[pk] = &opAgg{key: key}
			}
			addOp(m[pk], op)
			used[i] = true
		}
	}
	return m
}

func alignOps(base, cand *Snapshot) ([]OpDelta, []UnmatchedOp) {
	if base == nil {
		sorted := slices.Clone(cand.Ops)
		slices.SortFunc(sorted, func(a, b OpInput) int {
			return cmp.Or(cmp.Compare(b.WallMS, a.WallMS), cmp.Compare(a.Kernel, b.Kernel))
		})
		sorted = sorted[:min(len(sorted), maxSingleOps)]
		out := make([]OpDelta, 0, len(sorted))
		for _, op := range sorted {
			var sd *SASSDelta
			if op.SASS.Status == StatusMeasured {
				sd = &SASSDelta{Status: StatusMeasured, CandArch: op.SASS.Arch, CandMathPipe: op.SASS.MathPipe}
			}
			out = append(out, OpDelta{
				MatchTier: "single", Key: cmp.Or(op.NVTXOp, op.Kernel), Phase: op.Phase, CandKernel: op.Kernel, Source: op.Source,
				CandWallMS: op.WallMS, DeltaWallMS: op.WallMS, CandLaunches: op.Launches, DeltaLaunches: op.Launches, CandGEMM: op.GEMM, SASS: sd,
			})
		}
		return out, nil
	}

	baseUsed, candUsed := make([]bool, len(base.Ops)), make([]bool, len(cand.Ops))
	baseNVTX, candNVTX := groupOps(base.Ops, baseUsed, func(op OpInput) string { return op.NVTXOp }), groupOps(cand.Ops, candUsed, func(op OpInput) string { return op.NVTXOp })
	gemmKey := func(op OpInput) string {
		if op.GEMM != nil && op.GEMM.N > 0 && op.GEMM.K > 0 {
			return fmt.Sprintf("gemm:%dx%d", op.GEMM.N, op.GEMM.K)
		}
		return ""
	}
	baseGEMM, candGEMM := groupOps(base.Ops, baseUsed, gemmKey), groupOps(cand.Ops, candUsed, gemmKey)

	var matched []OpDelta
	matchTier := func(tier string, b, c map[string]*opAgg) {
		for k, ca := range c {
			if ba, ok := b[k]; ok {
				matched = append(matched, OpDelta{
					MatchTier: tier, Key: ca.key, Phase: ca.phase, BaseKernel: ba.kernel, CandKernel: ca.kernel, Source: ca.source,
					BaseWallMS: ba.wallMS, CandWallMS: ca.wallMS, DeltaWallMS: ca.wallMS - ba.wallMS,
					BaseLaunches: ba.launches, CandLaunches: ca.launches, DeltaLaunches: ca.launches - ba.launches,
					BaseGEMM: ba.gemm, CandGEMM: ca.gemm, GEMMDiff: formatGEMMDiff(ba.gemm, ca.gemm), SASS: diffSASS(ba.sass, ca.sass),
				})
				delete(b, k)
				delete(c, k)
			}
		}
	}
	matchTier("nvtx", baseNVTX, candNVTX)
	matchTier("gemm_nk", baseGEMM, candGEMM)
	matched = append(matched, matchPropFingerprints(base.Ops, baseUsed, cand.Ops, candUsed)...)
	slices.SortFunc(matched, func(a, b OpDelta) int {
		return cmp.Or(cmp.Compare(math.Abs(b.DeltaWallMS), math.Abs(a.DeltaWallMS)), cmp.Compare(b.CandWallMS, a.CandWallMS), cmp.Compare(a.Key, b.Key))
	})

	var unmatched []UnmatchedOp
	addU := func(side, phase, kernel, source string, wallMS float64, launches int) {
		unmatched = append(unmatched, UnmatchedOp{Side: side, Phase: phase, Kernel: kernel, Source: source, WallMS: wallMS, Launches: launches, NVTXHint: nvtxHint(kernel)})
	}
	for _, p := range []struct {
		s string
		m map[string]*opAgg
	}{{"cand", candNVTX}, {"base", baseNVTX}, {"cand", candGEMM}, {"base", baseGEMM}} {
		for _, a := range p.m {
			addU(p.s, a.phase, a.kernel, a.source, a.wallMS, a.launches)
		}
	}
	for i, op := range cand.Ops {
		if !candUsed[i] {
			addU("cand", op.Phase, op.Kernel, op.Source, op.WallMS, op.Launches)
		}
	}
	for i, op := range base.Ops {
		if !baseUsed[i] {
			addU("base", op.Phase, op.Kernel, op.Source, op.WallMS, op.Launches)
		}
	}
	slices.SortFunc(unmatched, func(a, b UnmatchedOp) int {
		return cmp.Or(cmp.Compare(b.WallMS, a.WallMS), cmp.Compare(a.Kernel, b.Kernel))
	})
	return matched, unmatched[:min(len(unmatched), maxUnmatchedOps)]
}

func formatGEMMDiff(b, c *GEMMShape) string {
	if b == nil || c == nil {
		return ""
	}
	var parts []string
	if b.M != c.M {
		parts = append(parts, fmt.Sprintf("M:%d->%d", b.M, c.M))
	}
	if b.N != c.N {
		parts = append(parts, fmt.Sprintf("N:%d->%d", b.N, c.N))
	}
	if b.K != c.K {
		parts = append(parts, fmt.Sprintf("K:%d->%d", b.K, c.K))
	}
	if b.DType != c.DType && (b.DType != "" || c.DType != "") {
		parts = append(parts, fmt.Sprintf("dtype:%s->%s", b.DType, c.DType))
	}
	return strings.Join(parts, " ")
}

func nvtxHint(kernel string) string {
	if idx := strings.IndexAny(kernel, "(< "); idx > 0 {
		kernel = kernel[:idx]
	}
	return fmt.Sprintf(`nvtx.RangePush("op=%s")`, cmp.Or(kernel, "op_name"))
}

func buildMemorySnapshot(cand *Snapshot) MemorySnapshot {
	m := cand.Memory
	return MemorySnapshot{
		MinMemAvailStatus: normalizeStatus(m.MinMemAvailStatus), MinMemAvailGiB: m.MinMemAvailGiB, MemFloorGiB: effectiveMemFloorGiB(cand),
		RssFileStatus: normalizeStatus(m.RssFileStatus), RssFileDeltaGiB: m.RssFileDeltaGiB,
		MajFltStatus: normalizeStatus(m.MajFltStatus), MajFlt: m.MajFlt,
		TopAllocsStatus: normalizeStatus(m.TopAllocsStatus), TopAllocs: slices.Clone(m.TopAllocs), HowToMeasure: m.HowToMeasure,
	}
}

func buildCounterfactuals(hasBase bool, phases []PhaseDelta, ops []OpDelta) []Counterfactual {
	var out []Counterfactual
	addPhase := func(phase, kind string, delta float64, summary, action string) {
		out = append(out, Counterfactual{ID: kind + ":" + phase, Phase: phase, Kind: kind, CeilingMS: -delta, Disjoint: hasBase, Summary: summary, VerifyAction: action})
	}
	for _, p := range phases {
		if p.DeltaLaunchTaxMS > minActionableMS && (hasBase || p.CandLaunches > 10) {
			addPhase(p.Phase, "launch_tax", p.DeltaLaunchTaxMS, fmt.Sprintf("%s: %d launches -> CUDA graph eliminates <= -%.2f ms launch tax", p.Phase, p.CandLaunches, p.DeltaLaunchTaxMS), "capture phase with CUDA graph and re-compare")
		}
		if p.DeltaIdleMS > minActionableMS {
			addPhase(p.Phase, "idle_gap", p.DeltaIdleMS, fmt.Sprintf("%s: host/stream idle gap accounts for <= -%.2f ms", p.Phase, p.DeltaIdleMS), "remove host sync or overlap stream work and re-compare")
		}
		if p.DeltaMemcpyMS > minActionableMS {
			addPhase(p.Phase, "memcpy", p.DeltaMemcpyMS, fmt.Sprintf("%s: memcpy overhead accounts for <= -%.2f ms", p.Phase, p.DeltaMemcpyMS), "eliminate redundant H2D/D2H/D2D copy and re-compare")
		}
	}
	for _, op := range ops {
		if op.SASS != nil && op.SASS.MathDowngrade && op.DeltaWallMS > 0.10 {
			out = append(out, Counterfactual{
				ID: "math_pipe:" + op.Key, Phase: op.Phase, Kind: "math_pipe", CeilingMS: -op.DeltaWallMS, Source: op.Source,
				Summary:      fmt.Sprintf("%s: math pipeline %s -> %s accounts for <= -%.2f ms", op.Key, op.SASS.BaseMathPipe, op.SASS.CandMathPipe, op.DeltaWallMS),
				VerifyAction: fmt.Sprintf("restore %s instruction path in %s and re-compare", op.SASS.BaseMathPipe, op.CandKernel),
			})
		}
	}
	slices.SortFunc(out, func(a, b Counterfactual) int {
		return cmp.Or(cmp.Compare(a.CeilingMS, b.CeilingMS), cmp.Compare(a.ID, b.ID))
	})
	return out
}

func cloneFloatPtr(p *float64) *float64 {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

func diffFloatPtr(a, b *float64) *float64 {
	if a == nil || b == nil {
		return nil
	}
	d := *b - *a
	return &d
}
