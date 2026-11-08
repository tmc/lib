package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprof/advise"
)

// adviseSteadyWindow restricts step-based cost findings on a multi-step
// serving capture to the steady decode window and demotes warm-up stalls and
// between-request idle to capture-hygiene Context findings.
func adviseSteadyWindow(report *advise.Report, path string, opts adviseOptions, limits cudacapture.Limits) {
	if report == nil {
		return
	}
	rules, err := loadDeltaOpRules(opts.ops)
	if err != nil {
		return
	}
	run, err := analyzeDeltaCapture("", path, rules, deltaOptions{limits: limits, prefillIndex: -1}, "", nil, "")
	if err != nil || len(run.steadyDecodeIndices) < 2 || run.DecodeStep.WallMS <= 0 {
		return
	}
	demoteWholeCaptureIdleToHygiene(report, run, false)
	sortAdviseItemsBySeverity(report.Items)
}

func isWholeCaptureIdleFinding(item advise.Item) bool {
	if item.Category != advise.CategoryArchitectureDispatch && item.Category != advise.CategoryDispatch {
		return false
	}
	f := strings.ToLower(item.Finding)
	return strings.Contains(f, "gap holds") ||
		strings.Contains(f, "idle for ") ||
		strings.Contains(f, "was idle ")
}

func isDominanceFinding(item advise.Item) bool {
	return strings.Contains(item.Finding, "Kernel family") && strings.Contains(item.Finding, "dominates GPU execution")
}

func demoteWholeCaptureIdleToHygiene(report *advise.Report, run *DeltaCaptureRun, hasBase bool) {
	if report == nil || run == nil || run.DecodeStep.Steps == 0 {
		return
	}
	if !hasBase && run.DecodeStep.IdleMS >= 0.20*run.DecodeStep.WallMS {
		return
	}
	hygienePrefix := fmt.Sprintf("Capture hygiene (warm-up / between-request idle outside steady_decode; steady_decode idle is %.3f ms/step of %.3f ms/step wall across %d steps): ",
		run.DecodeStep.IdleMS, run.DecodeStep.WallMS, run.DecodeStep.Steps)
	for i := range report.Items {
		item := &report.Items[i]
		if isWholeCaptureIdleFinding(*item) {
			item.Severity = advise.SeverityContext
			if !strings.HasPrefix(item.Finding, "Capture hygiene") {
				item.Finding = hygienePrefix + item.Finding
			}
			if hasBase {
				item.Gap = &advise.GapBound{
					Term:           "capture_hygiene",
					TermDeltaNanos: 0,
					BoundNanos:     0,
				}
			}
		}
	}
}

func sortAdviseItemsBySeverity(items []advise.Item) {
	sevRank := func(s advise.Severity) int {
		switch s {
		case advise.SeverityReadFirst:
			return 0
		case advise.SeverityCost:
			return 1
		default:
			return 2
		}
	}
	sort.SliceStable(items, func(i, j int) bool {
		a, b := items[i], items[j]
		if sa, sb := sevRank(a.Severity), sevRank(b.Severity); sa != sb {
			return sa < sb
		}
		if a.DeviceTimeNanos != b.DeviceTimeNanos {
			return a.DeviceTimeNanos > b.DeviceTimeNanos
		}
		return a.ShareOfProfile > b.ShareOfProfile
	})
}

// adviseAgainstBase compares the target capture at path against opts.base and
// ranks report by the comparison. When both captures segment into steady
// forward steps via delta, findings are synthesized and ranked by delta
// against the baseline per steady step (ms/step).
func adviseAgainstBase(report *advise.Report, target *cudacapture.Capture, path string, opts adviseOptions, limits cudacapture.Limits) error {
	var rules opRules
	if opts.ops != "" {
		f, err := os.Open(opts.ops)
		if err != nil {
			return err
		}
		rules, err = parseOpRules(f)
		f.Close()
		if err != nil {
			return fmt.Errorf("%s: %w", opts.ops, err)
		}
	}
	basePath, err := filepath.Abs(opts.base)
	if err != nil {
		return err
	}
	base, err := readCapturePathLimits(basePath, limits)
	if err != nil {
		return fmt.Errorf("read base capture %s: %w", opts.base, err)
	}
	report.Validity = advise.BuildValidity(base, target)

	deltaRules, dErr := loadDeltaOpRules(opts.ops)
	if dErr == nil {
		dOpts := deltaOptions{limits: limits, prefillIndex: -1}
		baseRun, bErr := analyzeDeltaCapture("baseline", basePath, deltaRules, dOpts, "", nil, "")
		targetRun, tErr := analyzeDeltaCapture("target", path, deltaRules, dOpts, "", nil, "")
		if bErr == nil && tErr == nil && len(baseRun.steadyDecodeIndices) > 0 && len(targetRun.steadyDecodeIndices) > 0 {
			adviseSteadyDeltaAgainstBase(report, baseRun, targetRun, deltaRules)
			return nil
		}
	}

	c, err := compareCaptures(base, target, rules, nil, compareOptions{phase: opts.phase, opsPath: opts.ops})
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	c.Base.Capture, c.Target.Capture = basePath, path
	report.RankAgainst(newAdviseBaseline(c, rules))
	return nil
}

func adviseSteadyDeltaAgainstBase(report *advise.Report, baseRun, targetRun *DeltaCaptureRun, rules opRules) {
	demoteWholeCaptureIdleToHygiene(report, targetRun, true)

	nSteps := int64(max(1, targetRun.DecodeStep.Steps))
	stepNs := func(ms float64) int64 {
		return int64(math.Round(ms * 1e6))
	}
	windowNs := func(msPerStep float64) int64 {
		return stepNs(msPerStep) * nSteps
	}

	// Demote whole-capture dominance findings and equal-cost findings to Context
	// so positive per-step deltas lead the report.
	for i := range report.Items {
		item := &report.Items[i]
		if isDominanceFinding(*item) {
			kKey := deltaKernelKey(item.Location.Kernel)
			op, _ := rules.kernelOp(kKey)
			var deltaMS float64
			if op == "gemm" {
				for _, gop := range []string{"gemm_qkv", "gemm_o", "gemm_gate_up", "gemm_down", "lm_head"} {
					deltaMS += targetRun.DecodeStep.Ops[gop] - baseRun.DecodeStep.Ops[gop]
				}
			} else if op != "" && op != unmatchedOp {
				deltaMS = targetRun.DecodeStep.Ops[op] - baseRun.DecodeStep.Ops[op]
			}
			item.Severity = advise.SeverityContext
			item.Finding = fmt.Sprintf("Equal-cost context across engines (%s delta %+.3f ms/step in steady_decode): %s", op, deltaMS, item.Finding)
			item.Gap = &advise.GapBound{
				Term:           "op " + op,
				TermDeltaNanos: windowNs(deltaMS),
				BoundNanos:     0,
			}
			continue
		}
		if item.Gap == nil && item.Location.Kernel != "" {
			kKey := deltaKernelKey(item.Location.Kernel)
			op, idx := rules.kernelOp(kKey)
			if idx >= 0 && op != unmatchedOp {
				deltaMS := targetRun.DecodeStep.Ops[op] - baseRun.DecodeStep.Ops[op]
				// Static/geometry observations on a kernel whose op delta is already
				// represented as a primary op-delta finding become supporting context.
				item.Severity = advise.SeverityContext
				item.Gap = &advise.GapBound{
					Term:           "op " + op,
					TermDeltaNanos: windowNs(deltaMS),
					BoundNanos:     0,
				}
			}
		}
	}

	// Synthesize steady_decode per-step delta findings for every op (and idle)
	// with a meaningful positive delta (target - base >= 0.008 ms/step).
	opSet := make(map[string]bool)
	for op := range targetRun.DecodeStep.Ops {
		opSet[op] = true
	}
	for op := range baseRun.DecodeStep.Ops {
		opSet[op] = true
	}

	var deltaItems []advise.Item
	for op := range opSet {
		if op == "other" {
			continue
		}
		tMS := targetRun.DecodeStep.Ops[op]
		bMS := baseRun.DecodeStep.Ops[op]
		dMS := tMS - bMS
		if dMS < 0.008 {
			continue
		}
		// Skip tiny relative differences (< 2%) on large equal-cost GEMMs unless delta > 0.05 ms/step.
		if strings.HasPrefix(op, "gemm_") || op == "lm_head" {
			if bMS > 0 && math.Abs(dMS)/bMS < 0.025 && dMS < 0.05 {
				continue
			}
		}
		item := buildOpDeltaFinding(op, "steady_decode", tMS, bMS, dMS, targetRun.DecodeStep.WallMS, targetRun.DecodeStep.Steps,
			baseRun.opKernelDetails[op], targetRun.opKernelDetails[op])
		deltaItems = append(deltaItems, item)
	}

	// Synthesize steady_decode per-step idle finding when idle delta >= 0.01 ms/step.
	idleTarget := targetRun.DecodeStep.IdleMS
	idleBase := baseRun.DecodeStep.IdleMS
	idleDelta := idleTarget - idleBase
	if idleDelta >= 0.01 {
		deltaItems = append(deltaItems, buildIdleDeltaFinding(baseRun, targetRun, idleTarget, idleBase, idleDelta))
	}

	// Synthesize prefill per-step delta findings when comparable prefill steps exist.
	if baseRun.Prefill != nil && targetRun.Prefill != nil {
		minGrid := min(baseRun.Prefill.TokenGrid, targetRun.Prefill.TokenGrid)
		maxGrid := max(baseRun.Prefill.TokenGrid, targetRun.Prefill.TokenGrid)
		if minGrid > 0 && maxGrid <= minGrid*2 {
			prefillSteps := max(1, targetRun.Prefill.PrefillsInWindow)
			for op, tMS := range targetRun.Prefill.Ops {
				if op == "other" {
					continue
				}
				bMS := baseRun.Prefill.Ops[op]
				dMS := tMS - bMS
				if dMS < 0.10 {
					continue
				}
				item := buildOpDeltaFinding(op, "prefill", tMS, bMS, dMS, targetRun.Prefill.MS, prefillSteps,
					baseRun.prefillOpKernelDetails[op], targetRun.prefillOpKernelDetails[op])
				deltaItems = append(deltaItems, item)
			}
		}
	}

	report.Items = append(deltaItems, report.Items...)
	base := newDeltaAdviseBaseline(baseRun, targetRun, rules)
	report.RankAgainst(base)
}

func buildOpDeltaFinding(op, phase string, targetMS, baseMS, deltaMS, stepWallMS float64, steps int, baseKernels, targetKernels []DeltaOpKernelDetail) advise.Item {
	baseDesc := summarizeOpKernels(baseKernels, false)
	targetDesc := summarizeOpKernels(targetKernels, true)
	ratioStr := ""
	if baseMS > 0.001 {
		ratioStr = fmt.Sprintf(", %.2fx", targetMS/baseMS)
	}
	unit := "ms/step"
	if phase == "prefill" {
		unit = "ms/step (prefill)"
	}
	primaryKernel := op
	if len(targetKernels) > 0 {
		primaryKernel = targetKernels[0].Name
	}

	finding := fmt.Sprintf("%s %+.3f %s in %s (target %.3f vs baseline %.3f %s%s across %d %s steps); baseline runs %s; target %s",
		op, deltaMS, unit, phase, targetMS, baseMS, unit, ratioStr, steps, phase, baseDesc, targetDesc)

	rec := fmt.Sprintf("%s %+.3f %s: baseline runs %s; target %s. %s",
		op, deltaMS, unit, baseDesc, targetDesc, opSpecificRemedy(op, phase, baseKernels, targetKernels))

	totalDeltaNs := int64(math.Round(deltaMS*1e6)) * int64(max(1, steps))
	boundNs := totalDeltaNs
	if phase == "prefill" {
		// Rank steady_decode per-step deltas ahead of prefill deltas, while preserving relative prefill delta order.
		boundNs = max(1, int64(math.Round(deltaMS*1e3)))
	}
	totalTargetNs := int64(math.Round(targetMS*1e6)) * int64(max(1, steps))
	share := 0.0
	if stepWallMS > 0 {
		share = targetMS / stepWallMS * 100.0
	}
	cat := advise.CategoryCompute
	if strings.Contains(op, "attention") || op == "rmsnorm" || op == "kv_write" || op == "rope" || op == "swiglu_act" {
		cat = advise.CategoryMemoryCompute
	} else if op == "memcpy/memset" {
		cat = advise.CategoryMemory
	}

	termName := "op " + op
	if phase == "prefill" {
		termName = "prefill op " + op
	}
	return advise.Item{
		Severity:                 advise.SeverityCost,
		Category:                 cat,
		EvidenceLevel:            advise.EvidenceObserved,
		Location:                 advise.Location{Kernel: primaryKernel},
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          fmt.Sprintf("cudaprof delta -kernels %q and ncu counter comparison on %s", primaryKernel, primaryKernel),
		DeviceTimeNanos:          totalTargetNs,
		ShareOfProfile:           share,
		Gap: &advise.GapBound{
			Term:           termName,
			TermDeltaNanos: totalDeltaNs,
			BoundNanos:     boundNs,
		},
	}
}

func buildIdleDeltaFinding(baseRun, targetRun *DeltaCaptureRun, idleTarget, idleBase, idleDelta float64) advise.Item {
	steps := max(1, targetRun.DecodeStep.Steps)
	apiUS := max(targetRun.apiOverheadPerLaunchUS, baseRun.apiOverheadPerLaunchUS)
	if apiUS <= 0 {
		apiUS = 1.5
	}
	estCallbackMS := targetRun.DecodeStep.Kernels * apiUS / 1e3
	idleAdjTarget := max(0, idleTarget-estCallbackMS)

	gaps := computeGapWhere(targetRun)
	topGapStr := fmt.Sprintf("DtoH/HtoD -> %s", strings.Trim(targetRun.Marker, "^$"))
	if gaps != nil && len(gaps.Pairs) > 0 {
		var parts []string
		for _, p := range gaps.Pairs[:min(2, len(gaps.Pairs))] {
			parts = append(parts, fmt.Sprintf("%s -> %s (%.1f us/step, %.0f%%)", p.PrevKernel, p.NextKernel, p.USStep, p.PctOfIdle))
		}
		topGapStr = strings.Join(parts, "; ")
	}

	finding := fmt.Sprintf("idle %+.3f ms/step in steady_decode (target %.3f vs baseline %.3f ms/step across %d steady_decode steps); profiler-asymmetry caveat: CUPTI per-launch callback / capture-mode overhead (~%.1f us/launch over %.0f launches/step = %.3f ms/step, idle_adj %.3f vs %.3f ms/step) and host step turnaround (%s)",
		idleDelta, idleTarget, idleBase, steps,
		apiUS, targetRun.DecodeStep.Kernels, estCallbackMS, idleAdjTarget, idleBase, topGapStr)

	rec := fmt.Sprintf("idle %+.3f ms/step: baseline (%s) averages %.3f ms/step idle across %.1f launches/step; target (%s) averages %.3f ms/step idle across %.1f launches/step (top gaps: %s). Caveat: profiler asymmetry (whole-process exit-group vs cudaProfilerApi range and ~%.1f us/launch callback tax) accounts for up to %.3f ms/step; cross-check against unprofiled servebench ITL p50 and overlap step token HtoD/DtoH on a dedicated stream.",
		idleDelta, baseRun.Engine, idleBase, baseRun.DecodeStep.Kernels,
		targetRun.Engine, idleTarget, targetRun.DecodeStep.Kernels, topGapStr, apiUS, estCallbackMS)

	totalDeltaNs := int64(math.Round(idleDelta*1e6)) * int64(steps)
	totalIdleNs := int64(math.Round(idleTarget*1e6)) * int64(steps)
	share := 0.0
	if targetRun.DecodeStep.WallMS > 0 {
		share = idleTarget / targetRun.DecodeStep.WallMS * 100.0
	}
	return advise.Item{
		Severity:                 advise.SeverityCost,
		Category:                 advise.CategoryArchitectureDispatch,
		EvidenceLevel:            advise.EvidenceObserved,
		Finding:                  finding,
		ActionableRecommendation: rec,
		NextMeasurement:          "cudaprof delta -gaps -servebench <results> to separate host turnaround sync from CUPTI callback overhead",
		HostTimeNanos:            totalIdleNs,
		ShareOfProfile:           share,
		Gap: &advise.GapBound{
			Term:           "idle",
			TermDeltaNanos: totalDeltaNs,
			BoundNanos:     totalDeltaNs,
		},
	}
}

func summarizeOpKernels(details []DeltaOpKernelDetail, isTarget bool) string {
	if len(details) == 0 {
		if isTarget {
			return "runs no matched kernel"
		}
		return "no matched kernel (fused into adjacent op)"
	}
	var parts []string
	limit := min(2, len(details))
	for i := 0; i < limit; i++ {
		d := details[i]
		ctaUnit := "CTAs"
		if d.CTAs == 1 {
			ctaUnit = "CTA"
		}
		if isTarget && i == 0 {
			parts = append(parts, fmt.Sprintf("%s runs %d %s (grid %s, block %s, %.1f/step, %.1f us/launch)",
				d.Name, d.CTAs, ctaUnit, d.Grid, d.Block, d.PerStep, d.MeanUS))
		} else {
			parts = append(parts, fmt.Sprintf("%s (%d %s, grid %s, block %s, %.1f us)",
				d.Name, d.CTAs, ctaUnit, d.Grid, d.Block, d.MeanUS))
		}
	}
	if len(details) > limit {
		parts = append(parts, fmt.Sprintf("+%d more", len(details)-limit))
	}
	return strings.Join(parts, " + ")
}

func opSpecificRemedy(op, phase string, baseKernels, targetKernels []DeltaOpKernelDetail) string {
	switch op {
	case "attention_decode":
		return "Split the KV sequence dimension across CTAs (split-KV + combine, matching flash_fwd_splitkv_kernel) so decode attention saturates all SMs instead of launching 1 CTA per KV head."
	case "rmsnorm":
		return "Fuse residual addition into RMSNorm (matching fused_add_rms_norm_kernel) and widen vectorized loads per threadblock."
	case "attention_prefill":
		return "Tile Q and KV blocks in shared memory with Tensor Core MMA (WMMA/WGMMA FlashAttention-2) instead of scalar/warp reductions."
	case "gemm_gate_up", "gemm_down", "gemm_qkv", "gemm_o", "lm_head":
		return fmt.Sprintf("Select a higher-throughput cuBLASLt/CUTLASS tile heuristic for %s (%s) matching the baseline kernel geometry.", op, phase)
	default:
		return fmt.Sprintf("Align %s kernel implementation and launch geometry with the baseline.", op)
	}
}

// deltaAdviseBaseline adapts two DeltaCaptureRun steady-decode decompositions
// to [advise.Baseline].
type deltaAdviseBaseline struct {
	BaseRun   *DeltaCaptureRun   `json:"base"`
	TargetRun *DeltaCaptureRun   `json:"target"`
	OpDeltas  map[string]float64 `json:"op_deltas_ms_per_step"`
	rules     opRules
}

func newDeltaAdviseBaseline(baseRun, targetRun *DeltaCaptureRun, rules opRules) *deltaAdviseBaseline {
	opDeltas := make(map[string]float64)
	for op, tMS := range targetRun.DecodeStep.Ops {
		opDeltas[op] = round4(tMS - baseRun.DecodeStep.Ops[op])
	}
	for op, bMS := range baseRun.DecodeStep.Ops {
		if _, ok := opDeltas[op]; !ok {
			opDeltas[op] = round4(0 - bMS)
		}
	}
	return &deltaAdviseBaseline{
		BaseRun:   baseRun,
		TargetRun: targetRun,
		OpDeltas:  opDeltas,
		rules:     rules,
	}
}

func (b *deltaAdviseBaseline) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "base    %s (%s, %d steady_decode steps, wall %.3f ms/step = busy %.3f + idle %.3f ms/step)\n",
		b.BaseRun.CapturePath, b.BaseRun.Engine, b.BaseRun.DecodeStep.Steps,
		b.BaseRun.DecodeStep.WallMS, b.BaseRun.DecodeStep.BusyMS, b.BaseRun.DecodeStep.IdleMS)
	fmt.Fprintf(&sb, "target  %s (%s, %d steady_decode steps, wall %.3f ms/step = busy %.3f + idle %.3f ms/step)\n",
		b.TargetRun.CapturePath, b.TargetRun.Engine, b.TargetRun.DecodeStep.Steps,
		b.TargetRun.DecodeStep.WallMS, b.TargetRun.DecodeStep.BusyMS, b.TargetRun.DecodeStep.IdleMS)
	fmt.Fprintf(&sb, "delta   wall %+.3f ms/step = busy %+.3f ms/step + idle %+.3f ms/step (steady_decode)\n",
		b.TargetRun.DecodeStep.WallMS-b.BaseRun.DecodeStep.WallMS,
		b.TargetRun.DecodeStep.BusyMS-b.BaseRun.DecodeStep.BusyMS,
		b.TargetRun.DecodeStep.IdleMS-b.BaseRun.DecodeStep.IdleMS)
	return sb.String()
}

func (b *deltaAdviseBaseline) TermDelta(term string) int64 {
	steps := int64(max(1, b.TargetRun.DecodeStep.Steps))
	ns := func(ms float64) int64 { return int64(math.Round(ms*1e6)) * steps }
	switch term {
	case "window":
		return ns(b.TargetRun.DecodeStep.WallMS - b.BaseRun.DecodeStep.WallMS)
	case "kernel":
		return ns(b.TargetRun.DecodeStep.BusyMS - b.BaseRun.DecodeStep.BusyMS)
	case "memcpy":
		return ns(b.OpDeltas["memcpy/memset"])
	case "idle":
		return ns(b.TargetRun.DecodeStep.IdleMS - b.BaseRun.DecodeStep.IdleMS)
	default:
		return 0
	}
}

func (b *deltaAdviseBaseline) OpDelta(kernel string) (string, int64, bool) {
	steps := int64(max(1, b.TargetRun.DecodeStep.Steps))
	kKey := deltaKernelKey(kernel)
	op, idx := b.rules.kernelOp(kKey)
	if idx < 0 || op == unmatchedOp {
		op = "other"
	}
	if op == "gemm" {
		var d float64
		for _, gop := range []string{"gemm_qkv", "gemm_o", "gemm_gate_up", "gemm_down", "lm_head"} {
			d += b.OpDeltas[gop]
		}
		return "gemm", int64(math.Round(d*1e6)) * steps, true
	}
	return op, int64(math.Round(b.OpDeltas[op]*1e6)) * steps, true
}

// adviseBaseline is a Comparison as an [advise.Baseline]. It marshals as the
// Comparison.
type adviseBaseline struct {
	c     *Comparison
	rules opRules
	ops   map[string]int64 // each op's exclusive delta
}

func newAdviseBaseline(c *Comparison, rules opRules) *adviseBaseline {
	ops := make(map[string]int64)
	for _, o := range c.Ops {
		ops[o.Op] = o.DeltaExclusiveNanos
	}
	return &adviseBaseline{c: c, rules: rules, ops: ops}
}

func (b *adviseBaseline) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "base    %s\n        %s\n", b.c.Base.Capture, b.c.Base.windowLine())
	fmt.Fprintf(&sb, "target  %s\n        %s\n", b.c.Target.Capture, b.c.Target.windowLine())
	for _, n := range b.c.Notes {
		fmt.Fprintf(&sb, "note: %s\n", n)
	}
	sb.WriteString(b.c.identity())
	return sb.String()
}

func (b *adviseBaseline) TermDelta(term string) int64 { return b.c.term(term).Delta }

// OpDelta reports ok false unless the comparison measured ops. A kernel no
// rule names is counted under the unmatched op.
func (b *adviseBaseline) OpDelta(kernel string) (string, int64, bool) {
	if b.c.OpStatus != "MEASURED" {
		return "", 0, false
	}
	op, _ := b.rules.kernelOp(opKey(kernel, false))
	return op, b.ops[op], true
}

func (b *adviseBaseline) MarshalJSON() ([]byte, error) { return json.Marshal(b.c) }
