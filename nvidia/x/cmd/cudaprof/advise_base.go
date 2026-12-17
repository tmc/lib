package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"

	"github.com/tmc/lib/nvidia/internal/capturefiles"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

// adviseSteadyWindow restricts step-based cost findings on a multi-step
// serving capture to the steady decode window and demotes warm-up stalls and
// between-request idle to capture-hygiene Context findings.
func adviseSteadyWindow(report *advise.Report, path string, opts adviseOptions, limits cudaprof.Limits) {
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

// readAdviseOpRules preserves launch-shape rules for the whole-window
// comparison. Steady steps use loadDeltaOpRules and its own default groups.
func readAdviseOpRules(path string) (opRules, error) {
	switch path {
	case "":
		return nil, nil
	case defaultOps:
		return parseUncombinedOpRules(strings.NewReader(defaultOpsText))
	case ds4Ops:
		return parseUncombinedOpRules(strings.NewReader(ds4DeltaOpsText))
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rules, err := parseUncombinedOpRules(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return rules, nil
}

// adviseAgainstBase compares the target capture at path against opts.base and
// ranks report by the comparison. When both captures segment into steady
// forward steps via delta, findings are synthesized and ranked by delta
// against the baseline per steady step (ms/step).
func adviseAgainstBase(report *advise.Report, target *cudaprof.Capture, path string, opts adviseOptions, limits cudaprof.Limits) error {
	rules, err := readAdviseOpRules(opts.ops)
	if err != nil {
		return err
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
	if note := adviseEnvironmentNote(base, target); note != "" {
		if report.EvidenceGuidance != "" {
			report.EvidenceGuidance += " "
		}
		report.EvidenceGuidance += note
	}

	if !opts.selectsWindow() {
		deltaRules, dErr := loadDeltaOpRules(opts.ops)
		if dErr == nil {
			baseRun, targetRun, pErr := analyzeAdvisePair(basePath, path, deltaRules, limits)
			if pErr == nil {
				enrichRunEvidenceFromCapture(baseRun, base, basePath)
				enrichRunEvidenceFromCapture(targetRun, target, path)
				adviseSteadyDeltaAgainstBaseWithMap(report, baseRun, targetRun, deltaRules, opts.familyMap)
				return nil
			}
		}
	}

	c, err := compareCaptures(base, target, rules, nil, compareOptions{
		phase: opts.phase, opsPath: opts.ops, familyMap: opts.familyMap, warmup: opts.warmup,
	})
	if err != nil {
		return fmt.Errorf("compare: %w", err)
	}
	c.Base.Capture, c.Target.Capture = basePath, path
	if len(c.MissingWork) > 0 {
		report.Items = append(append([]advise.Item(nil), c.MissingWork...), report.Items...)
	}
	report.RankAgainst(newAdviseBaseline(c, rules))
	return nil
}

// analyzeAdvisePair segments the base and target captures into steps under
// the one window rule delta applies to its arms. It refuses a pair that
// does not both hold steady decode steps, or whose warm-up rules differ.
func analyzeAdvisePair(basePath, path string, rules opRules, limits cudaprof.Limits) (baseRun, targetRun *DeltaCaptureRun, err error) {
	dOpts := deltaOptions{limits: limits, prefillIndex: -1}
	baseRun, err = analyzeDeltaCapture("baseline", basePath, rules, dOpts, "", nil, "")
	if err != nil {
		return nil, nil, err
	}
	targetRun, err = analyzeDeltaCapture("target", path, rules, dOpts, "", nil, "")
	if err != nil {
		return nil, nil, err
	}
	if len(baseRun.steadyDecodeIndices) == 0 || len(targetRun.steadyDecodeIndices) == 0 {
		return nil, nil, errors.New("a capture has no steady decode steps")
	}
	if ok, note := alignDeltaRuns([]*DeltaCaptureRun{baseRun, targetRun}, dOpts.prefillIndex); !ok {
		return nil, nil, errors.New(note)
	}
	return baseRun, targetRun, nil
}

func adviseSteadyDeltaAgainstBaseWithMap(report *advise.Report, baseRun, targetRun *DeltaCaptureRun, rules opRules, fm *advise.FamilyMap) {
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

	// Synthesize prefill per-step delta findings when comparable prefill
	// steps exist. Prefills of different token counts are compared per
	// token: the baseline's time is scaled to the target's token count.
	if baseRun.Prefill != nil && targetRun.Prefill != nil {
		bGrid, tGrid := baseRun.Prefill.TokenGrid, targetRun.Prefill.TokenGrid
		if minGrid := min(bGrid, tGrid); minGrid > 0 && max(bGrid, tGrid) <= minGrid*2 {
			scale := float64(tGrid) / float64(bGrid)
			prefillSteps := max(1, targetRun.Prefill.PrefillsInWindow)
			tWin, tWinOK := prefillWindowOps(targetRun)
			bWin, bWinOK := prefillWindowOps(baseRun)
			for op, tMS := range targetRun.Prefill.Ops {
				if op == "other" {
					continue
				}
				bMS := baseRun.Prefill.Ops[op] * scale
				dMS := tMS - bMS
				if dMS < 0.10 {
					continue
				}
				item := buildOpDeltaFinding(op, "prefill", tMS, bMS, dMS, targetRun.Prefill.MS, prefillSteps,
					baseRun.prefillOpKernelDetails[op], targetRun.prefillOpKernelDetails[op])
				if bGrid != tGrid {
					item.Finding += fmt.Sprintf(" (baseline %.3f ms at %d tokens, scaled per token to the target's %d)",
						baseRun.Prefill.Ops[op], bGrid, tGrid)
				}
				if tWinOK && bWinOK {
					// The window term from every prefill step, per token.
					d := float64(tWin.ops[op]) - float64(bWin.ops[op])*float64(tWin.tokens)/float64(bWin.tokens)
					item.Gap.TermDeltaNanos = int64(math.Round(d))
					item.Gap.BoundNanos = min(item.Gap.BoundNanos, item.Gap.TermDeltaNanos)
					item.DeviceTimeNanos = tWin.ops[op]
					item.Finding += fmt.Sprintf("; over all prefill steps (target %d, %d tokens; baseline %d, %d tokens) per token: %+.3f ms",
						tWin.steps, tWin.tokens, bWin.steps, bWin.tokens, d/1e6)
				} else {
					item.Finding += fmt.Sprintf("; window delta extrapolated: 1 sampled prefill step x %d prefill steps in the window", prefillSteps)
				}
				deltaItems = append(deltaItems, item)
			}
		}
	}

	baseFam, baseFamSteps := collectDeltaRunFamilies(baseRun, fm)
	targetFam, targetFamSteps := collectDeltaRunFamilies(targetRun, fm)
	var famDiff []FamilyCountDelta
	if baseFamSteps > 0 && targetFamSteps > 0 {
		famDiff = computeFamilyCountDiff(baseFam, targetFam, baseFamSteps, targetFamSteps)
		crossEngine := baseRun.Engine != "" && targetRun.Engine != "" && baseRun.Engine != targetRun.Engine
		missingWork := detectMissingWork(famDiff, baseFam, targetFam, baseFamSteps, targetFamSteps,
			stepNs(baseRun.DecodeStep.WallMS), stepNs(targetRun.DecodeStep.WallMS), crossEngine)
		if len(missingWork) > 0 {
			deltaItems = append(missingWork, deltaItems...)
		}
	}

	report.Items = append(deltaItems, report.Items...)
	base := newDeltaAdviseBaseline(baseRun, targetRun, rules)
	base.FamilyCountDiff = famDiff
	base.baseFamSteps, base.targetFamSteps = baseFamSteps, targetFamSteps
	report.RankAgainst(base)
}

// prefillWindow is the op time and token count summed over a run's
// prefill steps.
type prefillWindow struct {
	ops    map[string]int64
	tokens int
	steps  int
}

// prefillWindowOps sums the prefill steps of run's measured window. It
// reports false when the run has no step records, as a run not analyzed
// from a capture does not, or a prefill step has no token count.
func prefillWindowOps(run *DeltaCaptureRun) (prefillWindow, bool) {
	w := prefillWindow{ops: make(map[string]int64)}
	for _, s := range run.steps {
		if s.Class != "prefill" {
			continue
		}
		if s.Tokens <= 0 {
			return prefillWindow{}, false
		}
		w.steps++
		w.tokens += s.Tokens
		for op, ns := range s.PhaseOps {
			w.ops[op] += ns
		}
	}
	return w, w.steps > 0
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

	remedy, evLoc := opSpecificRemedyWithLocation(op, phase, baseKernels, targetKernels)
	rec := fmt.Sprintf("%s %+.3f %s: baseline runs %s; target %s. %s",
		op, deltaMS, unit, baseDesc, targetDesc, remedy)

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
	rule := "op-base"
	if phase == "prefill" {
		rule = "op-prefill-base"
	}
	loc := advise.Location{
		Kernel: primaryKernel,
		File:   evLoc.File,
		Line:   evLoc.Line,
		PC:     evLoc.PC,
	}
	return advise.Item{
		Rule:                     rule,
		Severity:                 advise.SeverityCost,
		Category:                 cat,
		EvidenceLevel:            advise.EvidenceObserved,
		Location:                 loc,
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
		Rule:                     "idle-base",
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
	remedy, _ := opSpecificRemedyWithLocation(op, phase, baseKernels, targetKernels)
	return remedy
}

func opSpecificRemedyWithLocation(op, phase string, baseKernels, targetKernels []DeltaOpKernelDetail) (string, advise.Location) {
	if rem, loc, ok := evidenceBackedOpRemedy(baseKernels, targetKernels); ok {
		return rem, loc
	}
	switch op {
	case "attention_decode":
		return "Split the KV sequence dimension across CTAs (split-KV + combine, matching flash_fwd_splitkv_kernel) so decode attention saturates all SMs instead of launching 1 CTA per KV head.", advise.Location{}
	case "rmsnorm":
		return "Fuse residual addition into RMSNorm (matching fused_add_rms_norm_kernel) and widen vectorized loads per threadblock.", advise.Location{}
	case "attention_prefill":
		return "Tile Q and KV blocks in shared memory with Tensor Core MMA (WMMA/WGMMA FlashAttention-2) instead of scalar/warp reductions.", advise.Location{}
	case "gemm_gate_up", "gemm_down", "gemm_qkv", "gemm_o", "lm_head":
		return fmt.Sprintf("Select a higher-throughput cuBLASLt/CUTLASS tile heuristic for %s (%s) matching the baseline kernel geometry.", op, phase), advise.Location{}
	default:
		return fmt.Sprintf("Align %s kernel implementation and launch geometry with the baseline.", op), advise.Location{}
	}
}

func evidenceBackedOpRemedy(baseKernels, targetKernels []DeltaOpKernelDetail) (string, advise.Location, bool) {
	if len(targetKernels) == 0 {
		return "", advise.Location{}, false
	}
	var remedies []string
	var firstLoc advise.Location

	recordLoc := func(h *DeltaSASSHot) string {
		if h == nil {
			return ""
		}
		if firstLoc.PC == 0 && h.PCOffset != "" {
			if pc, err := parseHexOrIntPC(h.PCOffset); err == nil {
				firstLoc.PC = pc
			}
		}
		if firstLoc.File == "" && h.SourceFile != "" {
			firstLoc.File = h.SourceFile
			firstLoc.Line = h.SourceLine
		}
		if h.SourceFile != "" && h.SourceLine > 0 {
			return fmt.Sprintf(" (%s:%d)", h.SourceFile, h.SourceLine)
		}
		return ""
	}

	for _, tk := range targetKernels {
		var bk DeltaOpKernelDetail
		for _, cand := range baseKernels {
			if cand.Name == tk.Name {
				bk = cand
				break
			}
		}
		if bk.Name == "" && len(baseKernels) > 0 {
			bk = baseKernels[0]
		}

		// 1. stall_long_scoreboard increase + hot PC is LDG.E / LDGSTS (RoleGlobalMem) + DRAMThroughputPct < 50%.
		tLong := stallSharePct(tk.StallSharesPct, "long_scoreboard", "stall_long_scoreboard")
		bLong := stallSharePct(bk.StallSharesPct, "long_scoreboard", "stall_long_scoreboard")
		hotGlobal := findHotSASSByRole(tk.SASSHot, sass.RoleGlobalMem, "long_scoreboard", "stall_long_scoreboard")
		dramPct := tk.DRAMThroughputPct
		if dramPct == nil {
			dramPct = tk.PctMemCeiling
		}
		if tLong > bLong && hotGlobal != nil && dramPct != nil && *dramPct < 50.0 {
			srcLoc := recordLoc(hotGlobal)
			remedies = append(remedies, fmt.Sprintf(
				"Uncoalesced or L2-missing global load at SASS PC %s (%s)%s: stall_long_scoreboard increased %.1f%% -> %.1f%% while DRAM throughput is %.1f%% (< 50%% roofline ceiling); coalesce global loads (LDG.E.128 / LDGSTS) or stage tiles in L2/shared memory.",
				hotGlobal.PCOffset, hotGlobal.SASS, srcLoc, bLong, tLong, *dramPct))
		}

		// 2. stall_short_scoreboard or stall_mio_throttle increase + hot PC is LDS / STS (RoleSharedMem).
		tShort := stallSharePct(tk.StallSharesPct, "short_scoreboard", "stall_short_scoreboard")
		bShort := stallSharePct(bk.StallSharesPct, "short_scoreboard", "stall_short_scoreboard")
		tMIO := stallSharePct(tk.StallSharesPct, "mio_throttle", "stall_mio_throttle")
		bMIO := stallSharePct(bk.StallSharesPct, "mio_throttle", "stall_mio_throttle")
		hotShared := findHotSASSByRole(tk.SASSHot, sass.RoleSharedMem, "short_scoreboard", "stall_short_scoreboard", "mio_throttle", "stall_mio_throttle")
		if (tShort > bShort || tMIO > bMIO) && hotShared != nil {
			srcLoc := recordLoc(hotShared)
			stallDesc := fmt.Sprintf("stall_short_scoreboard %.1f%% -> %.1f%%", bShort, tShort)
			if tMIO > bMIO {
				if tShort > bShort {
					stallDesc += fmt.Sprintf(", stall_mio_throttle %.1f%% -> %.1f%%", bMIO, tMIO)
				} else {
					stallDesc = fmt.Sprintf("stall_mio_throttle %.1f%% -> %.1f%%", bMIO, tMIO)
				}
			}
			remedies = append(remedies, fmt.Sprintf(
				"Shared-memory bank conflict or MIO throttle at SASS PC %s (%s)%s: %s; pad or swizzle shared-memory tiles to eliminate bank conflicts.",
				hotShared.PCOffset, hotShared.SASS, srcLoc, stallDesc))
		}

		// 3. stall_barrier increase + IKET WarpSkewNs increase.
		tBar := stallSharePct(tk.StallSharesPct, "barrier", "stall_barrier")
		bBar := stallSharePct(bk.StallSharesPct, "barrier", "stall_barrier")
		if tBar > bBar && tk.WarpSkewNs > bk.WarpSkewNs {
			hotBar := findHotSASSByRole(tk.SASSHot, sass.RoleBarrier, "barrier", "stall_barrier")
			barLoc := ""
			if hotBar != nil {
				srcLoc := recordLoc(hotBar)
				barLoc = fmt.Sprintf(" at SASS PC %s (%s)%s", hotBar.PCOffset, hotBar.SASS, srcLoc)
			}
			remedies = append(remedies, fmt.Sprintf(
				"Intra-CTA warp load imbalance%s: stall_barrier increased %.1f%% -> %.1f%% with IKET WarpSkewNs %d -> %d ns (+%d ns); rebalance per-warp work across the CTA or replace CTA-wide BAR.SYNC with warp-level reductions.",
				barLoc, bBar, tBar, bk.WarpSkewNs, tk.WarpSkewNs, tk.WarpSkewNs-bk.WarpSkewNs))
		}

		// 4. STL / LDL (RoleLocalMem) > 0 or peakGPR crossing an occupancy cliff (64/96/128).
		hotLocal := findHotSASSByRole(tk.SASSHot, sass.RoleLocalMem)
		spills := tk.LocalSpills
		if spills == 0 && hotLocal != nil {
			spills = max(1, hotLocal.Samples)
		}
		tGPR := tk.PeakGPR
		if tGPR == 0 && tk.RegistersPerThread != nil {
			tGPR = int(*tk.RegistersPerThread)
		}
		bGPR := bk.PeakGPR
		if bGPR == 0 && bk.RegistersPerThread != nil {
			bGPR = int(*bk.RegistersPerThread)
		}
		crossedCliff := 0
		for _, cliff := range []int{64, 96, 128} {
			if tGPR > cliff && tGPR > bGPR && (bGPR == 0 || bGPR <= cliff) {
				crossedCliff = cliff
			}
		}
		if (spills > bk.LocalSpills && spills > 0) || crossedCliff > 0 {
			spillLoc := ""
			if hotLocal != nil {
				srcLoc := recordLoc(hotLocal)
				spillLoc = fmt.Sprintf(" at SASS PC %s (%s)%s", hotLocal.PCOffset, hotLocal.SASS, srcLoc)
			}
			switch {
			case spills > bk.LocalSpills && spills > 0 && crossedCliff > 0:
				remedies = append(remedies, fmt.Sprintf(
					"Register spill and occupancy cliff on %s%s: %d STL/LDL (RoleLocalMem) spill instructions and peakGPR %d -> %d crossed the %d-GPR occupancy cliff; bound register pressure <= %d GPRs via __launch_bounds__ or narrower accumulator tiles.",
					tk.Name, spillLoc, spills, bGPR, tGPR, crossedCliff, crossedCliff))
			case spills > bk.LocalSpills && spills > 0:
				remedies = append(remedies, fmt.Sprintf(
					"Register spill to local memory on %s%s: %d STL/LDL (RoleLocalMem) spill instructions detected; eliminate local-memory spills via __launch_bounds__ or narrower register tiles.",
					tk.Name, spillLoc, spills))
			case crossedCliff > 0:
				remedies = append(remedies, fmt.Sprintf(
					"Register occupancy cliff on %s: peakGPR increased %d -> %d across the %d-GPR occupancy cliff; cap register allocation <= %d GPRs via __launch_bounds__ to restore active warps per SM.",
					tk.Name, bGPR, tGPR, crossedCliff, crossedCliff))
			}
		}
	}

	if len(remedies) == 0 {
		return "", advise.Location{}, false
	}
	return strings.Join(remedies, " "), firstLoc, true
}

func stallSharePct(stalls map[string]float64, keys ...string) float64 {
	if len(stalls) == 0 {
		return 0
	}
	for _, k := range keys {
		if v, ok := stalls[k]; ok && v > 0 {
			return v
		}
	}
	return 0
}

func findHotSASSByRole(hot []DeltaSASSHot, role sass.InstructionRole, preferredStalls ...string) *DeltaSASSHot {
	var fallback *DeltaSASSHot
	for i := range hot {
		h := &hot[i]
		if sass.ClassifyRole(h.SASS) != role {
			continue
		}
		if fallback == nil {
			fallback = h
		}
		for _, want := range preferredStalls {
			if strings.EqualFold(h.StallReason, want) {
				return h
			}
		}
	}
	return fallback
}

func parseHexOrIntPC(s string) (uint64, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.ToLower(s), "0x")
	if s == "" {
		return 0, fmt.Errorf("empty pc")
	}
	var v uint64
	_, err := fmt.Sscanf(s, "%x", &v)
	return v, err
}

func enrichRunEvidenceFromCapture(run *DeltaCaptureRun, cap *cudaprof.Capture, capturePath string) {
	if run == nil || cap == nil {
		return
	}
	run.Device = captureDeviceOf(cap)

	// 1. Parse SASS disassembly (if present in cap.SASS or cap.Files["*.sass"]) and run ProveDisassembly.
	type sassKernelEvidence struct {
		fn     *sass.Function
		spills int
		gpr    int
	}
	sassByKey := make(map[string]sassKernelEvidence)
	var spillViolations []string

	var sassTexts []string
	if rawSASS, ok := capturefiles.SASS(cap); ok && len(rawSASS) > 0 {
		sassTexts = append(sassTexts, string(rawSASS))
	}
	for name, data := range cap.Files {
		if strings.HasSuffix(strings.ToLower(name), ".sass") && len(data) > 0 {
			sassTexts = append(sassTexts, string(data))
		}
	}
	for _, txt := range sassTexts {
		d, err := sass.ParseString(txt)
		if err != nil || d == nil {
			continue
		}
		reports, _ := sass.ProveDisassembly(d, nil, sass.CubinConstraint{
			ForbidSpills:      true,
			MaxRedundantWaits: -1,
		})
		repByKernel := make(map[string]sass.CubinAuditReport, len(reports))
		for _, r := range reports {
			repByKernel[r.Kernel] = r
			if r.STL > 0 || r.LDL > 0 {
				spillViolations = append(spillViolations, fmt.Sprintf("%s: STL=%d LDL=%d", r.Kernel, r.STL, r.LDL))
			}
		}
		for _, fn := range d.Functions {
			ar := repByKernel[fn.Name]
			gpr := max(ar.PeakLiveGPRs, ar.UsedGPRs)
			ev := sassKernelEvidence{
				fn:     fn,
				spills: ar.STL + ar.LDL,
				gpr:    gpr,
			}
			sassByKey[fn.Name] = ev
			sassByKey[stepsKey(fn.Name)] = ev
		}
	}
	if len(spillViolations) > 0 {
		slices.Sort(spillViolations)
		run.spillViolations = slices.Compact(spillViolations)
	}

	// 2. Extract IKET intra-CTA WarpSkewNs if an IKET trace is attached.
	var maxTraceWarpSkewNs uint64
	if trace, _, err := capturefiles.IKET(cap); err == nil && trace != nil {
		for _, l := range trace.Launches {
			byCTA := make(map[[3]int][2]uint64)
			for _, wl := range l.WarpLifetimes {
				if wl.EndTs == 0 || wl.LocIdx < 0 || wl.LocIdx >= len(trace.LocationTable) {
					continue
				}
				cta := trace.LocationTable[wl.LocIdx].CTAID
				if mm, ok := byCTA[cta]; !ok {
					byCTA[cta] = [2]uint64{wl.EndTs, wl.EndTs}
				} else {
					byCTA[cta] = [2]uint64{min(mm[0], wl.EndTs), max(mm[1], wl.EndTs)}
				}
			}
			for _, mm := range byCTA {
				if mm[1] > mm[0] {
					maxTraceWarpSkewNs = max(maxTraceWarpSkewNs, mm[1]-mm[0])
				}
			}
		}
	}

	// 3. Join NCU CSV directory if adjacent or configured.
	ncuByKernel := make(map[string]*DeltaNCURow)
	if capturePath != "" {
		candDirs := []string{
			filepath.Dir(capturePath),
			filepath.Join(filepath.Dir(capturePath), "ncu"),
		}
		for _, dir := range candDirs {
			if rows, err := joinNCUDir(dir, run); err == nil && len(rows) > 0 {
				for _, r := range rows {
					ncuByKernel[r.KernelName] = r
				}
				break
			}
		}
	}

	// 4. Apply SASS, NCU, and IKET evidence onto opKernelDetails and prefillOpKernelDetails.
	applyToMap := func(m map[string][]DeltaOpKernelDetail) {
		for op, list := range m {
			for i := range list {
				kd := &list[i]
				if ev, ok := sassByKey[kd.Name]; ok {
					if kd.LocalSpills == 0 {
						kd.LocalSpills = ev.spills
					}
					if kd.PeakGPR == 0 {
						kd.PeakGPR = ev.gpr
					}
					if len(kd.SASSHot) == 0 && ev.fn != nil {
						for _, inst := range ev.fn.Instructions {
							role := inst.Role()
							if role == sass.RoleLocalMem || role == sass.RoleGlobalMem || role == sass.RoleSharedMem || role == sass.RoleBarrier {
								sassText := inst.Opcode
								if inst.Operands != "" {
									sassText += " " + inst.Operands
								}
								kd.SASSHot = append(kd.SASSHot, DeltaSASSHot{
									PCOffset:   fmt.Sprintf("0x%x", inst.Address),
									SASS:       sassText,
									SourceFile: inst.SourceFile,
									SourceLine: inst.SourceLine,
									Samples:    1,
								})
							}
						}
					}
				}
				if kd.WarpSkewNs == 0 && maxTraceWarpSkewNs > 0 {
					kd.WarpSkewNs = maxTraceWarpSkewNs
				}
				if nr, ok := ncuByKernel[kd.Name]; ok {
					populateNCURooflineMetrics(nr, run.Device)
					if kd.DRAMThroughputPct == nil {
						kd.DRAMThroughputPct = nr.DRAMThroughputPct
					}
					if kd.SMThroughputPct == nil {
						kd.SMThroughputPct = nr.SMThroughputPct
					}
					if kd.L2HitRatePct == nil {
						kd.L2HitRatePct = nr.L2HitRatePct
					}
					if kd.AchievedOccupancyPct == nil {
						kd.AchievedOccupancyPct = nr.AchievedOccupancyPct
					}
					if kd.AchievedGBps == nil {
						kd.AchievedGBps = nr.AchievedGBps
					}
					if kd.PctMemCeiling == nil {
						kd.PctMemCeiling = nr.PctMemCeiling
					}
					if kd.Bound == "" {
						kd.Bound = nr.Bound
					}
					if kd.RegistersPerThread == nil {
						kd.RegistersPerThread = nr.RegistersPerThread
					}
					if kd.PeakGPR == 0 && nr.RegistersPerThread != nil {
						kd.PeakGPR = int(*nr.RegistersPerThread)
					}
					if len(kd.StallSharesPct) == 0 && len(nr.StallSharesPct) > 0 {
						kd.StallSharesPct = nr.StallSharesPct
					}
					if len(nr.SASSHot) > 0 {
						kd.SASSHot = nr.SASSHot
					}
				}
			}
			m[op] = list
		}
	}
	applyToMap(run.opKernelDetails)
	applyToMap(run.prefillOpKernelDetails)
}

// populateNCURooflineMetrics fills the derived memory metrics of nr. A
// percentage of the memory ceiling is computed against the ceiling of the
// device that ran the capture: its cudaroofline device entry, else the
// architecture entry for its arch. With neither there is no ceiling, and
// PctMemCeiling is Nsight Compute's own DRAM throughput percentage, or is
// left unset. MemCeilingSource says which.
func populateNCURooflineMetrics(nr *DeltaNCURow, dev captureDevice) {
	if nr == nil {
		return
	}
	ceiling, ceilingSource, ceilingWhy := dev.memoryCeiling()
	if nr.AchievedGBps == nil {
		var totalBytes int64
		if nr.DRAMReadBytes != nil {
			totalBytes += *nr.DRAMReadBytes
		}
		if nr.DRAMWriteBytes != nil {
			totalBytes += *nr.DRAMWriteBytes
		}
		durUS := nr.NCUDurationUS
		if durUS == nil {
			durUS = nr.TimingDurationUSP50
		}
		if totalBytes > 0 && durUS != nil && *durUS > 0 {
			gbps := round2(float64(totalBytes) / (*durUS * 1e3))
			nr.AchievedGBps = &gbps
		} else if nr.DRAMThroughputPct != nil && ceiling.PeakMemoryGBps > 0 {
			gbps := round2(*nr.DRAMThroughputPct / 100.0 * ceiling.PeakMemoryGBps)
			nr.AchievedGBps = &gbps
		}
	}
	if nr.PctMemCeiling == nil {
		switch {
		case nr.AchievedGBps != nil && ceiling.PeakMemoryGBps > 0:
			pct := round2(*nr.AchievedGBps / ceiling.PeakMemoryGBps * 100.0)
			nr.PctMemCeiling = &pct
			nr.MemCeilingSource = fmt.Sprintf("%s %.1f GB/s (%s)", ceilingSource, ceiling.PeakMemoryGBps, ceiling.MemoryProvenance)
		case nr.DRAMThroughputPct != nil:
			pct := round2(*nr.DRAMThroughputPct)
			nr.PctMemCeiling = &pct
			nr.MemCeilingSource = "ncu dram throughput"
			if ceiling.PeakMemoryGBps <= 0 {
				nr.MemCeilingSource += "; unknown ceiling: " + ceilingWhy
			}
		case ceiling.PeakMemoryGBps <= 0:
			nr.MemCeilingSource = "unknown ceiling: " + ceilingWhy
		}
	}
	if nr.Bound == "" {
		dramPct := 0.0
		if nr.DRAMThroughputPct != nil {
			dramPct = *nr.DRAMThroughputPct
		} else if nr.PctMemCeiling != nil {
			dramPct = *nr.PctMemCeiling
		}
		smPct := 0.0
		if nr.SMThroughputPct != nil {
			smPct = *nr.SMThroughputPct
		}
		switch {
		case dramPct >= 50.0 && dramPct >= smPct:
			nr.Bound = diag.ClassMemoryBound
		case smPct >= 50.0:
			nr.Bound = diag.ClassComputeBound
		case dramPct > 0 || smPct > 0:
			if dramPct >= smPct {
				nr.Bound = diag.ClassMemoryBound
			} else {
				nr.Bound = diag.ClassComputeBound
			}
		}
	}
}

// deltaAdviseBaseline adapts two DeltaCaptureRun steady-decode decompositions
// to [advise.Baseline].
//
// The kernel term is the delta of the union of each steady step's kernel
// intervals, when both runs carry their step records. Copies can overlap
// kernels, so then the unresolved term holds the change in that overlap.
// Without step records the kernel term is busy less copy time, a lower
// bound on kernel-only time, and String says so.
type deltaAdviseBaseline struct {
	BaseRun         *DeltaCaptureRun   `json:"base"`
	TargetRun       *DeltaCaptureRun   `json:"target"`
	OpDeltas        map[string]float64 `json:"op_deltas_ms_per_step"`
	FamilyCountDiff []FamilyCountDelta `json:"family_count_diff,omitempty"`
	rules           opRules
	baseFamSteps    int
	targetFamSteps  int

	// kernelMS is each run's mean kernel-only busy time per steady step,
	// [base, target]; kernelUnion reports whether it was measured.
	kernelMS    [2]float64
	kernelUnion bool
}

// steadyKernelBusyMS returns the mean over run's steady decode steps of
// the union of each step's kernel intervals, in ms. It reports false when
// run has no step records.
func steadyKernelBusyMS(run *DeltaCaptureRun) (float64, bool) {
	if len(run.steadyDecodeIndices) == 0 || len(run.steps) == 0 {
		return 0, false
	}
	var total float64
	for _, idx := range run.steadyDecodeIndices {
		s := run.steps[idx]
		if len(s.WinRecords) == 0 {
			return 0, false
		}
		var iv []timeline.Interval
		for _, r := range s.WinRecords {
			if r.act.Subtype == "kernel" {
				iv = append(iv, timeline.Interval{Start: uint64(r.start), End: uint64(r.end)})
			}
		}
		total += float64(timeline.Union(iv))
	}
	return total / float64(len(run.steadyDecodeIndices)) / 1e6, true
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
	b := &deltaAdviseBaseline{
		BaseRun:   baseRun,
		TargetRun: targetRun,
		OpDeltas:  opDeltas,
		rules:     rules,
	}
	baseMS, baseOK := steadyKernelBusyMS(baseRun)
	targetMS, targetOK := steadyKernelBusyMS(targetRun)
	if baseOK && targetOK {
		b.kernelMS, b.kernelUnion = [2]float64{baseMS, targetMS}, true
	}
	return b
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
	if !b.kernelUnion {
		sb.WriteString("note: no step records; the kernel term is busy less copy time, a lower bound on kernel-only time\n")
	}
	if len(b.FamilyCountDiff) > 0 {
		_ = writeFamilyCountDiff(&sb, b.FamilyCountDiff, b.baseFamSteps, b.targetFamSteps)
	}
	return sb.String()
}

// TermDelta returns the delta of a steady-decode term over the target's
// steps, so that window = kernel + memcpy + idle + unresolved. A step's
// busy time is the union of its kernels, memcpys and memsets. The memcpy
// term covers memsets, and the memset term is zero.
func (b *deltaAdviseBaseline) TermDelta(term string) int64 {
	steps := int64(max(1, b.TargetRun.DecodeStep.Steps))
	ns := func(ms float64) int64 { return int64(math.Round(ms*1e6)) * steps }
	switch term {
	case "window":
		return ns(b.TargetRun.DecodeStep.WallMS - b.BaseRun.DecodeStep.WallMS)
	case "kernel":
		if b.kernelUnion {
			return ns(b.kernelMS[1] - b.kernelMS[0])
		}
		return ns(b.TargetRun.DecodeStep.BusyMS - b.BaseRun.DecodeStep.BusyMS - b.OpDeltas["memcpy/memset"])
	case "unresolved":
		if !b.kernelUnion {
			return 0
		}
		return b.TermDelta("window") - b.TermDelta("kernel") - b.TermDelta("memcpy") - b.TermDelta("idle")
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
	c         *Comparison
	rules     opRules
	ops       map[string]int64  // each op's exclusive delta
	targetOps map[string]string // kernel match key to measured op, empty when ambiguous
}

func newAdviseBaseline(c *Comparison, rules opRules) *adviseBaseline {
	ops := make(map[string]int64)
	for _, o := range c.Ops {
		ops[o.Op] = o.DeltaExclusiveNanos
	}
	b := &adviseBaseline{c: c, rules: rules, ops: ops}
	if rules.hasShapes() {
		b.targetOps = make(map[string]string)
		for op, kernels := range c.Target.kernels {
			for key := range kernels {
				if prev, exists := b.targetOps[key]; exists && prev != op {
					b.targetOps[key] = ""
				} else {
					b.targetOps[key] = op
				}
			}
		}
	}
	return b
}

func (b *adviseBaseline) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "base    %s\n        %s\n", b.c.Base.Capture, b.c.Base.windowLine())
	fmt.Fprintf(&sb, "target  %s\n        %s\n", b.c.Target.Capture, b.c.Target.windowLine())
	for _, n := range b.c.Notes {
		fmt.Fprintf(&sb, "note: %s\n", n)
	}
	sb.WriteString(b.c.identity())
	if len(b.c.FamilyCountDiff) > 0 {
		_ = writeFamilyCountDiff(&sb, b.c.FamilyCountDiff, compareSideSteps(b.c.Base), compareSideSteps(b.c.Target))
	}
	return sb.String()
}

func (b *adviseBaseline) TermDelta(term string) int64 { return b.c.term(term).Delta }

// OpDelta reports ok false unless the comparison measured ops. With shape
// rules, a name-only finding needs a unique assignment in the target window.
func (b *adviseBaseline) OpDelta(kernel string) (string, int64, bool) {
	if b.c.OpStatus != "MEASURED" {
		return "", 0, false
	}
	key := opKey(kernel, false)
	if b.targetOps != nil {
		op := b.targetOps[key]
		if op == "" {
			return "", 0, false
		}
		return op, b.ops[op], true
	}
	op, _ := b.rules.kernelOp(key)
	return op, b.ops[op], true
}

func (b *adviseBaseline) MarshalJSON() ([]byte, error) { return json.Marshal(b.c) }
