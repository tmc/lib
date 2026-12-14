package sasslint

import (
	"fmt"
	"strings"
)

// Severity classifies the impact of a lint finding.
type Severity string

const (
	SeverityInfo  Severity = "info"
	SeverityWarn  Severity = "warn"
	SeverityError Severity = "error"
)

// RuleID identifies a static SASS/ptxas lint rule.
type RuleID string

const (
	RuleHotCallSlowpath        RuleID = "hot_call_slowpath"
	RuleScalarSmemStoreNearMMA RuleID = "scalar_smem_store_near_mma"
	RuleScalarGlobalReduction  RuleID = "scalar_global_reduction"
	RuleExcessiveBarriers      RuleID = "excessive_barriers_depbar"
	RuleOccupancyRegCliff      RuleID = "occupancy_reg_cliff"
	RulePossibleDCE            RuleID = "possible_dce"
)

// Finding is one actionable diagnostic emitted by a lint rule.
type Finding struct {
	Rule       RuleID             `json:"rule"`
	Severity   Severity           `json:"severity"`
	Kernel     string             `json:"kernel"`
	Message    string             `json:"message"`
	Hint       string             `json:"hint"`
	StallHints []string           `json:"stall_hints,omitempty"`
	Metrics    map[string]float64 `json:"metrics,omitempty"`
}

// Input configures linting for a single kernel.
type Input struct {
	// Kernel names the kernel. When empty, it is taken from SASS or PTXAS.
	Kernel string

	// Arch names the target SM (such as "sm_121a", "sm_90a", "sm_80").
	// When empty, it falls back to PTXAS.Arch, SASS.Arch, or "sm_121a".
	Arch string

	// PTXAS holds parsed "ptxas --verbose" resource statistics, if available.
	PTXAS *PTXASInfo

	// SASS holds parsed "nvdisasm" instruction statistics, if available.
	SASS *SASSStats

	// BlockThreads is the CTA thread count used for occupancy cliff checks.
	// Defaults to 256 when <= 0.
	BlockThreads int

	// DeclaredFLOPs is the expected FLOPs per launch (or benchmark unit) used
	// by possible_dce to flag kernels whose SASS collapsed to a tiny body.
	DeclaredFLOPs float64

	// MeasuredTFLOPS and PeakTFLOPS are optional throughput figures used by
	// possible_dce to flag impossible >1.25x hardware-peak measurements.
	MeasuredTFLOPS float64
	PeakTFLOPS     float64
}

// Report summarizes static stats and lint findings for one kernel.
type Report struct {
	Kernel   string      `json:"kernel"`
	Arch     string      `json:"arch"`
	Profile  ArchProfile `json:"profile"`
	PTXAS    *PTXASInfo  `json:"ptxas,omitempty"`
	SASS     *SASSStats  `json:"sass,omitempty"`
	Findings []Finding   `json:"findings,omitempty"`
}

// Pass reports whether the report contains zero SeverityError findings.
func (r Report) Pass() bool {
	return !r.HasError()
}

// HasError reports whether any finding has SeverityError.
func (r Report) HasError() bool {
	for _, f := range r.Findings {
		if f.Severity == SeverityError {
			return true
		}
	}
	return false
}

// HasRule reports whether any finding matches rule.
func (r Report) HasRule(rule RuleID) bool {
	for _, f := range r.Findings {
		if f.Rule == rule {
			return true
		}
	}
	return false
}

// HighSeverity returns all findings with SeverityError.
func (r Report) HighSeverity() []Finding {
	var out []Finding
	for _, f := range r.Findings {
		if f.Severity == SeverityError {
			out = append(out, f)
		}
	}
	return out
}

// Option customizes [LintText].
type Option func(*lintOptions)

type lintOptions struct {
	blockThreads   int
	declaredFLOPs  float64
	kernelFLOPs    map[string]float64
	measuredTFLOPS float64
	peakTFLOPS     float64
}

// WithBlockThreads sets the CTA thread count used for occupancy-cliff checks.
func WithBlockThreads(n int) Option {
	return func(o *lintOptions) {
		o.blockThreads = n
	}
}

// WithDeclaredFLOPs sets the declared FLOPs applied to every kernel in LintText
// unless overridden by [WithKernelFLOPs].
func WithDeclaredFLOPs(flops float64) Option {
	return func(o *lintOptions) {
		o.declaredFLOPs = flops
	}
}

// WithKernelFLOPs sets per-kernel declared FLOPs for DCE checks in LintText.
func WithKernelFLOPs(m map[string]float64) Option {
	return func(o *lintOptions) {
		o.kernelFLOPs = m
	}
}

// WithThroughputCheck supplies measured and peak TFLOP/s for DCE detection.
func WithThroughputCheck(measuredTFLOPS, peakTFLOPS float64) Option {
	return func(o *lintOptions) {
		o.measuredTFLOPS = measuredTFLOPS
		o.peakTFLOPS = peakTFLOPS
	}
}

// Lint runs all static rules against a single kernel's ptxas and SASS stats.
func Lint(in Input) Report {
	kernel := strings.TrimSpace(in.Kernel)
	if kernel == "" && in.SASS != nil {
		kernel = in.SASS.Kernel
	}
	if kernel == "" && in.PTXAS != nil {
		kernel = in.PTXAS.Kernel
	}

	arch := strings.TrimSpace(in.Arch)
	if arch == "" && in.PTXAS != nil {
		arch = in.PTXAS.Arch
	}
	if arch == "" && in.SASS != nil {
		arch = in.SASS.Arch
	}
	profile := ProfileForArch(arch)

	blockThreads := in.BlockThreads
	if blockThreads <= 0 {
		blockThreads = 256
	}

	rep := Report{
		Kernel:  kernel,
		Arch:    profile.Arch,
		Profile: profile,
		PTXAS:   in.PTXAS,
		SASS:    in.SASS,
	}

	if in.SASS != nil {
		checkHotCallSlowpath(&rep, in.SASS)
		checkScalarSmemStoreNearMMA(&rep, in.SASS, profile)
		checkScalarGlobalReduction(&rep, in.SASS, profile)
		checkExcessiveBarriers(&rep, in.SASS, profile)
	}
	if in.PTXAS != nil {
		checkOccupancyRegCliff(&rep, in.PTXAS, profile, blockThreads)
	}
	checkPossibleDCE(&rep, in)

	return rep
}

// LintText parses ptxasText and sassText, pairs kernels by name (or pairs
// single-kernel inputs when one side omits the kernel name), and returns a
// Report for each kernel in order of appearance.
func LintText(arch, ptxasText, sassText string, opts ...Option) []Report {
	var cfg lintOptions
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}

	ptxasList := ParsePTXAS(ptxasText)
	sassList := ParseSASS(sassText)

	type pair struct {
		kernel string
		ptxas  *PTXASInfo
		sass   *SASSStats
	}

	var pairs []pair
	byName := make(map[string]int)

	for i := range ptxasList {
		p := ptxasList[i]
		idx := len(pairs)
		pairs = append(pairs, pair{kernel: p.Kernel, ptxas: &p})
		if p.Kernel != "" {
			byName[p.Kernel] = idx
		}
	}

	for i := range sassList {
		s := sassList[i]
		if idx, ok := byName[s.Kernel]; ok {
			pairs[idx].sass = &s
			continue
		}
		// Single-kernel fallback when one side omitted the function name.
		if len(pairs) == 1 && len(sassList) == 1 && pairs[0].sass == nil && (pairs[0].kernel == "" || s.Kernel == "") {
			if pairs[0].kernel == "" {
				pairs[0].kernel = s.Kernel
			}
			pairs[0].sass = &s
			continue
		}
		idx := len(pairs)
		pairs = append(pairs, pair{kernel: s.Kernel, sass: &s})
		if s.Kernel != "" {
			byName[s.Kernel] = idx
		}
	}

	reports := make([]Report, 0, len(pairs))
	for _, pr := range pairs {
		flops := cfg.declaredFLOPs
		if cfg.kernelFLOPs != nil {
			if kf, ok := cfg.kernelFLOPs[pr.kernel]; ok {
				flops = kf
			}
		}
		reports = append(reports, Lint(Input{
			Kernel:         pr.kernel,
			Arch:           arch,
			PTXAS:          pr.ptxas,
			SASS:           pr.sass,
			BlockThreads:   cfg.blockThreads,
			DeclaredFLOPs:  flops,
			MeasuredTFLOPS: cfg.measuredTFLOPS,
			PeakTFLOPS:     cfg.peakTFLOPS,
		}))
	}
	return reports
}

func checkHotCallSlowpath(rep *Report, s *SASSStats) {
	if s.CallRelNoinc <= 0 {
		return
	}
	rep.Findings = append(rep.Findings, Finding{
		Rule:     RuleHotCallSlowpath,
		Severity: SeverityError,
		Kernel:   rep.Kernel,
		Message:  fmt.Sprintf("kernel emits %d CALL.REL.NOINC device library call(s) on the hot path", s.CallRelNoinc),
		Hint:     "replace slow IEEE division/transcendental calls with rcp.approx.ftz.f32 / ex2.approx.ftz.f32 or compile with --prec-div=false",
		StallHints: []string{
			"short_scoreboard",
			"math_pipe_throttle",
		},
		Metrics: map[string]float64{
			"call_rel_noinc": float64(s.CallRelNoinc),
		},
	})
}

func checkScalarSmemStoreNearMMA(rep *Report, s *SASSStats, p ArchProfile) {
	mma := s.TotalMMA()
	if mma <= 0 || s.STSU16 < 16 {
		return
	}
	// If the kernel already uses STSM predominantly, do not warn on small scalar tail stores.
	if s.STSM > 0 && s.STSU16 <= s.STSM*4 {
		return
	}
	sev := SeverityWarn
	if s.STSU16 >= 32 {
		sev = SeverityError
	}
	var hint string
	if p.SupportsSTSM {
		hint = fmt.Sprintf("replace %d scalar STS.U16 shared-memory stores near %d MMA ops with stmatrix.sync.aligned (STSM) on %s to relieve MIO throttle", s.STSU16, mma, p.Arch)
	} else {
		hint = fmt.Sprintf("vectorize %d scalar STS.U16 shared-memory stores near %d MMA ops into STS.64/STS.128 (st.shared.v2/v4.b32); stmatrix is unavailable on %s", s.STSU16, mma, p.Arch)
	}
	rep.Findings = append(rep.Findings, Finding{
		Rule:     RuleScalarSmemStoreNearMMA,
		Severity: sev,
		Kernel:   rep.Kernel,
		Message:  fmt.Sprintf("%d scalar STS.U16 stores alongside %d MMA instructions (STSM=%d)", s.STSU16, mma, s.STSM),
		Hint:     hint,
		StallHints: []string{
			"mio_throttle",
		},
		Metrics: map[string]float64{
			"sts_u16": float64(s.STSU16),
			"stsm":    float64(s.STSM),
			"mma":     float64(mma),
		},
	})
}

func checkScalarGlobalReduction(rep *Report, s *SASSStats, p ArchProfile) {
	if s.REDGScalarF32 < 4 {
		return
	}
	sev := SeverityWarn
	if s.REDGScalarF32 >= 8 {
		sev = SeverityError
	}
	var hint string
	if p.SupportsREDGVec {
		hint = fmt.Sprintf("vectorize %d scalar REDG.E.ADD.F32 instructions with red.global.v2.f32.add / red.global.v4.f32.add (REDG.F32x2/x4) on %s", s.REDGScalarF32, p.Arch)
	} else {
		hint = fmt.Sprintf("coalesce %d scalar REDG.E.ADD.F32 instructions via warp/shared reduction before global atomic add on %s", s.REDGScalarF32, p.Arch)
	}
	rep.Findings = append(rep.Findings, Finding{
		Rule:     RuleScalarGlobalReduction,
		Severity: sev,
		Kernel:   rep.Kernel,
		Message:  fmt.Sprintf("%d scalar REDG.E.ADD.F32 global reductions (vectorized=%d)", s.REDGScalarF32, s.REDGVecF32),
		Hint:     hint,
		StallHints: []string{
			"lg_throttle",
			"long_scoreboard",
		},
		Metrics: map[string]float64{
			"redg_scalar_f32": float64(s.REDGScalarF32),
			"redg_vec_f32":    float64(s.REDGVecF32),
		},
	})
}

func checkExcessiveBarriers(rep *Report, s *SASSStats, p ArchProfile) {
	mma := s.TotalMMA()
	syncs := s.BarSync + s.DepBarLE0
	if syncs < 6 {
		return
	}

	var ratio float64
	excessiveByRatio := false
	if mma > 0 {
		ratio = float64(syncs) / float64(mma)
		if ratio >= 0.35 {
			excessiveByRatio = true
		}
	}
	excessiveDrains := s.DepBarLE0 >= 6 && s.DepBarNonZero == 0

	if !excessiveByRatio && !excessiveDrains {
		return
	}

	sev := SeverityWarn
	if (mma > 0 && ratio >= 0.50) || s.DepBarLE0 >= 8 {
		sev = SeverityError
	}

	var hint string
	if p.SupportsTMA {
		hint = fmt.Sprintf("pipeline async copies with cp.async.wait_group N (N > 0) or TMA (UTMALDG.2D) on %s to cut %d BAR.SYNC and %d full DEPBAR.LE 0 drains", p.Arch, s.BarSync, s.DepBarLE0)
	} else {
		hint = fmt.Sprintf("pipeline async copies with cp.async.wait_group N (N > 0) and double-buffering on %s to cut %d BAR.SYNC and %d full DEPBAR.LE 0 drains", p.Arch, s.BarSync, s.DepBarLE0)
	}

	msg := fmt.Sprintf("%d BAR.SYNC + %d DEPBAR.LE 0 drains", s.BarSync, s.DepBarLE0)
	if mma > 0 {
		msg = fmt.Sprintf("%s (ratio %.2f vs %d MMA)", msg, ratio, mma)
	}

	rep.Findings = append(rep.Findings, Finding{
		Rule:     RuleExcessiveBarriers,
		Severity: sev,
		Kernel:   rep.Kernel,
		Message:  msg,
		Hint:     hint,
		StallHints: []string{
			"long_scoreboard",
			"barrier",
		},
		Metrics: map[string]float64{
			"bar_sync":        float64(s.BarSync),
			"depbar_le_0":     float64(s.DepBarLE0),
			"depbar_non_zero": float64(s.DepBarNonZero),
			"mma":             float64(mma),
			"sync_mma_ratio":  ratio,
		},
	})
}

func checkOccupancyRegCliff(rep *Report, info *PTXASInfo, p ArchProfile, blockThreads int) {
	if info.HasSpills() {
		rep.Findings = append(rep.Findings, Finding{
			Rule:     RuleOccupancyRegCliff,
			Severity: SeverityError,
			Kernel:   rep.Kernel,
			Message:  fmt.Sprintf("register spills detected (%d B stores, %d B loads, %d regs)", info.SpillStores, info.SpillLoads, info.Registers),
			Hint:     "eliminate local-memory spills by shortening live ranges, reducing tile footprint, or relaxing --maxrregcount",
			StallHints: []string{
				"long_scoreboard",
				"lg_throttle",
			},
			Metrics: map[string]float64{
				"registers":    float64(info.Registers),
				"spill_stores": float64(info.SpillStores),
				"spill_loads":  float64(info.SpillLoads),
			},
		})
	}

	if info.Registers <= 0 {
		return
	}
	boundary, overBy, curBlocks, boundBlocks := p.RegCliff(info.Registers, blockThreads, 4)
	if overBy <= 0 {
		return
	}
	rep.Findings = append(rep.Findings, Finding{
		Rule:     RuleOccupancyRegCliff,
		Severity: SeverityError,
		Kernel:   rep.Kernel,
		Message:  fmt.Sprintf("%d registers is %d over the %d-reg occupancy boundary at block=%d on %s (%d -> %d blocks/SM)", info.Registers, overBy, boundary, blockThreads, p.Arch, boundBlocks, curBlocks),
		Hint:     fmt.Sprintf("cap registers to %d (--maxrregcount=%d or __launch_bounds__(%d, %d)) to recover %d blocks/SM residency", boundary, boundary, blockThreads, boundBlocks, boundBlocks),
		StallHints: []string{
			"not_selected",
			"long_scoreboard",
		},
		Metrics: map[string]float64{
			"registers":       float64(info.Registers),
			"boundary_regs":   float64(boundary),
			"over_by_regs":    float64(overBy),
			"block_threads":   float64(blockThreads),
			"blocks_per_sm":   float64(curBlocks),
			"boundary_blocks": float64(boundBlocks),
		},
	})
}

func checkPossibleDCE(rep *Report, in Input) {
	// Check 1: Throughput exceeds physical hardware peak by >25%.
	if in.MeasuredTFLOPS > 0 && in.PeakTFLOPS > 0 && in.MeasuredTFLOPS > in.PeakTFLOPS*1.25 {
		rep.Findings = append(rep.Findings, Finding{
			Rule:     RulePossibleDCE,
			Severity: SeverityError,
			Kernel:   rep.Kernel,
			Message:  fmt.Sprintf("measured %.1f TFLOP/s exceeds %.1f TFLOP/s hardware peak (%.2fx)", in.MeasuredTFLOPS, in.PeakTFLOPS, in.MeasuredTFLOPS/in.PeakTFLOPS),
			Hint:     "ptxas likely dead-code-eliminated the compute loop; store the final accumulator to observable global memory",
			Metrics: map[string]float64{
				"measured_tflops": in.MeasuredTFLOPS,
				"peak_tflops":     in.PeakTFLOPS,
			},
		})
		return
	}

	// Check 2: Static SASS body is tiny with no loop/MMA despite large declared FLOPs.
	if in.SASS == nil || in.DeclaredFLOPs < 1e6 {
		return
	}
	s := in.SASS
	if s.Instructions > 0 && s.Instructions <= 24 && s.BRA == 0 && s.TotalMMA() == 0 {
		rep.Findings = append(rep.Findings, Finding{
			Rule:     RulePossibleDCE,
			Severity: SeverityError,
			Kernel:   rep.Kernel,
			Message:  fmt.Sprintf("only %d SASS instructions (0 BRA, 0 MMA) for %.3g declared FLOPs", s.Instructions, in.DeclaredFLOPs),
			Hint:     "compute loop was likely dead-code-eliminated by ptxas; write the reduced accumulator to global memory or mark side-effecting store",
			Metrics: map[string]float64{
				"instructions":   float64(s.Instructions),
				"declared_flops": in.DeclaredFLOPs,
			},
		})
	}
}
