package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/compile/ptxcubin"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
)

const kernelSlotName = "swiglu"

// Config controls one autonomous optloop run.
type Config struct {
	Arch          string
	SMLimit       int
	Elements      int
	BlockThreads  int
	GridBlocks    int
	WarmupIters   int
	MeasureIters  int
	ParityTol     float64
	RefClockMHz   float64
	OutDir        string
	MaxCandidates int
	PTXAS         string
	NVDisasm      string
}

func (c Config) withDefaults() Config {
	if c.Arch == "" {
		c.Arch = "sm_121a"
	}
	if c.Elements <= 0 {
		c.Elements = 4 * 1024 * 1024 // 4M float32 = 16 MB/buf (48 MB total VRAM)
	}
	if c.BlockThreads <= 0 {
		c.BlockThreads = 256
	}
	if c.GridBlocks <= 0 {
		c.GridBlocks = 1024
	}
	if c.WarmupIters <= 0 {
		c.WarmupIters = 5
	}
	if c.MeasureIters <= 0 {
		c.MeasureIters = 30
	}
	if c.ParityTol <= 0 {
		c.ParityTol = 5e-4
	}
	if c.RefClockMHz <= 0 {
		c.RefClockMHz = DefaultRefClockMHz
	}
	return c
}

// KernelEvaluator executes the currently active generation in a hotswap.Service
// to check numerical parity and measure GPU execution latency.
type KernelEvaluator interface {
	CheckParity(ctx context.Context, svc *hotswap.Service, slot string) (maxAbsDiff float64, err error)
	MeasureUS(ctx context.Context, svc *hotswap.Service, slot string, warmup, iters int) (rawUS float64, err error)
}

// LedgerRecord is one JSONL line written to candidates.jsonl.
type LedgerRecord struct {
	Index          int      `json:"index"`
	ID             string   `json:"id"`
	Label          string   `json:"label"`
	Kernel         string   `json:"kernel"`
	Mutation       string   `json:"mutation"`
	MaxRegisters   int      `json:"max_registers,omitempty"`
	OptLevel       int      `json:"opt_level,omitempty"`
	Tier0MS        float64  `json:"tier0_ms"`
	Registers      int      `json:"regs"`
	Spills         int      `json:"spills"`
	CallRelNoinc   int      `json:"call_rel_noinc"`
	SASSInsts      int      `json:"sass_insts"`
	SASSLintStatus string   `json:"sasslint_status"`
	SASSFindings   []string `json:"sasslint_findings,omitempty"`
	HotswapStatus  string   `json:"hotswap_status"`
	HotswapMS      float64  `json:"hotswap_ms,omitempty"`
	Generation     uint64   `json:"generation,omitempty"`
	RolledBack     bool     `json:"rolled_back,omitempty"`
	MaxAbsDiff     float64  `json:"max_abs_diff,omitempty"`
	RawUS          float64  `json:"raw_us,omitempty"`
	ClockMHz       float64  `json:"clock_mhz,omitempty"`
	ClockSource    string   `json:"clock_source,omitempty"`
	ClockNormUS    float64  `json:"clock_norm_us,omitempty"`
	SpeedupVsBase  float64  `json:"speedup_vs_base,omitempty"`
	ParetoOptimal  bool     `json:"pareto_optimal,omitempty"`
	Error          string   `json:"error,omitempty"`
}

// RunSummary summarizes an entire optloop run.
type RunSummary struct {
	Arch           string         `json:"arch"`
	SMLimit        int            `json:"sm_limit"`
	Elements       int            `json:"elements"`
	BlockThreads   int            `json:"block_threads"`
	GridBlocks     int            `json:"grid_blocks"`
	RefClockMHz    float64        `json:"ref_clock_mhz"`
	Device         string         `json:"device,omitempty"`
	ComputeCap     string         `json:"compute_cap,omitempty"`
	Total          int            `json:"total_candidates"`
	Accepted       int            `json:"accepted"`
	Tier0Rejected  int            `json:"tier0_rejected"`
	RolledBack     int            `json:"rolled_back"`
	CompileErrors  int            `json:"compile_errors"`
	BaselineNormUS float64        `json:"baseline_norm_us"`
	WinnerID       string         `json:"winner_id,omitempty"`
	WinnerNormUS   float64        `json:"winner_norm_us,omitempty"`
	WinnerSpeedup  float64        `json:"winner_speedup,omitempty"`
	ParetoIDs      []string       `json:"pareto_ids,omitempty"`
	Records        []LedgerRecord `json:"records"`
}

// Runner executes the closed-loop optimizer over a live hotswap.Service.
type Runner struct {
	Config   Config
	Compiler Tier0Compiler
	Cache    *artifactCache
	Service  *hotswap.Service
	Eval     KernelEvaluator
	Clock    ClockReader
	Device   string
	Compute  string
}

// Run evaluates candidates through Tier 0 (CPU sasslint gate) and Tier 1
// (live in-process PushPTXWithAdmission, parity check + automatic rollback,
// and clock-normalized GPU timing), returning the full RunSummary.
func (r *Runner) Run(ctx context.Context, candidates []Candidate) (*RunSummary, error) {
	cfg := r.Config.withDefaults()
	if len(candidates) == 0 {
		return nil, errors.New("optloop: no candidates provided")
	}
	if cfg.MaxCandidates > 0 && cfg.MaxCandidates < len(candidates) {
		candidates = candidates[:cfg.MaxCandidates]
	}

	var lastParityDiff float64
	if _, err := r.Service.SetCheck(kernelSlotName, hotswap.CheckConfig{
		Checker: func(cctx context.Context, _ hotswap.State) error {
			diff, err := r.Eval.CheckParity(cctx, r.Service, kernelSlotName)
			lastParityDiff = diff
			if err != nil {
				return err
			}
			if diff > cfg.ParityTol {
				return fmt.Errorf("parity mismatch: max_abs_diff=%g > tol=%g", diff, cfg.ParityTol)
			}
			return nil
		},
	}, "optloop-parity-check"); err != nil {
		// Registration hasn't happened yet; we'll attach SetCheck right after baseline Register.
		_ = err
	}

	admit := hotswap.SASSLintTextAdmission(
		cfg.Arch,
		r.Cache.Disasm,
		false,
		sasslint.WithBlockThreads(cfg.BlockThreads),
	)

	summary := &RunSummary{
		Arch:         cfg.Arch,
		SMLimit:      cfg.SMLimit,
		Elements:     cfg.Elements,
		BlockThreads: cfg.BlockThreads,
		GridBlocks:   cfg.GridBlocks,
		RefClockMHz:  cfg.RefClockMHz,
		Device:       r.Device,
		ComputeCap:   r.Compute,
		Total:        len(candidates),
	}

	var baselineNormUS float64

	for i, cand := range candidates {
		rec := LedgerRecord{
			Index:        i,
			ID:           cand.ID,
			Label:        cand.Label,
			Kernel:       cand.Kernel,
			Mutation:     cand.Mutation,
			MaxRegisters: cand.MaxRegisters,
			OptLevel:     cand.OptLevel,
		}

		// Tier 0: CPU compile + nvdisasm + sasslint.
		t0 := RunTier0(ctx, r.Compiler, CompileRequest{
			Entry:        cand.Kernel,
			PTX:          cand.PTX,
			Arch:         cfg.Arch,
			MaxRegisters: cand.MaxRegisters,
			OptLevel:     cand.OptLevel,
		}, cfg.BlockThreads)
		rec.Tier0MS = t0.Tier0MS
		rec.Registers = t0.Registers
		rec.Spills = t0.Spills
		rec.CallRelNoinc = t0.CallRelNoinc
		rec.SASSInsts = t0.SASSInsts
		rec.SASSLintStatus = t0.Status
		rec.SASSFindings = t0.Findings

		if t0.Status == "compile_error" {
			rec.HotswapStatus = "skipped_compile_error"
			rec.Error = t0.Err.Error()
			summary.CompileErrors++
			summary.Records = append(summary.Records, rec)
			continue
		}

		// Cache compiled CUBIN + logs so hotswap reuses exact artifacts.
		r.Cache.Put(cand.PTX, t0.Artifact)

		if cand.IsBaseline || i == 0 {
			reg, err := r.Service.Register(ctx, kernelSlotName, hotswap.Source{
				Code:  cand.PTX,
				Entry: cand.Kernel,
				Contract: hotswap.Contract{
					Kernel: cand.Kernel,
					Alignment: []hotswap.AlignmentClause{
						{Param: 0, Bytes: 16},
						{Param: 1, Bytes: 16},
						{Param: 2, Bytes: 16},
					},
				},
			}, cand.Label)
			if err != nil {
				rec.HotswapStatus = "register_error"
				rec.Error = err.Error()
				summary.Records = append(summary.Records, rec)
				return summary, fmt.Errorf("register baseline %s: %w", cand.ID, err)
			}
			// Wire post-publish parity checker now that slot is registered.
			if _, err := r.Service.SetCheck(kernelSlotName, hotswap.CheckConfig{
				Checker: func(cctx context.Context, _ hotswap.State) error {
					diff, err := r.Eval.CheckParity(cctx, r.Service, kernelSlotName)
					lastParityDiff = diff
					if err != nil {
						return err
					}
					if diff > cfg.ParityTol {
						return fmt.Errorf("parity mismatch: max_abs_diff=%g > tol=%g", diff, cfg.ParityTol)
					}
					return nil
				},
			}, "optloop-parity-check"); err != nil {
				return summary, fmt.Errorf("set parity check: %w", err)
			}

			diff, err := r.Eval.CheckParity(ctx, r.Service, kernelSlotName)
			if err != nil {
				return summary, fmt.Errorf("baseline parity check: %w", err)
			}
			if diff > cfg.ParityTol {
				return summary, fmt.Errorf("baseline parity mismatch: %g > %g", diff, cfg.ParityTol)
			}
			rawUS, err := r.Eval.MeasureUS(ctx, r.Service, kernelSlotName, cfg.WarmupIters, cfg.MeasureIters)
			if err != nil {
				return summary, fmt.Errorf("baseline measure: %w", err)
			}
			clockMHz, clockSrc := r.sampleClock(ctx, cfg.RefClockMHz)
			normUS := NormalizeClockUS(rawUS, clockMHz, cfg.RefClockMHz)
			baselineNormUS = normUS
			summary.BaselineNormUS = baselineNormUS

			rec.HotswapStatus = "baseline"
			rec.Generation = reg.Generation
			rec.MaxAbsDiff = diff
			rec.RawUS = rawUS
			rec.ClockMHz = clockMHz
			rec.ClockSource = clockSrc
			rec.ClockNormUS = normUS
			rec.SpeedupVsBase = 1.0
			summary.Accepted++
			summary.Records = append(summary.Records, rec)
			continue
		}

		// Tier 1: live in-process PushPTXWithAdmission (SASSLintTextAdmission
		// enforces Tier 0 rejection before any GPU lease is acquired; parity
		// Checker enforces automatic rollback on numeric mismatch).
		lastParityDiff = 0
		swapStart := time.Now()
		res, err := r.Service.PushPTXWithAdmission(ctx, kernelSlotName, hotswap.PTXSource{
			PTX:   cand.PTX,
			Entry: cand.Kernel,
			Arch:  cfg.Arch,
			Options: ptxcubin.Options{
				Arch:         cfg.Arch,
				Tool:         ptxcubin.PTXAS,
				MaxRegisters: cand.MaxRegisters,
			},
		}, cand.Label, admit)
		rec.HotswapMS = float64(time.Since(swapStart).Microseconds()) / 1000.0

		if err != nil {
			rec.Error = err.Error()
			switch {
			case errors.Is(err, hotswap.ErrAdmission):
				rec.HotswapStatus = "rejected_tier0"
				if rec.SASSLintStatus == "pass" {
					rec.SASSLintStatus = "reject"
				}
				summary.Tier0Rejected++
			case res != nil && res.RolledBack:
				rec.HotswapStatus = "rolled_back"
				rec.RolledBack = true
				rec.Generation = res.Selected.Generation
				rec.MaxAbsDiff = lastParityDiff
				summary.RolledBack++
			default:
				rec.HotswapStatus = "swap_error"
				if res != nil {
					rec.Generation = res.Selected.Generation
				}
			}
			summary.Records = append(summary.Records, rec)
			continue
		}

		// Accepted and live on GPU: measure GPU latency + SM clock normalization.
		rawUS, merr := r.Eval.MeasureUS(ctx, r.Service, kernelSlotName, cfg.WarmupIters, cfg.MeasureIters)
		if merr != nil {
			rec.HotswapStatus = "measure_error"
			rec.Error = merr.Error()
			rec.Generation = res.State.Generation
			summary.Records = append(summary.Records, rec)
			continue
		}
		clockMHz, clockSrc := r.sampleClock(ctx, cfg.RefClockMHz)
		normUS := NormalizeClockUS(rawUS, clockMHz, cfg.RefClockMHz)

		rec.HotswapStatus = "accepted"
		rec.Generation = res.State.Generation
		rec.MaxAbsDiff = lastParityDiff
		rec.RawUS = rawUS
		rec.ClockMHz = clockMHz
		rec.ClockSource = clockSrc
		rec.ClockNormUS = normUS
		if baselineNormUS > 0 && normUS > 0 {
			rec.SpeedupVsBase = baselineNormUS / normUS
		}
		summary.Accepted++
		summary.Records = append(summary.Records, rec)
	}

	ComputePareto(summary.Records)
	var bestIdx = -1
	for i, rec := range summary.Records {
		if rec.ParetoOptimal {
			summary.ParetoIDs = append(summary.ParetoIDs, rec.ID)
		}
		if isVerifiedAccepted(rec) && rec.ClockNormUS > 0 {
			if bestIdx < 0 || rec.ClockNormUS < summary.Records[bestIdx].ClockNormUS {
				bestIdx = i
			}
		}
	}
	if bestIdx >= 0 {
		w := summary.Records[bestIdx]
		summary.WinnerID = w.ID
		summary.WinnerNormUS = w.ClockNormUS
		summary.WinnerSpeedup = w.SpeedupVsBase
	}

	if cfg.OutDir != "" {
		if err := WriteOutputs(cfg.OutDir, summary); err != nil {
			return summary, err
		}
	}
	return summary, nil
}

func (r *Runner) sampleClock(ctx context.Context, fallbackMHz float64) (float64, string) {
	if r.Clock == nil {
		return fallbackMHz, "ref_fallback"
	}
	mhz, src, err := r.Clock.SMClockMHz(ctx)
	if err != nil || mhz <= 0 {
		return fallbackMHz, "ref_fallback"
	}
	return mhz, src
}

func isVerifiedAccepted(rec LedgerRecord) bool {
	return rec.HotswapStatus == "accepted" || rec.HotswapStatus == "baseline"
}

// ComputePareto marks ParetoOptimal=true on every verified accepted candidate
// that is not dominated in (clock_norm_us, regs) by another verified accepted
// candidate (lower is better for both objectives).
func ComputePareto(records []LedgerRecord) {
	for i := range records {
		records[i].ParetoOptimal = false
	}
	for i := range records {
		a := records[i]
		if !isVerifiedAccepted(a) || a.ClockNormUS <= 0 || math.IsNaN(a.ClockNormUS) {
			continue
		}
		dominated := false
		for j := range records {
			if i == j {
				continue
			}
			b := records[j]
			if !isVerifiedAccepted(b) || b.ClockNormUS <= 0 || math.IsNaN(b.ClockNormUS) {
				continue
			}
			bRegs := b.Registers
			aRegs := a.Registers
			if bRegs <= 0 {
				bRegs = math.MaxInt
			}
			if aRegs <= 0 {
				aRegs = math.MaxInt
			}
			noWorse := b.ClockNormUS <= a.ClockNormUS && bRegs <= aRegs
			strictlyBetter := b.ClockNormUS < a.ClockNormUS || bRegs < aRegs
			if noWorse && strictlyBetter {
				dominated = true
				break
			}
		}
		if !dominated {
			records[i].ParetoOptimal = true
		}
	}
}

// FormatParetoTable renders a human-readable summary table of all candidates.
func FormatParetoTable(records []LedgerRecord) string {
	var buf bytes.Buffer
	tw := tabwriter.NewWriter(&buf, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tCLOCK_NORM_US\tRAW_US\tCLOCK_MHZ\tMAX_ABS_DIFF\tREGS\tSPILLS\tSASSLINT_STATUS\tHOTSWAP_STATUS\tPARETO")
	for _, rec := range records {
		normStr := "-"
		rawStr := "-"
		clkStr := "-"
		diffStr := "-"
		if rec.ClockNormUS > 0 {
			normStr = fmt.Sprintf("%.2f", rec.ClockNormUS)
		}
		if rec.RawUS > 0 {
			rawStr = fmt.Sprintf("%.2f", rec.RawUS)
		}
		if rec.ClockMHz > 0 {
			clkStr = fmt.Sprintf("%.0f", rec.ClockMHz)
		}
		if rec.HotswapStatus == "accepted" || rec.HotswapStatus == "baseline" || rec.RolledBack {
			diffStr = fmt.Sprintf("%.2e", rec.MaxAbsDiff)
		}
		paretoStr := ""
		if rec.ParetoOptimal {
			paretoStr = "*"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%d\t%d\t%s\t%s\t%s\n",
			rec.ID, normStr, rawStr, clkStr, diffStr,
			rec.Registers, rec.Spills, rec.SASSLintStatus, rec.HotswapStatus, paretoStr)
	}
	_ = tw.Flush()
	return buf.String()
}

// WriteOutputs persists candidates.jsonl, pareto.txt, and summary.json to dir.
func WriteOutputs(dir string, summary *RunSummary) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("create output dir %s: %w", dir, err)
	}

	var jsonl bytes.Buffer
	enc := json.NewEncoder(&jsonl)
	for _, rec := range summary.Records {
		if err := enc.Encode(rec); err != nil {
			return fmt.Errorf("encode jsonl record %s: %w", rec.ID, err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "candidates.jsonl"), jsonl.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write candidates.jsonl: %w", err)
	}

	var pareto bytes.Buffer
	fmt.Fprintf(&pareto, "optloop Pareto summary (arch=%s sm_limit=%d elements=%d ref_clock_mhz=%.1f)\n",
		summary.Arch, summary.SMLimit, summary.Elements, summary.RefClockMHz)
	if summary.Device != "" {
		fmt.Fprintf(&pareto, "device=%s compute_cap=%s\n", summary.Device, summary.ComputeCap)
	}
	fmt.Fprintf(&pareto, "total=%d accepted=%d tier0_rejected=%d rolled_back=%d compile_errors=%d\n",
		summary.Total, summary.Accepted, summary.Tier0Rejected, summary.RolledBack, summary.CompileErrors)
	if summary.WinnerID != "" {
		fmt.Fprintf(&pareto, "winner=%s clock_norm_us=%.2f speedup_vs_baseline=%.3fx pareto=[%s]\n",
			summary.WinnerID, summary.WinnerNormUS, summary.WinnerSpeedup, strings.Join(summary.ParetoIDs, ", "))
	}
	pareto.WriteString("\n")
	pareto.WriteString(FormatParetoTable(summary.Records))
	if err := os.WriteFile(filepath.Join(dir, "pareto.txt"), pareto.Bytes(), 0o644); err != nil {
		return fmt.Errorf("write pareto.txt: %w", err)
	}

	sumBytes, err := json.MarshalIndent(summary, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal summary.json: %w", err)
	}
	sumBytes = append(sumBytes, '\n')
	if err := os.WriteFile(filepath.Join(dir, "summary.json"), sumBytes, 0o644); err != nil {
		return fmt.Errorf("write summary.json: %w", err)
	}
	return nil
}
