package cudakorrect

import (
	"context"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/sass"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// StaticCheck inspects a candidate without executing it and returns static
// diagnostics. Returned errors indicate harness failures rather than kernel
// findings.
type StaticCheck func(ctx context.Context, candidate Candidate) ([]StaticFinding, error)

// StaticConfig configures Stage 1 static verification checks.
//
// Built-in checks run automatically whenever the corresponding artifact
// (Signature, PTX, TileIR, or SASS) is present on the candidate unless
// explicitly skipped.
type StaticConfig struct {
	// BaselineSignature, if non-nil, enforces hotswap.CheckABI against the
	// candidate signature (Candidate.Signature, or extracted from Candidate.PTX).
	BaselineSignature *cuda.Signature

	// RequireABI fails Stage 1 when BaselineSignature is set but neither
	// Candidate.Signature nor Candidate.PTX supplies a candidate signature.
	// When false, an explicit SeverityHint finding is recorded instead.
	RequireABI bool

	// Entry names the kernel entry point for PTX ABI and contract derivation.
	// When empty, Candidate.Entry (or the sole .entry in Candidate.PTX) is used.
	Entry string

	// SkipPTX, SkipTileIR, and SkipSASS disable the corresponding built-in
	// static analyzers even when the artifact text is populated.
	SkipPTX    bool
	SkipTileIR bool
	SkipSASS   bool

	// SharedLimit bounds shared memory for sass.CheckSharedBounds when Bytes > 0.
	SharedLimit sass.SharedLimit

	// BlockShape and MaxThreads configure sass.CheckBarriers.
	BlockShape [3]int
	MaxThreads int

	// ExtraChecks runs caller-supplied static checks after built-in checks.
	ExtraChecks []StaticCheck
}

// RunStatic runs Stage 1 static checks on candidate. The returned boolean reports
// whether at least one built-in or extra check ran.
func RunStatic(ctx context.Context, cfg StaticConfig, candidate Candidate) ([]StaticFinding, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, fmt.Errorf("cudakorrect: static stage: %w", err)
	}

	var findings []StaticFinding
	var ran bool

	entry := candidate.Entry
	if entry == "" {
		entry = cfg.Entry
	}

	var parsedPTX *ptxast.Module
	if !cfg.SkipPTX && strings.TrimSpace(candidate.PTX) != "" {
		ran = true
		mod, err := ptxast.Parse([]byte(candidate.PTX))
		if err != nil {
			findings = append(findings, StaticFinding{
				Checker:  "ptxast",
				Severity: SeverityError,
				Code:     "ptx_parse_error",
				Message:  err.Error(),
				Proved:   true,
			})
		} else {
			parsedPTX = mod
			if entry == "" {
				entry = solePTXEntry(mod)
			}
			if entry != "" {
				if _, err := hotswap.DeriveContract(candidate.PTX, entry); err != nil {
					findings = append(findings, StaticFinding{
						Checker:  "hotswap.contract",
						Severity: SeverityError,
						Code:     "contract_error",
						Message:  err.Error(),
						Location: entry,
						Proved:   true,
					})
				}
			}
		}
	}

	if cfg.BaselineSignature != nil {
		ran = true
		var candSig *cuda.Signature
		switch {
		case candidate.Signature != nil:
			candSig = candidate.Signature
		case strings.TrimSpace(candidate.PTX) != "" && parsedPTX != nil:
			targetEntry := entry
			if targetEntry == "" {
				targetEntry = cfg.BaselineSignature.KernelName
			}
			if targetEntry != "" {
				sig, err := cuda.SignatureFromPTX(candidate.PTX, targetEntry)
				if err != nil {
					findings = append(findings, StaticFinding{
						Checker:  "hotswap.abi",
						Severity: SeverityError,
						Code:     "abi_mismatch",
						Message:  err.Error(),
						Location: targetEntry,
						Proved:   true,
					})
				} else {
					candSig = &sig
				}
			}
		}
		if candSig != nil {
			if err := hotswap.CheckABI(*cfg.BaselineSignature, *candSig); err != nil {
				findings = append(findings, StaticFinding{
					Checker:  "hotswap.abi",
					Severity: SeverityError,
					Code:     "abi_mismatch",
					Message:  err.Error(),
					Location: candSig.KernelName,
					Proved:   true,
				})
			}
		} else if !hasFindingCode(findings, "abi_mismatch") && !hasFindingCode(findings, "ptx_parse_error") {
			sev := SeverityHint
			if cfg.RequireABI {
				sev = SeverityError
			}
			findings = append(findings, StaticFinding{
				Checker:  "hotswap.abi",
				Severity: sev,
				Code:     "abi_unverified",
				Message:  "baseline signature configured, but candidate supplied no signature or PTX",
				Proved:   false,
			})
		}
	}

	if !cfg.SkipTileIR && strings.TrimSpace(candidate.TileIR) != "" {
		ran = true
		mod, err := tileir.ParseString(candidate.TileIR)
		if err != nil {
			findings = append(findings, StaticFinding{
				Checker:  "tileir",
				Severity: SeverityError,
				Code:     "tileir_parse_error",
				Message:  err.Error(),
				Proved:   true,
			})
		} else {
			hazards, shapeErrs := mod.Verify()
			for _, h := range hazards {
				loc := ""
				if h.Op != nil && h.Op.Line > 0 {
					loc = fmt.Sprintf("line %d", h.Op.Line)
				}
				findings = append(findings, StaticFinding{
					Checker:  "tileir.verify",
					Severity: SeverityError,
					Code:     "tileir_" + h.Kind.String(),
					Message:  h.String(),
					Location: loc,
					Proved:   true,
				})
			}
			for _, se := range shapeErrs {
				loc := ""
				if se.Op != nil && se.Op.Line > 0 {
					loc = fmt.Sprintf("line %d", se.Op.Line)
				}
				findings = append(findings, StaticFinding{
					Checker:  "tileir.verify",
					Severity: SeverityError,
					Code:     "tileir_shape_error",
					Message:  se.String(),
					Location: loc,
					Proved:   true,
				})
			}
		}
	}

	if !cfg.SkipSASS && strings.TrimSpace(candidate.SASS) != "" {
		ran = true
		disasm, err := sass.ParseString(candidate.SASS)
		if err != nil {
			findings = append(findings, StaticFinding{
				Checker:  "sass",
				Severity: SeverityError,
				Code:     "sass_parse_error",
				Message:  err.Error(),
				Proved:   true,
			})
		} else {
			for _, fn := range disasm.Functions {
				if cfg.SharedLimit.Bytes > 0 {
					accesses, err := sass.CheckSharedBounds(fn, cfg.SharedLimit)
					if err != nil {
						return findings, ran, fmt.Errorf("cudakorrect: sass shared bounds %s: %w", fn.Name, err)
					}
					for _, acc := range accesses {
						switch acc.Verdict {
						case sass.SharedOutOfBounds:
							findings = append(findings, StaticFinding{
								Checker:  "sass.sharedbounds",
								Severity: SeverityError,
								Code:     "shared_oob",
								Message:  acc.String(),
								Location: fmt.Sprintf("%s+%#x", fn.Name, acc.Address),
								Proved:   true,
							})
						case sass.SharedUnknown:
							findings = append(findings, StaticFinding{
								Checker:  "sass.sharedbounds",
								Severity: SeverityHint,
								Code:     "shared_unknown",
								Message:  acc.String(),
								Location: fmt.Sprintf("%s+%#x", fn.Name, acc.Address),
								Proved:   false,
							})
						}
					}
				}
				issues, err := sass.CheckBarriers(fn, cfg.BlockShape, cfg.MaxThreads)
				if err != nil {
					return findings, ran, fmt.Errorf("cudakorrect: sass barriers %s: %w", fn.Name, err)
				}
				for _, issue := range issues {
					sev := SeverityWarning
					code := "barrier_unproved"
					if issue.Proved {
						sev = SeverityError
						code = "barrier_divergence"
					}
					findings = append(findings, StaticFinding{
						Checker:  "sass.barriers",
						Severity: sev,
						Code:     code,
						Message:  issue.String(),
						Location: fmt.Sprintf("%s+%#x", fn.Name, issue.Address),
						Proved:   issue.Proved,
					})
				}
			}
		}
	}

	for _, check := range cfg.ExtraChecks {
		if check == nil {
			continue
		}
		if err := ctx.Err(); err != nil {
			return findings, ran, fmt.Errorf("cudakorrect: static stage: %w", err)
		}
		ran = true
		extra, err := check(ctx, candidate)
		if err != nil {
			return findings, ran, fmt.Errorf("cudakorrect: static check: %w", err)
		}
		findings = append(findings, extra...)
	}

	return findings, ran, nil
}

func solePTXEntry(mod *ptxast.Module) string {
	var entry string
	var count int
	for _, decl := range mod.Decls {
		fn, ok := decl.(*ptxast.Func)
		if !ok || !fn.Entry {
			continue
		}
		entry = fn.Name
		count++
	}
	if count == 1 {
		return entry
	}
	return ""
}

func hasFindingCode(findings []StaticFinding, code string) bool {
	for _, f := range findings {
		if f.Code == code {
			return true
		}
	}
	return false
}

func classifyStaticFailure(findings []StaticFinding) (hotswap.Outcome, string) {
	var firstMsg string
	hasABI := false
	hasParse := false
	for _, f := range findings {
		if f.Severity != SeverityError {
			continue
		}
		if firstMsg == "" {
			firstMsg = fmt.Sprintf("%s: %s", f.Checker, f.Message)
		}
		switch f.Code {
		case "abi_mismatch":
			hasABI = true
		case "ptx_parse_error", "tileir_parse_error", "sass_parse_error":
			hasParse = true
		}
	}
	switch {
	case hasABI:
		return hotswap.OutcomeABIMismatch, firstMsg
	case hasParse:
		return hotswap.OutcomeCompileError, firstMsg
	default:
		return hotswap.OutcomeContractViolation, firstMsg
	}
}

// Runner executes the staged correctness pipeline:
// Static checks, host emulation, symbolic equivalence, and an external oracle.
// The zero value has no configured checks.
//
// Each stage short-circuits on failure so expensive stages do not run after
// cheaper stages reject a candidate.
type Runner struct {
	Static  StaticConfig
	HostEmu *HostEmuSpec
	Oracle  OracleFunc

	// BaselineSASS enables symbolic comparison against Candidate.SASS.
	// An undecidable comparison returns an unknown verdict.
	BaselineSASS string
}

// Evaluate runs all configured stages on candidate and returns a [Verdict].
//
// Verdict.Unmeasured always includes "device timing" and "throughput".
// If no static check, HostEmu spec, or Oracle is configured, Evaluate fails
// with [hotswap.OutcomeHarnessError] rather than silently passing.
func (r *Runner) Evaluate(ctx context.Context, candidate Candidate) (Verdict, error) {
	if r == nil {
		return Verdict{
			Pass:       false,
			Stage:      StageStatic,
			Outcome:    hotswap.OutcomeHarnessError,
			Reason:     "nil runner",
			Unmeasured: DefaultUnmeasured(),
		}, fmt.Errorf("cudakorrect: nil runner")
	}

	sourceSHA := SHA256Hex([]byte(candidate.Source))
	var fixtureSHA string
	if r.HostEmu != nil {
		fixtureSHA = r.HostEmu.digest()
	}

	// Stage 1: Static checks.
	findings, staticRan, err := RunStatic(ctx, r.Static, candidate)
	if err != nil {
		return Verdict{
			Pass:           false,
			Stage:          StageStatic,
			Outcome:        hotswap.OutcomeHarnessError,
			Reason:         err.Error(),
			StaticFindings: findings,
			FixtureSHA256:  fixtureSHA,
			SourceSHA256:   sourceSHA,
			Unmeasured:     DefaultUnmeasured(),
		}, err
	}
	for _, f := range findings {
		if f.Severity == SeverityError {
			outcome, reason := classifyStaticFailure(findings)
			return Verdict{
				Pass:           false,
				Stage:          StageStatic,
				Outcome:        outcome,
				Reason:         reason,
				StaticFindings: findings,
				FixtureSHA256:  fixtureSHA,
				SourceSHA256:   sourceSHA,
				Unmeasured:     DefaultUnmeasured(),
			}, nil
		}
	}

	// Stage 2: HostEmu.
	var lastVerdict Verdict
	haveVerdict := false
	if r.HostEmu != nil {
		v, err := RunHostEmu(ctx, *r.HostEmu, candidate)
		v.StaticFindings = append(findings, v.StaticFindings...)
		v.Unmeasured = ensureUnmeasured(v.Unmeasured)
		if v.SourceSHA256 == "" {
			v.SourceSHA256 = sourceSHA
		}
		if v.FixtureSHA256 == "" {
			v.FixtureSHA256 = fixtureSHA
		}
		if err != nil || !v.Pass {
			return v, err
		}
		lastVerdict = v
		haveVerdict = true
	}

	if r.BaselineSASS != "" {
		if err := ctx.Err(); err != nil {
			return Verdict{Stage: StageEquiv, Outcome: hotswap.OutcomeTimeout, Reason: err.Error(), Unmeasured: DefaultUnmeasured()}, err
		}
		entry := candidate.Entry
		if entry == "" {
			entry = r.Static.Entry
		}
		v := compareSASS(r.BaselineSASS, candidate, entry)
		v.SourceSHA256, v.FixtureSHA256 = sourceSHA, fixtureSHA
		v.StaticFindings = findings
		v.Slices, v.Routes = lastVerdict.Slices, lastVerdict.Routes
		v.Unmeasured = ensureUnmeasured(lastVerdict.Unmeasured)
		if !v.Pass {
			return v, nil
		}
		lastVerdict, haveVerdict = v, true
	}

	// Stage 3: Custom / external oracle.
	if r.Oracle != nil {
		if err := ctx.Err(); err != nil {
			return Verdict{
				Pass:           false,
				Stage:          StageOracle,
				Outcome:        hotswap.OutcomeTimeout,
				Reason:         err.Error(),
				StaticFindings: findings,
				FixtureSHA256:  fixtureSHA,
				SourceSHA256:   sourceSHA,
				Unmeasured:     DefaultUnmeasured(),
			}, fmt.Errorf("cudakorrect: oracle stage: %w", err)
		}
		v, err := r.Oracle(ctx, candidate)
		if v.Stage == "" {
			v.Stage = StageOracle
		}
		if v.Outcome == "" {
			if v.Pass && err == nil {
				v.Outcome = hotswap.OutcomeOK
			} else if err != nil {
				v.Outcome = hotswap.OutcomeHarnessError
			} else {
				v.Outcome = hotswap.OutcomeWrongAnswer
			}
		}
		if err != nil {
			v.Pass = false
			if v.Reason == "" {
				v.Reason = err.Error()
			}
		}
		if len(findings) > 0 {
			v.StaticFindings = append(append([]StaticFinding(nil), findings...), v.StaticFindings...)
		}
		if v.SourceSHA256 == "" {
			v.SourceSHA256 = sourceSHA
		}
		if v.FixtureSHA256 == "" {
			v.FixtureSHA256 = fixtureSHA
		}
		v.Unmeasured = ensureUnmeasured(v.Unmeasured)
		return v, err
	}

	if haveVerdict {
		return lastVerdict, nil
	}
	if staticRan {
		return Verdict{
			Pass:           true,
			Stage:          StageStatic,
			Outcome:        hotswap.OutcomeOK,
			StaticFindings: findings,
			FixtureSHA256:  fixtureSHA,
			SourceSHA256:   sourceSHA,
			Unmeasured:     DefaultUnmeasured(),
		}, nil
	}
	return Verdict{
		Pass:          false,
		Stage:         StageStatic,
		Outcome:       hotswap.OutcomeHarnessError,
		Reason:        "no correctness stages or checks configured",
		FixtureSHA256: fixtureSHA,
		SourceSHA256:  sourceSHA,
		Unmeasured:    DefaultUnmeasured(),
	}, fmt.Errorf("cudakorrect: no correctness stages or checks configured")
}
