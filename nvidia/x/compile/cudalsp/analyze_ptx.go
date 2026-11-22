package cudalsp

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

func analyzePTXDoc(doc *Document, opts EngineOptions) {
	pd := &ptxDocAnalysis{
		Contracts: make(map[string]ptxContractInfo),
	}
	doc.ptxData = pd

	astMod, astErr := ptxast.ParseString(doc.Text)
	if astErr != nil {
		line := max(0, extractLineNumber(astErr.Error(), 1)-1)
		doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
			Range:    lineRange(doc.Text, line),
			Severity: SeverityError,
			Code:     "ptx.parse",
			Source:   "cudalsp/ptx",
			Message:  astErr.Error(),
		})
	} else {
		pd.AST = astMod
	}

	mod, err := ptx.ParseString(doc.Text)
	if err != nil {
		if astErr == nil {
			line := max(0, extractLineNumber(err.Error(), 1)-1)
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    lineRange(doc.Text, line),
				Severity: SeverityError,
				Code:     "ptx.parse",
				Source:   "cudalsp/ptx",
				Message:  err.Error(),
			})
		}
		return
	}
	pd.Module = mod

	if mod.Target != "" {
		if err := mod.AuditArchitecture(""); err != nil {
			doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
				Range:    Range{Start: Position{}, End: Position{Character: 1}},
				Severity: SeverityWarning,
				Code:     "ptx.arch",
				Source:   "cudalsp/ptx",
				Message:  err.Error(),
			})
		}
	}

	for _, k := range mod.Kernels {
		if !k.Entry || !k.Body {
			continue
		}
		line := max(0, k.StartLine-1)
		contract, err := hotswap.DeriveContract(doc.Text, k.Name)
		if err == nil {
			ci := ptxContractInfo{}
			for _, a := range contract.Alignment {
				ci.Alignments = append(ci.Alignments, fmt.Sprintf("param[%d]:%dB", a.Param, a.Bytes))
			}
			for _, ac := range contract.Access {
				if ac.Read {
					ci.Reads = append(ci.Reads, ac.Param)
				}
				if ac.Write {
					ci.Writes = append(ci.Writes, ac.Param)
				}
			}
			if opts.YieldParam != nil && *opts.YieldParam >= 0 && *opts.YieldParam < len(k.Params) {
				yc, yerr := hotswap.DeriveYield(doc.Text, k.Name, *opts.YieldParam)
				if yerr != nil {
					ci.YieldNote = yerr.Error()
					sev := SeverityWarning
					if errors.Is(yerr, ptx.ErrUnboundedRun) {
						sev = SeverityError
					}
					doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
						Range:    lineRange(doc.Text, line),
						Severity: sev,
						Code:     "hotswap.yield",
						Source:   "cudalsp/hotswap",
						Message:  yerr.Error(),
					})
				} else {
					ci.YieldNote = fmt.Sprintf("yield param[%d]: %d stop points, max_run=%d", yc.Param, yc.StopPoints, yc.MaxRun)
				}
			}
			pd.Contracts[k.Name] = ci
		}

		if baseSig, ok := opts.BaselineSignatures[k.Name]; ok {
			candSig := ptxKernelSignature(k)
			if err := hotswap.CheckABI(baseSig, candSig); err != nil {
				doc.Diagnostics = append(doc.Diagnostics, Diagnostic{
					Range:    lineRange(doc.Text, line),
					Severity: SeverityError,
					Code:     "hotswap.abi",
					Source:   "cudalsp/hotswap",
					Message:  err.Error(),
				})
			}
		}
	}
}

func ptxKernelSignature(k *ptx.Kernel) cuda.Signature {
	sig := cuda.Signature{KernelName: k.Name}
	for _, p := range k.Params {
		sz := p.Size
		if sz <= 0 {
			sz = ptxTypeByteSize(p.Type)
		}
		sig.Params = append(sig.Params, cuda.Param{
			Name: p.Name,
			Type: p.Type,
			Size: sz,
		})
	}
	return sig
}

func ptxTypeByteSize(typ string) int {
	switch typ {
	case "b8", "u8", "s8", "pred":
		return 1
	case "b16", "u16", "s16", "f16", "bf16":
		return 2
	case "b32", "u32", "s32", "f32", "tf32", "f16x2", "bf16x2":
		return 4
	case "b64", "u64", "s64", "f64":
		return 8
	case "b128":
		return 16
	default:
		return 0
	}
}
