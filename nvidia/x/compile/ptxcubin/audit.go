package ptxcubin

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// TileIRAS is the compiler name for NVIDIA's Tile IR assembler, which uses
// baseline SM spellings such as "sm_121" rather than "sm_121a".
const TileIRAS = "tileiras"

// AuditOptions configures [CompileAndAudit].
type AuditOptions struct {
	// Tool selects target spelling normalization: TileIRAS ("tileiras")
	// normalizes "sm_121a" -> "sm_121", whereas default/PTXAS/NVJitLink
	// normalizes "sm_121" -> "sm_121a".
	Tool string

	// Source overrides in-process SASS decoding; nil uses sass.Native.
	Source sass.Source

	// Grid optionally supplies the launch grid for AuditUnusedCTAIDDim.
	Grid [3]uint32

	// ExpectedSHA256, when non-empty, requires cubin's lowercase hex SHA-256
	// to match before auditing (fail-closed modified-byte guard).
	ExpectedSHA256 string
}

// AuditResult records target provenance, binary digest, and static SASS audit
// diagnostics returned by [CompileAndAudit].
type AuditResult struct {
	RequestedTarget string   // caller-requested target before normalization
	CompilerTarget  string   // normalized target spelling for Tool
	BinaryTarget    string   // target recorded in the CUBIN itself
	CubinSHA256     string   // lowercase hex SHA-256 of the audited CUBIN bytes
	Kernels         int      // number of kernels audited
	Unavailable     int      // non-zero when decode/audit could not complete (fail-closed)
	Diagnostics     []string // 1-line go vet-style diagnostics
	Pass            bool
}

// NormalizeTarget normalizes target spelling for tool without conflating
// tileiras ("sm_121") and ptxcubin ("sm_121a") targets.
func NormalizeTarget(target, tool string) (string, error) {
	t, err := sass.ParseTarget(strings.TrimSpace(target))
	if err != nil {
		return "", fmt.Errorf("ptxcubin: %w", err)
	}
	if strings.EqualFold(strings.TrimSpace(tool), TileIRAS) {
		return fmt.Sprintf("sm_%d", t.SM), nil
	}
	if t.Suffix == "" && t.SM == 121 {
		return "sm_121a", nil
	}
	return t.String(), nil
}

// CompileAndAudit verifies cubin's target and digest provenance, decodes its
// SASS in-process, enforces fail-closed Unavailable == 0, and runs
// AuditNonCoherentHostLoad, AuditLDGSTSPredication, and AuditDeterminism.
func CompileAndAudit(cubin []byte, target string, opts AuditOptions) (*AuditResult, error) {
	reqTarget := strings.TrimSpace(target)
	res := &AuditResult{RequestedTarget: reqTarget}
	if len(cubin) == 0 {
		res.Unavailable = 1
		return res, errors.New("ptxcubin: empty cubin")
	}
	sum := sha256.Sum256(cubin)
	res.CubinSHA256 = fmt.Sprintf("%x", sum)
	if opts.ExpectedSHA256 != "" && !strings.EqualFold(res.CubinSHA256, strings.TrimSpace(opts.ExpectedSHA256)) {
		return res, fmt.Errorf("ptxcubin: cubin sha256 mismatch: got %s, want %s", res.CubinSHA256, opts.ExpectedSHA256)
	}
	compTarget, err := NormalizeTarget(reqTarget, opts.Tool)
	if err != nil {
		return res, err
	}
	res.CompilerTarget = compTarget

	if bt, err := sass.ReadTarget(bytes.NewReader(cubin)); err == nil {
		res.BinaryTarget = bt.String()
	}

	src := opts.Source
	if src == nil {
		src = sass.Native
	}
	dis, err := src.DisassembleCUBIN(cubin)
	if err != nil {
		res.Unavailable++
		return res, fmt.Errorf("ptxcubin: sass decode unavailable: %w", err)
	}
	if res.BinaryTarget == "" && dis != nil {
		res.BinaryTarget = strings.TrimSpace(dis.Target)
	}
	if err := checkTargetMatch(reqTarget, res.BinaryTarget, opts.Tool); err != nil {
		return res, err
	}
	if dis == nil || len(dis.Functions) == 0 {
		res.Unavailable++
		return res, errors.New("ptxcubin: audit unavailable: disassembly has no kernels")
	}

	for _, fn := range dis.Functions {
		if fn == nil || len(fn.Instructions) == 0 {
			res.Unavailable++
			continue
		}
		for _, inst := range fn.Instructions {
			op := strings.ToUpper(strings.TrimSpace(inst.Opcode))
			if op == "" || strings.HasPrefix(op, "UNKNOWN") {
				res.Unavailable++
			}
		}
		for _, f := range sass.AuditNonCoherentHostLoad(fn).Findings {
			res.Diagnostics = append(res.Diagnostics, f.String())
		}
		for _, f := range sass.AuditLDGSTSPredication(fn).Findings {
			res.Diagnostics = append(res.Diagnostics, fmt.Sprintf("%s:%#04x: ldgstspred: %s: %s", fn.Name, f.PC, f.Opcode, f.Detail))
		}
		for _, f := range sass.AuditDeterminism(fn).Findings {
			res.Diagnostics = append(res.Diagnostics, fmt.Sprintf("%s:%#04x: %s: %s: %s", fn.Name, f.PC, f.Kind, f.Opcode, f.Detail))
		}
		if opts.Grid[1] > 1 || opts.Grid[2] > 1 {
			for _, f := range sass.AuditUnusedCTAIDDim(fn, opts.Grid).Findings {
				res.Diagnostics = append(res.Diagnostics, f.String())
			}
		}
		res.Kernels++
	}
	if res.Unavailable != 0 {
		return res, fmt.Errorf("ptxcubin: fail-closed audit: %d unavailable decode/audit items", res.Unavailable)
	}
	res.Pass = len(res.Diagnostics) == 0
	return res, nil
}

func checkTargetMatch(requested, binary, tool string) error {
	if binary == "" {
		return errors.New("ptxcubin: binary target unavailable")
	}
	reqT, err := sass.ParseTarget(requested)
	if err != nil {
		return fmt.Errorf("ptxcubin: %w", err)
	}
	binT, err := sass.ParseTarget(binary)
	if err != nil {
		return fmt.Errorf("ptxcubin: binary target %q: %w", binary, err)
	}
	if reqT.SM != binT.SM {
		return fmt.Errorf("ptxcubin: wrong target: binary is %s, requested %s", binT, reqT)
	}
	if !strings.EqualFold(strings.TrimSpace(tool), TileIRAS) && reqT.Suffix != "" && binT.Suffix != "" && reqT.Suffix != binT.Suffix {
		return fmt.Errorf("ptxcubin: wrong target suffix: binary is %s, requested %s", binT, reqT)
	}
	return nil
}
