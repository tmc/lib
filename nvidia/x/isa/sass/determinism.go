package sass

import (
	"fmt"
	"strings"
)

// DeterminismFinding describes one static batch-size nondeterminism hazard
// found in a SASS function.
type DeterminismFinding struct {
	PC     uint64
	Kind   string // "fp-atomic" or "grid-tainted-reduction"
	Opcode string
	Detail string
}

func (f DeterminismFinding) String() string {
	return fmt.Sprintf("%#04x %s [%s]: %s", f.PC, f.Opcode, f.Kind, f.Detail)
}

// DeterminismReport is the result of [AuditDeterminism].
type DeterminismReport struct {
	Function string
	Pass     bool
	Findings []DeterminismFinding
}

// AuditDeterminism performs static taint analysis from grid-size reads
// (SR_NCTAID) into floating-point reduction order and checks for
// non-associative floating-point atomics/reductions (REDG/RED/ATOMG/ATOM).
//
// Reads of SR_CTAID (block index) are not tainted, so kernels that use
// blockIdx to index disjoint output rows pass cleanly.
func AuditDeterminism(fn *Function) DeterminismReport {
	rep := DeterminismReport{Pass: true}
	if fn == nil {
		return rep
	}

	rep.Function = fn.Name
	tainted := make(map[Register]bool)
	var sources []string

	// Seed taint from SR_NCTAID reads and flag non-associative FP atomics.
	for _, inst := range fn.Instructions {
		if strings.Contains(inst.Operands, "SR_NCTAID") {
			if defs, _, ok := DefsUses(inst); ok {
				for _, d := range defs {
					tainted[d] = true
				}
			}
			sources = append(sources, fmt.Sprintf("%#04x %s", inst.Address, inst.Operands))
		}
		if isFPAtomic(inst.Opcode) {
			rep.Findings = append(rep.Findings, DeterminismFinding{
				PC:     inst.Address,
				Kind:   "fp-atomic",
				Opcode: inst.Opcode,
				Detail: "non-associative floating-point atomic/reduction depends on thread/CTA schedule",
			})
		}
	}

	// Fixed-point forward taint propagation over program order (handles loop back-edges).
	if len(tainted) > 0 {
		reportedPC := make(map[uint64]bool)
		for iter := 0; iter < len(fn.Instructions); iter++ {
			changed := false
			for _, inst := range fn.Instructions {
				defs, uses, ok := DefsUses(inst)
				if !ok {
					continue
				}
				usesTainted := false
				for _, u := range uses {
					if tainted[u] {
						usesTainted = true
						break
					}
				}
				if !usesTainted {
					continue
				}
				if isFPReduction(inst.Opcode) {
					if !reportedPC[inst.Address] {
						reportedPC[inst.Address] = true
						rep.Findings = append(rep.Findings, DeterminismFinding{
							PC:     inst.Address,
							Kind:   "grid-tainted-reduction",
							Opcode: inst.Opcode,
							Detail: fmt.Sprintf("SR_NCTAID (%s) taints floating-point reduction", strings.Join(sources, ", ")),
						})
					}
				}
				for _, d := range defs {
					if !tainted[d] {
						tainted[d] = true
						changed = true
					}
				}
			}
			if !changed {
				break
			}
		}
	}

	rep.Pass = len(rep.Findings) == 0
	return rep
}

func isFPAtomic(opcode string) bool {
	parts := strings.Split(strings.ToUpper(opcode), ".")
	switch parts[0] {
	case "RED", "REDG", "ATOM", "ATOMG":
	default:
		return false
	}
	for _, mod := range parts[1:] {
		if mod == "SHARED" {
			return false
		}
	}
	for _, mod := range parts[1:] {
		switch mod {
		case "F16", "F16X2", "BF16", "BF16X2", "F32", "F64", "FP16", "FP32", "FP64":
			return true
		}
	}
	return false
}

func isFPReduction(opcode string) bool {
	if c, ok := Classify(opcode); ok && c.FloatAccum {
		return true
	}
	base := BaseOpcode(opcode)
	return base == "HMMA" || base == "DMMA" || base == "QMMA" || base == "HADD2"
}
