package sass

import (
	"fmt"
	"strings"
)

// LDGSTSPredFinding describes an unpredicated LDGSTS (cp.async) instruction.
type LDGSTSPredFinding struct {
	PC     uint64
	Opcode string
	Detail string
}

func (f LDGSTSPredFinding) String() string {
	return fmt.Sprintf("%#04x %s [ldgstspred]: %s", f.PC, f.Opcode, f.Detail)
}

// LDGSTSPredReport is the result of [AuditLDGSTSPredication].
type LDGSTSPredReport struct {
	Function string
	Pass     bool
	Findings []LDGSTSPredFinding
}

// AuditLDGSTSPredication reports LDGSTS (cp.async) instructions lacking both
// a non-trivial guard predicate (@P0) and a non-trivial ZFILL predicate operand.
func AuditLDGSTSPredication(fn *Function) LDGSTSPredReport {
	rep := LDGSTSPredReport{Pass: true}
	if fn == nil {
		return rep
	}
	rep.Function = fn.Name
	for _, inst := range fn.Instructions {
		if BaseOpcode(inst.Opcode) != "LDGSTS" || isNonTrivialPred(strings.TrimPrefix(strings.TrimSpace(inst.Predicate), "@")) ||
			(strings.Contains(strings.ToUpper(inst.Opcode), ".ZFILL") && hasZFillPredOperand(inst.Operands)) {
			continue
		}
		rep.Findings = append(rep.Findings, LDGSTSPredFinding{
			PC: inst.Address, Opcode: inst.Opcode,
			Detail: "unpredicated LDGSTS (cp.async) may read past tail slack without @P guard or ZFILL predicate",
		})
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}

func isNonTrivialPred(p string) bool {
	p = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(p), "!"))
	if p == "" || p == "PT" || p == "UPT" {
		return false
	}
	reg, ok := parseRegister(p)
	return ok && (reg.Class == Pred || reg.Class == UPred) && !reg.Sink()
}

func hasZFillPredOperand(operands string) bool {
	for _, part := range strings.Split(operands, ",") {
		if isNonTrivialPred(part) {
			return true
		}
	}
	return false
}
