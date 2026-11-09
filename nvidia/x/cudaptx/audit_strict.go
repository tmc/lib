package cudaptx

// PTX_ISA_HTML names a saved copy of the official PTX ISA 9.5 HTML.
// The generator checks the pinned SHA256 before writing either text output.
//go:generate go run ./internal/genptxaudit -html-env PTX_ISA_HTML

import (
	"fmt"
	"regexp"
	"strings"
)

var specialRegisterOperand = regexp.MustCompile(`%[A-Za-z_][A-Za-z0-9_]*`)

// auditInstruction checks the vocabulary covered by the PTX ISA tables.
// It does not validate operand types, qualifier ordering, or combinations.
func auditInstruction(inst Instruction) error {
	if !IsInstructionKeyword(inst.Mnemonic) {
		return fmt.Errorf("unknown instruction %q", inst.Opcode)
	}
	qualifiers, ok := instructionQualifiers[inst.Mnemonic]
	if !ok {
		return fmt.Errorf("instruction %q has no audited syntax", inst.Opcode)
	}
	parts := strings.Split(inst.Opcode, ".")
	for _, part := range parts[1:] {
		if !strings.Contains(qualifiers, " ."+part+" ") {
			return fmt.Errorf("instruction %q has unknown qualifier %q", inst.Opcode, "."+part)
		}
	}
	return nil
}

// instructionRegisters returns the documented special registers referenced in
// the operand text. Ordinary user registers have no ISA requirements.
func instructionRegisters(inst Instruction) []*Doc {
	var docs []*Doc
	for _, name := range specialRegisterOperand.FindAllString(inst.Operands, -1) {
		if d := LookupDoc(name); d != nil && d.Kind == DocKindRegister {
			docs = append(docs, d)
		}
	}
	return docs
}

// instructionRequirements includes compound instruction names such as
// cp.async.bulk, whose minimum differs from the base cp keyword.
func instructionRequirements(inst Instruction) []*Doc {
	var docs []*Doc
	for name := inst.Opcode; name != ""; {
		if d := LookupDoc(name); d != nil && d.Kind == DocKindInstruction {
			docs = append(docs, d)
		}
		i := strings.LastIndexByte(name, '.')
		if i < 0 {
			break
		}
		name = name[:i]
	}
	return docs
}
