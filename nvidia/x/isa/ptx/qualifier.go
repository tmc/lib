package ptx

import "strings"

// IsInstructionQualifier reports whether the PTX ISA documents qualifier
// (with or without its leading dot) for the instruction mnemonic, as in
// IsInstructionQualifier("ld", ".global"). It knows the vocabulary only:
// it does not check that qualifiers combine or come in a valid order.
//
// Like IsInstructionKeyword it audits; ptxas decides what is accepted.
func IsInstructionQualifier(mnemonic, qualifier string) bool {
	qs, ok := instructionQualifiers[strings.ToLower(mnemonic)]
	if !ok || qualifier == "" {
		return false
	}
	if qualifier[0] != '.' {
		qualifier = "." + qualifier
	}
	return strings.Contains(qs, " "+qualifier+" ")
}
