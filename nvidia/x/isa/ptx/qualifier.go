package ptx

import "strings"

// IsInstructionQualifier reports whether the PTX ISA documents qualifier
// (with or without its leading dot) for the instruction mnemonic, as in
// IsInstructionQualifier("ld", ".global"). It knows the vocabulary only:
// it does not check that qualifiers combine or come in a valid order.
// The mnemonic is matched in any case; the qualifier is matched exactly,
// since the ISA spells some in mixed case, as in .scale_vec::4X.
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
