package cudasass

import "strings"

// InstructionRole classifies a SASS instruction into its primary execution or
// memory-hierarchy role for stall attribution, roofline analysis, and spill
// auditing.
type InstructionRole string

const (
	RoleUnknown     InstructionRole = "unknown"
	RoleALU         InstructionRole = "alu"
	RoleTensorMMA   InstructionRole = "tensor_mma"
	RoleGlobalMem   InstructionRole = "global_mem"
	RoleLocalMem    InstructionRole = "local_mem"
	RoleSharedMem   InstructionRole = "shared_mem"
	RoleConstantMem InstructionRole = "constant_mem"
	RoleTextureMem  InstructionRole = "texture_mem"
	RoleBarrier     InstructionRole = "barrier"
	RoleBranch      InstructionRole = "branch"
	RoleWarpShuffle InstructionRole = "warp_shuffle"
	RoleSpecialReg  InstructionRole = "special_reg"
)

// Role returns the semantic execution role of the instruction.
func (i Instruction) Role() InstructionRole {
	if i.Opcode != "" {
		return ClassifyRole(i.Opcode)
	}
	return ClassifyRole(i.Raw)
}

// ClassifyRole returns the [InstructionRole] for a SASS opcode or full SASS
// instruction text (such as "LDG.E.128", "LDL", "/*0010*/ @P0 STL [R1], R2 ;").
//
// Local-memory instructions (LDL, STL, LDLK, STLK, and LD/ST with .LOCAL)
// return [RoleLocalMem], distinct from [RoleGlobalMem] (LDG, STG, LDGSTS, RED,
// ATOM, ATOMG) so register spills are never conflated with global-memory traffic.
func ClassifyRole(sassOrOpcode string) InstructionRole {
	op := extractOpcodeToken(sassOrOpcode)
	if op == "" {
		return RoleUnknown
	}
	upper := strings.ToUpper(op)
	base := BaseOpcode(upper)

	if tensorMMA(base) || base == "WGMMA" || base == "GMMA" || base == "HGMMA" || base == "IGMMA" || base == "QGMMA" || base == "BGMMA" || strings.HasPrefix(base, "UTMMA") {
		return RoleTensorMMA
	}

	switch base {
	case "LDL", "STL", "LDLK", "STLK", "CCTL_L":
		return RoleLocalMem
	case "LDG", "STG", "LDGSTS", "LDGMC", "RED", "REDG", "ATOM", "ATOMG", "UTMALDG", "UTMASTG", "CCTL", "CCTLL", "MEMSET":
		return RoleGlobalMem
	case "LDS", "STS", "LDSM", "LDMATRIX", "STMATRIX", "ATOMS", "REDS", "LDTM", "STTM":
		return RoleSharedMem
	case "LDC", "LDCU", "ULDC":
		return RoleConstantMem
	case "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ", "SULD", "SUST", "SUATOM", "SURED":
		return RoleTextureMem
	case "LD", "ST":
		switch {
		case strings.Contains(upper, ".LOCAL"):
			return RoleLocalMem
		case strings.Contains(upper, ".SHARED"):
			return RoleSharedMem
		default:
			return RoleGlobalMem
		}
	case "BAR", "DEPBAR", "MEMBAR", "ERRBAR", "SYNCS", "BSYNC", "WARPSYNC", "CGABAR", "CGAERRBAR", "ARRIVES":
		return RoleBarrier
	case "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "BREAK", "BMOV", "BSSY", "BPT", "RPCMOV", "YIELD", "NANOSLEEP", "KILL", "RTT":
		return RoleBranch
	case "SHFL", "VOTE", "VOTEU", "MATCH", "REDUX":
		return RoleWarpShuffle
	case "S2R", "S2UR", "CS2R", "B2R", "R2B", "P2R", "R2P", "R2UR", "UR2R", "P2UP", "UP2P":
		return RoleSpecialReg
	case "NOP":
		return RoleUnknown
	default:
		return RoleALU
	}
}

// extractOpcodeToken strips optional leading address comments ("/*0010*/"),
// predicates ("@P0", "@!PT"), and trailing operands from a SASS string,
// returning the opcode token (mnemonic + dot-modifiers).
func extractOpcodeToken(s string) string {
	s = strings.TrimSpace(s)
	for strings.HasPrefix(s, "/*") {
		end := strings.Index(s[2:], "*/")
		if end < 0 {
			return ""
		}
		s = strings.TrimSpace(s[2+end+2:])
	}
	if idx := strings.Index(s, "//"); idx >= 0 {
		s = strings.TrimSpace(s[:idx])
	}
	s = strings.TrimSuffix(s, ";")
	fields := strings.Fields(s)
	for _, f := range fields {
		if strings.HasPrefix(f, "@") {
			continue
		}
		if strings.HasSuffix(f, ":") {
			continue
		}
		return strings.TrimSuffix(f, ";")
	}
	return ""
}
