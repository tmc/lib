package cudaptx

import "strings"

// PTX ISA 9.5 sections 9.7.10.29 and 9.7.10.30 enumerate target sets,
// not one minimum architecture. An architecture-specific "a" target matches
// exactly; an "f" requirement also covers higher targets in the same family.
// In particular sm_121a qualifies through sm_120f, not through sm_90a.
// sm_101{a,f} are the pre-PTX-9.0 names for sm_110{a,f}.
var tensormapReplaceTargets = []string{
	"sm_90a", "sm_100a", "sm_101a", "sm_110a", "sm_120a",
	"sm_100f", "sm_101f", "sm_110f", "sm_120f",
}

var tensormapAllocTargets = []string{
	"sm_90a", "sm_100f", "sm_110f", "sm_120f",
}

func instructionTargets(inst Instruction) []string {
	switch {
	case strings.HasPrefix(inst.Opcode, "tensormap.replace."):
		if hasAllocClass(inst.Opcode) {
			return tensormapAllocTargets
		}
		return tensormapReplaceTargets
	case strings.HasPrefix(inst.Opcode, "tensormap.query.alloc_class_large."):
		return tensormapAllocTargets
	}
	return nil
}

func hasAllocClass(opcode string) bool {
	for _, part := range strings.Split(opcode, ".") {
		switch part {
		case "alloc_small", "alloc_large", "alloc_same":
			return true
		}
	}
	return false
}

func architectureSetCompatible(target string, requirements []string) bool {
	for _, req := range requirements {
		if architectureCompatible(target, req) {
			return true
		}
	}
	return false
}

// tensormapMinPTX records the additional version bounds spelled out by the
// same sections: allocation classes and queries start at 9.5; family-specific
// targets start at 8.8. The renamed sm_110f target starts at 9.0.
func tensormapMinPTX(inst Instruction, target string) string {
	targets := instructionTargets(inst)
	if targets == nil {
		return ""
	}
	if hasAllocClass(inst.Opcode) || strings.HasPrefix(inst.Opcode, "tensormap.query.") {
		return "9.5"
	}
	for _, req := range targets {
		if strings.HasSuffix(req, "a") && target == req {
			return "8.3"
		}
	}
	if architectureCompatible(target, "sm_110f") {
		return "9.0"
	}
	if architectureSetCompatible(target, targets) {
		return "8.8"
	}
	return "8.3" // AuditArchitecture reports an ineligible target.
}
