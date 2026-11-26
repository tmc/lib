package ptx

import (
	"fmt"
	"strings"
)

// OpcodeSummary records instruction counts and opcodes for a kernel. It
// mirrors cudasass.OpcodeSummary so that the same audit can be written against
// PTX and against the SASS it lowers to.
type OpcodeSummary struct {
	Total      int
	Counts     map[string]int
	Predicated int
}

// Count returns the number of instructions whose opcode matches the prefix.
// Matching is case-insensitive and stops at a dot, so that a prefix names whole
// opcode fields. For example, Count("ld.global") matches "ld.global.f32" and
// "ld.global.v4.f32" but not "ld.global_nc.f32".
func (s *OpcodeSummary) Count(prefix string) int {
	if s == nil || len(s.Counts) == 0 {
		return 0
	}
	prefix = strings.ToLower(strings.TrimSpace(prefix))
	var total int
	for op, count := range s.Counts {
		opLower := strings.ToLower(op)
		if opLower == prefix || strings.HasPrefix(opLower, prefix+".") {
			total += count
		}
	}
	return total
}

// CategoryCount returns the number of instructions whose mnemonic belongs to cat.
func (s *OpcodeSummary) CategoryCount(cat Category) int {
	if s == nil || len(s.Counts) == 0 {
		return 0
	}
	var total int
	for op, count := range s.Counts {
		mnemonic := op
		if i := strings.Index(op, "."); i > 0 {
			mnemonic = op[:i]
		}
		if InstructionCategory(mnemonic) == cat {
			total += count
		}
	}
	return total
}

// Summary returns opcode frequency statistics for this kernel.
func (k *Kernel) Summary() *OpcodeSummary {
	if k == nil {
		return &OpcodeSummary{Counts: make(map[string]int)}
	}
	summary := &OpcodeSummary{
		Total:  len(k.Instructions),
		Counts: make(map[string]int, len(k.Instructions)),
	}
	for _, inst := range k.Instructions {
		if inst.Predicate != "" {
			summary.Predicated++
		}
		if inst.Opcode != "" {
			summary.Counts[inst.Opcode]++
		}
	}
	return summary
}

// Summary returns the opcode summary for the named kernel.
func (m *Module) Summary(kernelName string) (*OpcodeSummary, error) {
	if m == nil {
		return nil, fmt.Errorf("cudaptx: nil module")
	}
	k := m.Kernel(kernelName)
	if k == nil {
		return nil, fmt.Errorf("cudaptx: kernel %q not found", kernelName)
	}
	return k.Summary(), nil
}

// Fallback opcode forbid lists for [Module.AssertOpcodes].
//
// These lists capture legal-but-unoptimized fallback sequences that compiler
// toolchains emit when they fail to lower to specialized hardware instructions.
// Auditing against these lists ensures that silent performance regressions
// fail the audit gate.
var (
	// ForbidSIMDFallbacks contains scalar integer arithmetic and bit extraction
	// opcodes emitted when packed SIMD operations (such as dp4a or dp2a) fall back
	// to scalar computation and lane unpacking.
	ForbidSIMDFallbacks = []string{
		"mul.lo",
		"mul.wide",
		"mad.lo",
		"mad.wide",
		"shr",
		"bfe",
		"shf",
	}

	// ForbidFMAFallbacks contains separate multiply and add opcodes emitted when
	// fused multiply-add (fma) falls back to unfused arithmetic.
	ForbidFMAFallbacks = []string{
		"mul",
		"add",
	}

	// ForbidWarpShuffleFallbacks contains shared memory opcodes emitted when
	// warp register shuffles (shfl.sync) fall back to shared memory staging.
	ForbidWarpShuffleFallbacks = []string{
		"ld.shared",
		"st.shared",
	}
)

// AssertOpcodes checks that all required opcodes are present and forbidden
// opcodes are absent. Opcode matching is case-insensitive and prefix-aware
// (e.g. "ld.global" matches "ld.global.v4.f32"). Common fallback forbid lists
// like [ForbidSIMDFallbacks], [ForbidFMAFallbacks], and [ForbidWarpShuffleFallbacks]
// can be passed to catch optimization regressions.
func (m *Module) AssertOpcodes(kernelName string, require, forbid []string) error {
	sum, err := m.Summary(kernelName)
	if err != nil {
		return err
	}

	for _, req := range require {
		if sum.Count(req) == 0 {
			return fmt.Errorf("cudaptx: kernel %q missing required opcode %q", kernelName, req)
		}
	}

	for _, f := range forbid {
		if n := sum.Count(f); n > 0 {
			return fmt.Errorf("cudaptx: kernel %q contains forbidden opcode %q (count %d)", kernelName, f, n)
		}
	}

	return nil
}

// AuditArchitecture checks that instructions in kernelName are supported on the
// module's target architecture. It rejects unknown instruction and qualifier
// vocabulary and checks documented special register and compound instruction
// requirements. If kernelName is empty, it checks all kernels.
// This is not an assembler or an operand and qualifier combination validator.
func (m *Module) AuditArchitecture(kernelName string) error {
	if m == nil {
		return fmt.Errorf("cudaptx: nil module")
	}
	target := m.Target
	if target == "" {
		return fmt.Errorf("cudaptx: module has no .target directive")
	}
	arch, ok := targetArchitecture(target)
	if !ok {
		return fmt.Errorf("cudaptx: module .target %q: malformed architecture %q", target, arch)
	}
	target = arch
	if kernelName != "" {
		k := m.Kernel(kernelName)
		if k == nil {
			return fmt.Errorf("cudaptx: kernel %q not found", kernelName)
		}
		return k.AuditArchitecture(target)
	}
	for _, k := range m.Kernels {
		if err := k.AuditArchitecture(target); err != nil {
			return err
		}
	}
	return nil
}

// AuditArchitecture verifies that the kernel's instructions are supported on target.
func (k *Kernel) AuditArchitecture(target string) error {
	if k == nil {
		return nil
	}
	for _, inst := range k.Instructions {
		if err := auditInstruction(inst); err != nil {
			return fmt.Errorf("cudaptx: kernel %q: %w", k.Name, err)
		}
		for _, d := range instructionRegisters(inst) {
			if d.MinTarget == "" {
				return fmt.Errorf("cudaptx: entity %s has no audited target", d.Name)
			}
			if !architectureCompatible(target, d.MinTarget) {
				return fmt.Errorf("cudaptx: kernel %q: entity %s requires %s, target is %s", k.Name, d.Name, d.MinTarget, target)
			}
		}
		if targets := instructionTargets(inst); targets != nil {
			if !architectureSetCompatible(target, targets) {
				return fmt.Errorf("cudaptx: kernel %q: instruction %q requires one of %s, target is %s", k.Name, inst.Opcode, strings.Join(targets, ", "), target)
			}
			continue
		}
		for _, d := range instructionRequirements(inst) {
			if d.MinTarget == "" {
				return fmt.Errorf("cudaptx: instruction %q (%s) has no audited target", inst.Opcode, d.Name)
			}
			if !instructionArchitectureCompatible(inst, target, d.MinTarget) {
				return fmt.Errorf("cudaptx: kernel %q: instruction %q (%s) requires %s, target is %s", k.Name, inst.Opcode, d.Name, d.MinTarget, target)
			}
		}
		req := InstructionMinTarget(inst.Mnemonic)
		if req == "" || req == "all" {
			continue
		}
		if !instructionArchitectureCompatible(inst, target, req) {
			return fmt.Errorf("cudaptx: kernel %q: instruction %q (%s) requires %s, target is %s", k.Name, inst.Opcode, inst.Mnemonic, req, target)
		}
	}
	return nil
}

// These base tcgen05 forms have compiled sm_103a fixtures. Keep the
// exception local to the instruction audit because an architecture-specific
// a target does not imply general compatibility with other a targets.
func instructionArchitectureCompatible(inst Instruction, target, req string) bool {
	if architectureCompatible(target, req) {
		return true
	}
	if target != "sm_103a" || req != "sm_100a" {
		return false
	}
	opcode, ok := strings.CutPrefix(inst.Opcode, "tcgen05.")
	if !ok {
		return false
	}
	name, _, _ := strings.Cut(opcode, ".")
	name, _, _ = strings.Cut(name, "::")
	switch name {
	case "alloc", "dealloc", "relinquish_alloc_permit", "cp", "commit", "fence", "ld", "st", "wait":
		return true
	}
	return false
}

// architectureCompatible reports whether target meets or exceeds req architecture.
func architectureCompatible(target, req string) bool {
	target = strings.ToLower(strings.TrimSpace(target))
	req = strings.ToLower(strings.TrimSpace(req))
	if req == "" || req == "all" {
		return true
	}
	parse := func(s string) (int, string, bool) {
		if !strings.HasPrefix(s, "sm_") {
			return 0, "", false
		}
		s = strings.TrimPrefix(s, "sm_")
		suffix := ""
		if strings.HasSuffix(s, "a") || strings.HasSuffix(s, "f") {
			suffix = s[len(s)-1:]
			s = s[:len(s)-1]
		}
		if s == "" {
			return 0, "", false
		}
		n := 0
		for _, c := range s {
			if c < '0' || c > '9' {
				return 0, "", false
			}
			n = n*10 + int(c-'0')
		}
		return n, suffix, n > 0
	}
	tn, ts, tok := parse(target)
	rn, rs, rok := parse(req)
	if !tok || !rok {
		return false
	}
	switch rs {
	case "a":
		return tn == rn && ts == "a"
	case "f":
		return tn/10 == rn/10 && tn >= rn && (ts == "a" || ts == "f")
	default:
		return tn >= rn
	}
}
