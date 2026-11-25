package advise

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

const minFloatAtomicShare = 0.01

func auditNondeterministicAtomics(report *Report, dis *sass.Disassembly, modules map[*sass.Function]string, ptxMod *ptx.Module, times map[string]int64, total int64) {
	if total <= 0 {
		return
	}
	hot := func(name string) bool {
		return times[name] > 0 && float64(times[name])/float64(total) >= minFloatAtomicShare &&
			!strings.Contains(strings.ToLower(name), "nccl") && CommKindName(name) == ""
	}
	emit := func(loc Location, sites []string) {
		if len(sites) == 0 {
			return
		}
		report.Items = append(report.Items, Item{
			Rule: "nondeterministic-float-atomic", Severity: SeverityContext,
			Category: CategoryCompute, EvidenceLevel: EvidenceObserved, Location: loc,
			Finding: fmt.Sprintf("Kernel %q uses global floating-point atomics at %s. Execution order can change the exact result.",
				loc.Kernel, strings.Join(sites, ", ")),
			ActionableRecommendation: "Use a deterministic reduction order where exact bitwise parity is required.",
			NextMeasurement:          "Repeat identical launches and compare output digests.",
		})
	}
	seen := make(map[string]bool)
	if dis != nil {
		for _, fn := range dis.Functions {
			if !hot(fn.Name) {
				continue
			}
			seen[fn.Name] = true
			var sites []string
			loc := Location{Kernel: fn.Name, Module: modules[fn]}
			for _, f := range sass.AuditDeterminism(fn).Findings {
				if f.Kind != "fp-atomic" {
					continue
				}
				if len(sites) == 0 {
					loc.PC = f.PC
				}
				sites = append(sites, fmt.Sprintf("%s at %#x", f.Opcode, f.PC))
			}
			emit(loc, sites)
		}
	}
	if ptxMod == nil {
		return
	}
	for _, fn := range ptxMod.Kernels {
		if !fn.Entry || seen[fn.Name] || !hot(fn.Name) {
			continue
		}
		var sites []string
		loc := Location{Kernel: fn.Name}
		for _, inst := range fn.Instructions {
			if !ptxGlobalFloatAtomic(inst.Opcode) {
				continue
			}
			if len(sites) == 0 {
				loc.File, loc.Line = inst.Loc.File, inst.Line
			}
			sites = append(sites, fmt.Sprintf("%s at PTX line %d", inst.Opcode, inst.Line))
		}
		emit(loc, sites)
	}
}

func ptxGlobalFloatAtomic(opcode string) bool {
	parts := strings.Split(opcode, ".")
	if (parts[0] != "atom" && parts[0] != "red") || !slices.Contains(parts, "global") {
		return false
	}
	if !slices.Contains(parts, "add") && !slices.Contains(parts, "min") && !slices.Contains(parts, "max") {
		return false
	}
	switch parts[len(parts)-1] {
	case "f16", "f16x2", "bf16", "bf16x2", "f32", "f64":
		return true
	}
	return false
}
