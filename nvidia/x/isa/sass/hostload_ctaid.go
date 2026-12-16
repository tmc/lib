package sass

import (
	"fmt"
	"strings"
)

// NonCoherentHostLoadFinding describes a non-coherent constant-cache global load
// (LDG.E*.CONSTANT) that bypasses L1 coherence on global pointers.
type NonCoherentHostLoadFinding struct {
	Kernel string
	PC     uint64
	Opcode string
	Detail string
}

// String formats f as a single-line go vet-style diagnostic.
func (f NonCoherentHostLoadFinding) String() string {
	return fmt.Sprintf("%s:%#04x: noncoherent-host-load: %s: %s", f.Kernel, f.PC, f.Opcode, f.Detail)
}

// NonCoherentHostLoadReport is the result of [AuditNonCoherentHostLoad].
type NonCoherentHostLoadReport struct {
	Function string
	Pass     bool
	Findings []NonCoherentHostLoadFinding
}

// AuditNonCoherentHostLoad flags LDG.E*.CONSTANT non-coherent constant-cache
// loads on global pointers.
func AuditNonCoherentHostLoad(fn *Function) NonCoherentHostLoadReport {
	rep := NonCoherentHostLoadReport{Pass: true}
	if fn == nil {
		return rep
	}
	rep.Function = fn.Name
	for _, inst := range fn.Instructions {
		if !isNonCoherentGlobalLoad(inst.Opcode) {
			continue
		}
		rep.Findings = append(rep.Findings, NonCoherentHostLoadFinding{
			Kernel: fn.Name,
			PC:     inst.Address,
			Opcode: inst.Opcode,
			Detail: "non-coherent constant-cache load on global pointer may observe stale host/device writes",
		})
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}

func isNonCoherentGlobalLoad(opcode string) bool {
	parts := strings.Split(strings.ToUpper(strings.TrimSpace(opcode)), ".")
	if len(parts) < 3 || parts[0] != "LDG" {
		return false
	}
	var hasE, hasConstant bool
	for _, mod := range parts[1:] {
		if mod == "E" {
			hasE = true
		} else if mod == "CONSTANT" {
			hasConstant = true
		}
	}
	return hasE && hasConstant
}

// UnusedCTAIDFinding describes a multi-dimensional grid launch dimension whose
// corresponding SR_CTAID special register is never read in SASS.
type UnusedCTAIDFinding struct {
	Kernel string
	Dim    string // "Y" or "Z"
	Grid   [3]uint32
	Detail string
}

// String formats f as a single-line go vet-style diagnostic.
func (f UnusedCTAIDFinding) String() string {
	return fmt.Sprintf("%s:0x0: unused-ctaid-%s: %s", f.Kernel, strings.ToLower(f.Dim), f.Detail)
}

// UnusedCTAIDReport is the result of [AuditUnusedCTAIDDim].
type UnusedCTAIDReport struct {
	Function string
	Grid     [3]uint32
	Pass     bool
	Findings []UnusedCTAIDFinding
}

// AuditUnusedCTAIDDim flags launches with gridDim.y > 1 (or gridDim.z > 1)
// where the corresponding SR_CTAID.Y (or SR_CTAID.Z) register is absent in SASS.
func AuditUnusedCTAIDDim(fn *Function, grid [3]uint32) UnusedCTAIDReport {
	rep := UnusedCTAIDReport{Grid: grid, Pass: true}
	if fn == nil {
		return rep
	}
	rep.Function = fn.Name
	var hasY, hasZ bool
	for _, inst := range fn.Instructions {
		if strings.Contains(inst.Operands, "SR_CTAID.Y") {
			hasY = true
		}
		if strings.Contains(inst.Operands, "SR_CTAID.Z") {
			hasZ = true
		}
	}
	if grid[1] > 1 && !hasY {
		rep.Findings = append(rep.Findings, UnusedCTAIDFinding{
			Kernel: fn.Name,
			Dim:    "Y",
			Grid:   grid,
			Detail: fmt.Sprintf("gridDim.y=%d (>1) but SR_CTAID.Y is absent in SASS", grid[1]),
		})
	}
	if grid[2] > 1 && !hasZ {
		rep.Findings = append(rep.Findings, UnusedCTAIDFinding{
			Kernel: fn.Name,
			Dim:    "Z",
			Grid:   grid,
			Detail: fmt.Sprintf("gridDim.z=%d (>1) but SR_CTAID.Z is absent in SASS", grid[2]),
		})
	}
	rep.Pass = len(rep.Findings) == 0
	return rep
}
