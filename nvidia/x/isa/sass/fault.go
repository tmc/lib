package sass

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// FieldLayout maps a kernel parameter ordinal to a Go struct field.
type FieldLayout struct {
	Ordinal int
	Name    string // e.g. "PagedKVArgs.BlockTable"
	GoType  string // e.g. "cuda.Slice[uint8]"
	Offset  int
	Size    int
}

// FaultSliceStep is one instruction in the backward address-formation slice
// from a faulting memory instruction.
type FaultSliceStep struct {
	PC          uint64
	Opcode      string
	Operands    string
	ParamOffset int // >= 0 if this instruction reads c[0x0][ParamOffset], else -1
}

// FaultDiagnosis is the host-only reconstruction of a recorded fault PC.
type FaultDiagnosis struct {
	FaultPC      uint64
	Instruction  Instruction
	AddrOperands []string
	Slice        []FaultSliceStep
	ParamOrdinal int // -1 if no parameter load was reached
	ParamOffset  int // -1 if no parameter load was reached
	Field        *FieldLayout
}

var (
	memBracketRE = regexp.MustCompile(`\[([^\]]+)\]`)
	cbankParamRE = regexp.MustCompile(`c\[0x0\]\[(0x[0-9a-fA-F]+|[0-9]+)\]`)
	regTokenRE   = regexp.MustCompile(`\b(UR|R)(\d+)\b`)
)

// DiagnoseFaultPC maps a recorded fault PC in fn to the faulting instruction,
// its address operands, the backward def-use slice of its address registers,
// and the Go struct field from layout via k (EIATTR_PARAM_CBANK and
// EIATTR_KPARAM_INFO).
//
// This is a host-only static analysis over a recorded fault PC; it does not
// execute code or read a live GPU fault.
func DiagnoseFaultPC(fn *Function, faultPC uint64, k elfinspect.Kernel, layout []FieldLayout) (*FaultDiagnosis, error) {
	if fn == nil {
		return nil, fmt.Errorf("cudasass: nil function")
	}
	if k.ParamBank == 0 {
		return nil, fmt.Errorf("cudasass: kernel %q has no parameter bank", k.Name)
	}
	faultIdx := -1
	for i := range fn.Instructions {
		if fn.Instructions[i].Address == faultPC {
			faultIdx = i
			break
		}
	}
	if faultIdx < 0 {
		return nil, fmt.Errorf("cudasass: fault PC %#x not found in %s", faultPC, fn.Name)
	}

	faultInst := fn.Instructions[faultIdx]
	matches := memBracketRE.FindAllStringSubmatch(faultInst.Operands, -1)
	if len(matches) == 0 {
		return nil, fmt.Errorf("cudasass: instruction at %#x (%s %s) has no memory address operand",
			faultPC, faultInst.Opcode, faultInst.Operands)
	}

	diag := &FaultDiagnosis{
		FaultPC:      faultPC,
		Instruction:  faultInst,
		ParamOrdinal: -1,
		ParamOffset:  -1,
	}
	tracked := make(map[Register]bool)
	for _, m := range matches {
		diag.AddrOperands = append(diag.AddrOperands, "["+m[1]+"]")
		for _, rm := range regTokenRE.FindAllStringSubmatch(m[1], -1) {
			num, _ := strconv.Atoi(rm[2])
			class := GPR
			if rm[1] == "UR" {
				class = UGPR
			}
			if (class == GPR && num != RZNum) || (class == UGPR && num != URZNum) {
				tracked[Register{Class: class, Num: num}] = true
			}
		}
	}

	// Backward def-use slice within fn.Instructions[0 : faultIdx].
	var revSlice []FaultSliceStep
	for i := faultIdx - 1; i >= 0 && len(tracked) > 0; i-- {
		inst := fn.Instructions[i]
		defs, uses, ok := DefsUses(inst)
		if !ok {
			continue
		}
		hit := false
		for _, d := range defs {
			if tracked[d] {
				hit = true
				break
			}
		}
		if !hit {
			continue
		}

		// Remove defined registers from tracked, add source registers.
		for _, d := range defs {
			delete(tracked, d)
		}
		for _, u := range uses {
			if (u.Class == GPR && u.Num != RZNum) || (u.Class == UGPR && u.Num != URZNum) {
				tracked[u] = true
			}
		}

		paramOff := -1
		if cm := cbankParamRE.FindStringSubmatch(inst.Operands); cm != nil {
			if v, err := strconv.ParseInt(cm[1], 0, 64); err == nil {
				paramOff = int(v)
				if diag.ParamOffset < 0 && paramOff >= k.ParamBank {
					diag.ParamOffset = paramOff
				}
			}
		}
		revSlice = append(revSlice, FaultSliceStep{
			PC:          inst.Address,
			Opcode:      inst.Opcode,
			Operands:    inst.Operands,
			ParamOffset: paramOff,
		})
	}

	// Reverse slice so it reads in forward program order.
	diag.Slice = make([]FaultSliceStep, len(revSlice))
	for i, s := range revSlice {
		diag.Slice[len(revSlice)-1-i] = s
	}

	// Match ParamOffset against k.Params using k.ParamBank.
	if diag.ParamOffset >= 0 {
		ord := matchParamOrdinal(diag.ParamOffset, k.ParamBank, k.Params)
		if ord >= 0 {
			diag.ParamOrdinal = ord
			for i := range layout {
				if layout[i].Ordinal == ord {
					f := layout[i]
					diag.Field = &f
					break
				}
			}
		}
	}

	return diag, nil
}

func matchParamOrdinal(cbankOff, paramBank int, params []elfinspect.Param) int {
	if cbankOff < paramBank {
		return -1
	}
	rel := cbankOff - paramBank
	for _, p := range params {
		if p.Offset == rel {
			return p.Ordinal
		}
	}
	return -1
}

// String formats a human-readable autopsy report.
func (d *FaultDiagnosis) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "Fault PC %#04x: %s %s (addr: %s)\n",
		d.FaultPC, d.Instruction.Opcode, d.Instruction.Operands, strings.Join(d.AddrOperands, ", "))
	for _, s := range d.Slice {
		fmt.Fprintf(&b, "  <- %#04x: %s %s\n", s.PC, s.Opcode, s.Operands)
	}
	if d.Field != nil {
		fmt.Fprintf(&b, "Struct field #%d: %s (%s)", d.Field.Ordinal, d.Field.Name, d.Field.GoType)
	} else if d.ParamOrdinal >= 0 {
		fmt.Fprintf(&b, "Kernel param #%d (offset %#x)", d.ParamOrdinal, d.ParamOffset)
	} else {
		b.WriteString("Struct field: unresolved")
	}
	return b.String()
}
