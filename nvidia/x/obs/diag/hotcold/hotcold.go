// Package hotcold measures what one SASS instruction costs by timing a
// kernel against a copy of itself with that instruction replaced by a NOP.
//
// [ColdPlan] builds the replacement: a NOP taken from the function's own
// padding, carrying the original's stall count, yield flag and wait mask but
// setting no scoreboard, so whatever waited on the original's result stops
// waiting. The replacement changes what the program computes, which is the
// point, so it cannot pass [sass.CheckMutation]'s semantic gates; it has
// its own, narrower ones instead.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch
// releases.
package hotcold

import (
	"bytes"
	"fmt"
	"strings"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/isa/sass"
)

// KeepStall, passed as stall to [ColdPlan], keeps the original's stall count.
const KeepStall = -1

// ColdPlan returns the plan that replaces the instruction at addr in fn with
// a NOP. If stall is [KeepStall] the NOP keeps the original's stall count;
// otherwise it gets stall, for experiments about the stall itself.
//
// It refuses an instruction that changes control flow, synchronizes, stores,
// or reads a timer, and an fn without a padding NOP to copy. fn must carry
// encodings (nvdisasm -hex) for sm_121a.
func ColdPlan(fn *sass.Function, addr uint64, stall int) (sass.MutationPlan, error) {
	var x, nop *sass.Instruction
	idx := -1
	for i := range fn.Instructions {
		in := &fn.Instructions[i]
		if in.Address == addr {
			x, idx = in, i
		}
		if nop == nil && in.Opcode == "NOP" && in.Predicate == "" && in.Encoding.Present() {
			nop = in
		}
	}
	if x == nil {
		return sass.MutationPlan{}, fmt.Errorf("cold plan: no instruction at %#x in %s", addr, fn.Name)
	}
	if nop == nil {
		return sass.MutationPlan{}, fmt.Errorf("cold plan: %s has no padding NOP to copy", fn.Name)
	}
	if why := unsafeToRemove(*x); why != "" {
		return sass.MutationPlan{}, fmt.Errorf("cold plan: %s at %#x %s", x.Opcode, addr, why)
	}
	c, err := sass.DecodeControl(x.Encoding, sass.SM121a)
	if err != nil {
		return sass.MutationPlan{}, fmt.Errorf("cold plan: %w", err)
	}
	cold := sass.ControlCode{
		Stall:        c.Stall,
		Yield:        c.Yield,
		WriteBarrier: sass.NoBarrier,
		ReadBarrier:  sass.NoBarrier,
		WaitMask:     c.WaitMask,
	}
	if stall != KeepStall {
		if stall < 0 || stall > 15 {
			return sass.MutationPlan{}, fmt.Errorf("cold plan: stall %d out of range", stall)
		}
		cold.Stall = uint8(stall)
	}
	after, err := sass.EncodeControl(nop.Encoding, cold, sass.SM121a)
	if err != nil {
		return sass.MutationPlan{}, fmt.Errorf("cold plan: %w", err)
	}
	return sass.MutationPlan{
		Function: fn.Name,
		Index:    idx,
		Address:  addr,
		FormFrom: x.Opcode,
		FormTo:   "NOP",
		Before:   x.Encoding,
		After:    after,
		Control:  cold,
	}, nil
}

// unsafeToRemove says why removing inst could hang, fault or desynchronize
// the kernel rather than only change its values, or "" if nothing does.
func unsafeToRemove(inst sass.Instruction) string {
	op := sass.BaseOpcode(inst.Opcode)
	switch op {
	case "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT", "KILL",
		"BSSY", "BSYNC", "WARPSYNC", "BAR", "BMOV", "DEPBAR", "MEMBAR", "ERRBAR", "CGAERRBAR",
		"SYNCS", "ARRIVES", "NANOSLEEP", "YIELD", "BPT":
		return "changes control flow or synchronizes"
	case "ST", "STG", "STS", "STL", "STAS", "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDAS":
		return "stores"
	case "S2R", "CS2R", "S2UR", "CS2UR":
		if strings.Contains(inst.Operands, "SR_CLOCK") || strings.Contains(inst.Operands, "SR_GLOBALTIMER") {
			return "reads a timer"
		}
	}
	if strings.HasPrefix(op, "UTMA") || strings.HasPrefix(op, "UBLKCP") || strings.HasPrefix(op, "LDGSTS") {
		return "starts an asynchronous copy"
	}
	return ""
}

// Variants returns the hot and cold images of cubin for plan. Both have every
// .nv.capmerc.* section stripped, so the device runs the text this package
// wrote rather than a mirror of it, and they differ in exactly the 16 bytes
// of the planned instruction. The cold image is returned as the patched
// image [sass.AuthorizeLoad] judges.
func Variants(cubin []byte, plan sass.MutationPlan) (hot []byte, cold sass.PatchedImage, err error) {
	hot, _, err = elfinspect.StripCapmerc(cubin)
	if err != nil {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: %w", err)
	}
	im, err := sass.OpenCubin(hot)
	if err != nil {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: %w", err)
	}
	cold, err = im.Apply(plan.Function, []sass.MutationPlan{plan})
	if err != nil {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: %w", err)
	}
	if err := cold.Loadable(); err != nil {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: %w", err)
	}
	if len(cold.Bytes) != len(hot) || len(cold.Patches) != 1 {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: cold image is not one patch of the hot one")
	}
	off := int(cold.Patches[0].FileOffset)
	if !bytes.Equal(hot[:off], cold.Bytes[:off]) || !bytes.Equal(hot[off+16:], cold.Bytes[off+16:]) || bytes.Equal(hot[off:off+16], cold.Bytes[off:off+16]) {
		return nil, sass.PatchedImage{}, fmt.Errorf("variants: hot and cold do not differ in exactly the instruction at file offset %#x", off)
	}
	return hot, cold, nil
}
