package ptxaddr

import (
	"fmt"
	"maps"
	"math/bits"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// maxAlign is the alignment, as a power of two, assumed for a pointer
// the host passes or the kernel loads: the base of a 16-byte access is
// the launcher's contract. Shift amounts saturate here.
const maxAlign = 8 // 256 bytes

// StrideReason is the Finding reason for a 16-byte access whose offset
// from its base pointer is a runtime value not known to be a multiple
// of 16, such as a stride parameter times the element size.
const StrideReason = "16-byte access offset depends on a runtime value"

// CheckStride reports 16-byte global accesses in the entries of source
// whose address is not provably a multiple of 16 even when every pointer,
// passed as a parameter or loaded, is taken as 256-byte aligned. Such an
// access is the subset of Check's unproved alignments that depends on
// runtime values beyond the pointers: a row stride times 4 bytes is
// 16-byte aligned only when the host ensures the stride is a multiple of
// 4. A 64-bit value that the entry multiplies is a scalar, not a pointer.
// Each Finding's reason starts with StrideReason.
func CheckStride(source []byte) ([]Finding, error) {
	m, err := ptxast.Parse(source)
	if err != nil {
		return nil, err
	}
	var findings []Finding
	for _, d := range m.Decls {
		if f, ok := d.(*ptxast.Func); ok && f.Entry && f.Body != nil {
			findings = append(findings, checkStride(f)...)
		}
	}
	return findings, nil
}

func checkStride(f *ptxast.Func) []Finding {
	cfg := ptxpass.NewCFG(f)
	// A 64-bit value that is multiplied is a scalar, such as an int64
	// stride, not a pointer.
	scalar := make(map[string]bool)
	for _, b := range cfg.Blocks {
		for _, in := range b.Instrs {
			if (in.Mnemonic == "mul" || in.Mnemonic == "mad") && !in.HasMod("hi") {
				for _, x := range in.Args[1:min(3, len(in.Args))] {
					if r, ok := x.(*ptxast.Reg); ok {
						scalar[r.Base()] = true
					}
				}
			}
		}
	}
	step := func(state map[string]int, in *ptxast.Instr) { alignStep(state, in, scalar) }
	incoming := make([]map[string]int, len(cfg.Blocks))
	incoming[0] = make(map[string]int)
	queue := []*ptxpass.Block{cfg.Blocks[0]}
	for len(queue) != 0 {
		block := queue[0]
		queue = queue[1:]
		state := maps.Clone(incoming[block.Index])
		for _, in := range block.Instrs {
			step(state, in)
		}
		for _, next := range block.Succs {
			joined := incoming[next.Index]
			changed := joined == nil
			if changed {
				joined = maps.Clone(state)
				incoming[next.Index] = joined
			} else {
				for r, a := range joined {
					b, ok := state[r]
					if !ok {
						b = 0
					}
					if b < a {
						joined[r] = b
						changed = true
					}
				}
			}
			if changed {
				queue = append(queue, next)
			}
		}
	}
	var findings []Finding
	for _, block := range cfg.Blocks {
		state := incoming[block.Index]
		if state == nil {
			continue
		}
		state = maps.Clone(state)
		for _, in := range block.Instrs {
			if a, ok := access16(state, in); ok && a < 4 {
				findings = append(findings, Finding{f.Name, in.Line,
					fmt.Sprintf("%s aligned to %d bytes", StrideReason, 1<<a)})
			}
			step(state, in)
		}
	}
	return findings
}

// access16 returns the alignment of the address of a 16-byte global
// access, if in is one.
func access16(state map[string]int, in *ptxast.Instr) (int, bool) {
	if !in.HasMod("global") {
		return 0, false
	}
	copy16 := strings.HasPrefix(in.Opcode(), "cp.async.") && len(in.Args) >= 3 && immediate(in.Args[2], 16)
	vector16 := (in.Mnemonic == "ld" || in.Mnemonic == "st") && in.HasMod("v4") &&
		(in.HasMod("u32") || in.HasMod("s32") || in.HasMod("b32") || in.HasMod("f32"))
	if !copy16 && !vector16 {
		return 0, false
	}
	i := 0 // ld: the source is Args[1]; st: the address is Args[0]
	switch {
	case copy16:
		i = 1
	case in.Mnemonic == "ld":
		i = 1
	}
	if i >= len(in.Args) {
		return 0, false
	}
	addr, ok := in.Args[i].(*ptxast.Addr)
	if !ok {
		return 0, false
	}
	a := operandAlign(state, addr.Base)
	if addr.Offset != 0 {
		a = min(a, trailing(uint64(addr.Offset)))
	}
	return a, true
}

// trailing returns the alignment of n as a power of two.
func trailing(n uint64) int {
	if n == 0 {
		return maxAlign
	}
	return min(bits.TrailingZeros64(n), maxAlign)
}

// operandAlign returns the alignment of x. An unknown register is a
// runtime value of alignment 1.
func operandAlign(state map[string]int, x ptxast.Operand) int {
	switch x := x.(type) {
	case *ptxast.Imm:
		if n, ok := x.Int(); ok {
			return trailing(uint64(n))
		}
	case *ptxast.Reg:
		if a, ok := state[x.Base()]; ok {
			return a
		}
	case *ptxast.Sym:
		return maxAlign // a symbol address: the base of an access
	}
	return 0
}

func alignStep(state map[string]int, in *ptxast.Instr, scalar map[string]bool) {
	if len(in.Args) == 0 {
		return
	}
	dst, ok := in.Args[0].(*ptxast.Reg)
	if !ok || in.Mnemonic == "st" || in.Mnemonic == "setp" {
		return
	}
	a := 0
	arg := func(i int) int {
		if i < len(in.Args) {
			return operandAlign(state, in.Args[i])
		}
		return 0
	}
	wide := in.HasMod("u64") || in.HasMod("s64") || in.HasMod("b64")
	switch in.Mnemonic {
	case "ld":
		// A loaded or passed 64-bit value is taken as a pointer whose
		// alignment the host guarantees. A 32-bit one is a scalar.
		if wide && !in.HasMod("v2") && !in.HasMod("v4") && !scalar[dst.Base()] {
			a = maxAlign
		}
	case "mov", "cvta":
		a = arg(1)
	case "cvt":
		a = arg(1)
	case "add", "sub", "or", "xor", "min", "max":
		a = min(arg(1), arg(2))
	case "selp":
		a = min(arg(1), arg(2))
	case "mul":
		if !in.HasMod("hi") {
			a = min(arg(1)+arg(2), maxAlign)
		}
	case "mad":
		if !in.HasMod("hi") {
			a = min(arg(1)+arg(2), arg(3), maxAlign)
		}
	case "shl":
		if len(in.Args) == 3 {
			if imm, ok := in.Args[2].(*ptxast.Imm); ok {
				if k, ok := imm.Uint(); ok {
					a = min(arg(1)+int(min(k, maxAlign)), maxAlign)
					break
				}
			}
			a = arg(1)
		}
	case "and":
		a = max(arg(1), arg(2))
	}
	if in.Guard != nil {
		if old, ok := state[dst.Base()]; ok {
			a = min(a, old)
		} else {
			a = 0
		}
	}
	state[dst.Base()] = a
}
