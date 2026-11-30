// Package ptxaddr reports local PTX address hazards for review.
package ptxaddr

import (
	"maps"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// Finding identifies an address operand whose safety was not established.
type Finding struct {
	Entry  string
	Line   int
	Reason string
}

// Check reports possible truncating arithmetic reaching a global address
// along modeled control-flow edges, and 16-byte accesses whose immediate address
// does not establish alignment. A lack of findings does not prove safety.
// Register values, symbol alignment, and launch bounds are not assumed.
func Check(source []byte) ([]Finding, error) {
	m, err := ptxast.Parse(source)
	if err != nil {
		return nil, err
	}
	var findings []Finding
	for _, declaration := range m.Decls {
		f, ok := declaration.(*ptxast.Func)
		if !ok || !f.Entry || f.Body == nil {
			continue
		}
		cfg := ptxpass.NewCFG(f)
		incoming := make([]map[string]bool, len(cfg.Blocks))
		incoming[0] = make(map[string]bool)
		queue := []*ptxpass.Block{cfg.Blocks[0]}
		for len(queue) != 0 {
			block := queue[0]
			queue = queue[1:]
			state := maps.Clone(incoming[block.Index])
			for _, in := range block.Instrs {
				transfer(state, in)
			}
			for _, next := range block.Succs {
				joined := incoming[next.Index]
				changed := joined == nil
				if changed {
					joined = make(map[string]bool)
					incoming[next.Index] = joined
				}
				for r := range state {
					if !joined[r] {
						joined[r] = true
						changed = true
					}
				}
				if changed {
					queue = append(queue, next)
				}
			}
		}
		for _, block := range cfg.Blocks {
			state := incoming[block.Index]
			if state == nil {
				continue
			}
			for _, in := range block.Instrs {
				for _, reason := range addressFindings(state, in) {
					findings = append(findings, Finding{f.Name, in.Line, reason})
				}
				transfer(state, in)
			}
		}
	}
	return findings, nil
}

func addressFindings(state map[string]bool, in *ptxast.Instr) []string {
	var result []string
	global := in.HasMod("global")
	copy16 := strings.HasPrefix(in.Opcode(), "cp.async.") && global &&
		len(in.Args) >= 3 && immediate(in.Args[2], 16)
	vector16 := (in.Mnemonic == "ld" || in.Mnemonic == "st") && global && in.HasMod("v4") &&
		(in.HasMod("u32") || in.HasMod("s32") || in.HasMod("b32") || in.HasMod("f32"))
	for i, operand := range in.Args {
		addr, ok := operand.(*ptxast.Addr)
		if !ok {
			continue
		}
		if vector16 || copy16 {
			n, known := addr.Base.(*ptxast.Imm)
			if !known || !aligned16(n, addr.Offset) {
				result = append(result, "16-byte alignment is unproved")
			}
		}
		if r, ok := addr.Base.(*ptxast.Reg); ok && global && (!copy16 || i == 1) && state[r.Name] {
			result = append(result, "possible 32-bit truncation in global address")
		}
	}
	return result
}

func transfer(state map[string]bool, in *ptxast.Instr) {
	switch in.Mnemonic {
	case "mov", "add", "sub", "mul", "mad", "shl", "shr", "cvt", "cvta", "and", "or", "xor", "selp":
	default:
		return
	}
	if len(in.Args) == 0 {
		return
	}
	dst, ok := in.Args[0].(*ptxast.Reg)
	if !ok {
		return
	}
	op := in.Opcode()
	suspect := op == "mul.lo.s32" || op == "mad.lo.s32" || op == "shl.b32"
	for _, src := range in.Args[1:] {
		if r, ok := src.(*ptxast.Reg); ok {
			suspect = suspect || state[r.Name]
		}
	}
	if suspect {
		state[dst.Name] = true
	} else if in.Guard == nil {
		delete(state, dst.Name)
	}
}

func immediate(operand ptxast.Operand, want uint64) bool {
	imm, ok := operand.(*ptxast.Imm)
	if !ok {
		return false
	}
	n, ok := imm.Uint()
	return ok && n == want
}

func aligned16(imm *ptxast.Imm, offset int64) bool {
	n, ok := imm.Uint()
	return ok && (n+uint64(offset))&15 == 0
}
