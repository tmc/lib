package cudahotswap

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudaptx"
)

// A Contract lists the effects a kernel assumes of its launch arguments.
// CheckABI compares parameter types; a contract states what the instructions
// require of the values bound to them, which the types cannot show: a u64
// parameter read with ld.global.v4.f32 needs a 16-byte aligned address, and
// an aligned allocation does not imply an aligned sub-slice of it.
type Contract struct {
	Kernel    string
	Alignment []AlignmentClause
}

// An AlignmentClause requires the device address bound to parameter Param to
// be a multiple of Bytes. Derived reports that the clause was read from the
// kernel's PTX instructions rather than declared by the generator.
type AlignmentClause struct {
	Param   int
	Bytes   int
	Derived bool
}

// ContractError reports a launch argument that violates a contract clause.
type ContractError struct {
	Kernel string
	Clause AlignmentClause
	Arg    driver.DevicePtr
}

func (e *ContractError) Error() string {
	src := "declared"
	if e.Clause.Derived {
		src = "derived"
	}
	return fmt.Sprintf("cudahotswap: %s: parameter %d address 0x%x is not %d-byte aligned (%s alignment clause)", e.Kernel, e.Clause.Param, uint64(e.Arg), e.Clause.Bytes, src)
}

// DeriveContract reads the alignment each pointer parameter of entry needs
// from the global memory accesses in ptx. It follows a parameter's value
// through mov, cvta.to.global, add, sub and mad into the address operands of
// ld, st and cp.async, and requires the widest access reached. A constant
// offset c reduces a w-byte requirement to gcd(w, c), which every valid base
// satisfies. Register offsets are assumed to preserve the access width;
// addresses loaded from memory are not followed and yield no clause.
func DeriveContract(ptx, entry string) (Contract, error) {
	m, err := cudaptx.ParseString(ptx)
	if err != nil {
		return Contract{}, fmt.Errorf("derive contract: %w", err)
	}
	k := m.Kernel(entry)
	if k == nil || !k.Entry {
		return Contract{}, fmt.Errorf("derive contract: entry %q not found", entry)
	}
	param := make(map[string]int, len(k.Params))
	for i, p := range k.Params {
		param[p.Name] = i
	}
	regs := make(map[string]paramOrigin)
	need := make(map[int]int)
	access := func(addr string, width int) {
		base, off, ok := parseAddress(addr)
		if !ok || width <= 1 {
			return
		}
		o, ok := regs[base]
		if !ok {
			return
		}
		if b := alignmentOf(width, o.off+off); b > need[o.param] {
			need[o.param] = b
		}
	}
	for _, inst := range k.Instructions {
		ops := cudaptx.SplitOperands(inst.Operands)
		tok := strings.Split(inst.Opcode, ".")
		var def string
		if len(ops) > 0 && strings.HasPrefix(ops[0], "%") && inst.Mnemonic != "st" && inst.Mnemonic != "cp" {
			def = ops[0]
		}
		switch {
		case inst.Mnemonic == "ld" && hasToken(tok, "param") && len(ops) == 2:
			if name := strings.Trim(ops[1], "[] "); name != "" {
				if i, ok := param[name]; ok {
					regs[def] = paramOrigin{param: i}
					continue
				}
			}
		case (inst.Mnemonic == "mov" || inst.Mnemonic == "cvta" && hasToken(tok, "global")) && len(ops) == 2:
			if o, ok := regs[ops[1]]; ok {
				regs[def] = o
				continue
			}
		case (inst.Mnemonic == "add" || inst.Mnemonic == "sub") && len(ops) == 3:
			if o, ok := traceSum(regs, ops[1], ops[2], inst.Mnemonic == "sub"); ok {
				regs[def] = o
				continue
			}
		case inst.Mnemonic == "mad" && len(ops) == 4:
			if o, ok := regs[ops[3]]; ok {
				if _, a := regs[ops[1]]; !a {
					if _, b := regs[ops[2]]; !b {
						regs[def] = o
						continue
					}
				}
			}
		case (inst.Mnemonic == "ld" || inst.Mnemonic == "st") && isGlobalOrGeneric(tok) && len(ops) == 2:
			addr := ops[1]
			if inst.Mnemonic == "st" {
				addr = ops[0]
			}
			access(addr, accessWidth(tok))
		case inst.Mnemonic == "cp" && len(tok) > 1 && tok[1] == "async" && len(ops) >= 3:
			if i := globalOperand(tok); i >= 0 && i < 2 {
				width := 16
				if !hasToken(tok, "bulk") {
					n, err := strconv.Atoi(ops[2])
					if err != nil {
						continue
					}
					width = n
				}
				access(ops[i], width)
			}
		}
		if def != "" {
			delete(regs, def)
		}
	}
	c := Contract{Kernel: entry}
	for i := range k.Params {
		if b := need[i]; b > 1 {
			c.Alignment = append(c.Alignment, AlignmentClause{Param: i, Bytes: b, Derived: true})
		}
	}
	return c, nil
}

// CheckContract refuses args that violate c. A clause on a parameter bound to
// a value that is not a device address is refused too: the check cannot
// establish it. An empty device slice packs as a null pointer and passes.
func CheckContract(c Contract, args []any) error {
	for _, cl := range c.Alignment {
		if cl.Param < 0 || cl.Param >= len(args) || cl.Bytes <= 0 {
			return fmt.Errorf("cudahotswap: %s: alignment clause for parameter %d outside %d arguments", c.Kernel, cl.Param, len(args))
		}
		var p driver.DevicePtr
		switch a := args[cl.Param].(type) {
		case cudalaunch.DevicePtrProvider:
			p = a.Ptr()
			if s, ok := a.(cudalaunch.DeviceSlice); ok && s.Len() == 0 {
				p = 0
			}
		case driver.DevicePtr:
			p = a
		case uint64:
			p = driver.DevicePtr(a)
		case uintptr:
			p = driver.DevicePtr(a)
		default:
			return fmt.Errorf("cudahotswap: %s: parameter %d bound to %T, not a device address", c.Kernel, cl.Param, a)
		}
		if uint64(p)%uint64(cl.Bytes) != 0 {
			return &ContractError{Kernel: c.Kernel, Clause: cl, Arg: p}
		}
	}
	return nil
}

// paramOrigin records that a register holds parameter param plus off bytes.
type paramOrigin struct {
	param int
	off   int64
}

// traceSum traces a+b or a-b when exactly one term is a traced address.
// A constant term moves the offset; a register term is assumed aligned.
func traceSum(regs map[string]paramOrigin, a, b string, sub bool) (paramOrigin, bool) {
	oa, aok := regs[a]
	_, bok := regs[b]
	if !aok && !sub {
		oa, aok = regs[b]
		a, b = b, a
		bok = false
	}
	if !aok || bok {
		return oa, false
	}
	if n, err := strconv.ParseInt(b, 0, 64); err == nil {
		if sub {
			n = -n
		}
		oa.off += n
	}
	return oa, true
}

// parseAddress splits "[%rd4]", "[%rd4+16]" or "[%rd4+-8]".
func parseAddress(s string) (reg string, off int64, ok bool) {
	s = strings.TrimSpace(s)
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return "", 0, false
	}
	s = strings.TrimSpace(s[1 : len(s)-1])
	if i := strings.IndexByte(s, '+'); i >= 0 {
		n, err := strconv.ParseInt(strings.TrimSpace(s[i+1:]), 0, 64)
		if err != nil {
			return "", 0, false
		}
		reg, off = strings.TrimSpace(s[:i]), n
	} else {
		reg = s
	}
	return reg, off, strings.HasPrefix(reg, "%")
}

// alignmentOf returns the largest power of two dividing both width and off.
func alignmentOf(width int, off int64) int {
	if off < 0 {
		off = -off
	}
	b := width & -width
	for off != 0 && off%int64(b) != 0 {
		b /= 2
	}
	return b
}

func hasToken(tok []string, s string) bool {
	for _, t := range tok {
		if t == s {
			return true
		}
	}
	return false
}

// isGlobalOrGeneric reports whether an ld or st opcode addresses global or
// generic memory; generic addresses may name global memory.
func isGlobalOrGeneric(tok []string) bool {
	for _, t := range tok[1:] {
		switch t {
		case "global":
			return true
		case "shared", "local", "const", "param", "tex":
			return false
		}
		if strings.HasPrefix(t, "shared::") || strings.HasPrefix(t, "param::") {
			return false
		}
	}
	return true
}

// accessWidth returns the bytes one thread moves for an ld or st opcode.
func accessWidth(tok []string) int {
	n, size := 1, 0
	for _, t := range tok[1:] {
		switch t {
		case "v2":
			n = 2
		case "v4":
			n = 4
		case "v8":
			n = 8
		default:
			if s := ptxScalarBytes(t); s > 0 {
				size = s
			}
		}
	}
	return n * size
}

func ptxScalarBytes(t string) int {
	switch t {
	case "b8", "u8", "s8":
		return 1
	case "b16", "u16", "s16", "f16", "bf16":
		return 2
	case "b32", "u32", "s32", "f32", "f16x2", "bf16x2", "tf32":
		return 4
	case "b64", "u64", "s64", "f64":
		return 8
	case "b128":
		return 16
	}
	return 0
}

// globalOperand returns the operand index of the global address in a
// cp.async opcode. State spaces appear in the opcode in operand order:
// cp.async.ca.shared.global copies [shared], [global].
func globalOperand(tok []string) int {
	i := 0
	for _, t := range tok[2:] {
		switch {
		case t == "global":
			return i
		case t == "shared" || strings.HasPrefix(t, "shared::"):
			i++
		}
	}
	return -1
}
