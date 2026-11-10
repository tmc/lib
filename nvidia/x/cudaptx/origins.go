package cudaptx

import (
	"fmt"
	"strconv"
	"strings"
)

// An Access is one global or generic memory access in a kernel, with the
// parameter its address was computed from.
type Access struct {
	Inst  int    // index into Kernel.Instructions
	Space string // "global" or "generic"
	Width int    // bytes one thread moves
	Read  bool
	Write bool

	// Param is the index into Kernel.Params of the parameter the address
	// is computed from, or -1 if it reaches none: a pointer loaded from
	// memory, or one that merges two parameters.
	Param int

	// The address is the parameter's value plus Offset plus some multiple
	// of Stride. Stride is 0 when the offset is the same on every path,
	// and positive when paths or loop iterations add different constants.
	Offset, Stride int64

	// Reached says whether the address is the parameter plus constants
	// only (Exact), or also adds a register (Assumed), whose value the
	// analysis does not know and assumes keeps the access aligned.
	Reached Reach
}

// A Reach says how an [Access] address was derived from its parameter.
type Reach int

const (
	Exact Reach = iota + 1
	Assumed
)

func (r Reach) String() string {
	switch r {
	case Exact:
		return "exact"
	case Assumed:
		return "assumed"
	}
	return "none"
}

// Align returns the alignment the parameter's value needs for the access
// to be aligned to its width on every path: the largest power of two that
// divides the width, Offset and Stride. It is 0 for an access that reaches
// no parameter.
func (a Access) Align() int {
	if a.Param < 0 || a.Width < 1 {
		return 0
	}
	off := gcd(a.Offset, a.Stride)
	b := a.Width & -a.Width
	for off != 0 && off%int64(b) != 0 {
		b /= 2
	}
	return b
}

// AddressOrigins returns the global and generic memory accesses of k, in
// instruction order, each traced back to the kernel parameter its address
// is computed from.
//
// It follows a parameter's value from ld.param through mov, cvta.to.global,
// add, sub and mad into the address operands of ld, st, atom, red and
// cp.async, along every path of k's control flow graph. Where paths meet,
// the origins they carry merge: the same parameter at different offsets
// becomes a stride, and different parameters reach none. A loop is
// followed until its origins stop changing. A predicated definition merges
// with the value it may not replace. Adding a register to an address makes
// it [Assumed]. A pointer stored to memory and loaded back is not
// followed.
//
// Shared, local, constant and parameter-space accesses are not reported.
// It returns an error for a kernel with no body or an indirect branch.
func AddressOrigins(k *Kernel) ([]Access, error) {
	if k == nil || !k.Body {
		return nil, fmt.Errorf("cudaptx: address origins: no kernel body")
	}
	param := make(map[string]int, len(k.Params))
	for i, p := range k.Params {
		param[p.Name] = i
	}
	blocks, succ, err := flowGraph(k)
	if err != nil {
		return nil, fmt.Errorf("cudaptx: address origins of %s: %w", k.Name, err)
	}
	in := make([]originSet, len(blocks))
	done := make([]bool, len(blocks))
	in[0], done[0] = originSet{}, true
	for changed := true; changed; {
		changed = false
		for b, blk := range blocks {
			if !done[b] {
				continue
			}
			out := in[b].clone()
			for i := blk.start; i < blk.end; i++ {
				out.step(k.Instructions[i], param, nil)
			}
			for _, s := range succ[b] {
				if !done[s] {
					in[s], done[s], changed = out.clone(), true, true
					continue
				}
				if m := in[s].merge(out); !m.equal(in[s]) {
					in[s], changed = m, true
				}
			}
		}
	}
	var out []Access
	for b, blk := range blocks {
		if !done[b] {
			continue
		}
		s := in[b].clone()
		for i := blk.start; i < blk.end; i++ {
			s.step(k.Instructions[i], param, func(a Access) {
				a.Inst = i
				out = append(out, a)
			})
		}
	}
	sortAccesses(out)
	return out, nil
}

func sortAccesses(a []Access) {
	for i := 1; i < len(a); i++ {
		for j := i; j > 0 && a[j].Inst < a[j-1].Inst; j-- {
			a[j], a[j-1] = a[j-1], a[j]
		}
	}
}

// A block is the instructions [start, end) of a kernel.
type block struct{ start, end int }

// flowGraph splits k into basic blocks at labels and after branches, and
// returns each block's successors.
func flowGraph(k *Kernel) ([]block, [][]int, error) {
	n := len(k.Instructions)
	leader := make([]bool, n+1)
	leader[0] = true
	target := make(map[string]int, len(k.Labels))
	for _, l := range k.Labels {
		leader[l.Instruction] = true
		target[l.Name] = l.Instruction
	}
	for i, inst := range k.Instructions {
		switch inst.Mnemonic {
		case "brx":
			return nil, nil, fmt.Errorf("line %d: indirect branch %s", inst.Line, inst.Opcode)
		case "bra", "ret", "exit", "trap":
			leader[i+1] = true
		}
	}
	var blocks []block
	at := make(map[int]int)
	for i := 0; i < n; {
		j := i + 1
		for j < n && !leader[j] {
			j++
		}
		at[i] = len(blocks)
		blocks = append(blocks, block{i, j})
		i = j
	}
	succ := make([][]int, len(blocks))
	for b, blk := range blocks {
		last := k.Instructions[blk.end-1]
		guarded := last.Predicate != ""
		fall := true
		switch last.Mnemonic {
		case "bra":
			if t, ok := at[target[strings.TrimSpace(last.Operands)]]; ok {
				succ[b] = append(succ[b], t)
			}
			fall = guarded
		case "ret", "exit", "trap":
			fall = guarded
		}
		if fall && b+1 < len(blocks) {
			succ[b] = append(succ[b], b+1)
		}
	}
	return blocks, succ, nil
}

// An origin records that a register holds parameter param plus off plus a
// multiple of stride.
type origin struct {
	param       int
	off, stride int64
	assumed     bool
}

// merge returns the origin a register has when it may hold a or b, and
// false if no single parameter describes both.
func (a origin) merge(b origin) (origin, bool) {
	if a.param != b.param {
		return origin{}, false
	}
	d := a.off - b.off
	s := gcd(gcd(a.stride, b.stride), d)
	m := origin{param: a.param, off: a.off, stride: s, assumed: a.assumed || b.assumed}
	if s > 0 {
		m.off = (m.off%s + s) % s
	}
	return m, true
}

func gcd(a, b int64) int64 {
	if a < 0 {
		a = -a
	}
	if b < 0 {
		b = -b
	}
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// An originSet maps a register name to the parameter it holds.
type originSet map[string]origin

func (s originSet) clone() originSet {
	c := make(originSet, len(s))
	for r, o := range s {
		c[r] = o
	}
	return c
}

// merge returns the origins that hold on both s and t.
func (s originSet) merge(t originSet) originSet {
	m := make(originSet)
	for r, a := range s {
		if b, ok := t[r]; ok {
			if o, ok := a.merge(b); ok {
				m[r] = o
			}
		}
	}
	return m
}

func (s originSet) equal(t originSet) bool {
	if len(s) != len(t) {
		return false
	}
	for r, a := range s {
		if b, ok := t[r]; !ok || a != b {
			return false
		}
	}
	return true
}

// step applies inst to s, calling access for each global or generic memory
// access it makes, if access is not nil.
func (s originSet) step(inst Instruction, param map[string]int, access func(Access)) {
	ops := SplitOperands(inst.Operands)
	tok := strings.Split(inst.Opcode, ".")
	report := func(addr, sp string, width int, read, write bool) {
		if access == nil {
			return
		}
		a := Access{Space: sp, Width: width, Read: read, Write: write, Param: -1}
		if base, off, ok := parseAddress(addr); ok {
			if o, ok := s[base]; ok {
				a.Param, a.Offset, a.Stride, a.Reached = o.param, o.off+off, o.stride, Exact
				if o.assumed {
					a.Reached = Assumed
				}
				if a.Stride > 0 {
					a.Offset = (a.Offset%a.Stride + a.Stride) % a.Stride
				}
			}
		}
		access(a)
	}
	var def string
	var o origin
	traced := false
	switch m := inst.Mnemonic; {
	case m == "ld" && hasToken(tok, "param") && len(ops) == 2:
		if i, ok := param[strings.Trim(ops[1], "[] ")]; ok {
			o, traced = origin{param: i}, true
		}
	case (m == "mov" || m == "cvta" && hasToken(tok, "global")) && len(ops) == 2:
		o, traced = s[ops[1]]
	case (m == "add" || m == "sub") && len(ops) == 3:
		o, traced = s.sum(ops[1], ops[2], m == "sub")
	case m == "mad" && len(ops) == 4:
		if a, ok := s[ops[3]]; ok {
			_, x := s[ops[1]]
			_, y := s[ops[2]]
			if !x && !y {
				a.assumed = true
				o, traced = a, true
			}
		}
	case (m == "ld" || m == "st") && stateSpace(tok) != "" && len(ops) == 2:
		if m == "st" {
			report(ops[0], stateSpace(tok), accessWidth(tok), false, true)
		} else {
			report(ops[1], stateSpace(tok), accessWidth(tok), true, false)
		}
	case m == "atom" && stateSpace(tok) != "" && len(ops) >= 3:
		report(ops[1], stateSpace(tok), accessWidth(tok), true, true)
	case m == "red" && stateSpace(tok) != "" && len(ops) >= 2:
		report(ops[0], stateSpace(tok), accessWidth(tok), false, true)
	case m == "cp" && len(tok) > 1 && tok[1] == "async" && len(ops) >= 3:
		if i := globalOperand(tok); i == 0 || i == 1 {
			width := 16
			if !hasToken(tok, "bulk") {
				n, err := strconv.Atoi(ops[2])
				if err != nil {
					break
				}
				width = n
			}
			report(ops[i], "global", width, i == 1, i == 0)
		}
	}
	if len(ops) > 0 && inst.Mnemonic != "st" && inst.Mnemonic != "cp" && inst.Mnemonic != "red" {
		switch d := ops[0]; {
		case strings.HasPrefix(d, "%"):
			def = d
		case strings.HasPrefix(d, "{"):
			// A vector destination redefines each of its registers.
			for _, r := range SplitOperands(strings.Trim(d, "{}")) {
				delete(s, strings.TrimSpace(r))
			}
		}
	}
	if def == "" {
		return
	}
	switch {
	case !traced:
		delete(s, def)
	case inst.Predicate != "":
		// On the path where the guard is false the old value survives.
		if old, ok := s[def]; ok {
			if m, ok := old.merge(o); ok {
				s[def] = m
				break
			}
		}
		delete(s, def)
	default:
		s[def] = o
	}
}

// sum traces a+b or a-b when exactly one term is a traced address. A
// constant term moves the offset; a register term makes it assumed.
func (s originSet) sum(a, b string, sub bool) (origin, bool) {
	oa, aok := s[a]
	_, bok := s[b]
	if !aok && !sub {
		oa, aok = s[b]
		a, b = b, a
		bok = false
	}
	if !aok || bok {
		return origin{}, false
	}
	if n, err := strconv.ParseInt(b, 0, 64); err == nil {
		if sub {
			n = -n
		}
		oa.off += n
	} else {
		oa.assumed = true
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

func hasToken(tok []string, s string) bool {
	for _, t := range tok {
		if t == s {
			return true
		}
	}
	return false
}

// stateSpace returns "global" or "generic" for an ld, st, atom or red opcode
// that addresses that space, and "" for any other state space. A generic
// address may name global memory.
func stateSpace(tok []string) string {
	for _, t := range tok[1:] {
		switch t {
		case "global":
			return "global"
		case "shared", "local", "const", "param", "tex":
			return ""
		}
		if strings.HasPrefix(t, "shared::") || strings.HasPrefix(t, "param::") {
			return ""
		}
	}
	return "generic"
}

// accessWidth returns the bytes one thread moves for an ld, st, atom or
// red opcode.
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
			if s := scalarBytes(t); s > 0 {
				size = s
			}
		}
	}
	return n * size
}

func scalarBytes(t string) int {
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
