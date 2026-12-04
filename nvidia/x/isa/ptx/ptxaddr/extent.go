package ptxaddr

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxpass"
)

// Reasons for CheckExtent findings. A row-extent reason is followed by
// ": " and the parameter that holds the row width.
const (
	RowExtentReason = "column index of a C-wide row is not bounded by C"
	TileGuardReason = "ctaid-scaled store is guarded only by tile constants"
)

// CheckExtent reports two kinds of global access whose index is checked
// against something other than the extent it indexes.
//
// Row extent: a global load whose address is base + (r*C + j)*w, where C
// is a scalar parameter, and j depends on a loop counter or on loaded
// data, needs a guard that compares C with a runtime value. A comparison
// of C with a constant, such as C > 0, does not bound j. A j computed as
// x % C is bounded by C. Terms of the address scaled by C at a finer
// level, such as d in (r*C + j)*D + d, are not taken as j.
//
// Tile guard: a global store whose address has a %ctaid term, and which
// runs only under some guard, needs a guard that compares a value derived
// from its address index with a value derived from a parameter or from
// global memory. A guard such as tid < 16, or a parameter flag compared
// with a constant, bounds the tile and not the extent. A store with no
// guard at all is not reported.
//
// A guard of an access is the predicate of the access itself, or of a
// branch the access is control dependent on, directly or through other
// such branches. A branch whose outcomes both reach the access does not
// guard it. The direction of a comparison is not checked. A lack of
// findings does not prove safety.
func CheckExtent(source []byte) ([]Finding, error) {
	m, err := ptxast.Parse(source)
	if err != nil {
		return nil, err
	}
	var findings []Finding
	for _, d := range m.Decls {
		if f, ok := d.(*ptxast.Func); ok && f.Entry && f.Body != nil {
			findings = append(findings, newExtent(f).check()...)
		}
	}
	return findings, nil
}

// extent holds the per-function state of CheckExtent.
type extent struct {
	f       *ptxast.Func
	cfg     *ptxpass.CFG
	du      *ptxpass.DefUse
	blockOf map[*ptxast.Instr]int
	cd      [][]int       // cd[b]: branch blocks b is control dependent on
	guards  map[int][]int // closure of cd, by block
	slices  map[string]map[string]bool
	sums    map[string][]term
	params  map[string]string // register to the parameter it was loaded from
	ptrs    map[string]bool   // parameters converted to global addresses
}

func newExtent(f *ptxast.Func) *extent {
	e := &extent{
		f:       f,
		cfg:     ptxpass.NewCFG(f),
		du:      ptxpass.NewDefUse(f),
		blockOf: make(map[*ptxast.Instr]int),
		guards:  make(map[int][]int),
		slices:  make(map[string]map[string]bool),
		sums:    make(map[string][]term),
		params:  make(map[string]string),
		ptrs:    make(map[string]bool),
	}
	for _, b := range e.cfg.Blocks {
		for _, in := range b.Instrs {
			e.blockOf[in] = b.Index
		}
	}
	e.cd = controlDeps(e.cfg)
	e.loadParams()
	for _, in := range ptxast.Instrs(f.Body) {
		if in.Mnemonic == "cvta" && len(in.Args) == 2 {
			if p := e.paramOf(in.Args[1]); p != "" {
				e.ptrs[p] = true
			}
		}
	}
	return e
}

func (e *extent) check() []Finding {
	var findings []Finding
	for _, b := range e.cfg.Blocks {
		for _, in := range b.Instrs {
			if !in.HasMod("global") || in.Mnemonic != "ld" && in.Mnemonic != "st" {
				continue
			}
			i := 1 // ld: the address is Args[1]; st: Args[0]
			if in.Mnemonic == "st" {
				i = 0
			}
			if i >= len(in.Args) {
				continue
			}
			addr, ok := in.Args[i].(*ptxast.Addr)
			if !ok {
				continue
			}
			r, ok := addr.Base.(*ptxast.Reg)
			if !ok {
				continue
			}
			terms := e.terms(r.Name)
			if in.Mnemonic == "ld" {
				if c := e.rowExtent(in, terms); c != "" {
					findings = append(findings, Finding{e.f.Name, in.Line, RowExtentReason + ": " + c})
				}
			} else if e.tileOnly(in, r.Name, terms) {
				findings = append(findings, Finding{e.f.Name, in.Line, TileGuardReason})
			}
		}
	}
	return findings
}

// rowExtent returns the parameter C of the first row width that load in
// indexes without a guard, or "".
func (e *extent) rowExtent(in *ptxast.Instr, terms []term) string {
	var widths []string
	for _, t := range terms {
		if len(t) < 2 {
			continue
		}
		for _, x := range t {
			if isParam(x) && !slices.Contains(widths, x) {
				widths = append(widths, x)
			}
		}
	}
	slices.Sort(widths)
	for _, c := range widths {
		if e.unboundedColumn(terms, c) && !e.compared(in, c) {
			return strings.TrimPrefix(c, "param:")
		}
	}
	return ""
}

// unboundedColumn reports whether terms has the form r*C + j for the
// parameter c, with j a data-dependent value at the same scale as r*C.
func (e *extent) unboundedColumn(terms []term, c string) bool {
	for _, row := range terms {
		if !slices.Contains(row, c) {
			continue
		}
		scale := paramsOf(row, c)
		for _, j := range terms {
			if slices.Contains(j, c) || !slices.Equal(paramsOf(j, ""), scale) {
				continue
			}
			for _, x := range j {
				if !isParam(x) && e.dataDependent(x) && !e.remBy(x, c) && !e.pointer(x) {
					return true
				}
			}
		}
	}
	return false
}

// compared reports whether a guard of in compares the parameter c with
// a value that is not a constant.
func (e *extent) compared(in *ptxast.Instr, c string) bool {
	for _, cmp := range e.compares(in) {
		a, b := cmp.Args[1], cmp.Args[2]
		for _, p := range [][2]ptxast.Operand{{a, b}, {b, a}} {
			if e.paramOf(p[0]) == c {
				if _, imm := p[1].(*ptxast.Imm); !imm && e.paramOf(p[1]) != c {
					return true
				}
			}
		}
	}
	return false
}

// tileOnly reports whether store in, at address register addr, is
// ctaid-scaled and guarded, with no guard that compares its index with
// a runtime extent.
func (e *extent) tileOnly(in *ptxast.Instr, addr string, terms []term) bool {
	scaled := false
	for _, t := range terms {
		for _, x := range t {
			scaled = scaled || strings.HasPrefix(x, "%ctaid")
		}
	}
	if !scaled {
		return false
	}
	cmps := e.compares(in)
	if len(cmps) == 0 {
		return false
	}
	index := e.slice(addr)
	for _, cmp := range cmps {
		a, b := cmp.Args[1], cmp.Args[2]
		for _, p := range [][2]ptxast.Operand{{a, b}, {b, a}} {
			if e.related(p[0], index) && e.extentValue(p[1]) {
				return false
			}
		}
	}
	return true
}

// related reports whether operand x shares a varying value with index,
// the backward slice of an address.
func (e *extent) related(x ptxast.Operand, index map[string]bool) bool {
	r, ok := x.(*ptxast.Reg)
	if !ok {
		return false
	}
	for v := range e.slice(r.Name) {
		if index[v] && varying(v) {
			return true
		}
	}
	return false
}

// extentValue reports whether operand x is derived from a parameter or
// from memory.
func (e *extent) extentValue(x ptxast.Operand) bool {
	r, ok := x.(*ptxast.Reg)
	if !ok {
		return false
	}
	for v := range e.slice(r.Name) {
		if strings.HasPrefix(v, "param:") || strings.HasPrefix(v, "load:") {
			return true
		}
	}
	return false
}

// varying reports whether slice element v differs between threads or
// blocks: a thread or block index, a loaded value, or a register written
// more than once.
func varying(v string) bool {
	for _, p := range []string{"%tid", "%ctaid", "%laneid", "%warpid", "%clusterid", "%cluster_ctaid", "load:", "multi:"} {
		if strings.HasPrefix(v, p) {
			return true
		}
	}
	return false
}

// compares returns the setp instructions whose predicates guard in.
func (e *extent) compares(in *ptxast.Instr) []*ptxast.Instr {
	preds := e.branchPreds(e.blockOf[in])
	if in.Guard != nil {
		preds = append(preds, in.Guard.Pred)
	}
	var out []*ptxast.Instr
	seen := make(map[string]bool)
	for len(preds) != 0 {
		p := preds[len(preds)-1]
		preds = preds[:len(preds)-1]
		if seen[p] {
			continue
		}
		seen[p] = true
		defs := e.du.Defs[p]
		for _, d := range defs {
			if len(defs) > 1 {
				// The branches that choose which write reaches the use
				// are part of the predicate's value.
				preds = append(preds, e.branchPreds(e.blockOf[d])...)
			}
			switch d.Mnemonic {
			case "setp":
				if len(d.Args) >= 3 && !slices.Contains(out, d) {
					out = append(out, d)
				}
				for _, x := range d.Args[min(3, len(d.Args)):] {
					preds = appendRegs(preds, x)
				}
			case "and", "or", "xor", "not", "mov":
				for _, x := range d.Args[1:] {
					preds = appendRegs(preds, x)
				}
			}
		}
	}
	return out
}

// branchPreds returns the predicates of the branches that block b is
// control dependent on.
func (e *extent) branchPreds(b int) []string {
	var preds []string
	for _, g := range e.guardBlocks(b) {
		instrs := e.cfg.Blocks[g].Instrs
		if last := instrs[len(instrs)-1]; last.Guard != nil {
			preds = append(preds, last.Guard.Pred)
		}
	}
	return preds
}

func appendRegs(list []string, x ptxast.Operand) []string {
	if n, ok := x.(*ptxast.Not); ok {
		x = n.X
	}
	if r, ok := x.(*ptxast.Reg); ok {
		list = append(list, r.Base())
	}
	return list
}

// guardBlocks returns the branch blocks that block b is control
// dependent on, directly or transitively.
func (e *extent) guardBlocks(b int) []int {
	if g, ok := e.guards[b]; ok {
		return g
	}
	var out []int
	seen := map[int]bool{b: true}
	work := []int{b}
	for len(work) != 0 {
		x := work[len(work)-1]
		work = work[:len(work)-1]
		for _, d := range e.cd[x] {
			if !seen[d] {
				seen[d] = true
				out = append(out, d)
				work = append(work, d)
			}
		}
	}
	slices.Sort(out)
	e.guards[b] = out
	return out
}

// controlDeps returns, for each block, the blocks ending in a branch
// that decides whether it runs: b is control dependent on d when b
// post-dominates a successor of d but does not strictly post-dominate d.
func controlDeps(g *ptxpass.CFG) [][]int {
	n := len(g.Blocks)
	ipdom := postDominators(g)
	cd := make([][]int, n)
	for _, d := range g.Blocks {
		if len(d.Succs) < 2 {
			continue
		}
		for _, x := range d.Succs {
			for r := x.Index; r != ipdom[d.Index] && r >= 0 && r < n; r = ipdom[r] {
				if !slices.Contains(cd[r], d.Index) {
					cd[r] = append(cd[r], d.Index)
				}
				if r == ipdom[r] {
					break
				}
			}
		}
	}
	return cd
}

// postDominators returns the immediate post-dominator of each block: n
// for the virtual exit that follows every block without successors, and
// -1 for a block that reaches no exit. It is the iterative algorithm of
// Cooper, Harvey and Kennedy on the reversed graph.
func postDominators(g *ptxpass.CFG) []int {
	n := len(g.Blocks)
	exit := n
	// Reverse post-order of the reversed graph, from the exit.
	order := make([]int, 0, n+1)
	seen := make([]bool, n+1)
	var visit func(int)
	visit = func(b int) {
		seen[b] = true
		var preds []*ptxpass.Block
		if b == exit {
			for _, x := range g.Blocks {
				if len(x.Succs) == 0 {
					preds = append(preds, x)
				}
			}
		} else {
			preds = g.Blocks[b].Preds
		}
		for _, p := range preds {
			if !seen[p.Index] {
				visit(p.Index)
			}
		}
		order = append(order, b)
	}
	visit(exit)
	slices.Reverse(order)
	rank := make([]int, n+1)
	for i := range rank {
		rank[i] = -1
	}
	for i, b := range order {
		rank[b] = i
	}
	ipdom := make([]int, n+1)
	for i := range ipdom {
		ipdom[i] = -1
	}
	ipdom[exit] = exit
	intersect := func(a, b int) int {
		for a != b {
			for rank[a] > rank[b] {
				a = ipdom[a]
			}
			for rank[b] > rank[a] {
				b = ipdom[b]
			}
		}
		return a
	}
	for changed := true; changed; {
		changed = false
		for _, b := range order[1:] {
			var succs []int
			if len(g.Blocks[b].Succs) == 0 {
				succs = []int{exit}
			}
			for _, s := range g.Blocks[b].Succs {
				succs = append(succs, s.Index)
			}
			idom := -1
			for _, s := range succs {
				if ipdom[s] == -1 {
					continue
				}
				if idom == -1 {
					idom = s
				} else {
					idom = intersect(s, idom)
				}
			}
			if idom != -1 && ipdom[b] != idom {
				ipdom[b] = idom
				changed = true
			}
		}
	}
	return ipdom[:n]
}

// A term is a product of factors, sorted: parameters ("param:" and the
// parameter), special registers ("%ctaid.x") and opaque registers.
// Constant factors are dropped.
type term []string

const maxTerms = 64

// terms returns the address register r as a sum of products, following
// registers written once through moves, conversions, additions and
// multiplications. A register met again while it is being expanded is
// an opaque factor.
func (e *extent) terms(r string) []term {
	if t, ok := e.sums[r]; ok {
		return t
	}
	e.sums[r] = []term{{r}}
	t := e.expand(r)
	e.sums[r] = t
	return t
}

func (e *extent) expand(r string) []term {
	if ptx.IsSpecialRegister(strings.SplitN(r, ".", 2)[0]) {
		return []term{{r}}
	}
	if p, ok := e.params[r]; ok {
		return []term{{p}}
	}
	defs := e.du.Defs[r]
	if len(defs) != 1 || defs[0].Guard != nil {
		return []term{{r}}
	}
	in := defs[0]
	arg := func(i int) []term {
		switch x := operand(in, i).(type) {
		case *ptxast.Reg:
			return e.terms(x.Name)
		case *ptxast.Imm:
			return nil
		}
		return []term{{r}}
	}
	_, imm2 := operand(in, 2).(*ptxast.Imm)
	_, imm1 := operand(in, 1).(*ptxast.Imm)
	switch in.Mnemonic {
	case "mov", "cvt", "cvta":
		return arg(1)
	case "add", "sub":
		return sum(arg(1), arg(2))
	case "shl":
		if imm2 {
			return arg(1)
		}
	case "mul":
		if in.HasMod("hi") {
			break
		}
		switch {
		case imm2:
			return arg(1)
		case imm1:
			return arg(2)
		}
		return product(arg(1), arg(2))
	case "mad":
		if in.HasMod("hi") {
			break
		}
		switch {
		case imm2:
			return sum(arg(1), arg(3))
		case imm1:
			return sum(arg(2), arg(3))
		}
		return sum(product(arg(1), arg(2)), arg(3))
	}
	return []term{{r}}
}

func operand(in *ptxast.Instr, i int) ptxast.Operand {
	if i < len(in.Args) {
		return in.Args[i]
	}
	return nil
}

func sum(a, b []term) []term {
	out := append(slices.Clip(a), b...)
	return out[:min(len(out), maxTerms)]
}

func product(a, b []term) []term {
	var out []term
	for _, x := range a {
		for _, y := range b {
			if len(out) == maxTerms {
				return out
			}
			t := append(slices.Clone(x), y...)
			slices.Sort(t)
			out = append(out, t)
		}
	}
	return out
}

func isParam(x string) bool { return strings.HasPrefix(x, "param:") }

// paramsOf returns the parameters of t other than except, sorted and
// without repeats.
func paramsOf(t term, except string) []string {
	var out []string
	for _, x := range t {
		if isParam(x) && x != except {
			out = append(out, x)
		}
	}
	return slices.Compact(out)
}

// dataDependent reports whether the opaque factor x depends on loaded
// data or on a register written more than once, such as a loop counter.
func (e *extent) dataDependent(x string) bool {
	if strings.HasPrefix(x, "%") && ptx.IsSpecialRegister(strings.SplitN(x, ".", 2)[0]) {
		return false
	}
	for v := range e.slice(x) {
		if strings.HasPrefix(v, "load:") || strings.HasPrefix(v, "multi:") {
			return true
		}
	}
	return false
}

// pointer reports whether the opaque factor x is computed from a pointer
// parameter, as a pointer a loop advances is: it is the address base,
// not a column index.
func (e *extent) pointer(x string) bool {
	for v := range e.slice(x) {
		if e.ptrs[v] {
			return true
		}
	}
	return false
}

// remBy reports whether register x is written once, as y % C for the
// parameter c.
func (e *extent) remBy(x, c string) bool {
	defs := e.du.Defs[x]
	return len(defs) == 1 && defs[0].Mnemonic == "rem" && len(defs[0].Args) == 3 &&
		e.paramOf(defs[0].Args[2]) == c
}

// paramOf returns the parameter that operand x holds, after moves and
// conversions, or "".
func (e *extent) paramOf(x ptxast.Operand) string {
	r, ok := x.(*ptxast.Reg)
	for depth := 0; ok && depth < 16; depth++ {
		if p, found := e.params[r.Name]; found {
			return p
		}
		defs := e.du.Defs[r.Name]
		if len(defs) != 1 || defs[0].Guard != nil || len(defs[0].Args) != 2 {
			return ""
		}
		switch defs[0].Mnemonic {
		case "mov", "cvt":
			r, ok = defs[0].Args[1].(*ptxast.Reg)
		default:
			return ""
		}
	}
	return ""
}

// loadParams records the registers each ld.param writes, unguarded and
// only once, under the parameter and byte offset they hold. A parameter
// addressed through a register that holds the parameter's address, as
// in a kernel taking a struct, is named by that address.
func (e *extent) loadParams() {
	for _, in := range ptxast.Instrs(e.f.Body) {
		if in.Mnemonic != "ld" || !in.HasMod("param") || in.Guard != nil || len(in.Args) != 2 {
			continue
		}
		addr, ok := in.Args[1].(*ptxast.Addr)
		if !ok {
			continue
		}
		var name string
		switch b := addr.Base.(type) {
		case *ptxast.Sym:
			name = paramName(b.Name, b.Offset+addr.Offset)
		case *ptxast.Reg:
			defs := e.du.Defs[b.Name]
			if len(defs) != 1 || defs[0].Mnemonic != "mov" || len(defs[0].Args) != 2 {
				continue
			}
			s, ok := defs[0].Args[1].(*ptxast.Sym)
			if !ok {
				continue
			}
			name = paramName(s.Name, s.Offset+addr.Offset)
		default:
			continue
		}
		dsts := []ptxast.Operand{in.Args[0]}
		if v, ok := in.Args[0].(*ptxast.Vec); ok {
			dsts = v.Elems
		}
		for i, d := range dsts {
			r, ok := d.(*ptxast.Reg)
			if !ok || len(e.du.Defs[r.Name]) != 1 {
				continue
			}
			key := "param:" + name
			if len(dsts) > 1 {
				key = fmt.Sprintf("%s.%d", key, i)
			}
			e.params[r.Name] = key
		}
	}
}

// paramName names the parameter at byte offset off of sym.
func paramName(sym string, off int64) string {
	if off == 0 {
		return sym
	}
	return sym + "+" + strconv.FormatInt(off, 10)
}

// slice returns the backward slice of register r: the parameters
// ("param:"), loads ("load:"), registers written more than once
// ("multi:"), special registers, and registers it is computed from.
func (e *extent) slice(r string) map[string]bool {
	if s, ok := e.slices[r]; ok {
		return s
	}
	s := make(map[string]bool)
	work := []string{r}
	for len(work) != 0 {
		x := work[len(work)-1]
		work = work[:len(work)-1]
		if s[x] {
			continue
		}
		s[x] = true
		if ptx.IsSpecialRegister(strings.SplitN(x, ".", 2)[0]) {
			continue
		}
		if p, ok := e.params[x]; ok {
			s[p] = true
			continue
		}
		defs := e.du.Defs[x]
		if len(defs) > 1 {
			s["multi:"+x] = true
		}
		for _, d := range defs {
			if d.Mnemonic == "ld" || d.Mnemonic == "ldu" || d.Mnemonic == "atom" {
				if d.HasMod("param") {
					s["param:?"] = true
				} else {
					s["load:"+x] = true
				}
				continue
			}
			for _, a := range d.Args[1:] {
				ptxast.Regs(a, func(y *ptxast.Reg) {
					if ptx.IsSpecialRegister(y.Base()) {
						s[y.Name] = true
					} else if !s[y.Base()] {
						work = append(work, y.Base())
					}
				})
			}
		}
	}
	e.slices[r] = s
	return s
}
