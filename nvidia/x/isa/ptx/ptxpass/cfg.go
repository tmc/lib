package ptxpass

import (
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A CFG is the control-flow graph of a function body. Nested blocks are
// flattened: a "{ }" scope in PTX does not change control flow, but it
// does scope the labels declared in it.
type CFG struct {
	Blocks []*Block // Blocks[0] is the entry

	// Target maps each direct branch to the block its label names.
	Target map[*ptxast.Instr]*Block

	// Returns holds the function's .reg return parameters, which are
	// read by every ret.
	Returns []string
}

// A Block is a basic block: a run of instructions entered only at the
// first and left only after the last.
type Block struct {
	Index  int
	Labels []string // labels that name the block's first instruction
	Instrs []*ptxast.Instr
	Succs  []*Block
	Preds  []*Block
}

// NewCFG builds the control-flow graph of f's body.
//
// A bra or bra.uni goes to its label, and also falls through if it is
// guarded. A label is visible in the "{ }" scope that declares it and in
// scopes nested there, and an inner label hides an outer one of the same
// name. Inline assembly often repeats labels like "DONE" in each scope.
// A ret, exit or trap ends the function unless guarded. A brx.idx may go
// to any label in the function. Other instructions fall through.
func NewCFG(f *ptxast.Func) *CFG {
	type item struct {
		labels []*ptxast.Label
		in     *ptxast.Instr
	}
	var items []item
	var pending []*ptxast.Label
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		switch s := s.(type) {
		case *ptxast.Label:
			pending = append(pending, s)
		case *ptxast.Instr:
			items = append(items, item{pending, s})
			pending = nil
		}
		return true
	})
	g := &CFG{Target: make(map[*ptxast.Instr]*Block)}
	for _, v := range f.Returns {
		if v.Space == "reg" {
			for _, d := range v.Declared {
				g.Returns = append(g.Returns, d.Name)
			}
		}
	}
	if len(items) == 0 {
		g.Blocks = []*Block{{}}
		return g
	}
	var cur *Block
	byLabel := make(map[*ptxast.Label]*Block)
	for i, it := range items {
		if cur == nil || len(it.labels) > 0 || i > 0 && endsBlock(items[i-1].in) {
			cur = &Block{Index: len(g.Blocks)}
			g.Blocks = append(g.Blocks, cur)
		}
		for _, l := range it.labels {
			cur.Labels = append(cur.Labels, l.Name)
			byLabel[l] = cur
		}
		cur.Instrs = append(cur.Instrs, it.in)
	}
	for in, l := range branchLabels(f.Body) {
		if b := byLabel[l]; b != nil {
			g.Target[in] = b
		}
	}
	for i, b := range g.Blocks {
		last := b.Instrs[len(b.Instrs)-1]
		var succ []*Block
		fall := true
		switch last.Mnemonic {
		case "bra":
			if t := g.Target[last]; t != nil {
				succ = append(succ, t)
			}
			fall = last.Guard != nil
		case "brx":
			for _, t := range g.Blocks {
				if len(t.Labels) > 0 {
					succ = append(succ, t)
				}
			}
			fall = last.Guard != nil
		case "ret", "exit", "trap":
			fall = last.Guard != nil
		}
		if fall && i+1 < len(g.Blocks) {
			succ = append(succ, g.Blocks[i+1])
		}
		for _, s := range succ {
			if !contains(b.Succs, s) {
				b.Succs = append(b.Succs, s)
				s.Preds = append(s.Preds, b)
			}
		}
	}
	return g
}

// branchLabels resolves the label each direct branch in body names.
func branchLabels(body *ptxast.Block) map[*ptxast.Instr]*ptxast.Label {
	out := make(map[*ptxast.Instr]*ptxast.Label)
	var walk func(b *ptxast.Block, outer func(string) *ptxast.Label)
	walk = func(b *ptxast.Block, outer func(string) *ptxast.Label) {
		// Collect all labels first so an inner forward branch cannot
		// bind to an outer declaration of the same name.
		local := make(map[string]*ptxast.Label)
		for _, s := range b.Stmts {
			if l, ok := s.(*ptxast.Label); ok {
				local[l.Name] = l
			}
		}
		lookup := func(name string) *ptxast.Label {
			if l := local[name]; l != nil || outer == nil {
				return l
			}
			return outer(name)
		}
		for _, s := range b.Stmts {
			switch s := s.(type) {
			case *ptxast.Instr:
				if s.Mnemonic != "bra" || len(s.Args) == 0 {
					continue
				}
				if sym, ok := s.Args[0].(*ptxast.Sym); ok {
					if l := lookup(sym.Name); l != nil {
						out[s] = l
					}
				}
			case *ptxast.Block:
				walk(s, lookup)
			}
		}
	}
	if body != nil {
		walk(body, nil)
	}
	return out
}

func endsBlock(in *ptxast.Instr) bool {
	switch in.Mnemonic {
	case "bra", "brx", "ret", "exit", "trap":
		return true
	}
	return false
}

func contains(bs []*Block, b *Block) bool {
	for _, x := range bs {
		if x == b {
			return true
		}
	}
	return false
}

// A Set is a set of register names.
type Set map[string]bool

// Liveness holds the registers live into and out of each block.
type Liveness struct {
	In, Out []Set // indexed by Block.Index
}

// NewLiveness computes which registers are live at each block boundary
// of g: read on some path before being written.
func NewLiveness(g *CFG) *Liveness {
	n := len(g.Blocks)
	lv := &Liveness{In: make([]Set, n), Out: make([]Set, n)}
	for i := range n {
		lv.In[i], lv.Out[i] = Set{}, Set{}
	}
	for changed := true; changed; {
		changed = false
		for i := n - 1; i >= 0; i-- {
			b := g.Blocks[i]
			out := Set{}
			last := ""
			if len(b.Instrs) > 0 {
				last = b.Instrs[len(b.Instrs)-1].Mnemonic
			}
			// A function returns at a ret, guarded or not, and where
			// control falls off its end.
			if last == "ret" || len(b.Succs) == 0 && last != "exit" && last != "trap" {
				for _, r := range g.Returns {
					out[r] = true
				}
			}
			for _, s := range b.Succs {
				for r := range lv.In[s.Index] {
					out[r] = true
				}
			}
			in := LiveBefore(b.Instrs, out)
			if len(in) != len(lv.In[i]) || len(out) != len(lv.Out[i]) {
				changed = true
			}
			lv.In[i], lv.Out[i] = in, out
		}
	}
	return lv
}

// LiveBefore returns the registers live before instrs, given those live
// after them.
func LiveBefore(instrs []*ptxast.Instr, after Set) Set {
	live := make(Set, len(after))
	for r := range after {
		live[r] = true
	}
	for i := len(instrs) - 1; i >= 0; i-- {
		step(live, instrs[i])
	}
	return live
}

// step updates live from after instruction in to before it.
func step(live Set, in *ptxast.Instr) {
	defs, uses, exact := Access(in)
	if exact {
		for _, r := range defs {
			delete(live, r)
		}
	}
	for _, r := range uses {
		live[r] = true
	}
}
