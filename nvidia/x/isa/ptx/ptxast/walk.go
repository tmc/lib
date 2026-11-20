package ptxast

// Inspect calls f for each statement of b in source order, descending
// into nested blocks. If f returns false for a *Block, Inspect skips its
// statements.
func Inspect(b *Block, f func(Stmt) bool) {
	if b == nil {
		return
	}
	for _, s := range b.Stmts {
		if !f(s) {
			continue
		}
		if nb, ok := s.(*Block); ok {
			Inspect(nb, f)
		}
	}
}

// Instrs returns the instructions of b and its nested blocks in source
// order.
func Instrs(b *Block) []*Instr {
	var ins []*Instr
	Inspect(b, func(s Stmt) bool {
		if in, ok := s.(*Instr); ok {
			ins = append(ins, in)
		}
		return true
	})
	return ins
}

// Regs calls f for each register x mentions, including those in
// addresses, vectors and pairs.
func Regs(x Operand, f func(*Reg)) {
	switch x := x.(type) {
	case *Reg:
		f(x)
	case *Addr:
		Regs(x.Base, f)
	case *CoordAddr:
		Regs(x.Ref, f)
		for _, e := range x.Coords {
			Regs(e, f)
		}
	case *Vec:
		for _, e := range x.Elems {
			Regs(e, f)
		}
	case *List:
		for _, e := range x.Elems {
			Regs(e, f)
		}
	case *Pair:
		Regs(x.A, f)
		Regs(x.B, f)
	case *Not:
		Regs(x.X, f)
	}
}
