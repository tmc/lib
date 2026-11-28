package tmemaddr

import "regexp"

// tcgen05Aligned matches a warp-collective tcgen05 instruction: one with
// the .sync.aligned qualifier, which every thread of the warp must execute
// with the same instruction.
var tcgen05Aligned = regexp.MustCompile(`tcgen05\.[\w.:]*\.sync\.aligned`)

// CheckCUDAConvergence checks that every warp-collective tcgen05
// instruction (one with .sync.aligned) in the inline asm of the CUDA C++
// source src, and every call of a function issuing one, is reached by all
// lanes of a warp or none. It returns the number of such sites and those
// governed by a condition that may depend on the lane id: the condition of
// an enclosing if, for, while or switch statement; of an earlier if that
// returns; of an earlier if in the same loop body that continues; or of an
// if anywhere in the loop body that breaks. Each Site's Cond is that
// condition. A condition such as tid < L is reported even when L is a
// multiple of 32; write it in warps, warp < L / 32, so the source says it
// holds for whole warps. Only threadIdx.x compared with a literal multiple
// of 32 is taken to hold for whole warps.
func CheckCUDAConvergence(src string) (n int, bad []Site, err error) {
	toks := tokenize(src)
	p := &program{funcs: map[string][]*function{}}
	p.findFuncs(toks)
	p.propagate()

	// collective[f] reports whether f issues a collective instruction,
	// itself or through a call.
	collective := map[*function]bool{}
	for _, f := range p.all {
		for _, a := range f.asms {
			if tcgen05Aligned.MatchString(a.template) {
				collective[f] = true
			}
		}
	}
	calls := func(f *function, i int) bool {
		b := f.body
		if b[i].kind != 'i' || i+1 >= len(b) || b[i+1].s != "(" || i > 0 && (b[i-1].s == "." || b[i-1].s == "->") {
			return false
		}
		for _, g := range p.funcs[b[i].s] {
			if collective[g] {
				return true
			}
		}
		return false
	}
	for changed := true; changed; {
		changed = false
		for _, f := range p.all {
			if collective[f] {
				continue
			}
			for i := range f.body {
				if calls(f, i) {
					collective[f] = true
					changed = true
					break
				}
			}
		}
	}

	for _, f := range p.all {
		guards := f.guards(p)
		check := func(i int, op string) {
			n++
			for _, g := range guards {
				if g.from <= i && i < g.to {
					bad = append(bad, Site{Line: f.body[i].line, Func: f.name, Op: op, Cond: text(g.cond)})
					return
				}
			}
		}
		for _, a := range f.asms {
			if m := tcgen05Aligned.FindString(a.template); m != "" {
				check(a.pos, m)
			}
		}
		for i := range f.body {
			if calls(f, i) {
				check(i, f.body[i].s)
			}
		}
	}
	return n, bad, err
}

// A guard is a lane-dependent condition and the body tokens [from, to) it
// governs.
type guard struct {
	cond     []token
	from, to int
}

// guards returns the lane-dependent conditions of f's if, for, while and
// switch statements, each with the tokens it governs: the statement's body
// and else branch; for an if whose body returns, the rest of f (or of the
// enclosing lambda); for one that continues, the rest of its loop body; and
// for one that breaks, all of its loop body.
func (f *function) guards(p *program) []guard {
	b := f.body
	loops := loopBodies(b)
	var gs []guard
	for i := 0; i < len(b); i++ {
		kw := b[i].s
		if kw != "if" && kw != "for" && kw != "while" && kw != "switch" || i+1 >= len(b) || b[i+1].s != "(" {
			continue
		}
		if kw == "while" && i > 0 && b[i-1].s == "}" && isDoWhile(b, i) {
			continue
		}
		close := match(b, i+1)
		cond := b[i+2 : min(close, len(b))]
		if kw == "for" {
			parts := splitSemi(cond)
			if len(parts) < 2 {
				continue
			}
			cond = parts[1]
		}
		if len(cond) == 0 || !f.tainted(p, cond) {
			continue
		}
		end := stmtEnd(b, close+1)
		if kw == "if" && end+1 < len(b) && b[end+1].s == "else" {
			end = stmtEnd(b, end+2)
		}
		gs = append(gs, guard{cond: cond, from: close + 1, to: end + 1})
		if kw != "if" {
			continue
		}
		if hasReturn(b[close+1 : end+1]) {
			gs = append(gs, guard{cond: cond, from: end + 1, to: lambdaEnd(b, i)})
		}
		// A continue skips the rest of its loop's body; a break skips the
		// rest of the body and every later iteration, so all of it.
		loop := innermost(loops, i)
		if loop.to == 0 {
			continue
		}
		for j := close + 1; j <= end; j++ {
			if (b[j].s == "continue" || b[j].s == "break") && innermost(loops, j) == loop && !inLambda(b[close+1:j+1], j-close-1) {
				if b[j].s == "break" && loop.kw == "switch" {
					continue
				}
				from := end + 1
				if b[j].s == "break" {
					from = loop.from
				}
				gs = append(gs, guard{cond: cond, from: from, to: loop.to})
			}
		}
	}
	return gs
}

// A loopBody is the body tokens [from, to) of a for, while, do or switch
// statement.
type loopBody struct {
	kw       string
	from, to int
}

func loopBodies(b []token) []loopBody {
	var ls []loopBody
	for i := 0; i < len(b); i++ {
		switch kw := b[i].s; kw {
		case "for", "while", "switch":
			if i+1 >= len(b) || b[i+1].s != "(" || kw == "while" && i > 0 && b[i-1].s == "}" && isDoWhile(b, i) {
				continue
			}
			close := match(b, i+1)
			ls = append(ls, loopBody{kw, close + 1, stmtEnd(b, close+1) + 1})
		case "do":
			ls = append(ls, loopBody{kw, i + 1, stmtEnd(b, i+1) + 1})
		}
	}
	return ls
}

// innermost returns the smallest of ls whose body contains b[i], or the
// zero loopBody.
func innermost(ls []loopBody, i int) loopBody {
	var in loopBody
	for _, l := range ls {
		if l.from <= i && i < l.to && (in.to == 0 || l.to-l.from < in.to-in.from) {
			in = l
		}
	}
	return in
}

// isDoWhile reports whether the while at b[i], after a closing brace, ends
// a do statement.
func isDoWhile(b []token, i int) bool {
	depth := 0
	for j := i - 1; j >= 0; j-- {
		switch b[j].s {
		case "}":
			depth++
		case "{":
			depth--
			if depth == 0 {
				return j > 0 && b[j-1].s == "do"
			}
		}
	}
	return false
}

// stmtEnd returns the index of the last token of the statement starting at
// b[i].
func stmtEnd(b []token, i int) int {
	for i < len(b) {
		switch b[i].s {
		case "if", "for", "while", "switch":
			if i+1 < len(b) && b[i+1].s == "(" {
				end := stmtEnd(b, match(b, i+1)+1)
				if b[i].s == "if" && end+1 < len(b) && b[end+1].s == "else" {
					return stmtEnd(b, end+2)
				}
				return end
			}
		case "else", "do":
			i++
			continue
		case "{":
			return match(b, i)
		}
		break
	}
	depth := 0
	for j := i; j < len(b); j++ {
		switch b[j].s {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			depth--
		case ";":
			if depth == 0 {
				return j
			}
		}
	}
	return len(b) - 1
}

// splitSemi splits toks at the semicolons outside brackets.
func splitSemi(toks []token) [][]token {
	var parts [][]token
	depth, start := 0, 0
	for i, t := range toks {
		switch t.s {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			depth--
		case ";":
			if depth == 0 {
				parts = append(parts, toks[start:i])
				start = i + 1
			}
		}
	}
	return append(parts, toks[start:])
}

// hasReturn reports whether toks contain a return statement outside a
// lambda body.
func hasReturn(toks []token) bool {
	for i, t := range toks {
		if t.s == "return" && !inLambda(toks, i) {
			return true
		}
	}
	return false
}

// lambdaEnd returns the end of the innermost lambda body enclosing b[i],
// or len(b) if there is none.
func lambdaEnd(b []token, i int) int {
	depth := 0
	for j := i - 1; j >= 0; j-- {
		switch b[j].s {
		case "}":
			depth++
		case "{":
			if depth > 0 {
				depth--
				continue
			}
			if isLambdaBrace(b, j) {
				return match(b, j)
			}
		}
	}
	return len(b)
}

func isLambdaBrace(b []token, j int) bool {
	k := j - 1
	if k >= 0 && b[k].s == ")" {
		k = matchBack(b, k) - 1
	}
	return k >= 0 && b[k].s == "]"
}

// inLambda reports whether toks[i] is inside a lambda body: a brace block
// opened after "](...)" or "]".
func inLambda(toks []token, i int) bool {
	depth := 0
	for j := i - 1; j >= 0; j-- {
		switch toks[j].s {
		case "}":
			depth++
		case "{":
			if depth > 0 {
				depth--
				continue
			}
			if isLambdaBrace(toks, j) {
				return true
			}
		}
	}
	return false
}
