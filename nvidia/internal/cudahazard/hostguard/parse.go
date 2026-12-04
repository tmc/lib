package hostguard

import (
	"fmt"
	"strings"
)

// A cond is one enclosing condition: the condition of an if statement
// that encloses an event, negated for its else branch and for the code
// after an if whose body returns.
type cond struct {
	toks []token
	neg  bool
}

// An event is a call or an assignment inside a function body.
type event struct {
	call  string    // called name; "" for an assignment
	args  [][]token // call arguments, split at top-level commas
	lhs   string    // assigned name, for an assignment
	rhs   []token   // assigned value
	ctx   []cond    // enclosing conditions, outermost first
	line  int
	order int // position in the body
}

// A function is one function definition found in the source.
type function struct {
	name   string
	line   int
	events []event
}

// parseFunc finds the definition of the function named name in toks.
// It is an error for there to be none or more than one.
func parseFunc(toks []token, name string) (*function, error) {
	var found *function
	for i := 0; i+1 < len(toks); i++ {
		if toks[i].kind != tokIdent || toks[i].text != name || toks[i+1].text != "(" {
			continue
		}
		if i > 0 && (toks[i-1].text == "." || toks[i-1].text == "->") {
			continue
		}
		j := match(toks, i+1)
		if j < 0 {
			return nil, fmt.Errorf("line %d: unbalanced parentheses after %s", toks[i].line, name)
		}
		k := j + 1
		for k < len(toks) && toks[k].kind == tokIdent && (toks[k].text == "const" || toks[k].text == "noexcept" || toks[k].text == "override") {
			k++
		}
		if k >= len(toks) || toks[k].text != "{" {
			continue // a declaration or a call
		}
		end := match(toks, k)
		if end < 0 {
			return nil, fmt.Errorf("line %d: unbalanced braces in %s", toks[k].line, name)
		}
		if found != nil {
			return nil, fmt.Errorf("%s defined twice, at lines %d and %d", name, found.line, toks[i].line)
		}
		f := &function{name: name, line: toks[i].line}
		w := walker{f: f}
		w.walk(toks[k+1:end], nil)
		found = f
		i = end
	}
	if found == nil {
		return nil, fmt.Errorf("no definition of %s", name)
	}
	return found, nil
}

type walker struct {
	f *function
}

func (w *walker) add(e event) {
	e.order = len(w.f.events)
	w.f.events = append(w.f.events, e)
}

// walk records the events in a statement list. ctx is not modified.
func (w *walker) walk(toks []token, ctx []cond) {
	ctx = ctx[:len(ctx):len(ctx)] // appends below must copy
	for i := 0; i < len(toks); {
		t := toks[i]
		switch {
		case t.kind == tokIdent && t.text == "if" && i+1 < len(toks) && toks[i+1].text == "(":
			i = w.ifStmt(toks, i, &ctx)
		case t.kind == tokIdent && t.text == "else":
			i++ // a dangling else; walk its statement in place
		case t.kind == tokIdent && (t.text == "for" || t.text == "while" || t.text == "switch") && i+1 < len(toks) && toks[i+1].text == "(":
			j := match(toks, i+1)
			if j < 0 {
				return
			}
			end := stmtEnd(toks, j+1)
			w.walk(toks[j+1:end], ctx)
			i = end
		case t.text == "{" && t.kind == tokPunct:
			j := match(toks, i)
			if j < 0 {
				return
			}
			w.walk(toks[i+1:j], ctx)
			i = j + 1
		case t.kind == tokIdent && i+1 < len(toks) && toks[i+1].text == "(" && !member(toks, i):
			j := match(toks, i+1)
			if j < 0 {
				return
			}
			var args [][]token
			if j > i+2 {
				args = split(toks[i+2:j], ",")
			}
			w.add(event{call: t.text, args: args, ctx: ctx, line: t.line})
			i = j + 1
		case t.kind == tokIdent && i+1 < len(toks) && toks[i+1].text == "=" && !member(toks, i):
			end := i + 2
			for end < len(toks) && !(toks[end].text == ";" && toks[end].kind == tokPunct) {
				if toks[end].kind == tokPunct && (toks[end].text == "(" || toks[end].text == "[" || toks[end].text == "{") {
					if m := match(toks, end); m > 0 {
						end = m
					}
				}
				end++
			}
			w.add(event{lhs: t.text, rhs: toks[i+2 : end], ctx: ctx, line: t.line})
			// Walk the value too, so calls in it are recorded.
			w.walk(toks[i+2:end], ctx)
			i = end
		default:
			i++
		}
	}
}

// member reports whether the name at toks[i] follows a member access.
func member(toks []token, i int) bool {
	return i > 0 && (toks[i-1].text == "." || toks[i-1].text == "->")
}

// ifStmt walks the if statement at toks[i] and returns the index after
// it. If the statement has no else branch and its body returns, the
// negated condition is added to *ctx for the statements that follow.
func (w *walker) ifStmt(toks []token, i int, ctx *[]cond) int {
	j := match(toks, i+1)
	if j < 0 {
		return len(toks)
	}
	c := toks[i+2 : j]
	thenEnd := stmtEnd(toks, j+1)
	body := toks[j+1 : thenEnd]
	if len(body) > 0 && body[0].text == "{" {
		body = body[1 : len(body)-1]
	}
	w.walk(body, append(*ctx, cond{toks: c}))
	if thenEnd < len(toks) && toks[thenEnd].text == "else" {
		elseEnd := stmtEnd(toks, thenEnd+1)
		w.walk(toks[thenEnd+1:elseEnd], append(*ctx, cond{toks: c, neg: true}))
		return elseEnd
	}
	if returns(body) {
		*ctx = append(*ctx, cond{toks: c, neg: true})
	}
	return thenEnd
}

// returns reports whether a statement list has a return or throw
// statement of its own, not one nested in a further statement.
func returns(toks []token) bool {
	for i := 0; i < len(toks); i = stmtEnd(toks, i) {
		if t := toks[i]; t.kind == tokIdent && (t.text == "return" || t.text == "throw") {
			return true
		}
	}
	return false
}

// stmtEnd returns the index after the statement that starts at toks[i].
func stmtEnd(toks []token, i int) int {
	if i >= len(toks) {
		return len(toks)
	}
	t := toks[i]
	switch {
	case t.text == "{":
		if j := match(toks, i); j >= 0 {
			return j + 1
		}
		return len(toks)
	case t.kind == tokIdent && (t.text == "if" || t.text == "for" || t.text == "while" || t.text == "switch") && i+1 < len(toks) && toks[i+1].text == "(":
		j := match(toks, i+1)
		if j < 0 {
			return len(toks)
		}
		end := stmtEnd(toks, j+1)
		if t.text == "if" && end < len(toks) && toks[end].text == "else" {
			end = stmtEnd(toks, end+1)
		}
		return end
	}
	for j := i; j < len(toks); j++ {
		if toks[j].kind != tokPunct {
			continue
		}
		switch toks[j].text {
		case "(", "[", "{":
			if m := match(toks, j); m >= 0 {
				j = m
			}
		case ";":
			return j + 1
		}
	}
	return len(toks)
}

// A comparison is a conjunct of the form lhs op rhs.
type comparison struct {
	lhs, op, rhs string
}

// facts returns the conjuncts that hold where ctx holds, as text.
// A negated condition yields facts only when it is a single comparison
// or a disjunction; the negation of a conjunction yields none.
func facts(ctx []cond) []string {
	var out []string
	for _, c := range ctx {
		if !c.neg {
			out = append(out, conjuncts(c.toks)...)
			continue
		}
		parts := split(trimParens(c.toks), "||")
		if len(parts) == 1 && len(split(trimParens(c.toks), "&&")) > 1 {
			continue
		}
		for _, p := range parts {
			out = append(out, negate(trimParens(p)))
		}
	}
	return out
}

// conjuncts splits a condition at its top-level && operators.
func conjuncts(toks []token) []string {
	var out []string
	for _, p := range split(trimParens(toks), "&&") {
		out = append(out, text(trimParens(p)))
	}
	return out
}

// trimParens strips parentheses that enclose all of toks.
func trimParens(toks []token) []token {
	for len(toks) >= 2 && toks[0].text == "(" && match(toks, 0) == len(toks)-1 {
		toks = toks[1 : len(toks)-1]
	}
	return toks
}

var flip = map[string]string{"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">"}

// negate returns the text of the negation of a single conjunct.
func negate(toks []token) string {
	if len(toks) > 1 && toks[0].text == "!" && (len(toks) == 2 || toks[1].text == "(" && match(toks, 1) == len(toks)-1) {
		return text(trimParens(toks[1:]))
	}
	if c, ok := compare(toks); ok {
		return c.lhs + flip[c.op] + c.rhs
	}
	return "!(" + text(toks) + ")"
}

// compare parses toks as a comparison. It prefers the two-character
// operators, so that template arguments on either side are not taken
// for < or >.
func compare(toks []token) (comparison, bool) {
	for _, ops := range [][]string{{"<=", ">=", "==", "!="}, {"<", ">"}} {
		depth := 0
		for j, t := range toks {
			if t.kind != tokPunct {
				continue
			}
			switch t.text {
			case "(", "[", "{":
				depth++
			case ")", "]", "}":
				depth--
			default:
				if depth != 0 || j == 0 || j == len(toks)-1 {
					continue
				}
				for _, op := range ops {
					if t.text == op {
						return comparison{text(toks[:j]), op, text(toks[j+1:])}, true
					}
				}
			}
		}
	}
	return comparison{}, false
}

// compareText parses the text of a fact back into a comparison.
func compareText(s string) (comparison, bool) {
	toks, err := lex(s)
	if err != nil {
		return comparison{}, false
	}
	return compare(trimParens(toks))
}

// names reports whether operand x names one of vs: x is the name, or a
// member access that ends in it, such as params.seqlen_q.
func names(x string, vs ...string) bool {
	for _, v := range vs {
		if x == v || strings.HasSuffix(x, "."+v) || strings.HasSuffix(x, "->"+v) {
			return true
		}
	}
	return false
}

// positive reports whether fact s implies that one of vs is positive.
func positive(s string, vs ...string) bool {
	c, ok := compareText(s)
	if !ok {
		return false
	}
	switch {
	case names(c.lhs, vs...):
		return c.op == ">" && c.rhs == "0" || c.op == ">=" && c.rhs == "1" || c.op == "!=" && c.rhs == "0"
	case names(c.rhs, vs...):
		return c.op == "<" && c.lhs == "0" || c.op == "<=" && c.lhs == "1" || c.op == "!=" && c.lhs == "0"
	}
	return false
}

// atMost reports whether fact s states that x <= y, where x names one
// of xs and y names one of ys.
func atMost(s string, xs, ys []string) bool {
	c, ok := compareText(s)
	if !ok {
		return false
	}
	switch c.op {
	case "<=":
		return names(c.lhs, xs...) && names(c.rhs, ys...)
	case ">=":
		return names(c.lhs, ys...) && names(c.rhs, xs...)
	}
	return false
}
