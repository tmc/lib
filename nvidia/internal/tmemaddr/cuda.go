package tmemaddr

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// A Site is a tcgen05.ld or tcgen05.st whose address depends on the lane
// id, or a warp-collective tcgen05 instruction or call under a condition
// that does.
type Site struct {
	Line int    // 1-based line of the instruction in the source
	Func string // enclosing function, or "" for PTX outside one
	Op   string // the instruction's opcode, such as tcgen05.ld.sync.aligned.32x32b.x1.b32
	Addr string // the address operand
	Cond string // for CheckCUDAConvergence, the lane-dependent condition
}

func (s Site) String() string {
	if s.Cond != "" {
		return fmt.Sprintf("line %d: %s: %s under (%s)", s.Line, s.Func, s.Op, s.Cond)
	}
	if s.Func == "" {
		return fmt.Sprintf("line %d: %s [%s]", s.Line, s.Op, s.Addr)
	}
	return fmt.Sprintf("line %d: %s: %s [%s]", s.Line, s.Func, s.Op, s.Addr)
}

// CheckCUDA checks every tcgen05.ld and tcgen05.st in the inline asm
// statements of the CUDA C++ source src. It returns the number of them and
// those whose address operand may depend on the lane id. The error reports
// an asm statement whose address operand it cannot find.
func CheckCUDA(src string) (n int, bad []Site, err error) {
	toks := tokenize(src)
	p := &program{funcs: map[string][]*function{}}
	p.findFuncs(toks)
	p.propagate()
	for _, f := range p.all {
		for _, a := range f.asms {
			ops := tcgen05Ops(a.template)
			if len(ops) == 0 {
				continue
			}
			for _, op := range ops {
				n++
				if op.operand < 0 {
					err = errors.Join(err, fmt.Errorf("line %d: %s: %s has no [%%N] address operand", a.line, f.name, op.opcode))
					continue
				}
				if op.operand >= len(a.operands) {
					err = errors.Join(err, fmt.Errorf("line %d: %s: %s address operand %%%d of %d", a.line, f.name, op.opcode, op.operand, len(a.operands)))
					continue
				}
				expr := a.operands[op.operand]
				if f.tainted(p, expr) {
					bad = append(bad, Site{Line: a.line, Func: f.name, Op: op.opcode, Addr: text(expr)})
				}
			}
		}
	}
	return n, bad, err
}

type tcgen05Op struct {
	opcode  string
	operand int // index of the [%N] address operand, or -1
}

var (
	tcgen05LdSt = regexp.MustCompile(`tcgen05\.(ld|st)\.[\w.:]+`)
	asmAddr     = regexp.MustCompile(`\[\s*%(\d+)\s*\]`)
)

// tcgen05Ops returns the tcgen05.ld and tcgen05.st instructions in an asm
// template and the operand number of each one's address.
func tcgen05Ops(template string) []tcgen05Op {
	var ops []tcgen05Op
	for _, ins := range strings.Split(template, ";") {
		m := tcgen05LdSt.FindString(ins)
		if m == "" {
			continue
		}
		op := tcgen05Op{opcode: m, operand: -1}
		if a := asmAddr.FindStringSubmatch(ins); a != nil {
			op.operand, _ = strconv.Atoi(a[1])
		}
		ops = append(ops, op)
	}
	return ops
}

// A token is a C++ token.
type token struct {
	s    string
	line int
	kind byte   // 'i' identifier, 'n' number, 's' string, 'p' punctuation
	v    string // for an identifier naming a local variable, its scope-unique name
}

// key returns the name of the variable t names.
func (t token) key() string {
	if t.v != "" {
		return t.v
	}
	return t.s
}

var puncts = []string{
	">>=", "<<=", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||",
	"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "::",
}

// tokenize splits src into tokens, dropping comments and preprocessor lines.
func tokenize(src string) []token {
	var toks []token
	line := 1
	bol := true // only whitespace since the start of the line
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == '\n':
			line++
			bol = true
			i++
			continue
		case c == ' ' || c == '\t' || c == '\r':
			i++
			continue
		case c == '#' && bol:
			for i < len(src) && src[i] != '\n' {
				if src[i] == '\\' && i+1 < len(src) && src[i+1] == '\n' {
					line++
					i++
				}
				i++
			}
			continue
		case strings.HasPrefix(src[i:], "//"):
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		case strings.HasPrefix(src[i:], "/*"):
			j := strings.Index(src[i+2:], "*/")
			if j < 0 {
				j = len(src) - i - 2
			}
			line += strings.Count(src[i:i+2+j], "\n")
			i += j + 4
			continue
		}
		bol = false
		start := i
		switch {
		case c == '"' || c == '\'':
			i++
			for i < len(src) && src[i] != c && src[i] != '\n' {
				if src[i] == '\\' {
					i++
				}
				i++
			}
			i++
			toks = append(toks, token{s: src[start:min(i, len(src))], line: line, kind: 's'})
		case isIdentStart(c):
			for i < len(src) && isIdent(src[i]) {
				i++
			}
			toks = append(toks, token{s: src[start:i], line: line, kind: 'i'})
		case c >= '0' && c <= '9':
			for i < len(src) && (isIdent(src[i]) || src[i] == '.') {
				i++
			}
			toks = append(toks, token{s: src[start:i], line: line, kind: 'n'})
		default:
			n := 1
			for _, p := range puncts {
				if strings.HasPrefix(src[i:], p) {
					n = len(p)
					break
				}
			}
			i += n
			toks = append(toks, token{s: src[start:i], line: line, kind: 'p'})
		}
	}
	return toks
}

func isIdentStart(c byte) bool {
	return c == '_' || 'a' <= c && c <= 'z' || 'A' <= c && c <= 'Z'
}

func isIdent(c byte) bool { return isIdentStart(c) || '0' <= c && c <= '9' }

func text(toks []token) string {
	var b strings.Builder
	for i, t := range toks {
		if i > 0 && (t.kind == 'i' || t.kind == 'n') && (toks[i-1].kind == 'i' || toks[i-1].kind == 'n') {
			b.WriteByte(' ')
		}
		b.WriteString(t.s)
	}
	return b.String()
}

// match returns the index of the token closing the bracket at toks[i], or
// len(toks) if there is none.
func match(toks []token, i int) int {
	open := toks[i].s
	close := map[string]string{"(": ")", "[": "]", "{": "}"}[open]
	depth := 0
	for j := i; j < len(toks); j++ {
		switch toks[j].s {
		case open:
			depth++
		case close:
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return len(toks)
}

// matchBack returns the index of the token opening the bracket at toks[i],
// or -1 if there is none.
func matchBack(toks []token, i int) int {
	close := toks[i].s
	open := map[string]string{")": "(", "]": "["}[close]
	depth := 0
	for j := i; j >= 0; j-- {
		switch toks[j].s {
		case close:
			depth++
		case open:
			depth--
			if depth == 0 {
				return j
			}
		}
	}
	return -1
}

// split splits toks at the commas outside brackets.
func split(toks []token) [][]token {
	var parts [][]token
	depth, start := 0, 0
	for i, t := range toks {
		switch t.s {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			depth--
		case ",":
			if depth == 0 {
				parts = append(parts, toks[start:i])
				start = i + 1
			}
		}
	}
	return append(parts, toks[start:])
}

var keywords = map[string]bool{
	"if": true, "for": true, "while": true, "switch": true, "return": true, "sizeof": true,
	"catch": true, "do": true, "else": true, "alignas": true, "decltype": true,
}

type program struct {
	funcs map[string][]*function
	all   []*function
}

// A function's values depend on sources: bit 0 is the lane id, and bit
// i+1 is parameter i.
type sources uint64

const laneSource sources = 1

type function struct {
	name   string
	params []string
	pTaint []bool // some caller passes a lane-dependent argument
	body   []token
	deps   map[string]sources // the sources of each variable
	ret    sources            // the sources of the return value
	asms   []asmStmt
}

// laneDependent reports whether a value with sources s may depend on the
// lane id in some call of f.
func (f *function) laneDependent(s sources) bool {
	if s&laneSource != 0 {
		return true
	}
	for i, t := range f.pTaint {
		if t && i < 63 && s&(1<<(i+1)) != 0 {
			return true
		}
	}
	return false
}

func (f *function) tainted(p *program, expr []token) bool {
	return f.laneDependent(f.sources(p, expr))
}

type asmStmt struct {
	pos      int // index of the asm keyword in the body
	line     int
	template string
	outputs  int
	operands [][]token
}

// findFuncs records each function definition in toks. extern "C" and
// namespace blocks are transparent; other blocks at file scope are skipped.
func (p *program) findFuncs(toks []token) {
	for i := 0; i < len(toks); i++ {
		if toks[i].s != "{" {
			continue
		}
		if i == 0 || toks[i-1].s == `"C"` || i > 1 && toks[i-2].s == "namespace" {
			continue
		}
		end := match(toks, i)
		if toks[i-1].s == ")" {
			if open := matchBack(toks, i-1); open > 0 && toks[open-1].kind == 'i' && !keywords[toks[open-1].s] {
				p.add(toks[open-1].s, toks[open+1:i-1], toks[i+1:min(end, len(toks))])
			}
		}
		i = end
	}
}

func (p *program) add(name string, params, body []token) {
	f := &function{name: name, body: body, deps: map[string]sources{}}
	if len(params) > 0 {
		for _, part := range split(params) {
			if j := indexTok(part, "="); j >= 0 {
				part = part[:j]
			}
			for len(part) > 0 && part[len(part)-1].s == "]" {
				part = part[:max(matchBack(part, len(part)-1), 0)]
			}
			name := ""
			for _, t := range part {
				if t.kind == 'i' {
					name = t.s
				}
			}
			f.params = append(f.params, name)
		}
	}
	f.pTaint = make([]bool, len(f.params))
	for i, name := range f.params {
		if name != "" && i < 63 {
			f.deps[name] |= 1 << (i + 1)
		}
	}
	scope(body)
	f.asms = asmStmts(body)
	p.funcs[name] = append(p.funcs[name], f)
	p.all = append(p.all, f)
}

func indexTok(toks []token, s string) int {
	for i, t := range toks {
		if t.s == s {
			return i
		}
	}
	return -1
}

// asmStmts returns the asm statements in body.
func asmStmts(body []token) []asmStmt {
	var stmts []asmStmt
	for i := 0; i < len(body); i++ {
		if body[i].s != "asm" && body[i].s != "__asm__" {
			continue
		}
		j := i + 1
		for j < len(body) && (body[j].s == "volatile" || body[j].s == "__volatile__") {
			j++
		}
		if j >= len(body) || body[j].s != "(" {
			continue
		}
		end := match(body, j)
		inner := body[j+1 : min(end, len(body))]
		a := asmStmt{pos: i, line: body[i].line}
		k := 0
		for ; k < len(inner) && inner[k].kind == 's'; k++ {
			a.template += unquote(inner[k].s)
		}
		// The sections after the template: outputs, inputs, clobbers.
		var sections [][]token
		depth, start := 0, -1
		for ; k < len(inner); k++ {
			switch s := inner[k].s; s {
			case "(", "[":
				depth++
			case ")", "]":
				depth--
			case ":", "::":
				if depth != 0 {
					continue
				}
				if start >= 0 {
					sections = append(sections, inner[start:k])
				}
				if s == "::" {
					sections = append(sections, nil)
				}
				start = k + 1
			}
		}
		if start >= 0 {
			sections = append(sections, inner[start:])
		}
		for si := 0; si < len(sections) && si < 2; si++ {
			if len(sections[si]) == 0 {
				continue
			}
			for _, op := range split(sections[si]) {
				// "constraint"(expr)
				o := indexTok(op, "(")
				if o < 0 {
					continue
				}
				a.operands = append(a.operands, op[o+1:max(o+1, match(op, o))])
				if si == 0 {
					a.outputs++
				}
			}
		}
		stmts = append(stmts, a)
		i = end
	}
	return stmts
}

func unquote(s string) string {
	if u, err := strconv.Unquote(s); err == nil {
		return u
	}
	return strings.Trim(s, `"`)
}

var assignOps = map[string]bool{
	"=": true, "+=": true, "-=": true, "*=": true, "/=": true, "%=": true,
	"&=": true, "|=": true, "^=": true, "<<=": true, ">>=": true,
}

// propagate computes, to a fixed point, the sources of the variables and
// return value of each function, and which parameters some caller passes
// a lane-dependent argument.
func (p *program) propagate() {
	for changed := true; changed; {
		changed = false
		mark := func(f *function, v string, s sources) {
			if v != "" && f.deps[v]|s != f.deps[v] {
				f.deps[v] |= s
				changed = true
			}
		}
		for _, f := range p.all {
			b := f.body
			for i, t := range b {
				switch {
				case assignOps[t.s]:
					mark(f, lhsIdent(b, i), f.sources(p, rhs(b, i+1)))
				case t.s == "return":
					if s := f.sources(p, rhs(b, i+1)); f.ret|s != f.ret {
						f.ret |= s
						changed = true
					}
				case t.kind == 'i' && i+1 < len(b) && b[i+1].s == "(" && p.funcs[t.s] != nil:
					end := match(b, i+1)
					args := split(b[i+2 : min(end, len(b))])
					for _, g := range p.funcs[t.s] {
						if len(g.params) != len(args) {
							continue
						}
						for k, arg := range args {
							if !g.pTaint[k] && f.tainted(p, arg) {
								g.pTaint[k] = true
								changed = true
							}
						}
					}
				}
			}
			// asm("mov.u32 %0, %%laneid;" : "=r"(lane))
			for _, a := range f.asms {
				if !strings.Contains(a.template, "%laneid") && !strings.Contains(a.template, "%tid") {
					continue
				}
				for _, o := range a.operands[:a.outputs] {
					mark(f, lhsIdent(o, len(o)), laneSource)
				}
			}
		}
	}
}

// lhsIdent returns the variable assigned by the operator at b[i], or ""
// if it stores through a subscript, a pointer or a member: a lane-dependent
// value stored in an array does not make the array's address depend on the
// lane id.
func lhsIdent(b []token, i int) string {
	j := i - 1
	if j < 0 || b[j].kind != 'i' {
		return ""
	}
	if j >= 1 && (b[j-1].s == "." || b[j-1].s == "->") {
		return ""
	}
	if j >= 1 && b[j-1].s == "*" && (j < 2 || !(b[j-2].kind == 'i' || b[j-2].s == ")" || b[j-2].s == "]")) {
		return ""
	}
	return b[j].key()
}

// rhs returns the expression starting at b[i]: the tokens up to the first
// comma, semicolon or unmatched closing bracket.
func rhs(b []token, i int) []token {
	depth := 0
	for j := i; j < len(b); j++ {
		switch b[j].s {
		case "(", "[", "{":
			depth++
		case ")", "]", "}":
			if depth == 0 {
				return b[i:j]
			}
			depth--
		case ",", ";":
			if depth == 0 {
				return b[i:j]
			}
		}
	}
	return b[i:]
}

// seeds are the identifiers whose values hold the lane id.
var seeds = map[string]bool{"threadIdx": true, "__lane_id": true, "eg_emu_lane": true}

// uniformCalls return the same value in every lane.
var uniformCalls = map[string]bool{
	"__shfl_sync": true, "__ballot_sync": true, "__activemask": true, "__all_sync": true, "__any_sync": true,
}

// sources returns the sources of expr in f.
func (f *function) sources(p *program, expr []token) sources {
	// First mark the operands whose lane id an operator removes, and the
	// calls that return the same value in every lane.
	clean := make([]bool, len(expr))
	for i, t := range expr {
		switch {
		case t.kind == 'i' && uniformCalls[t.s] && i+1 < len(expr) && expr[i+1].s == "(":
			// __shfl_sync(mask, v, src) broadcasts when src is a constant.
			end := match(expr, i+1)
			args := split(expr[i+2 : min(end, len(expr))])
			if t.s == "__shfl_sync" && (len(args) < 3 || !isConst(args[2])) {
				continue
			}
			for k := i; k <= end && k < len(expr); k++ {
				clean[k] = true
			}
		case (t.s == "<" || t.s == ">=") && i >= 3 && text(expr[i-3:i]) == "threadIdx.x":
			// threadIdx.x < 32k holds for whole warps of a block whose
			// warps are runs of 32 consecutive threadIdx.x.
			if v, ok := literal(expr[i+1:]); ok && v > 0 && v%32 == 0 {
				for k := i - 3; k < i; k++ {
					clean[k] = true
				}
			}
		case t.s == ">>" || t.s == "/" || t.s == "&":
			if i == 0 || !(expr[i-1].kind == 'i' || expr[i-1].kind == 'n' || expr[i-1].s == ")" || expr[i-1].s == "]") {
				continue // unary &
			}
			v, ok := literal(expr[i+1:])
			if !ok {
				continue
			}
			switch {
			case t.s == ">>" && v >= 5, t.s == "/" && v > 0 && v%32 == 0, t.s == "&" && v&31 == 0:
			default:
				continue
			}
			for k := primaryStart(expr, i-1); k < i; k++ {
				clean[k] = true
			}
		}
	}
	var src sources
	for i := 0; i < len(expr); i++ {
		t := expr[i]
		if clean[i] || t.kind != 'i' {
			continue
		}
		if i+1 < len(expr) && expr[i+1].s == "(" && p.funcs[t.s] != nil {
			// A call of a function defined here: its return value's
			// sources, with the arguments' sources for its parameters'.
			end := match(expr, i+1)
			args := split(expr[i+2 : min(end, len(expr))])
			for _, g := range p.funcs[t.s] {
				src |= g.ret & laneSource
				for k, arg := range args {
					if k < 63 && g.ret&(1<<(k+1)) != 0 {
						src |= f.sources(p, arg)
					}
				}
			}
			i = end
			continue
		}
		src |= f.tokenSource(expr, i)
	}
	return src
}

// tokenSource returns the sources of the single token expr[i].
func (f *function) tokenSource(expr []token, i int) sources {
	t := expr[i]
	if t.kind != 'i' {
		return 0
	}
	if seeds[t.s] {
		return laneSource
	}
	return f.deps[t.key()]
}

func isConst(toks []token) bool {
	_, ok := literal(toks)
	return ok && len(toks) == 1
}

// literal parses an integer constant at the start of toks: a number,
// possibly complemented, negated, parenthesized or cast.
func literal(toks []token) (uint64, bool) {
	neg, not := false, false
	for i := 0; i < len(toks); i++ {
		t := toks[i]
		switch {
		case t.s == "~":
			not = !not
		case t.s == "-":
			neg = !neg
		case t.s == "(" && i+2 < len(toks) && toks[i+1].kind == 'i' && toks[i+2].s == ")":
			i += 2 // cast
		case t.s == "(":
			v, ok := literal(toks[i+1:])
			return apply(v, neg, not), ok
		case t.kind == 'n':
			s := strings.TrimRight(strings.ToLower(t.s), "ul")
			v, err := strconv.ParseUint(s, 0, 64)
			if err != nil {
				return 0, false
			}
			return apply(v, neg, not), true
		default:
			return 0, false
		}
	}
	return 0, false
}

func apply(v uint64, neg, not bool) uint64 {
	if neg {
		v = -v
	}
	if not {
		v = ^v
	}
	return v & 0xffffffff
}

// primaryStart returns the index of the first token of the primary
// expression ending at toks[j]: an identifier, a member access chain, a
// subscript, a call or a parenthesized expression.
func primaryStart(toks []token, j int) int {
	for {
		if toks[j].s == ")" || toks[j].s == "]" {
			j = matchBack(toks, j)
			if j < 0 {
				return 0
			}
			if j > 0 && toks[j-1].kind == 'i' {
				j--
			} else if toks[j].s == "[" && j > 0 {
				j--
				continue
			}
		}
		if j >= 2 && (toks[j-1].s == "." || toks[j-1].s == "->") {
			j -= 2
			continue
		}
		return j
	}
}

// scope gives each local variable declared in body a name unique to its
// declaration, so that variables of the same name in different blocks do
// not share their sources. A declaration is an identifier after a type
// name, or after a comma in a declaration, followed by =, ;, , or [.
func scope(body []token) {
	type frame struct {
		names map[string]string
		end   string // the token that closes the scope
	}
	stack := []frame{{names: map[string]string{}}}
	lookup := func(name string) string {
		for i := len(stack) - 1; i >= 0; i-- {
			if v, ok := stack[i].names[name]; ok {
				return v
			}
		}
		return ""
	}
	n := 0
	decl := false // the current statement declares variables
	pendingFor := false
	for i := range body {
		t := &body[i]
		switch t.s {
		case "{":
			stack = append(stack, frame{names: map[string]string{}, end: "}"})
			decl = false
			continue
		case "(":
			if pendingFor {
				stack = append(stack, frame{names: map[string]string{}, end: "for"})
				pendingFor = false
			}
			continue
		case "}":
			for len(stack) > 1 {
				top := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if top.end == "}" {
					break
				}
			}
			// A for scope ends with the statement it heads.
			for len(stack) > 1 && stack[len(stack)-1].end == "for" && !inForHeader(body, i) {
				stack = stack[:len(stack)-1]
			}
			decl = false
			continue
		case ";":
			decl = false
			if len(stack) > 1 && stack[len(stack)-1].end == "for" && !inForHeader(body, i) {
				stack = stack[:len(stack)-1]
			}
			continue
		case "for":
			pendingFor = true
			continue
		}
		if t.kind != 'i' {
			continue
		}
		next := ""
		if i+1 < len(body) {
			next = body[i+1].s
		}
		isDecl := false
		if next == "=" || next == ";" || next == "," || next == "[" {
			if i > 0 {
				prev := body[i-1]
				switch {
				case prev.kind == 'i' && lookup(prev.s) == "" && !keywords[prev.s]:
					isDecl = true
				case (prev.s == "*" || prev.s == "&") && i > 1 && body[i-2].kind == 'i' && lookup(body[i-2].s) == "":
					isDecl = true
				case prev.s == "," && decl:
					isDecl = true
				}
			}
		}
		if isDecl {
			n++
			v := fmt.Sprintf("%s#%d", t.s, n)
			stack[len(stack)-1].names[t.s] = v
			t.v = v
			decl = true
			continue
		}
		if v := lookup(t.s); v != "" {
			t.v = v
		}
	}
}

// inForHeader reports whether body[i] is inside the parentheses of a for
// statement.
func inForHeader(body []token, i int) bool {
	depth := 0
	for j := i; j >= 0; j-- {
		switch body[j].s {
		case ")":
			depth++
		case "(":
			if depth == 0 {
				return j > 0 && body[j-1].s == "for"
			}
			depth--
		case "{", "}":
			if depth == 0 {
				return false
			}
		}
	}
	return false
}
