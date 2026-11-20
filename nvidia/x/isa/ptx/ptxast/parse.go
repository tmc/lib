package ptxast

import (
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
)

// Parse parses PTX source into a Module.
//
// Parse keeps every statement: what it does not model, such as a .section
// block, it keeps verbatim as a *Raw, and an operand it does not model as
// a *RawOperand, so that Print reproduces the module. Comments are not
// kept. Parse checks syntax only; ptxas decides what PTX is valid.
func Parse(src []byte) (*Module, error) {
	return ParseString(string(src))
}

// ParseString is like Parse but takes a string.
func ParseString(src string) (*Module, error) {
	toks, err := lex(src)
	if err != nil {
		return nil, fmt.Errorf("ptxast: %w", err)
	}
	p := &parser{src: src, toks: toks}
	m, err := p.module()
	if err != nil {
		return nil, fmt.Errorf("ptxast: %w", err)
	}
	return m, nil
}

type parser struct {
	src  string
	toks []token
	pos  int
}

// errBacktrack reports that a construct did not match the form a typed
// node needs; the caller keeps the text as Raw instead.
var errBacktrack = errors.New("not a modeled form")

func (p *parser) peek() token { return p.toks[p.pos] }
func (p *parser) peekAt(n int) token {
	if p.pos+n < len(p.toks) {
		return p.toks[p.pos+n]
	}
	return p.toks[len(p.toks)-1]
}
func (p *parser) next() token {
	t := p.toks[p.pos]
	if t.kind != tEOF {
		p.pos++
	}
	return t
}

func (p *parser) is(text string) bool {
	t := p.peek()
	return (t.kind == tPunct || t.kind == tIdent) && t.text == text
}

func (p *parser) accept(text string) bool {
	if p.is(text) {
		p.next()
		return true
	}
	return false
}

func (p *parser) expect(text string) (token, error) {
	t := p.peek()
	if !p.is(text) {
		return t, fmt.Errorf("line %d: want %q, found %q", t.line, text, t.text)
	}
	return p.next(), nil
}

func (p *parser) errorf(t token, format string, args ...any) error {
	return fmt.Errorf("line %d: %s", t.line, fmt.Sprintf(format, args...))
}

// restOfLine consumes the tokens on the line of the last consumed token
// and returns their text.
func (p *parser) restOfLine(line int) string {
	start := p.peek()
	end := start.off
	for p.peek().kind != tEOF && p.peek().line == line {
		end = p.next().end
	}
	if end <= start.off {
		return ""
	}
	return p.src[start.off:end]
}

// newlineDirectives are written without a terminator and end at the end
// of the line.
var newlineDirectives = map[string]bool{
	".version": true, ".target": true, ".address_size": true, ".file": true,
	".loc": true, ".loc_intermediate": true,
}

var linkages = map[string]bool{".visible": true, ".extern": true, ".weak": true, ".common": true}

var spaces = map[string]bool{
	".reg": true, ".sreg": true, ".const": true, ".global": true,
	".local": true, ".param": true, ".shared": true, ".tex": true,
}

// rawBlocks are module-scope directives whose brace-delimited body this
// package keeps verbatim.
var rawBlocks = map[string]bool{
	".section": true, ".metadata_section": true, ".nv_intermediate_source_section": true,
}

func (p *parser) module() (*Module, error) {
	m := new(Module)
	for p.peek().kind != tEOF {
		d, err := p.decl()
		if err != nil {
			return nil, err
		}
		m.Decls = append(m.Decls, d)
	}
	return m, nil
}

func (p *parser) decl() (Decl, error) {
	t := p.peek()
	if t.kind != tIdent || !strings.HasPrefix(t.text, ".") {
		return nil, p.errorf(t, "unexpected %q at module scope", t.text)
	}
	switch {
	case t.text == ".version":
		p.next()
		arg := p.restOfLine(t.line)
		maj, min, ok := strings.Cut(arg, ".")
		v := &Version{Line: t.line}
		var err1, err2 error
		v.Major, err1 = strconv.Atoi(maj)
		v.Minor, err2 = strconv.Atoi(min)
		if !ok || err1 != nil || err2 != nil {
			return nil, p.errorf(t, "malformed .version %q", arg)
		}
		return v, nil
	case t.text == ".target":
		p.next()
		tg := &Target{Line: t.line}
		for _, name := range strings.Split(p.restOfLine(t.line), ",") {
			tg.Names = append(tg.Names, strings.TrimSpace(name))
		}
		return tg, nil
	case t.text == ".address_size":
		p.next()
		arg := p.restOfLine(t.line)
		bits, err := strconv.Atoi(arg)
		if err != nil {
			return nil, p.errorf(t, "malformed .address_size %q", arg)
		}
		return &AddressSize{Line: t.line, Bits: bits}, nil
	case t.text == ".file":
		return p.file()
	case rawBlocks[t.text]:
		return p.rawBlock()
	case linkages[t.text] || t.text == ".entry" || t.text == ".func":
		if p.isFuncHeader() {
			return p.function()
		}
		return p.varOrRaw()
	case spaces[t.text]:
		return p.varOrRaw()
	}
	return p.directive()
}

func (p *parser) file() (Decl, error) {
	t := p.next()
	f := &File{Line: t.line}
	n := p.next()
	idx, err := strconv.Atoi(n.text)
	if n.line != t.line || err != nil {
		return nil, p.errorf(t, "malformed .file")
	}
	f.Index = idx
	s := p.next()
	if s.kind != tString {
		return nil, p.errorf(t, "malformed .file: want a quoted name")
	}
	f.Name, err = strconv.Unquote(s.text)
	if err != nil {
		f.Name = s.text[1 : len(s.text)-1]
	}
	if p.is(",") && p.peek().line == s.line {
		p.next()
		f.Rest = p.restOfLine(s.line)
	}
	return f, nil
}

// rawBlock keeps a directive and its brace-delimited body verbatim.
func (p *parser) rawBlock() (*Raw, error) {
	start := p.next()
	for !p.is("{") {
		if p.peek().kind == tEOF {
			return nil, p.errorf(start, "%s without a body", start.text)
		}
		p.next()
	}
	depth := 0
	for {
		t := p.next()
		switch {
		case t.kind == tEOF:
			return nil, p.errorf(start, "unterminated %s", start.text)
		case t.text == "{" && t.kind == tPunct:
			depth++
		case t.text == "}" && t.kind == tPunct:
			depth--
			if depth == 0 {
				return &Raw{Line: start.line, Text: p.src[start.off:t.end]}, nil
			}
		}
	}
}

// isFuncHeader reports whether the linkage directives at the current
// position lead to .entry or .func.
func (p *parser) isFuncHeader() bool {
	for i := 0; ; i++ {
		t := p.peekAt(i)
		if t.text == ".entry" || t.text == ".func" {
			return true
		}
		if !linkages[t.text] {
			return false
		}
	}
}

// directive parses a directive this package keeps as text. It ends at the
// line's end if it is newline-terminated, otherwise at its ";".
func (p *parser) directive() (*Directive, error) {
	t := p.next()
	d := &Directive{Line: t.line, Name: t.text}
	if newlineDirectives[t.text] {
		d.Args = p.restOfLine(t.line)
		return d, nil
	}
	start := p.peek()
	end := start.off
	for !p.is(";") {
		if p.peek().kind == tEOF {
			return nil, p.errorf(t, "unterminated %s", t.text)
		}
		end = p.next().end
	}
	p.next()
	d.Semi = true
	if end > start.off {
		d.Args = p.src[start.off:end]
	}
	return d, nil
}

// statementEnd returns the index of the token that ends the statement
// beginning at the current position: its ";" at brace depth zero.
func (p *parser) statementEnd() int {
	depth := 0
	for i := p.pos; i < len(p.toks); i++ {
		t := p.toks[i]
		if t.kind == tEOF {
			return i
		}
		if t.kind != tPunct {
			continue
		}
		switch t.text {
		case "{", "(", "[":
			depth++
		case "}", ")", "]":
			depth--
		case ";":
			if depth <= 0 {
				return i
			}
		}
	}
	return len(p.toks) - 1
}

// varOrRaw parses a declaration statement, or keeps it verbatim if it is
// not in a form Var models.
func (p *parser) varOrRaw() (interface {
	Decl
	Stmt
}, error) {
	start := p.pos
	v, err := p.variable(false)
	if err == nil {
		return v, nil
	}
	if !errors.Is(err, errBacktrack) {
		return nil, err
	}
	p.pos = start
	end := p.statementEnd()
	if p.toks[end].kind == tEOF {
		return nil, p.errorf(p.toks[start], "unterminated declaration")
	}
	first := p.toks[start]
	p.pos = end + 1
	return &Raw{Line: first.line, Text: p.src[first.off:p.toks[end].end]}, nil
}

// variable parses a declaration. As a parameter it has one declarator
// and no ";".
func (p *parser) variable(param bool) (*Var, error) {
	first := p.peek()
	v := &Var{Line: first.line}
	for linkages[p.peek().text] {
		v.Linkage = append(v.Linkage, p.next().text[1:])
	}
	sp := p.next()
	if !spaces[sp.text] {
		return nil, errBacktrack
	}
	v.Space = sp.text[1:]
	for {
		t := p.peek()
		if t.kind != tIdent || !strings.HasPrefix(t.text, ".") {
			break
		}
		p.next()
		switch {
		case t.text == ".align":
			n, err := p.int()
			if err != nil {
				return nil, errBacktrack
			}
			if v.Ptr != nil {
				v.Ptr.Align = n
			} else {
				v.Align = n
			}
		case t.text == ".ptr":
			v.Ptr = new(Ptr)
		case v.Ptr != nil && spaces[t.text]:
			v.Ptr.Space = t.text[1:]
		case t.text == ".v2" || t.text == ".v4" || t.text == ".v8":
			v.Vector, _ = strconv.Atoi(t.text[2:])
		case v.Type == "" && isVarType(t.text[1:]):
			v.Type = t.text[1:]
		default:
			return nil, errBacktrack
		}
	}
	if v.Type == "" {
		return nil, errBacktrack
	}
	for {
		d, err := p.declarator(param)
		if err != nil {
			return nil, err
		}
		v.Declared = append(v.Declared, d)
		if param || !p.accept(",") {
			break
		}
	}
	if !param && !p.accept(";") {
		return nil, errBacktrack
	}
	return v, nil
}

func isVarType(t string) bool {
	return ptx.IsDataType(t) || t == "texref" || t == "samplerref" || t == "surfref"
}

func (p *parser) declarator(param bool) (Declarator, error) {
	var d Declarator
	name := p.next()
	if name.kind != tIdent || strings.HasPrefix(name.text, ".") {
		return d, errBacktrack
	}
	d.Name = name.text
	if p.accept("<") {
		n, err := p.int()
		if err != nil || !p.accept(">") {
			return d, errBacktrack
		}
		d.Count = n
	}
	for p.accept("[") {
		if p.accept("]") {
			d.Dims = append(d.Dims, -1)
			continue
		}
		n, err := p.int()
		if err != nil || !p.accept("]") {
			return d, errBacktrack
		}
		d.Dims = append(d.Dims, n)
	}
	if !param && p.is("=") {
		eq := p.next()
		start := p.peek()
		end := eq.end
		depth := 0
		for {
			t := p.peek()
			if t.kind == tEOF {
				return d, errBacktrack
			}
			if t.kind == tPunct {
				switch t.text {
				case "{", "(", "[":
					depth++
				case "}", ")", "]":
					depth--
				}
				if depth == 0 && (t.text == "," || t.text == ";") {
					break
				}
			}
			end = p.next().end
		}
		if end <= start.off {
			return d, errBacktrack
		}
		d.Init = p.src[start.off:end]
	}
	return d, nil
}

func (p *parser) int() (int, error) {
	t := p.next()
	if t.kind != tNum {
		return 0, errBacktrack
	}
	x := &Imm{Text: t.text}
	n, ok := x.Int()
	if !ok {
		return 0, errBacktrack
	}
	return int(n), nil
}

func (p *parser) function() (*Func, error) {
	first := p.peek()
	f := &Func{Line: first.line}
	for linkages[p.peek().text] {
		f.Linkage = append(f.Linkage, p.next().text[1:])
	}
	kind := p.next()
	f.Entry = kind.text == ".entry"
	if !f.Entry && p.is("(") {
		params, err := p.params()
		if err != nil {
			return nil, err
		}
		f.Returns = params
	}
	name := p.next()
	if name.kind != tIdent || strings.HasPrefix(name.text, ".") {
		return nil, p.errorf(name, "want a function name, found %q", name.text)
	}
	f.Name = name.text
	if p.is("(") {
		params, err := p.params()
		if err != nil {
			return nil, err
		}
		f.Params = params
	}
	for {
		t := p.peek()
		if t.kind != tIdent || !strings.HasPrefix(t.text, ".") {
			break
		}
		p.next()
		d := &Directive{Line: t.line, Name: t.text}
		start := p.peek()
		end := start.off
		for p.peek().kind == tNum || p.peek().kind == tString || p.is(",") {
			end = p.next().end
		}
		if end > start.off {
			d.Args = p.src[start.off:end]
		}
		f.Attrs = append(f.Attrs, d)
	}
	if p.accept(";") {
		return f, nil
	}
	if !p.is("{") {
		t := p.peek()
		return nil, p.errorf(t, "%s: want { or ;, found %q", f.Name, t.text)
	}
	body, err := p.block()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", f.Name, err)
	}
	f.Body = body
	return f, nil
}

func (p *parser) params() ([]*Var, error) {
	open, _ := p.expect("(")
	vs := []*Var{}
	if p.accept(")") {
		return vs, nil
	}
	for {
		start := p.peek()
		v, err := p.variable(true)
		if err != nil {
			return nil, p.errorf(start, "malformed parameter")
		}
		vs = append(vs, v)
		if p.accept(")") {
			return vs, nil
		}
		if _, err := p.expect(","); err != nil {
			return nil, fmt.Errorf("parameter list at line %d: %w", open.line, err)
		}
	}
}

func (p *parser) block() (*Block, error) {
	open, err := p.expect("{")
	if err != nil {
		return nil, err
	}
	b := &Block{Line: open.line}
	for {
		t := p.peek()
		switch {
		case t.kind == tEOF:
			return nil, p.errorf(open, "unterminated block")
		case t.kind == tPunct && t.text == "}":
			p.next()
			return b, nil
		}
		s, err := p.stmt()
		if err != nil {
			return nil, err
		}
		b.Stmts = append(b.Stmts, s)
	}
}

func (p *parser) stmt() (Stmt, error) {
	t := p.peek()
	switch {
	case t.kind == tPunct && t.text == "{":
		return p.block()
	case t.kind == tPunct && t.text == "@":
		return p.instr()
	case t.kind == tIdent && p.peekAt(1).kind == tPunct && p.peekAt(1).text == ":":
		p.next()
		p.next()
		return &Label{Line: t.line, Name: t.text}, nil
	case t.kind == tIdent && strings.HasPrefix(t.text, "."):
		if linkages[t.text] || spaces[t.text] {
			return p.varOrRaw()
		}
		return p.directive()
	case t.kind == tIdent:
		return p.instr()
	}
	return nil, p.errorf(t, "unexpected %q", t.text)
}

func (p *parser) instr() (*Instr, error) {
	first := p.peek()
	in := &Instr{Line: first.line}
	if p.accept("@") {
		g := new(Guard)
		g.Neg = p.accept("!")
		pr := p.next()
		if pr.kind != tIdent {
			return nil, p.errorf(pr, "want a guard predicate, found %q", pr.text)
		}
		g.Pred = pr.text
		in.Guard = g
	}
	op := p.next()
	if op.kind != tIdent || strings.HasPrefix(op.text, ".") {
		return nil, p.errorf(op, "want an opcode, found %q", op.text)
	}
	parts := strings.Split(op.text, ".")
	in.Mnemonic, in.Mods = parts[0], parts[1:]
	if len(in.Mods) == 0 {
		in.Mods = nil
	}
	if p.accept(";") {
		return in, nil
	}
	for {
		x, err := p.operandOrRaw()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op.text, err)
		}
		in.Args = append(in.Args, x)
		if p.accept(";") {
			return in, nil
		}
		if !p.accept(",") {
			t := p.peek()
			return nil, p.errorf(t, "%s: want , or ; after operand, found %q", op.text, t.text)
		}
	}
}

// operandOrRaw parses an operand, or keeps its text verbatim up to the
// next top-level "," or ";". Two operands with no comma between them are
// an error, not raw text.
func (p *parser) operandOrRaw() (Operand, error) {
	start := p.pos
	x, err := p.operand()
	if err == nil {
		if p.is(",") || p.is(";") {
			return x, nil
		}
		if t := p.peek(); t.kind == tNum || t.kind == tIdent && !strings.HasPrefix(t.text, ".") {
			return nil, p.errorf(t, "want , or ; after operand, found %q", t.text)
		}
	}
	p.pos = start
	depth := 0
	end := p.peek().off
	for {
		t := p.peek()
		if t.kind == tEOF {
			break
		}
		if t.kind == tPunct {
			switch t.text {
			case "{", "(", "[":
				depth++
			case "}", ")", "]":
				depth--
			}
			if depth <= 0 && (t.text == "," || t.text == ";") || depth < 0 {
				break
			}
		}
		end = p.next().end
	}
	return &RawOperand{Text: p.src[p.toks[start].off:end]}, nil
}

func (p *parser) operand() (Operand, error) {
	x, err := p.primary()
	if err != nil {
		return nil, err
	}
	if p.accept("|") {
		y, err := p.primary()
		if err != nil {
			return nil, err
		}
		return &Pair{A: x, B: y}, nil
	}
	return x, nil
}

func (p *parser) primary() (Operand, error) {
	t := p.next()
	switch {
	case t.kind == tPunct && t.text == "!":
		x, err := p.primary()
		if err != nil {
			return nil, err
		}
		return &Not{X: x}, nil
	case t.kind == tPunct && t.text == "{":
		elems, err := p.list("}")
		if err != nil {
			return nil, err
		}
		return &Vec{Elems: elems}, nil
	case t.kind == tPunct && t.text == "(":
		elems, err := p.list(")")
		if err != nil {
			return nil, err
		}
		return &List{Elems: elems}, nil
	case t.kind == tPunct && t.text == "[":
		return p.addr()
	case t.kind == tPunct && t.text == "-" && p.peek().kind == tNum && p.peek().off == t.end:
		n := p.next()
		return &Imm{Text: "-" + n.text}, nil
	case t.kind == tNum:
		return &Imm{Text: t.text}, nil
	case t.kind == tIdent && strings.HasPrefix(t.text, "%"):
		return &Reg{Name: t.text}, nil
	case t.kind == tIdent && !strings.HasPrefix(t.text, "."):
		s := &Sym{Name: t.text}
		if off, ok := p.offset(); ok {
			s.Offset = off
		}
		return s, nil
	}
	return nil, errBacktrack
}

// offset parses "+N", "+-N" or "-N".
func (p *parser) offset() (int64, bool) {
	start := p.pos
	neg := false
	switch {
	case p.accept("+"):
		neg = p.accept("-")
	case p.accept("-"):
		neg = true
	default:
		return 0, false
	}
	t := p.next()
	if t.kind == tNum {
		if n, ok := (&Imm{Text: t.text}).Int(); ok {
			if neg {
				n = -n
			}
			return n, true
		}
	}
	p.pos = start
	return 0, false
}

func (p *parser) list(close string) ([]Operand, error) {
	var elems []Operand
	if p.accept(close) {
		return elems, nil
	}
	for {
		x, err := p.operand()
		if err != nil {
			return nil, err
		}
		elems = append(elems, x)
		if p.accept(close) {
			return elems, nil
		}
		if !p.accept(",") {
			return nil, errBacktrack
		}
	}
}

func (p *parser) addr() (Operand, error) {
	a := new(Addr)
	t := p.next()
	switch {
	case t.kind == tNum:
		a.Base = &Imm{Text: t.text}
	case t.kind == tIdent && strings.HasPrefix(t.text, "%"):
		a.Base = &Reg{Name: t.text}
	case t.kind == tIdent && !strings.HasPrefix(t.text, "."):
		a.Base = &Sym{Name: t.text}
	default:
		return nil, errBacktrack
	}
	if off, ok := p.offset(); ok {
		a.Offset = off
	}
	if a.Offset == 0 && p.accept(",") {
		if !p.accept("{") {
			return nil, errBacktrack
		}
		coords, err := p.list("}")
		if err != nil || !p.accept("]") {
			return nil, errBacktrack
		}
		return &CoordAddr{Ref: a.Base, Coords: coords}, nil
	}
	if !p.accept("]") {
		return nil, errBacktrack
	}
	return a, nil
}
