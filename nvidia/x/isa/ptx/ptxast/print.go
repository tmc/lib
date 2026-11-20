package ptxast

import (
	"bufio"
	"io"
	"strconv"
	"strings"
)

// Print writes m as PTX source. Parsing the output yields a Module equal
// to m, apart from line numbers.
func Print(w io.Writer, m *Module) error {
	b := bufio.NewWriter(w)
	pr := &printer{b: b}
	for i, d := range m.Decls {
		if i > 0 {
			if _, ok := d.(*Func); ok {
				b.WriteByte('\n')
			}
		}
		pr.decl(d)
	}
	return b.Flush()
}

// String returns m as PTX source.
func (m *Module) String() string {
	var b strings.Builder
	Print(&b, m)
	return b.String()
}

// String returns the instruction as PTX source, without indentation.
func (in *Instr) String() string {
	var s strings.Builder
	b := bufio.NewWriter(&s)
	(&printer{b: b}).instr(in)
	b.Flush()
	return s.String()
}

// FormatOperand returns x as PTX source.
func FormatOperand(x Operand) string {
	var s strings.Builder
	b := bufio.NewWriter(&s)
	(&printer{b: b}).operand(x)
	b.Flush()
	return s.String()
}

// A printer writes through a bufio.Writer, which keeps the first write
// error and reports it from Flush.
type printer struct {
	b      *bufio.Writer
	indent int
}

func (p *printer) tabs() {
	for range p.indent {
		p.b.WriteByte('\t')
	}
}

func (p *printer) decl(d Decl) {
	switch d := d.(type) {
	case *Version:
		p.b.WriteString(".version " + strconv.Itoa(d.Major) + "." + strconv.Itoa(d.Minor) + "\n")
	case *Target:
		p.b.WriteString(".target " + strings.Join(d.Names, ", ") + "\n")
	case *AddressSize:
		p.b.WriteString(".address_size " + strconv.Itoa(d.Bits) + "\n")
	case *File:
		p.b.WriteString(".file " + strconv.Itoa(d.Index) + " " + strconv.Quote(d.Name))
		if d.Rest != "" {
			p.b.WriteString(", " + d.Rest)
		}
		p.b.WriteByte('\n')
	case *Var:
		p.variable(d)
		p.b.WriteString(";\n")
	case *Func:
		p.function(d)
	case *Directive:
		p.directive(d)
	case *Raw:
		p.b.WriteString(d.Text + "\n")
	}
}

func (p *printer) directive(d *Directive) {
	p.b.WriteString(d.Name)
	if d.Args != "" {
		p.b.WriteString(" " + d.Args)
	}
	if d.Semi {
		p.b.WriteByte(';')
	}
	p.b.WriteByte('\n')
}

func (p *printer) variable(v *Var) {
	for _, l := range v.Linkage {
		p.b.WriteString("." + l + " ")
	}
	p.b.WriteString("." + v.Space)
	if v.Align != 0 {
		p.b.WriteString(" .align " + strconv.Itoa(v.Align))
	}
	if v.Vector != 0 {
		p.b.WriteString(" .v" + strconv.Itoa(v.Vector))
	}
	p.b.WriteString(" ." + v.Type)
	if v.Ptr != nil {
		p.b.WriteString(" .ptr")
		if v.Ptr.Space != "" {
			p.b.WriteString(" ." + v.Ptr.Space)
		}
		if v.Ptr.Align != 0 {
			p.b.WriteString(" .align " + strconv.Itoa(v.Ptr.Align))
		}
	}
	for i, d := range v.Declared {
		if i > 0 {
			p.b.WriteByte(',')
		}
		p.b.WriteString(" " + d.Name)
		if d.Count != 0 {
			p.b.WriteString("<" + strconv.Itoa(d.Count) + ">")
		}
		for _, n := range d.Dims {
			if n < 0 {
				p.b.WriteString("[]")
			} else {
				p.b.WriteString("[" + strconv.Itoa(n) + "]")
			}
		}
		if d.Init != "" {
			p.b.WriteString(" = " + d.Init)
		}
	}
}

func (p *printer) params(vs []*Var) {
	p.b.WriteByte('(')
	for i, v := range vs {
		if i > 0 {
			p.b.WriteByte(',')
		}
		p.b.WriteString("\n\t")
		p.variable(v)
	}
	if len(vs) > 0 {
		p.b.WriteByte('\n')
	}
	p.b.WriteByte(')')
}

func (p *printer) function(f *Func) {
	for _, l := range f.Linkage {
		p.b.WriteString("." + l + " ")
	}
	if f.Entry {
		p.b.WriteString(".entry ")
	} else {
		p.b.WriteString(".func ")
		if f.Returns != nil {
			p.params(f.Returns)
			p.b.WriteByte(' ')
		}
	}
	p.b.WriteString(f.Name)
	if f.Params != nil {
		p.params(f.Params)
	}
	p.b.WriteByte('\n')
	for _, d := range f.Attrs {
		p.directive(d)
	}
	if f.Body == nil {
		p.b.WriteString(";\n")
		return
	}
	p.block(f.Body)
}

func (p *printer) block(b *Block) {
	p.tabs()
	p.b.WriteString("{\n")
	p.indent++
	for _, s := range b.Stmts {
		p.stmt(s)
	}
	p.indent--
	p.tabs()
	p.b.WriteString("}\n")
}

func (p *printer) stmt(s Stmt) {
	switch s := s.(type) {
	case *Label:
		p.b.WriteString(s.Name + ":\n")
	case *Block:
		p.block(s)
	case *Instr:
		p.tabs()
		p.instr(s)
		p.b.WriteByte('\n')
	case *Var:
		p.tabs()
		p.variable(s)
		p.b.WriteString(";\n")
	case *Directive:
		p.tabs()
		p.directive(s)
	case *Raw:
		p.tabs()
		p.b.WriteString(s.Text + "\n")
	}
}

func (p *printer) instr(in *Instr) {
	if g := in.Guard; g != nil {
		p.b.WriteByte('@')
		if g.Neg {
			p.b.WriteByte('!')
		}
		p.b.WriteString(g.Pred + " ")
	}
	p.b.WriteString(in.Opcode())
	for i, x := range in.Args {
		if i == 0 {
			p.b.WriteByte(' ')
		} else {
			p.b.WriteString(", ")
		}
		p.operand(x)
	}
	p.b.WriteByte(';')
}

func (p *printer) operand(x Operand) {
	switch x := x.(type) {
	case *Reg:
		p.b.WriteString(x.Name)
	case *Imm:
		p.b.WriteString(x.Text)
	case *Sym:
		p.b.WriteString(x.Name)
		p.offset(x.Offset)
	case *Addr:
		p.b.WriteByte('[')
		p.operand(x.Base)
		p.offset(x.Offset)
		p.b.WriteByte(']')
	case *CoordAddr:
		p.b.WriteByte('[')
		p.operand(x.Ref)
		p.b.WriteString(", {")
		p.operands(x.Coords)
		p.b.WriteString("}]")
	case *Vec:
		p.b.WriteByte('{')
		p.operands(x.Elems)
		p.b.WriteByte('}')
	case *List:
		p.b.WriteByte('(')
		p.operands(x.Elems)
		p.b.WriteByte(')')
	case *Pair:
		p.operand(x.A)
		p.b.WriteByte('|')
		p.operand(x.B)
	case *Not:
		p.b.WriteByte('!')
		p.operand(x.X)
	case *RawOperand:
		p.b.WriteString(x.Text)
	}
}

func (p *printer) operands(xs []Operand) {
	for i, x := range xs {
		if i > 0 {
			p.b.WriteString(", ")
		}
		p.operand(x)
	}
}

// offset writes a byte offset the way nvcc does: +8, +-8.
func (p *printer) offset(n int64) {
	if n != 0 {
		p.b.WriteString("+" + strconv.FormatInt(n, 10))
	}
}
