package kernel

import (
	"bufio"
	"bytes"
	"fmt"
	"go/token"
	"strconv"
	"strings"
)

// A Spec is a parsed layout spec.
type LayoutSpec struct {
	Name    string // file name, for messages and generated headers
	Doc     []string
	Structs []*LayoutStruct
}

// A Struct is one shared struct.
type LayoutStruct struct {
	GoName, CName string
	Doc           []string
	Fields        []*LayoutField

	Size, Align int64 // set by Parse
}

// A Field is one field of a Struct.
type LayoutField struct {
	GoName, CName string
	Type          *LayoutType
	Doc           []string
	Blank         bool // a blank line precedes the field

	Offset int64 // set by Parse
}

// Kind is the kind of a Type.
type LayoutKind int

const (
	LayoutScalar  LayoutKind = iota // a fixed-size integer or float
	LayoutPointer                   // a device pointer
	LayoutArray                     // a fixed-length array
	LayoutRecord                    // a struct declared earlier in the spec
)

// A Type is the type of a field.
type LayoutType struct {
	Kind  LayoutKind
	Name  string        // scalar Go name, or the Go name of a Record
	Elem  *LayoutType   // pointee or array element
	Const bool          // const pointee
	Len   int64         // array length
	Rec   *LayoutStruct // the struct of a Record

	Size, Align int64
}

var layoutScalars = map[string]struct {
	c    string
	size int64
}{
	"int8":    {"signed char", 1},
	"uint8":   {"unsigned char", 1},
	"int16":   {"short", 2},
	"uint16":  {"unsigned short", 2},
	"int32":   {"int", 4},
	"uint32":  {"unsigned int", 4},
	"int64":   {"long long", 8},
	"uint64":  {"unsigned long long", 8},
	"float32": {"float", 4},
	"float64": {"double", 8},
}

// Parse parses and lays out the spec src. Name is used in messages.
func ParseLayout(name string, src []byte) (*LayoutSpec, error) {
	p := &layoutParser{spec: &LayoutSpec{Name: name}, byGo: map[string]*LayoutStruct{}, byC: map[string]bool{}}
	if err := p.parse(src); err != nil {
		return nil, err
	}
	return p.spec, nil
}

type layoutParser struct {
	spec *LayoutSpec
	byGo map[string]*LayoutStruct
	byC  map[string]bool
	cur  *LayoutStruct // the struct being parsed
	line int
}

func (p *layoutParser) errorf(format string, args ...any) error {
	return fmt.Errorf("%s:%d: %s", p.spec.Name, p.line, fmt.Sprintf(format, args...))
}

func (p *layoutParser) parse(src []byte) error {
	var (
		doc   []string
		cur   *LayoutStruct
		seen  map[string]bool
		blank bool
		head  = true // before the first struct: comments are the file doc
	)
	sc := bufio.NewScanner(bytes.NewReader(src))
	for sc.Scan() {
		p.line++
		line := strings.TrimSpace(sc.Text())
		switch {
		case line == "":
			if head && doc != nil {
				p.spec.Doc, doc = doc, nil
			}
			if cur != nil && len(cur.Fields) > 0 {
				blank = true
			}
			if cur == nil {
				doc = nil
			}
			continue
		case strings.HasPrefix(line, "//"):
			doc = append(doc, strings.TrimPrefix(strings.TrimPrefix(line, "//"), " "))
			continue
		}
		head = false
		if cur == nil {
			f := strings.Fields(line)
			if len(f) != 4 || f[0] != "struct" || f[3] != "{" {
				return p.errorf("want \"struct GoName c_name {\", have %q", line)
			}
			if err := p.names(f[1], f[2], false); err != nil {
				return err
			}
			if p.byGo[f[1]] != nil {
				return p.errorf("struct %s declared twice", f[1])
			}
			if p.byC[f[2]] {
				return p.errorf("C struct %s declared twice", f[2])
			}
			cur = &LayoutStruct{GoName: f[1], CName: f[2], Doc: doc}
			p.cur = cur
			seen = map[string]bool{}
			doc, blank = nil, false
			continue
		}
		if line == "}" {
			if len(cur.Fields) == 0 {
				return p.errorf("struct %s has no fields", cur.GoName)
			}
			if doc != nil {
				return p.errorf("comment before } documents nothing")
			}
			computeLayout(cur)
			p.byGo[cur.GoName] = cur
			p.byC[cur.CName] = true
			p.spec.Structs = append(p.spec.Structs, cur)
			cur = nil
			continue
		}
		f := strings.Fields(line)
		if len(f) < 3 {
			return p.errorf("want \"GoName c_name type\", have %q", line)
		}
		if err := p.names(f[0], f[1], true); err != nil {
			return err
		}
		if f[0] != "_" && seen["go "+f[0]] {
			return p.errorf("field %s declared twice", f[0])
		}
		if seen["c "+f[1]] {
			return p.errorf("C field %s declared twice", f[1])
		}
		seen["go "+f[0]], seen["c "+f[1]] = true, true
		typ, err := p.typ(strings.Join(f[2:], " "))
		if err != nil {
			return err
		}
		cur.Fields = append(cur.Fields, &LayoutField{GoName: f[0], CName: f[1], Type: typ, Doc: doc, Blank: blank})
		doc, blank = nil, false
	}
	if err := sc.Err(); err != nil {
		return fmt.Errorf("%s: %w", p.spec.Name, err)
	}
	if cur != nil {
		return p.errorf("struct %s is not closed", cur.GoName)
	}
	if len(p.spec.Structs) == 0 {
		return fmt.Errorf("%s: no structs", p.spec.Name)
	}
	return nil
}

func (p *layoutParser) names(goName, cName string, field bool) error {
	if !(field && goName == "_") && !token.IsIdentifier(goName) {
		return p.errorf("bad Go name %q", goName)
	}
	if !isCIdent(cName) {
		return p.errorf("bad C name %q", cName)
	}
	return nil
}

// cKeywords are the C++ keywords and the CUDA built-in variables, which
// cannot name a struct or field.
var cKeywords = map[string]bool{}

func init() {
	for _, k := range strings.Fields(`alignas alignof and and_eq asm auto bitand bitor bool break case
		catch char char8_t char16_t char32_t class compl concept const consteval constexpr
		constinit const_cast continue co_await co_return co_yield decltype default delete
		do double dynamic_cast else enum explicit export extern false float for friend goto
		if inline int long mutable namespace new noexcept not not_eq nullptr operator or
		or_eq private protected public register reinterpret_cast requires return short
		signed sizeof static static_assert static_cast struct switch template this
		thread_local throw true try typedef typeid typename union unsigned using virtual
		void volatile wchar_t while xor xor_eq
		threadIdx blockIdx blockDim gridDim warpSize`) {
		cKeywords[k] = true
	}
}

func isCIdent(s string) bool {
	if s == "" || s == "_" || cKeywords[s] {
		return false
	}
	for i, c := range s {
		switch {
		case c == '_', 'a' <= c && c <= 'z', 'A' <= c && c <= 'Z':
		case '0' <= c && c <= '9' && i > 0:
		default:
			return false
		}
	}
	return true
}

func (p *layoutParser) typ(s string) (*LayoutType, error) {
	switch {
	case strings.HasPrefix(s, "*"):
		s = strings.TrimSpace(s[1:])
		var c bool
		if rest, ok := strings.CutPrefix(s, "const "); ok {
			s, c = strings.TrimSpace(rest), true
		}
		var elem *LayoutType
		if p.cur != nil && s == p.cur.GoName {
			// A pointer to the struct being declared, whose layout
			// is not known yet and not needed.
			elem = &LayoutType{Kind: LayoutRecord, Name: s, Rec: p.cur}
		} else {
			var err error
			if elem, err = p.typ(s); err != nil {
				return nil, err
			}
		}
		return &LayoutType{Kind: LayoutPointer, Elem: elem, Const: c, Size: 8, Align: 8}, nil
	case strings.HasPrefix(s, "["):
		n, rest, ok := strings.Cut(s[1:], "]")
		if !ok {
			return nil, p.errorf("bad array type %q", s)
		}
		len, err := strconv.ParseInt(n, 10, 64)
		if err != nil || len <= 0 {
			return nil, p.errorf("bad array length %q", n)
		}
		elem, err := p.typ(strings.TrimSpace(rest))
		if err != nil {
			return nil, err
		}
		if elem.Kind == LayoutArray && elem.Len == 0 {
			return nil, p.errorf("bad array type %q", s)
		}
		return &LayoutType{Kind: LayoutArray, Elem: elem, Len: len, Size: len * elem.Size, Align: elem.Align}, nil
	}
	if sc, ok := layoutScalars[s]; ok {
		return &LayoutType{Kind: LayoutScalar, Name: s, Size: sc.size, Align: sc.size}, nil
	}
	if r := p.byGo[s]; r != nil {
		return &LayoutType{Kind: LayoutRecord, Name: s, Rec: r, Size: r.Size, Align: r.Align}, nil
	}
	return nil, p.errorf("unknown type %q", s)
}

// layout sets the field offsets and the size and alignment of s.
func computeLayout(s *LayoutStruct) {
	var off, align int64 = 0, 1
	for _, f := range s.Fields {
		a := f.Type.Align
		off = layoutRoundUp(off, a)
		f.Offset = off
		off += f.Type.Size
		align = max(align, a)
	}
	s.Size, s.Align = layoutRoundUp(off, align), align
}

func layoutRoundUp(n, a int64) int64 { return (n + a - 1) / a * a }

// cDecl returns the C declaration of a field named name of type t.
func cDecl(t *LayoutType, name string) string {
	var dims string
	for t.Kind == LayoutArray {
		dims += fmt.Sprintf("[%d]", t.Len)
		t = t.Elem
	}
	return cBase(t) + " " + name + dims
}

func cBase(t *LayoutType) string {
	switch t.Kind {
	case LayoutScalar:
		return layoutScalars[t.Name].c
	case LayoutRecord:
		return t.Rec.CName
	case LayoutPointer:
		e := t.Elem
		var s string
		if e.Kind == LayoutArray {
			// A pointer to an array decays to a pointer to its innermost
			// element; a device pointer carries no extent.
			for e.Kind == LayoutArray {
				e = e.Elem
			}
		}
		s = cBase(e) + "*"
		if t.Const {
			s = "const " + s
		}
		return s
	}
	panic("unreachable")
}

// goType returns the Go type of t.
func goType(t *LayoutType) string {
	switch t.Kind {
	case LayoutScalar, LayoutRecord:
		return t.Name
	case LayoutPointer:
		return "driver.DevicePtr"
	case LayoutArray:
		return fmt.Sprintf("[%d]%s", t.Len, goType(t.Elem))
	}
	panic("unreachable")
}
