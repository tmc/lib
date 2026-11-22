package ptxequiv

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// An inst is a decoded PTX instruction.
type inst struct {
	line   int
	text   string
	pred   string // guard predicate register, or ""
	negp   bool   // guard is negated (@!%p)
	mnem   string
	mods   []string // opcode suffixes in order, without dots
	ops    []operand
	target int // bra: instruction index of the label
}

func (in *inst) has(mod string) bool {
	for _, m := range in.mods {
		if m == mod {
			return true
		}
	}
	return false
}

// typ returns the last type suffix, or "".
func (in *inst) typ() string {
	for i := len(in.mods) - 1; i >= 0; i-- {
		if _, ok := typeWidth[in.mods[i]]; ok {
			return in.mods[i]
		}
	}
	return ""
}

// types returns all type suffixes in order.
func (in *inst) types() []string {
	var ts []string
	for _, m := range in.mods {
		if _, ok := typeWidth[m]; ok {
			ts = append(ts, m)
		}
	}
	return ts
}

func (in *inst) site() string {
	return fmt.Sprintf("line %d (%s)", in.line, in.text)
}

var typeWidth = map[string]int{
	"b8": 8, "b16": 16, "b32": 32, "b64": 64,
	"u8": 8, "u16": 16, "u32": 32, "u64": 64,
	"s8": 8, "s16": 16, "s32": 32, "s64": 64,
	"f32": 32, "f64": 64, "pred": 1,
}

func isSigned(t string) bool { return strings.HasPrefix(t, "s") }
func isFloat(t string) bool  { return strings.HasPrefix(t, "f") }

type opKind int

const (
	opReg opKind = iota + 1
	opImm
	opSpecial
	opMem   // [base+off]: base is a register, or a parameter name
	opVec   // {a, b, ...}
	opLabel // branch target
)

type operand struct {
	kind  opKind
	name  string // register, special register, parameter or label name
	imm   uint64 // immediate value (bits for floats), or memory offset
	float bool   // imm is a 0f/0d floating-point literal
	param bool   // opMem base is a parameter name
	elems []operand
}

// decode flattens the body of f, nested blocks included, into
// instructions. Labels resolve to the index of the instruction that
// follows them; directives are dropped.
func decode(f *ptxast.Func) ([]inst, error) {
	var out []inst
	labels := make(map[string]int)
	var walk func(b *ptxast.Block) error
	walk = func(b *ptxast.Block) error {
		for _, st := range b.Stmts {
			switch st := st.(type) {
			case *ptxast.Block:
				if err := walk(st); err != nil {
					return err
				}
			case *ptxast.Label:
				labels[st.Name] = len(out)
			case *ptxast.Raw:
				return fmt.Errorf("line %d: unparsed statement %q", st.Line, st.Text)
			case *ptxast.Instr:
				in := inst{line: st.Line, text: strings.TrimSuffix(st.String(), ";"), mnem: st.Mnemonic, mods: st.Mods}
				if g := st.Guard; g != nil {
					in.pred, in.negp = g.Pred, g.Neg
				}
				for _, a := range st.Args {
					op, err := convert(a)
					if err != nil {
						return fmt.Errorf("line %d: %w", st.Line, err)
					}
					in.ops = append(in.ops, op)
				}
				if in.mnem == "bra" && len(in.ops) != 1 {
					return fmt.Errorf("line %d: bra with %d operands", st.Line, len(in.ops))
				}
				out = append(out, in)
			}
		}
		return nil
	}
	if err := walk(f.Body); err != nil {
		return nil, err
	}
	for i := range out {
		if out[i].mnem != "bra" {
			continue
		}
		t, ok := labels[out[i].ops[0].name]
		if !ok {
			return nil, fmt.Errorf("line %d: unknown label %q", out[i].line, out[i].ops[0].name)
		}
		out[i].target = t
	}
	return out, nil
}

// convert translates a parsed operand. Forms the semantics has no use
// for keep their source text as a label operand, which every
// instruction that could read them reports as unsupported.
func convert(x ptxast.Operand) (operand, error) {
	switch x := x.(type) {
	case *ptxast.Reg:
		if specialRe.MatchString(x.Name) {
			return operand{kind: opSpecial, name: x.Name}, nil
		}
		return operand{kind: opReg, name: x.Name}, nil
	case *ptxast.Imm:
		return parseImm(x.Text)
	case *ptxast.Sym:
		if x.Offset != 0 {
			return operand{}, fmt.Errorf("symbol with offset %s", ptxast.FormatOperand(x))
		}
		return operand{kind: opLabel, name: x.Name}, nil
	case *ptxast.Addr:
		switch b := x.Base.(type) {
		case *ptxast.Reg:
			return operand{kind: opMem, name: b.Name, imm: uint64(x.Offset)}, nil
		case *ptxast.Sym:
			return operand{kind: opMem, name: b.Name, imm: uint64(b.Offset + x.Offset), param: true}, nil
		}
		return operand{}, fmt.Errorf("bad address operand %s", ptxast.FormatOperand(x))
	case *ptxast.Vec:
		v := operand{kind: opVec}
		for _, e := range x.Elems {
			op, err := convert(e)
			if err != nil {
				return operand{}, err
			}
			v.elems = append(v.elems, op)
		}
		return v, nil
	}
	return operand{kind: opLabel, name: ptxast.FormatOperand(x)}, nil
}

var specialRe = regexp.MustCompile(`^%(tid|ntid|ctaid|nctaid)\.[xyz]$`)

// parseImm decodes an immediate: an integer, or a floating-point
// literal in decimal or as 0f/0d bits.
func parseImm(s string) (operand, error) {
	switch {
	case strings.HasPrefix(s, "0f") || strings.HasPrefix(s, "0F"):
		v, err := strconv.ParseUint(s[2:], 16, 32)
		return operand{kind: opImm, imm: v, float: true}, err
	case strings.HasPrefix(s, "0d") || strings.HasPrefix(s, "0D"):
		v, err := strconv.ParseUint(s[2:], 16, 64)
		return operand{kind: opImm, imm: v, float: true}, err
	case strings.ContainsAny(s, ".eE") && !strings.HasPrefix(s, "0x") && !strings.HasPrefix(s, "0X"):
		f, err := strconv.ParseFloat(s, 64)
		return operand{kind: opImm, imm: math.Float64bits(f), float: true}, err
	}
	v, err := parseInt(s)
	return operand{kind: opImm, imm: uint64(v)}, err
}

func parseInt(s string) (int64, error) {
	s = strings.TrimSuffix(strings.TrimSuffix(s, "U"), "u")
	neg := strings.HasPrefix(s, "-")
	s = strings.TrimPrefix(s, "-")
	var v uint64
	var err error
	switch {
	case strings.HasPrefix(s, "0x") || strings.HasPrefix(s, "0X"):
		v, err = strconv.ParseUint(s[2:], 16, 64)
	case strings.HasPrefix(s, "0b") || strings.HasPrefix(s, "0B"):
		v, err = strconv.ParseUint(s[2:], 2, 64)
	case len(s) > 1 && s[0] == '0':
		v, err = strconv.ParseUint(s[1:], 8, 64)
	default:
		v, err = strconv.ParseUint(s, 10, 64)
	}
	if neg {
		return -int64(v), err
	}
	return int64(v), err
}

// regWidths maps the register names and parameterized prefixes (like
// "%rd") that f's body declares, nested blocks included, to bit widths,
// with 1 for predicates.
func regWidths(f *ptxast.Func) (map[string]int, error) {
	w := make(map[string]int)
	var err error
	ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool {
		v, ok := s.(*ptxast.Var)
		if !ok || v.Space != "reg" || err != nil {
			return true
		}
		bits, ok := typeWidth[v.Type]
		if !ok || v.Vector != 0 {
			err = fmt.Errorf("register type .%s unsupported", v.Type)
			return true
		}
		for _, d := range v.Declared {
			w[d.Name] = bits
		}
		return true
	})
	return w, err
}

var regNameRe = regexp.MustCompile(`^(%[A-Za-z_$][A-Za-z_$]*?)(\d+)$`)

func widthOf(w map[string]int, reg string) (int, bool) {
	if v, ok := w[reg]; ok {
		return v, true
	}
	if m := regNameRe.FindStringSubmatch(reg); m != nil {
		v, ok := w[m[1]]
		return v, ok
	}
	return 0, false
}
