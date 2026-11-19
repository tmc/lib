package ptxequiv

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/ptx"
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

func decode(k *ptx.Kernel) ([]inst, error) {
	labels := make(map[string]int)
	for _, l := range k.Labels {
		labels[l.Name] = l.Instruction
	}
	var out []inst
	// Map from parser index to decoded index: directives are dropped.
	remap := make([]int, len(k.Instructions)+1)
	for i, pi := range k.Instructions {
		remap[i] = len(out)
		if strings.HasPrefix(pi.Opcode, ".") {
			continue
		}
		in := inst{line: pi.Line, text: strings.TrimSuffix(strings.TrimSpace(pi.Raw), ";")}
		if p := pi.Predicate; p != "" {
			p = strings.TrimPrefix(p, "@")
			if strings.HasPrefix(p, "!") {
				in.negp = true
				p = p[1:]
			}
			in.pred = p
		}
		parts := strings.Split(pi.Opcode, ".")
		in.mnem = parts[0]
		in.mods = parts[1:]
		ops, err := parseOperands(pi.Operands)
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", pi.Line, err)
		}
		in.ops = ops
		if in.mnem == "bra" {
			if len(ops) != 1 {
				return nil, fmt.Errorf("line %d: bra with %d operands", pi.Line, len(ops))
			}
			t, ok := labels[ops[0].name]
			if !ok {
				return nil, fmt.Errorf("line %d: unknown label %q", pi.Line, ops[0].name)
			}
			in.target = t // remapped below
		}
		out = append(out, in)
	}
	remap[len(k.Instructions)] = len(out)
	for i := range out {
		if out[i].mnem == "bra" {
			out[i].target = remap[out[i].target]
		}
	}
	return out, nil
}

func splitTop(s string) []string {
	var parts []string
	depth, start := 0, 0
	for i, c := range s {
		switch c {
		case '{', '[':
			depth++
		case '}', ']':
			depth--
		case ',':
			if depth == 0 {
				parts = append(parts, s[start:i])
				start = i + 1
			}
		}
	}
	if strings.TrimSpace(s[start:]) != "" || len(parts) > 0 {
		parts = append(parts, s[start:])
	}
	return parts
}

func parseOperands(s string) ([]operand, error) {
	var ops []operand
	for _, p := range splitTop(s) {
		op, err := parseOperand(strings.TrimSpace(p))
		if err != nil {
			return nil, err
		}
		ops = append(ops, op)
	}
	return ops, nil
}

var specialRe = regexp.MustCompile(`^%(tid|ntid|ctaid|nctaid)\.[xyz]$`)

func parseOperand(s string) (operand, error) {
	switch {
	case s == "":
		return operand{}, fmt.Errorf("empty operand")
	case strings.HasPrefix(s, "{"):
		if !strings.HasSuffix(s, "}") {
			return operand{}, fmt.Errorf("bad vector operand %q", s)
		}
		elems, err := parseOperands(s[1 : len(s)-1])
		if err != nil {
			return operand{}, err
		}
		return operand{kind: opVec, elems: elems}, nil
	case strings.HasPrefix(s, "["):
		if !strings.HasSuffix(s, "]") {
			return operand{}, fmt.Errorf("bad address operand %q", s)
		}
		inner := strings.ReplaceAll(s[1:len(s)-1], " ", "")
		base, off := inner, int64(0)
		if i := strings.IndexAny(inner[1:], "+-"); i >= 0 {
			i++
			base = inner[:i]
			o, err := parseInt(strings.TrimPrefix(inner[i:], "+"))
			if err != nil {
				return operand{}, fmt.Errorf("bad address offset in %q", s)
			}
			off = o
		}
		return operand{kind: opMem, name: base, imm: uint64(off), param: !strings.HasPrefix(base, "%")}, nil
	case specialRe.MatchString(s):
		return operand{kind: opSpecial, name: s}, nil
	case strings.HasPrefix(s, "%"):
		return operand{kind: opReg, name: s}, nil
	case strings.HasPrefix(s, "0f") || strings.HasPrefix(s, "0F"):
		v, err := strconv.ParseUint(s[2:], 16, 32)
		return operand{kind: opImm, imm: v, float: true}, err
	case strings.HasPrefix(s, "0d") || strings.HasPrefix(s, "0D"):
		v, err := strconv.ParseUint(s[2:], 16, 64)
		return operand{kind: opImm, imm: v, float: true}, err
	case s[0] == '-' || s[0] >= '0' && s[0] <= '9':
		if strings.ContainsAny(s, ".eE") && !strings.HasPrefix(s, "0x") {
			f, err := strconv.ParseFloat(s, 64)
			return operand{kind: opImm, imm: math.Float64bits(f), float: true}, err
		}
		v, err := parseInt(s)
		return operand{kind: opImm, imm: uint64(v)}, err
	}
	return operand{kind: opLabel, name: s}, nil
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

var regDeclRe = regexp.MustCompile(`\.reg\s+\.(\w+)\s+([^;]+);`)

// regWidths parses the .reg declarations of the kernel body src: it maps
// register names and parameterized prefixes (like "%rd") to bit widths,
// with 1 for predicates.
func regWidths(src string) (map[string]int, error) {
	w := make(map[string]int)
	for _, m := range regDeclRe.FindAllStringSubmatch(src, -1) {
		bits, ok := typeWidth[m[1]]
		if !ok {
			return nil, fmt.Errorf("register type .%s unsupported", m[1])
		}
		for _, name := range strings.Split(m[2], ",") {
			name = strings.TrimSpace(name)
			if i := strings.IndexByte(name, '<'); i >= 0 {
				name = name[:i]
			}
			w[name] = bits
		}
	}
	return w, nil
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
