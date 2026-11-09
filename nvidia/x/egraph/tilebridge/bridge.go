package tilebridge

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// A DType is the element type of a tensor in memory.
type DType uint8

const (
	F32  DType = iota + 1
	BF16       // bfloat16, round to nearest even
	E4M3       // float8_e4m3fn, saturating to ±448
	E2M1       // float4_e2m1fn
	U8
	I32
	I64
)

// Bits reports the storage size of one element in bits.
func (d DType) Bits() int {
	switch d {
	case F32, I32:
		return 32
	case BF16:
		return 16
	case E4M3, U8:
		return 8
	case E2M1:
		return 4
	case I64:
		return 64
	}
	return 0
}

func (d DType) cType() string {
	switch d {
	case F32:
		return "float"
	case BF16:
		return "uint16_t"
	case E4M3, E2M1, U8:
		return "uint8_t"
	case I32:
		return "int32_t"
	case I64:
		return "int64_t"
	}
	return ""
}

// Round returns f rounded to d, as the matching CUDA conversion does.
func (d DType) Round(f float32) float32 {
	switch d {
	case BF16:
		return FromBF16Bits(BF16Bits(f))
	case E4M3:
		return FromE4M3Bits(E4M3Bits(f))
	}
	return f
}

// BF16Bits returns the bfloat16 encoding of f, rounded to nearest even.
func BF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7fffffff > 0x7f800000 {
		return 0x7fc0 | uint16(u>>16)&0x8000
	}
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

// FromBF16Bits decodes a bfloat16 encoding.
func FromBF16Bits(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

// E4M3Bits encodes f as float8_e4m3fn, rounding to nearest even and saturating to ±448.
func E4M3Bits(f float32) uint8 {
	bits := math.Float32bits(f)
	sign := uint8(bits>>24) & 0x80
	a := bits & 0x7fffffff
	if a > 0x7f800000 {
		return sign | 0x7f
	}
	if a >= 0x43e00000 {
		return sign | 0x7e
	}
	if a < 0x3c800000 {
		m := uint8(math.RoundToEven(float64(math.Float32frombits(a)) * 512))
		return sign | m
	}
	e := int(a>>23) - 127 + 7
	m := (a >> 20) & 7
	rem := a & 0xfffff
	if rem > 0x80000 || rem == 0x80000 && m&1 == 1 {
		m++
		if m == 8 {
			m = 0
			e++
		}
	}
	if e > 15 || e == 15 && m == 7 {
		return sign | 0x7e
	}
	return sign | uint8(e<<3) | uint8(m)
}

// FromE4M3Bits decodes a float8_e4m3fn encoding.
func FromE4M3Bits(b uint8) float32 {
	e, m := int(b>>3)&15, int(b&7)
	var v float32
	switch {
	case e == 15 && m == 7:
		v = float32(math.NaN())
	case e == 0:
		v = float32(m) / 512
	default:
		v = float32(math.Ldexp(1+float64(m)/8, e-7))
	}
	if b&0x80 != 0 {
		return -v
	}
	return v
}

// A RowKind says how a tensor is indexed by row r and column c.
type RowKind uint8

const (
	RowData   RowKind = iota + 1 // a row of D values per r
	ColVector                    // [D], shared by all rows
	RowScalar                    // one value per row group
	Scalar                       // T[0]
)

// A Broadcast says how an extra GEMM epilogue operand is indexed over [M, N].
type Broadcast uint8

const (
	Full   Broadcast = iota // [M, N], indexed at [m, n]
	PerRow                  // [M], indexed at [m]
	PerCol                  // [N], indexed at [n]
)

// A Lambda is a scalar FP32 function of operands $0, $1, ..., written as an
// S-expression such as "(mul $0 (sigmoid $1))" or "(add $0 1.5)".
type Lambda struct {
	src   string
	root  *lambdaNode
	arity int
}

type lambdaNode struct {
	op    string
	arg   int
	value float32
	kids  []*lambdaNode
}

var lambdaArity = map[string]int{
	"add": 2, "sub": 2, "mul": 2, "div": 2, "max": 2, "min": 2,
	"neg": 1, "abs": 1, "exp": 1, "log": 1, "sqrt": 1, "rsqrt": 1, "recip": 1,
	"sigmoid": 1, "silu": 1, "cos": 1, "sin": 1, "bf16": 1, "e4m3": 1,
}

// Identity is the lambda $0.
var Identity = MustLambda("$0")

// ParseLambda parses a lambda body.
func ParseLambda(s string) (Lambda, error) {
	toks := strings.Fields(strings.NewReplacer("(", " ( ", ")", " ) ").Replace(s))
	l := Lambda{src: strings.Join(strings.Fields(s), " ")}
	pos := 0
	root, err := l.parse(toks, &pos, 0)
	if err != nil {
		return Lambda{}, fmt.Errorf("parse lambda %q: %w", s, err)
	}
	if pos != len(toks) {
		return Lambda{}, fmt.Errorf("parse lambda %q: trailing %q", s, toks[pos])
	}
	l.root = root
	return l, nil
}

// MustLambda is like ParseLambda but panics on error.
func MustLambda(s string) Lambda {
	l, err := ParseLambda(s)
	if err != nil {
		panic(err)
	}
	return l
}

func (l *Lambda) parse(toks []string, pos *int, depth int) (*lambdaNode, error) {
	if depth > 64 {
		return nil, fmt.Errorf("too deep")
	}
	if *pos >= len(toks) {
		return nil, fmt.Errorf("unexpected end")
	}
	tok := toks[*pos]
	*pos++
	switch {
	case tok == "(":
		if *pos >= len(toks) {
			return nil, fmt.Errorf("unexpected end")
		}
		op := toks[*pos]
		*pos++
		n, ok := lambdaArity[op]
		if !ok {
			return nil, fmt.Errorf("unknown operator %q", op)
		}
		node := &lambdaNode{op: op}
		for i := 0; i < n; i++ {
			kid, err := l.parse(toks, pos, depth+1)
			if err != nil {
				return nil, err
			}
			node.kids = append(node.kids, kid)
		}
		if *pos >= len(toks) || toks[*pos] != ")" {
			return nil, fmt.Errorf("%s takes %d operands", op, n)
		}
		*pos++
		return node, nil
	case tok == ")":
		return nil, fmt.Errorf("unexpected )")
	case strings.HasPrefix(tok, "$"):
		i, err := strconv.Atoi(tok[1:])
		if err != nil || i < 0 || i > 31 {
			return nil, fmt.Errorf("bad operand %q", tok)
		}
		l.arity = max(l.arity, i+1)
		return &lambdaNode{op: "$", arg: i}, nil
	default:
		f, err := strconv.ParseFloat(tok, 32)
		if err != nil || math.IsInf(f, 0) || math.IsNaN(f) {
			return nil, fmt.Errorf("bad constant %q", tok)
		}
		return &lambdaNode{op: "#", value: float32(f)}, nil
	}
}

// String returns the lambda's normalized source.
func (l Lambda) String() string { return l.src }

// Arity reports one more than the largest operand index used.
func (l Lambda) Arity() int { return l.arity }

// Eval applies l to args in FP32.
func (l Lambda) Eval(args ...float32) float32 { return l.root.eval(args) }

func (n *lambdaNode) eval(args []float32) float32 {
	switch n.op {
	case "$":
		return args[n.arg]
	case "#":
		return n.value
	}
	a := n.kids[0].eval(args)
	var b float32
	if len(n.kids) > 1 {
		b = n.kids[1].eval(args)
	}
	f := func(g func(float64) float64) float32 { return float32(g(float64(a))) }
	switch n.op {
	case "add":
		return a + b
	case "sub":
		return a - b
	case "mul":
		return a * b
	case "div":
		return a / b
	case "max":
		return float32(math.Max(float64(a), float64(b)))
	case "min":
		return float32(math.Min(float64(a), float64(b)))
	case "neg":
		return -a
	case "abs":
		return float32(math.Abs(float64(a)))
	case "exp":
		return f(math.Exp)
	case "log":
		return f(math.Log)
	case "sqrt":
		return f(math.Sqrt)
	case "rsqrt":
		return f(func(x float64) float64 { return 1 / math.Sqrt(x) })
	case "recip":
		return 1 / a
	case "sigmoid":
		return 1 / (1 + f(func(x float64) float64 { return math.Exp(-x) }))
	case "silu":
		return a / (1 + f(func(x float64) float64 { return math.Exp(-x) }))
	case "cos":
		return f(math.Cos)
	case "sin":
		return f(math.Sin)
	case "bf16":
		return BF16.Round(a)
	case "e4m3":
		return E4M3.Round(a)
	}
	panic("unreachable: lambda operator " + n.op)
}

// CUDA returns a C expression computing l from the given operand expressions.
func (l Lambda) CUDA(args ...string) (string, error) {
	if len(args) < l.arity {
		return "", fmt.Errorf("lambda %s needs %d operands, have %d", l, l.arity, len(args))
	}
	return l.root.cuda(args), nil
}

func (n *lambdaNode) cuda(args []string) string {
	switch n.op {
	case "$":
		return "(" + args[n.arg] + ")"
	case "#":
		return floatLiteral(n.value)
	}
	k := make([]string, len(n.kids))
	for i, kid := range n.kids {
		k[i] = kid.cuda(args)
	}
	switch n.op {
	case "add", "sub", "mul", "div":
		sym := map[string]string{"add": "+", "sub": "-", "mul": "*", "div": "/"}[n.op]
		return "(" + k[0] + " " + sym + " " + k[1] + ")"
	case "max":
		return "fmaxf(" + k[0] + ", " + k[1] + ")"
	case "min":
		return "fminf(" + k[0] + ", " + k[1] + ")"
	case "neg":
		return "(-" + k[0] + ")"
	case "abs":
		return "fabsf(" + k[0] + ")"
	case "exp":
		return "expf(" + k[0] + ")"
	case "log":
		return "logf(" + k[0] + ")"
	case "sqrt":
		return "sqrtf(" + k[0] + ")"
	case "rsqrt":
		return "rsqrtf(" + k[0] + ")"
	case "recip":
		return "(1.0f / " + k[0] + ")"
	case "sigmoid":
		return "eg_sigmoid(" + k[0] + ")"
	case "silu":
		return "eg_silu(" + k[0] + ")"
	case "cos":
		return "cosf(" + k[0] + ")"
	case "sin":
		return "sinf(" + k[0] + ")"
	case "bf16":
		return "eg_bf16_to_f32(eg_f32_to_bf16(" + k[0] + "))"
	case "e4m3":
		return "eg_e4m3_to_f32(eg_f32x2_to_e4m3x2(" + k[0] + ", 0.0f) & 0xffu)"
	}
	panic("unreachable: lambda operator " + n.op)
}

func floatLiteral(v float32) string {
	s := strconv.FormatFloat(float64(v), 'g', -1, 32)
	if !strings.ContainsAny(s, ".e") {
		s += ".0"
	}
	return s + "f"
}

// A RowTensor is a row kernel input or output.
type RowTensor struct {
	Name   string
	DType  DType
	Kind   RowKind
	Value  string
	Offset int
	Buffer string
}

func (t RowTensor) buffer() string {
	if t.Buffer != "" {
		return t.Buffer
	}
	return t.Name
}

// A RowValue defines a named map or reduction value in a [RowKernel].
type RowValue struct {
	Name   string
	Reduce string // "", "sum" or "max"
	Body   Lambda
	Args   []string
}

// A RowKernel describes an elementwise map and reduction kernel over rows of D values.
type RowKernel struct {
	Name    string
	D       int
	Inputs  []RowTensor
	Values  []RowValue
	Outputs []RowTensor

	// CUDASource optionally holds pre-emitted CUDA C++ source (including Prelude)
	// when lowered from an upstream kernel generator. When empty, RowKernel emits
	// its own standalone CUDA C++ implementation for host emulation.
	CUDASource string
}

// An Operand is an extra tensor read by a GEMM epilogue.
type Operand struct {
	Name      string
	DType     DType
	Broadcast Broadcast
}

// A GEMM describes a tiled or skinny GEMM step lowered to Tile IR.
type GEMM struct {
	Kind           string // "tile_gemm" or "skinny_gemm" (defaults to "tile_gemm")
	Name           string
	N              int
	K              int
	GLU            bool
	Out            DType
	Epilogue       Lambda
	Extras         []Operand
	CUDASource     string
	Grid           [3]int
	Block          [3]int
	SharedBytes    int
	WorkspaceBytes int
}

// Step represents a kernel step (RowKernel or GEMM) that can be lowered to a
// Tile IR Module and verified against CUDA host emulation.
type Step struct {
	Row  *RowKernel
	GEMM *GEMM
}

// NewRMSNormKernel returns a RowKernel configured for RMSNorm over row width D:
//
//	out[m, c] = x[m, c] * rsqrt(mean(x[m, :]^2) + eps) * weight[c]
func NewRMSNormKernel(name string, d int, eps float32) RowKernel {
	if name == "" {
		name = "rmsnorm_f32"
	}
	if d <= 0 {
		d = 64
	}
	if eps <= 0 {
		eps = 1e-5
	}
	normBody := fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps)
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: F32, Kind: RowData},
			{Name: "weight", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: MustLambda(normBody), Args: []string{"x", "ss", "weight"}},
		},
		Outputs: []RowTensor{
			{Name: "out", DType: F32, Kind: RowData, Value: "y"},
		},
	}
}

// NewResidualRMSNormKernel returns a RowKernel configured for fused ResidualAdd + RMSNorm:
//
//	h[m, c]   = x[m, c] + residual[m, c]
//	out[m, c] = h[m, c] * rsqrt(mean(h[m, :]^2) + eps) * weight[c]
func NewResidualRMSNormKernel(name string, d int, eps float32) RowKernel {
	if name == "" {
		name = "residual_rmsnorm_f32"
	}
	if d <= 0 {
		d = 64
	}
	if eps <= 0 {
		eps = 1e-5
	}
	normBody := fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps)
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: F32, Kind: RowData},
			{Name: "residual", DType: F32, Kind: RowData},
			{Name: "weight", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "h", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
			{Name: "y", Body: MustLambda(normBody), Args: []string{"h", "ss", "weight"}},
		},
		Outputs: []RowTensor{
			{Name: "out", DType: F32, Kind: RowData, Value: "y"},
		},
	}
}

// NewSwiGLUKernel returns a RowKernel configured for elementwise SwiGLU:
//
//	out[m, c] = silu(gate[m, c]) * up[m, c]
func NewSwiGLUKernel(name string, d int) RowKernel {
	if name == "" {
		name = "swiglu_f32"
	}
	if d <= 0 {
		d = 64
	}
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "gate", DType: F32, Kind: RowData},
			{Name: "up", DType: F32, Kind: RowData},
		},
		Values: []RowValue{
			{Name: "y", Body: MustLambda("(mul (silu $0) $1)"), Args: []string{"gate", "up"}},
		},
		Outputs: []RowTensor{
			{Name: "out", DType: F32, Kind: RowData, Value: "y"},
		},
	}
}

// FormatTileIR formats a Tile IR Module into its textual representation.
func FormatTileIR(mod *tileir.Module) string {
	if mod == nil {
		return ""
	}
	return mod.String()
}

// ParseTileIR parses textual Tile IR into a Module.
func ParseTileIR(src string) (*tileir.Module, error) {
	return tileir.ParseString(src)
}

// EncodeTileIR encodes a Tile IR Module into binary Tile IR bytecode.
func EncodeTileIR(mod *tileir.Module) ([]byte, error) {
	if mod == nil {
		return nil, fmt.Errorf("tilebridge: nil tileir module")
	}
	return mod.EncodeBytecode()
}

// StepToTileIR lowers step with [RowToTileIR]. A GEMM step is refused; see
// [GEMMToTileIR].
func StepToTileIR(step Step) (*tileir.Module, error) {
	switch {
	case step.Row != nil:
		return RowToTileIR(step.Row)
	case step.GEMM != nil:
		return GEMMToTileIR(step.GEMM)
	default:
		return nil, fmt.Errorf("tilebridge: unsupported Step (need Row or GEMM)")
	}
}

// StepsToTileIRModules lowers a sequence of steps into Tile IR modules,
// checking that every module round-trips through Format -> Parse and
// encodes to Tile IR bytecode. That is a check of form, not of meaning.
func StepsToTileIRModules(steps []Step) ([]*tileir.Module, error) {
	var modules []*tileir.Module
	for i, st := range steps {
		if st.Row == nil && st.GEMM == nil {
			continue
		}
		mod, err := StepToTileIR(st)
		if err != nil {
			return nil, fmt.Errorf("tilebridge: step %d: %w", i, err)
		}
		text := FormatTileIR(mod)
		parsed, err := ParseTileIR(text)
		if err != nil {
			return nil, fmt.Errorf("tilebridge: step %d parse round-trip: %w", i, err)
		}
		if _, err := EncodeTileIR(parsed); err != nil {
			return nil, fmt.Errorf("tilebridge: step %d bytecode encode: %w", i, err)
		}
		modules = append(modules, mod)
	}
	return modules, nil
}

type tileBuilder struct {
	ops    []*tileir.Operation
	nextID int
}

func (b *tileBuilder) ssa(prefix string) string {
	id := b.nextID
	b.nextID++
	return fmt.Sprintf("%%%s_%d", prefix, id)
}

func (b *tileBuilder) emit(results []string, opCode string, operands []string, attrStr string, ty tileir.Type) *tileir.Operation {
	fullOp := opCode
	if !strings.HasPrefix(fullOp, "cuda_tile.") {
		fullOp = "cuda_tile." + fullOp
	}
	var allParts []string
	allParts = append(allParts, operands...)
	if attrStr != "" {
		allParts = append(allParts, attrStr)
	}
	var raw strings.Builder
	if len(results) > 0 {
		raw.WriteString(strings.Join(results, ", "))
		raw.WriteString(" = ")
	}
	raw.WriteString(fullOp)
	if len(allParts) > 0 {
		raw.WriteString(" ")
		raw.WriteString(strings.Join(allParts, ", "))
	}
	var typeStr string
	if ty != nil {
		typeStr = ty.String()
		raw.WriteString(" : ")
		raw.WriteString(typeStr)
	}
	op := &tileir.Operation{
		Results:    results,
		OpCode:     fullOp,
		Operands:   operands,
		Attributes: attrStr,
		Type:       typeStr,
		TypeVal:    ty,
		Raw:        raw.String(),
	}
	b.ops = append(b.ops, op)
	return op
}

func (b *tileBuilder) constF32(prefix string, val float32, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Float32)
	valStr := strconv.FormatFloat(float64(val), 'e', 8, 32)
	if val == float32(int32(val)) && math.Abs(float64(val)) < 1e6 {
		valStr = fmt.Sprintf("%.1f", val)
	}
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.emit([]string{res}, "constant", nil, attr, ty)
	return res
}

func (b *tileBuilder) constF64(prefix string, val float64, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Float64)
	valStr := fmt.Sprintf("%.1f", val)
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.emit([]string{res}, "constant", nil, attr, ty)
	return res
}

func (b *tileBuilder) constI32(prefix string, val int, shape []int64) string {
	res := b.ssa(prefix)
	ty := tileir.NewTile(shape, tileir.Int32)
	attr := fmt.Sprintf("{value = %d}", val)
	b.emit([]string{res}, "constant", nil, attr, ty)
	return res
}

func (b *tileBuilder) binOpF(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.ssa(opCode)
	b.emit([]string{res}, opCode, []string{lhs, rhs}, "{rounding_mode = nearest_even}", ty)
	return res
}

func (b *tileBuilder) binOpI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.ssa(opCode)
	b.emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = no_signed_wrap}", ty)
	return res
}

func (b *tileBuilder) negF(x string, ty tileir.Type) string {
	res := b.ssa("negf")
	b.emit([]string{res}, "negf", []string{x}, "", ty)
	return res
}

func (b *tileBuilder) absF(x string, ty tileir.Type) string {
	res := b.ssa("absf")
	b.emit([]string{res}, "absf", []string{x}, "", ty)
	return res
}

func (b *tileBuilder) maxF(lhs, rhs string, ty tileir.Type) string {
	res := b.ssa("maxf")
	b.emit([]string{res}, "maxf", []string{lhs, rhs}, "", ty)
	return res
}

func (b *tileBuilder) minF(lhs, rhs string, ty tileir.Type) string {
	res := b.ssa("minf")
	b.emit([]string{res}, "minf", []string{lhs, rhs}, "", ty)
	return res
}

func (b *tileBuilder) cmpF(pred, lhs, rhs string, shape []int64) string {
	res := b.ssa("cmpf")
	ty := tileir.NewTile(shape, tileir.Int1)
	attr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = ordered}", pred)
	b.emit([]string{res}, "cmpf", []string{lhs, rhs}, attr, ty)
	return res
}

func (b *tileBuilder) selectF(cond, tVal, fVal string, ty tileir.Type) string {
	res := b.ssa("sel")
	b.emit([]string{res}, "select", []string{cond, tVal, fVal}, "", ty)
	return res
}

func (b *tileBuilder) ftof(x string, dstTy tileir.Type) string {
	res := b.ssa("ftof")
	b.emit([]string{res}, "ftof", []string{x}, "{rounding_mode = nearest_even}", dstTy)
	return res
}

func (b *tileBuilder) reshape(x string, dstTy tileir.Type) string {
	res := b.ssa("reshape")
	b.emit([]string{res}, "reshape", []string{x}, "", dstTy)
	return res
}

func (b *tileBuilder) broadcast(x string, dstTy tileir.Type) string {
	res := b.ssa("bcast")
	b.emit([]string{res}, "broadcast", []string{x}, "", dstTy)
	return res
}

func (b *tileBuilder) extiU64(x string, shape []int64) string {
	res := b.ssa("exti")
	ty := tileir.NewTile(shape, tileir.Int64)
	b.emit([]string{res}, "exti", []string{x}, "{signedness = unsigned}", ty)
	return res
}

func (b *tileBuilder) offsetPtr(basePtr, idxI64 string, shape []int64) string {
	ptrTileTy := tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
	baseTile := basePtr
	if len(shape) > 0 {
		if len(shape) == 1 && shape[0] == 1 {
			baseTile = b.reshape(basePtr, ptrTileTy)
		} else {
			r1 := b.reshape(basePtr, tileir.NewTile([]int64{1}, tileir.NewPointer(tileir.Float32)))
			baseTile = b.broadcast(r1, ptrTileTy)
		}
	}
	res := b.ssa("ptr")
	b.emit([]string{res}, "offset", []string{baseTile, idxI64}, "", ptrTileTy)
	return res
}

func (b *tileBuilder) loadTile(ptrTile, tokIn string, shape []int64) (string, string) {
	val := b.ssa("ld")
	tokOut := b.ssa("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

func (b *tileBuilder) storeTile(ptrTile, val, tokIn string, shape []int64) string {
	tokOut := b.ssa("tok")
	_ = shape
	b.emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// loadMasked loads the lanes of ptrTile where mask is set and pad elsewhere.
func (b *tileBuilder) loadMasked(ptrTile, mask, pad, tokIn string, shape []int64) (string, string) {
	val := b.ssa("ld")
	tokOut := b.ssa("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, mask, pad, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

// storeMasked stores the lanes of val where mask is set.
func (b *tileBuilder) storeMasked(ptrTile, val, mask, tokIn string) string {
	tokOut := b.ssa("tok")
	b.emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, mask, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// emitExp emits cuda_tile.exp with full rounding.
func (b *tileBuilder) emitExp(x string, shape []int64) string {
	res := b.ssa("exp")
	b.emit([]string{res}, "exp", []string{x}, "{rounding_mode = full}", tileir.NewTile(shape, tileir.Float32))
	return res
}

// emitRsqrt emits cuda_tile.rsqrt.
func (b *tileBuilder) emitRsqrt(x string, shape []int64) string {
	res := b.ssa("rsqrt")
	b.emit([]string{res}, "rsqrt", []string{x}, "", tileir.NewTile(shape, tileir.Float32))
	return res
}

func (b *tileBuilder) emitSigmoid(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	nx := b.negF(x, ty)
	ex := b.emitExp(nx, shape)
	cOne := b.constF32("one", 1.0, shape)
	den := b.binOpF("addf", cOne, ex, ty)
	return b.binOpF("divf", cOne, den, ty)
}

func (b *tileBuilder) emitSiLU(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	sig := b.emitSigmoid(x, shape)
	return b.binOpF("mulf", x, sig, ty)
}

func (b *tileBuilder) emitLambda(l Lambda, args []string, shape []int64) (string, error) {
	if l.root == nil {
		if len(args) == 0 {
			return b.constF32("zero", 0, shape), nil
		}
		return args[0], nil
	}
	ty := tileir.NewTile(shape, tileir.Float32)
	var walk func(n *lambdaNode) (string, error)
	walk = func(n *lambdaNode) (string, error) {
		switch n.op {
		case "$":
			if n.arg < 0 || n.arg >= len(args) {
				return "", fmt.Errorf("tilebridge: lambda arg $%d out of range (have %d)", n.arg, len(args))
			}
			return args[n.arg], nil
		case "#":
			return b.constF32("lit", n.value, shape), nil
		}
		var kids []string
		for _, k := range n.kids {
			kv, err := walk(k)
			if err != nil {
				return "", err
			}
			kids = append(kids, kv)
		}
		switch n.op {
		case "add":
			return b.binOpF("addf", kids[0], kids[1], ty), nil
		case "sub":
			return b.binOpF("subf", kids[0], kids[1], ty), nil
		case "mul":
			return b.binOpF("mulf", kids[0], kids[1], ty), nil
		case "div":
			return b.binOpF("divf", kids[0], kids[1], ty), nil
		case "max":
			return b.maxF(kids[0], kids[1], ty), nil
		case "min":
			return b.minF(kids[0], kids[1], ty), nil
		case "neg":
			return b.negF(kids[0], ty), nil
		case "abs":
			return b.absF(kids[0], ty), nil
		case "recip":
			one := b.constF32("one", 1.0, shape)
			return b.binOpF("divf", one, kids[0], ty), nil
		case "rsqrt":
			return b.emitRsqrt(kids[0], shape), nil
		case "sqrt":
			rs := b.emitRsqrt(kids[0], shape)
			return b.binOpF("mulf", kids[0], rs, ty), nil
		case "exp":
			return b.emitExp(kids[0], shape), nil
		case "sigmoid":
			return b.emitSigmoid(kids[0], shape), nil
		case "silu":
			return b.emitSiLU(kids[0], shape), nil
		default:
			return "", fmt.Errorf("tilebridge: unsupported lambda op %q in TileIR lowering", n.op)
		}
	}
	return walk(l.root)
}

func encodeTypedBytes(dt DType, vals []float32) []byte {
	switch dt {
	case BF16:
		b := make([]byte, 2*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint16(b[2*i:], BF16Bits(v))
		}
		return b
	case E4M3:
		b := make([]byte, len(vals))
		for i, v := range vals {
			b[i] = E4M3Bits(v)
		}
		return b
	default:
		b := make([]byte, 4*len(vals))
		for i, v := range vals {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
		}
		return b
	}
}

func decodeTypedBytes(dt DType, raw []byte) []float32 {
	switch dt {
	case BF16:
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = FromBF16Bits(binary.LittleEndian.Uint16(raw[2*i:]))
		}
		return out
	case E4M3:
		out := make([]float32, len(raw))
		for i, b := range raw {
			out[i] = FromE4M3Bits(b)
		}
		return out
	default:
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
		}
		return out
	}
}

func makeHostEmuWorkDir() (string, func(), error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", nil, err
	}
	base := home + "/tmp/lib-wt-llama-megakernel/20261026-tileir-bridge"
	if err := os.MkdirAll(base, 0o755); err != nil {
		return "", nil, err
	}
	dir, err := os.MkdirTemp(base, "emu-*")
	if err != nil {
		return "", nil, err
	}
	return dir, func() { _ = os.RemoveAll(dir) }, nil
}

const standaloneEmuPrelude = `#ifndef EG_TILEBRIDGE_PRELUDE
#define EG_TILEBRIDGE_PRELUDE
#define EG_DEV static __device__ __forceinline__
EG_DEV float eg_bf16_to_f32(uint32_t b) { return __uint_as_float((b & 0xffffu) << 16); }
EG_DEV uint16_t eg_f32_to_bf16(float f) { return eg_emu_f32_to_bf16(f); }
EG_DEV float eg_e4m3_to_f32(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    float v;
    if (e == 0) v = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) v = __uint_as_float(0x7fc00000u);
    else v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    return (b & 0x80u) ? -v : v;
}
EG_DEV uint16_t eg_f32x2_to_e4m3x2(float lo, float hi) {
    return eg_emu_f32_to_e4m3(lo) | ((uint16_t)eg_emu_f32_to_e4m3(hi) << 8);
}
EG_DEV float eg_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
EG_DEV float eg_silu(float x) { return x / (1.0f + expf(-x)); }
#endif
`

func emitStandaloneRowCUDA(k RowKernel) (string, error) {
	var b strings.Builder
	b.WriteString(standaloneEmuPrelude)
	params := []string{"int rows"}
	seen := make(map[string]bool)
	for _, in := range k.Inputs {
		buf := in.buffer()
		if !seen[buf] {
			seen[buf] = true
			dt := in.DType
			if dt == 0 {
				dt = F32
			}
			params = append(params, "const "+dt.cType()+"* __restrict__ "+buf)
		}
	}
	for _, o := range k.Outputs {
		dt := o.DType
		if dt == 0 {
			dt = F32
		}
		params = append(params, dt.cType()+"* __restrict__ "+o.Name)
	}
	fmt.Fprintf(&b, "__global__ void %s(%s) {\n", k.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    const int r = blockIdx.x;\n    if (r >= rows || threadIdx.x != 0) return;\n")
	fmt.Fprintf(&b, "    constexpr int D = %d;\n", k.D)
	for _, in := range k.Inputs {
		buf := in.buffer()
		switch in.Kind {
		case ColVector:
			fmt.Fprintf(&b, "    float %s_v[D];\n    for (int c = 0; c < D; ++c) %s_v[c] = (float)%s[%d + c];\n", in.Name, in.Name, buf, in.Offset)
		case RowScalar:
			fmt.Fprintf(&b, "    float %s_v[D];\n    for (int c = 0; c < D; ++c) %s_v[c] = (float)%s[%d + r];\n", in.Name, in.Name, buf, in.Offset)
		case Scalar:
			fmt.Fprintf(&b, "    float %s_v[D];\n    for (int c = 0; c < D; ++c) %s_v[c] = (float)%s[%d];\n", in.Name, in.Name, buf, in.Offset)
		default:
			fmt.Fprintf(&b, "    float %s_v[D];\n    for (int c = 0; c < D; ++c) %s_v[c] = (float)%s[%d + r * D + c];\n", in.Name, in.Name, buf, in.Offset)
		}
	}
	for _, v := range k.Values {
		cArgs := make([]string, len(v.Args))
		for i, a := range v.Args {
			cArgs[i] = a + "_v[c]"
		}
		expr, err := v.Body.CUDA(cArgs...)
		if err != nil {
			return "", err
		}
		fmt.Fprintf(&b, "    float %s_v[D];\n", v.Name)
		switch v.Reduce {
		case "sum":
			fmt.Fprintf(&b, "    {\n        double s = 0.0;\n        for (int c = 0; c < D; ++c) s += (double)(%s);\n        for (int c = 0; c < D; ++c) %s_v[c] = (float)s;\n    }\n", expr, v.Name)
		case "max":
			fmt.Fprintf(&b, "    {\n        float m = -1e30f;\n        for (int c = 0; c < D; ++c) m = fmaxf(m, %s);\n        for (int c = 0; c < D; ++c) %s_v[c] = m;\n    }\n", expr, v.Name)
		default:
			fmt.Fprintf(&b, "    for (int c = 0; c < D; ++c) %s_v[c] = %s;\n", v.Name, expr)
		}
	}
	for _, o := range k.Outputs {
		fmt.Fprintf(&b, "    for (int c = 0; c < D; ++c) %s[r * D + c] = %s_v[c];\n", o.Name, o.Value)
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// runRowKernelHostEmu runs k's CUDA C++ under cudahostemu and returns each
// output, by name.
func runRowKernelHostEmu(ctx context.Context, k RowKernel, inputs map[string][]float32, rows, d int) (map[string][]float32, error) {
	inTypes := make(map[string]DType)
	for _, in := range k.Inputs {
		dt := in.DType
		if dt == 0 {
			dt = F32
		}
		inTypes[in.buffer()] = dt
	}
	outTypes := make(map[string]DType)
	for _, o := range k.Outputs {
		dt := o.DType
		if dt == 0 {
			dt = F32
		}
		outTypes[o.Name] = dt
	}

	var argNames []string
	seen := make(map[string]bool)
	for _, in := range k.Inputs {
		buf := in.buffer()
		if !seen[buf] {
			seen[buf] = true
			argNames = append(argNames, buf)
		}
	}
	for _, o := range k.Outputs {
		argNames = append(argNames, o.Name)
	}

	var cbufs []cudahostemu.Buffer
	for _, name := range argNames {
		if dt, isOut := outTypes[name]; isOut {
			cbufs = append(cbufs, cudahostemu.Buffer{
				Name:  name,
				CType: dt.cType(),
				Data:  make([]byte, rows*d*dt.Bits()/8),
			})
		} else {
			dt := inTypes[name]
			cbufs = append(cbufs, cudahostemu.Buffer{
				Name:  name,
				CType: dt.cType(),
				Data:  encodeTypedBytes(dt, inputs[name]),
			})
		}
	}

	src := k.CUDASource
	var gridX, blockX int
	if src == "" {
		var err error
		src, err = emitStandaloneRowCUDA(k)
		if err != nil {
			return nil, err
		}
		gridX, blockX = rows, 1
	} else {
		if k.D <= 1024 {
			gridX = (rows + 7) / 8
		} else {
			gridX = rows
		}
		blockX = 256
	}
	launch := fmt.Sprintf("eg_emu_launch(dim3(%d), dim3(%d), 0, %s, %d, %s)",
		gridX, blockX, k.Name, rows, strings.Join(argNames, ", "))

	dir, cleanup, err := makeHostEmuWorkDir()
	if err != nil {
		return nil, err
	}
	defer cleanup()

	res, err := cudahostemu.Run(ctx, dir, cudahostemu.Program{
		Source:  src,
		Launch:  launch,
		Buffers: cbufs,
		Flags:   strings.Fields(os.Getenv("EG_EMU_FLAGS")),
	})
	if errors.Is(err, cudahostemu.ErrNoCompiler) {
		return nil, err
	}
	if err != nil {
		return nil, err
	}
	outs := make(map[string][]float32, len(k.Outputs))
	for _, o := range k.Outputs {
		outs[o.Name] = decodeTypedBytes(outTypes[o.Name], res[o.Name])
	}
	return outs, nil
}
