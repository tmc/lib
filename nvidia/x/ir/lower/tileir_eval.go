package lower

import (
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// stripComments returns a copy of mod built from its structured fields only:
// no comments, no debug locations, no block lists and no Operation.Raw text,
// which the printer prefers to the fields the encoder reads. Every check in
// this package sees the stripped module, so nothing but operations can
// carry meaning into a verdict.
func stripComments(mod *tileir.Module) (*tileir.Module, error) {
	if mod == nil {
		return nil, errors.New("tileirlower: nil tileir module")
	}
	out := &tileir.Module{Name: mod.Name, Producer: mod.Producer, Globals: mod.Globals}
	for _, fn := range mod.Functions {
		if fn == nil {
			return nil, errors.New("tileirlower: nil function")
		}
		c := &tileir.Function{Name: fn.Name, Entry: fn.Entry, Returns: slices.Clone(fn.Returns)}
		for _, p := range fn.Params {
			cp := *p
			c.Params = append(c.Params, &cp)
		}
		for _, op := range fn.Operations {
			sop, err := stripOp(op)
			if err != nil {
				return nil, err
			}
			c.Operations = append(c.Operations, sop)
		}
		out.Functions = append(out.Functions, c)
	}
	return out, nil
}

// evalModule runs the first function of mod once per block of grid.
//
// It strips comments, encodes the module to bytecode (the encoder checks
// it against the cuda-tile operation table, [tileir.Module.CheckOpTable]),
// decodes the bytecode and interprets the decoded operations. It therefore sees exactly the operations tileiras
// would be given, and nothing else: no comment, tileValue name or Go-side
// description of the kernel. bufs maps parameter names, without the leading
// %, to FP32 buffers; stores write into them. A scalar f32 parameter takes
// its value from a one-element buffer. evalBuffers is the same for
// buffers of any element type.
//
// The interpreter is a debugging aid and a check of the module against an
// independent reference. It is not itself a reference.
func evalModule(mod *tileir.Module, grid [3]int, bufs map[string][]float32) error {
	typed := make(map[string]any, len(bufs))
	for name, buf := range bufs {
		typed[name] = buf
	}
	return evalBuffers(mod, grid, typed, nil)
}

// evalBuffers is evalModule for buffers of any element type; see
// [EvalBuffers] and newBuffer.
func evalBuffers(mod *tileir.Module, grid [3]int, bufs map[string]any, out io.Writer) error {
	stripped, err := stripComments(mod)
	if err != nil {
		return err
	}
	if len(stripped.Functions) == 0 {
		return errors.New("tileirlower: module has no functions")
	}
	params := stripped.Functions[0].Params
	data, err := stripped.EncodeBytecodeVersion(evalVersion(stripped))
	if err != nil {
		return fmt.Errorf("tileirlower: encode: %w", err)
	}
	bm, err := tileir.DecodeBytecodeBytes(data)
	if err != nil {
		return fmt.Errorf("tileirlower: decode: %w", err)
	}
	if len(bm.Functions) == 0 {
		return errors.New("tileirlower: decoded module has no functions")
	}
	fn := bm.Functions[0]
	if fn.BodyDecodeError != nil {
		return fmt.Errorf("tileirlower: decode body: %w", fn.BodyDecodeError)
	}
	sig, ok := fn.Signature.(*tileir.FunctionType)
	if !ok || len(sig.Inputs) != len(params) {
		return errors.New("tileirlower: decoded signature disagrees with parameters")
	}
	in := &interp{version: bm.Version, grid: grid, out: out}
	for i, p := range params {
		name := strings.TrimPrefix(p.Name, "%")
		data, ok := bufs[name]
		if !ok {
			return fmt.Errorf("tileirlower: no buffer for parameter %s", p.Name)
		}
		tt, ok := sig.Inputs[i].(*tileir.TileType)
		if !ok || len(tt.Shape) != 0 {
			return fmt.Errorf("tileirlower: parameter %s is not a scalar", p.Name)
		}
		elem := tt.ElementType
		pt, pointer := elem.(*tileir.PointerType)
		if pointer {
			elem = pt.Pointee
		}
		if pointer && pt.Attr == "multicast" {
			first, err := in.addReplicas(data, elem.Kind())
			if err != nil {
				return fmt.Errorf("tileirlower: parameter %s: %w", p.Name, err)
			}
			in.params = append(in.params, &tileValue{typ: tt, ptr: []ptrRef{{buf: first}}})
			continue
		}
		buf, err := newBuffer(data, elem.Kind())
		if err != nil {
			return fmt.Errorf("tileirlower: parameter %s: %w", p.Name, err)
		}
		in.bufs = append(in.bufs, buf)
		if pointer {
			in.params = append(in.params, &tileValue{typ: tt, ptr: []ptrRef{{buf: len(in.bufs) - 1}}})
			continue
		}
		// A scalar parameter takes its value from a one-element buffer.
		if buf.len() != 1 {
			return fmt.Errorf("tileirlower: scalar parameter %s needs a one-element buffer, got %d", p.Name, buf.len())
		}
		v := newValue(tt)
		buf.load(v, 0, 0)
		in.params = append(in.params, v)
	}
	if err := in.addGlobals(bm.Globals); err != nil {
		return fmt.Errorf("tileirlower: %w", err)
	}
	for z := 0; z < grid[2]; z++ {
		for y := 0; y < grid[1]; y++ {
			for x := 0; x < grid[0]; x++ {
				if err := in.run(fn.Operations, [3]int{x, y, z}); err != nil {
					return fmt.Errorf("tileirlower: block (%d,%d,%d): %w", x, y, z, err)
				}
			}
		}
	}
	return nil
}

// evalVersion returns the bytecode version the interpreter encodes mod
// at: tileir.DefaultBytecodeVersion, or the first newer one that has the
// features mod uses, such as the multimem operations of 13.5.
func evalVersion(mod *tileir.Module) tileir.BytecodeVersion {
	for _, v := range tileir.ASTBytecodeVersions() {
		if !versionBefore(v, tileir.DefaultBytecodeVersion) && mod.CheckTarget(tileir.Target{Version: v}) == nil {
			return v
		}
	}
	return tileir.DefaultBytecodeVersion
}

func versionBefore(a, b tileir.BytecodeVersion) bool {
	return a.Major < b.Major || a.Major == b.Major && a.Minor < b.Minor
}

type ptrRef struct {
	buf int
	off int64
}

// A value is a tile, a token or a view. Exactly one of f, i and ptr holds
// a tile's elements, chosen by the element type; a token has none, and a
// view has view set.
type tileValue struct {
	typ    *tileir.TileType // nil for a token or a view
	f      []float64
	raw    []uint64 // exact loaded/moved bit patterns for floating-point elements
	rawSet []bool
	i      []int64
	ptr    []ptrRef
	view   *tileView
}

func (v *tileValue) kind() tileir.TypeKind {
	if v.typ == nil {
		return tileir.KindToken
	}
	return v.typ.ElementType.Kind()
}

type interp struct {
	version tileir.BytecodeVersion
	params  []*tileValue
	bufs    []*buffer
	globals map[string]int // the buffer of each global, by symbol

	// replicas holds, for the buffer a multicast pointer points to, the
	// buffers of every replica of its memory, that one first.
	replicas map[int][]int
	grid     [3]int    // the blocks along each dimension of the launch
	out      io.Writer // where print_tko writes, or nil for nowhere
}

func elements(t *tileir.TileType) int {
	n := 1
	for _, d := range t.Shape {
		n *= int(d)
	}
	return n
}

func isFloat(k tileir.TypeKind) bool {
	switch k {
	case tileir.KindFloat16, tileir.KindBFloat16, tileir.KindFloat32, tileir.KindFloat64,
		tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0, tileir.KindFloat4E2M1:
		return true
	}
	return false
}

func intBits(k tileir.TypeKind) uint {
	switch k {
	case tileir.KindInt1:
		return 1
	case tileir.KindInt8:
		return 8
	case tileir.KindInt16:
		return 16
	case tileir.KindInt32:
		return 32
	case tileir.KindInt64:
		return 64
	}
	return 0
}

// wrap reduces v to a signed integer of the given width.
func wrap(v int64, bits uint) int64 {
	if bits == 64 {
		return v
	}
	if bits == 1 {
		return v & 1
	}
	shift := 64 - bits
	return v << shift >> shift
}

func unsigned(v int64, bits uint) uint64 {
	if bits == 64 {
		return uint64(v)
	}
	return uint64(v) & (1<<bits - 1)
}

// round returns f rounded to nearest even in the floating-point type k.
func round(k tileir.TypeKind, f float64) float64 {
	switch k {
	case tileir.KindFloat32:
		return float64(float32(f))
	case tileir.KindFloat16:
		return float64(cuda.F16frombits(cuda.F16bits(oddFloat32(f))))
	case tileir.KindBFloat16:
		return float64(cuda.BF16frombits(cuda.BF16bits(oddFloat32(f))))
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0, tileir.KindFloat4E2M1:
		return floatOf(k, floatBits(k, f))
	}
	return f
}

func tileAttr(op *tileir.Operation, name string) string {
	a := strings.TrimSpace(op.Attributes)
	a = strings.TrimSuffix(strings.TrimPrefix(a, "{"), "}")
	for _, field := range tileir.SplitOperands(a) {
		k, v, ok := strings.Cut(field, "=")
		if !ok {
			if strings.TrimSpace(field) == name {
				return "unit"
			}
			continue
		}
		if strings.TrimSpace(k) == name {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func resultTypes(op *tileir.Operation) []tileir.Type {
	if ft, ok := op.TypeVal.(*tileir.FunctionType); ok {
		return ft.Results
	}
	if op.TypeVal == nil {
		return nil
	}
	return []tileir.Type{op.TypeVal}
}

func (in *interp) run(ops []*tileir.Operation, block [3]int) error {
	env := make(map[string]*tileValue)
	for i, p := range in.params {
		env[fmt.Sprintf("%%arg%d", i)] = p
	}
	for idx, op := range ops {
		args := make([]*tileValue, len(op.Operands))
		for i, name := range op.Operands {
			v, ok := env[name]
			if !ok {
				return fmt.Errorf("op %d %s: undefined operand %s", idx, op.OpCode, name)
			}
			args[i] = v
		}
		types := resultTypes(op)
		results, out, err := in.apply(op, args, types, env, block)
		if err != nil {
			return fmt.Errorf("op %d %s: %w", idx, op.OpCode, err)
		}
		if out != nil {
			// Only a return leaves every operation around it.
			if out.term != "cuda_tile.return" {
				return fmt.Errorf("op %d %s: %s outside a loop", idx, op.OpCode, out.term)
			}
			return nil
		}
		if strings.TrimPrefix(op.OpCode, "cuda_tile.") == "return" {
			return nil
		}
		if len(results) != len(op.Results) {
			return fmt.Errorf("op %d %s: %d results, want %d", idx, op.OpCode, len(results), len(op.Results))
		}
		for i, r := range op.Results {
			env[r] = results[i]
		}
	}
	return errors.New("function has no return")
}

func tileOf(t tileir.Type) (*tileir.TileType, error) {
	tt, ok := t.(*tileir.TileType)
	if !ok || tt == nil {
		return nil, fmt.Errorf("result type %v is not a tile", t)
	}
	return tt, nil
}

func newValue(t *tileir.TileType) *tileValue {
	v := &tileValue{typ: t}
	n := elements(t)
	switch k := t.ElementType.Kind(); {
	case k == tileir.KindPointer:
		v.ptr = make([]ptrRef, n)
	case isFloat(k):
		v.f = make([]float64, n)
	default:
		v.i = make([]int64, n)
	}
	return v
}

// A call is one application of a region-free operation.
type call struct {
	in    *interp
	op    *tileir.Operation
	name  string           // op.OpCode without the dialect prefix
	args  []*tileValue     // operands
	types []tileir.Type    // result types
	rt    *tileir.TileType // types[0]; nil unless the stepOp's result is tileResult
	block [3]int
}

// A stepOp is the interpretation of one region-free operation.
type stepOp struct {
	name   string // without the dialect prefix
	step   func(c *call) ([]*tileValue, error)
	result resultCheck
}

// A resultCheck says what step requires of an operation's result types
// before it runs the operation.
type resultCheck int

const (
	tileResult resultCheck = iota // the first result is a tile, passed as call.rt
	someResult                    // there is a result, of any type
	anyResults                    // nothing
)

// stepOps returns the region-free operations the interpreter runs. Each
// category of operation lists its own in its own file; an operation is
// added there, not here.
func stepOps() []stepOp {
	return slices.Concat(
		constSteps(),
		memorySteps(),
		atomicSteps(),
		multimemSteps(),
		arithSteps(),
		bitwiseSteps(),
		mathSteps(),
		convertSteps(),
		compareSteps(),
		shapeSteps(),
		matmulSteps(),
		utilitySteps(),
		controlSteps(),
	)
}

// stepIndex is stepOps by name, built on first use; see regionIndex.
var stepIndex struct {
	once sync.Once
	ops  map[string]stepOp
}

func lookupStep(name string) (stepOp, bool) {
	stepIndex.once.Do(func() {
		stepIndex.ops = make(map[string]stepOp)
		for _, so := range stepOps() {
			stepIndex.ops[so.name] = so
		}
	})
	so, ok := stepIndex.ops[name]
	return so, ok
}

func (in *interp) step(op *tileir.Operation, args []*tileValue, types []tileir.Type, block [3]int) ([]*tileValue, error) {
	name := strings.TrimPrefix(op.OpCode, "cuda_tile.")
	so, ok := lookupStep(name)
	c := &call{in: in, op: op, name: name, args: args, types: types, block: block}
	if ok && so.result == anyResults {
		return so.step(c)
	}
	if len(types) == 0 {
		return nil, fmt.Errorf("operation %s has no result type", name)
	}
	rt, err := tileOf(types[0])
	if err != nil && !(ok && so.result == someResult) {
		return nil, err
	}
	if !ok {
		return nil, fmt.Errorf("no interpretation for %s", op.OpCode)
	}
	c.rt = rt
	return so.step(c)
}

func one(v *tileValue, err error) ([]*tileValue, error) {
	if err != nil {
		return nil, err
	}
	return []*tileValue{v}, nil
}

func b2i(b bool) int64 {
	if b {
		return 1
	}
	return 0
}
