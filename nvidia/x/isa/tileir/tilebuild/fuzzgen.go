package tilebuild

import (
	"encoding/binary"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// Tape supplies deterministic typed decisions to [GenerateProgram].
// *github.com/tmc/fuzztape.Tape satisfies this interface directly.
type Tape interface {
	Byte() byte
	Bool() bool
	IntN(n int) int
	Uint64() uint64
}

// BytesTape is a minimal [Tape] backed by a byte slice.
// Once exhausted, it yields zeros deterministically.
type BytesTape struct {
	data []byte
	pos  int
}

// NewBytesTape returns a [BytesTape] that reads decisions from data.
func NewBytesTape(data []byte) *BytesTape {
	return &BytesTape{data: data}
}

// Byte returns the next byte from the tape, or 0 if exhausted.
func (t *BytesTape) Byte() byte {
	if t == nil || t.pos >= len(t.data) {
		return 0
	}
	b := t.data[t.pos]
	t.pos++
	return b
}

// Bool returns the low bit of the next byte.
func (t *BytesTape) Bool() bool {
	return t.Byte()&1 != 0
}

// IntN returns a value in [0, n), or 0 if n <= 1.
func (t *BytesTape) IntN(n int) int {
	if n <= 1 {
		return 0
	}
	if n <= 256 {
		return int(t.Byte()) % n
	}
	return int(t.Uint64() % uint64(n))
}

// Uint64 reads up to 8 little-endian bytes, zero-padding past the end.
func (t *BytesTape) Uint64() uint64 {
	var buf [8]byte
	for i := range buf {
		buf[i] = t.Byte()
	}
	return binary.LittleEndian.Uint64(buf[:])
}

// FuzzConfig bounds the size and structure of a generated Tile IR program.
// The zero value uses sensible defaults with bounded loops enabled.
type FuzzConfig struct {
	ModuleName   string // default "fuzz_mod"
	FuncName     string // default "fuzz_kernel"
	MinOps       int    // default 4
	MaxOps       int    // default 24
	MaxLoops     int    // default 2
	MaxLoopOps   int    // default 8
	DisableLoops bool   // if true, do not emit cuda_tile.for
}

func (c FuzzConfig) withDefaults() FuzzConfig {
	if c.ModuleName == "" {
		c.ModuleName = "fuzz_mod"
	}
	if c.FuncName == "" {
		c.FuncName = "fuzz_kernel"
	}
	if c.MinOps <= 0 {
		c.MinOps = 4
	}
	if c.MaxOps < c.MinOps {
		c.MaxOps = max(c.MinOps, 24)
	}
	if c.MaxLoops <= 0 {
		c.MaxLoops = 2
	}
	if c.MaxLoopOps <= 0 {
		c.MaxLoopOps = 8
	}
	return c
}

// GeneratedParam describes one entry function parameter of a [GeneratedProgram].
type GeneratedParam struct {
	Name        string      // parameter name without leading "%"
	ElementType tileir.Type // pointee element type (Float32 or Int32)
	Elements    int         // total number of elements in the backing buffer
	Output      bool        // true for output buffers
}

// GeneratedProgram holds a valid-by-construction Tile IR module and metadata
// describing its entry parameters and tensor geometry.
type GeneratedProgram struct {
	Module     *tileir.Module
	TileShape  []int64
	TensorDims []int64
	Grid       [3]int
	Params     []GeneratedParam
}

var validTileShapes = [][]int64{
	{16},
	{32},
	{64},
	{16, 16},
}

var cmpPredicates = []string{
	"equal",
	"not_equal",
	"less_than",
	"less_than_or_equal",
	"greater_than",
	"greater_than_or_equal",
}

var f32ConstPool = []float32{
	0.0,
	1.0,
	-1.0,
	0.5,
	2.0,
	-0.25,
	3.5,
	0.125,
}

var i32ConstPool = []int{
	0,
	1,
	-1,
	2,
	3,
	7,
	15,
	-5,
}

type valuePools struct {
	tileF32   []string
	tileI32   []string
	tileI1    []string
	scalarF32 []string
	scalarI32 []string
	scalarI1  []string
	tokens    []string
}

func (p *valuePools) clone() *valuePools {
	return &valuePools{
		tileF32:   append([]string(nil), p.tileF32...),
		tileI32:   append([]string(nil), p.tileI32...),
		tileI1:    append([]string(nil), p.tileI1...),
		scalarF32: append([]string(nil), p.scalarF32...),
		scalarI32: append([]string(nil), p.scalarI32...),
		scalarI1:  append([]string(nil), p.scalarI1...),
		tokens:    append([]string(nil), p.tokens...),
	}
}

type fuzzGen struct {
	tape      Tape
	cfg       FuzzConfig
	b         Builder
	tileShape []int64
	tileF32Ty *tileir.TileType
	tileI32Ty *tileir.TileType
	tileI1Ty  *tileir.TileType
	scalF32Ty *tileir.TileType
	scalI32Ty *tileir.TileType
	scalI1Ty  *tileir.TileType

	pvInF0 string
	pvInF1 string
	pvInI0 string
	pvF32  *tileir.PartitionViewType
	pvI32  *tileir.PartitionViewType
	idx    []string

	loopsEmitted int
}

// GenerateProgram generates a valid-by-construction Tile IR module driven by
// decisions drawn from tape. If tape is nil, an empty [BytesTape] is used.
//
// The generated entry function takes typed pointer parameters (in_f0, in_f1,
// in_i0, out_f, out_i), builds static tensor and partition views over a
// power-of-two tile shape, executes a sequence of typed SSA tile and scalar
// operations (including arithmetic, bitwise, comparison, select, conversion,
// token joining, and bounded cuda_tile.for loops), and stores the final f32
// and i32 tiles through store_view_tko.
func GenerateProgram(tape Tape, cfg FuzzConfig) *GeneratedProgram {
	if tape == nil {
		tape = NewBytesTape(nil)
	}
	cfg = cfg.withDefaults()

	tileShape := append([]int64(nil), validTileShapes[tape.IntN(len(validTileShapes))]...)
	var (
		tensorDims []int64
		strides    []int64
		grid       [3]int
		totalElems int
	)
	if len(tileShape) == 1 {
		gx := 1 + tape.IntN(2)
		grid = [3]int{gx, 1, 1}
		tensorDims = []int64{int64(gx) * tileShape[0]}
		strides = []int64{1}
		totalElems = int(tensorDims[0])
	} else {
		gx := 1 + tape.IntN(2)
		gy := 1 + tape.IntN(2)
		grid = [3]int{gx, gy, 1}
		rows := int64(gy) * tileShape[0]
		cols := int64(gx) * tileShape[1]
		tensorDims = []int64{rows, cols}
		strides = []int64{cols, 1}
		totalElems = int(rows * cols)
	}

	tvF32 := &tileir.TensorViewType{Shape: tensorDims, Strides: strides, ElementType: tileir.Float32}
	tvI32 := &tileir.TensorViewType{Shape: tensorDims, Strides: strides, ElementType: tileir.Int32}
	pvF32 := &tileir.PartitionViewType{TileShape: tileShape, View: tvF32, Padding: tileir.PadZero}
	pvI32 := &tileir.PartitionViewType{TileShape: tileShape, View: tvI32, Padding: tileir.PadZero}

	g := &fuzzGen{
		tape:      tape,
		cfg:       cfg,
		tileShape: tileShape,
		tileF32Ty: tileir.NewTile(tileShape, tileir.Float32),
		tileI32Ty: tileir.NewTile(tileShape, tileir.Int32),
		tileI1Ty:  tileir.NewTile(tileShape, tileir.Int1),
		scalF32Ty: tileir.NewTile(nil, tileir.Float32),
		scalI32Ty: tileir.NewTile(nil, tileir.Int32),
		scalI1Ty:  tileir.NewTile(nil, tileir.Int1),
		pvF32:     pvF32,
		pvI32:     pvI32,
	}

	tok0 := g.b.MakeToken()
	bx, by, _ := g.b.BlockID()
	if len(tileShape) == 1 {
		g.idx = []string{bx}
	} else {
		g.idx = []string{by, bx}
	}

	g.pvInF0 = g.b.MakePartitionView(g.b.MakeTensorView("%in_f0", tvF32, nil), pvF32)
	g.pvInF1 = g.b.MakePartitionView(g.b.MakeTensorView("%in_f1", tvF32, nil), pvF32)
	g.pvInI0 = g.b.MakePartitionView(g.b.MakeTensorView("%in_i0", tvI32, nil), pvI32)
	pvOutF := g.b.MakePartitionView(g.b.MakeTensorView("%out_f", tvF32, nil), pvF32)
	pvOutI := g.b.MakePartitionView(g.b.MakeTensorView("%out_i", tvI32, nil), pvI32)

	vf0, t1 := g.b.LoadView(g.pvInF0, pvF32, g.idx, tok0)
	vf1, t2 := g.b.LoadView(g.pvInF1, pvF32, g.idx, tok0)
	vi0, t3 := g.b.LoadView(g.pvInI0, pvI32, g.idx, tok0)
	tok := g.b.JoinTokens(t1, t2, t3)

	cf0 := g.b.ConstF32("cf", g.pickF32Const(), tileShape)
	ci0 := g.b.ConstI32("ci", g.pickI32Const(), tileShape)
	sf0 := g.b.ConstF32("sf", g.pickF32Const(), nil)
	si0 := g.b.ConstI32("si", g.pickI32Const(), nil)

	m0 := g.b.CmpF("less_than", vf0, vf1, tileShape)
	sm0 := g.b.CmpI("equal", bx, si0, true, nil)

	pools := &valuePools{
		tileF32:   []string{vf0, vf1, cf0},
		tileI32:   []string{vi0, ci0},
		tileI1:    []string{m0},
		scalarF32: []string{sf0},
		scalarI32: []string{bx, by, si0},
		scalarI1:  []string{sm0},
		tokens:    []string{tok},
	}

	numOps := cfg.MinOps
	if span := cfg.MaxOps - cfg.MinOps; span > 0 {
		numOps += tape.IntN(span + 1)
	}
	for range numOps {
		g.emitStep(pools, true)
	}

	// Ensure final outputs depend on the generated computation.
	finalF32 := pools.tileF32[len(pools.tileF32)-1]
	finalI32 := pools.tileI32[len(pools.tileI32)-1]

	finalTok := pools.tokens[0]
	if len(pools.tokens) > 1 {
		finalTok = g.b.JoinTokens(pools.tokens...)
	}
	finalTok = g.b.StoreView(pvOutF, finalF32, g.idx, finalTok)
	_ = g.b.StoreView(pvOutI, finalI32, g.idx, finalTok)
	g.b.Return()

	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	ptrI32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))

	fn := &tileir.Function{
		Name:  cfg.FuncName,
		Entry: true,
		Params: []*tileir.Param{
			Param("%in_f0", ptrF32),
			Param("%in_f1", ptrF32),
			Param("%in_i0", ptrI32),
			Param("%out_f", ptrF32),
			Param("%out_i", ptrI32),
		},
		Operations: g.b.Ops(),
	}
	mod := &tileir.Module{
		Name:      cfg.ModuleName,
		Functions: []*tileir.Function{fn},
	}

	params := []GeneratedParam{
		{Name: "in_f0", ElementType: tileir.Float32, Elements: totalElems},
		{Name: "in_f1", ElementType: tileir.Float32, Elements: totalElems},
		{Name: "in_i0", ElementType: tileir.Int32, Elements: totalElems},
		{Name: "out_f", ElementType: tileir.Float32, Elements: totalElems, Output: true},
		{Name: "out_i", ElementType: tileir.Int32, Elements: totalElems, Output: true},
	}

	return &GeneratedProgram{
		Module:     mod,
		TileShape:  tileShape,
		TensorDims: tensorDims,
		Grid:       grid,
		Params:     params,
	}
}

func (g *fuzzGen) pick(vals []string) string {
	return vals[g.tape.IntN(len(vals))]
}

func (g *fuzzGen) pickF32Const() float32 {
	v := f32ConstPool[g.tape.IntN(len(f32ConstPool))]
	if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
		return 1.0
	}
	return v
}

func (g *fuzzGen) pickI32Const() int {
	return i32ConstPool[g.tape.IntN(len(i32ConstPool))]
}

func (g *fuzzGen) pickPred() string {
	return cmpPredicates[g.tape.IntN(len(cmpPredicates))]
}

func (g *fuzzGen) emitStep(p *valuePools, allowLoop bool) {
	choices := 14
	if allowLoop && !g.cfg.DisableLoops && g.loopsEmitted < g.cfg.MaxLoops {
		choices = 15
	}
	switch g.tape.IntN(choices) {
	case 0: // float binary: addf, subf, mulf
		op := []string{"addf", "subf", "mulf"}[g.tape.IntN(3)]
		v := g.b.BinaryF(op, g.pick(p.tileF32), g.pick(p.tileF32), g.tileF32Ty)
		p.tileF32 = append(p.tileF32, v)

	case 1: // fma
		v := g.b.FMA(g.pick(p.tileF32), g.pick(p.tileF32), g.pick(p.tileF32), g.tileF32Ty)
		p.tileF32 = append(p.tileF32, v)

	case 2: // maxf, minf, negf
		switch g.tape.IntN(3) {
		case 0:
			p.tileF32 = append(p.tileF32, g.b.MaxF(g.pick(p.tileF32), g.pick(p.tileF32), g.tileF32Ty))
		case 1:
			p.tileF32 = append(p.tileF32, g.b.MinF(g.pick(p.tileF32), g.pick(p.tileF32), g.tileF32Ty))
		default:
			p.tileF32 = append(p.tileF32, g.b.NegF(g.pick(p.tileF32), g.tileF32Ty))
		}

	case 3: // wrapping int binary: addi, subi, muli
		op := []string{"addi", "subi", "muli"}[g.tape.IntN(3)]
		v := g.b.WrapI(op, g.pick(p.tileI32), g.pick(p.tileI32), g.tileI32Ty)
		p.tileI32 = append(p.tileI32, v)

	case 4: // bitwise on i32 tile: andi, ori, xori
		op := []string{"andi", "ori", "xori"}[g.tape.IntN(3)]
		v := g.b.BitI(op, g.pick(p.tileI32), g.pick(p.tileI32), g.tileI32Ty)
		p.tileI32 = append(p.tileI32, v)

	case 5: // bitwise on i1 tile: andi, ori, xori
		op := []string{"andi", "ori", "xori"}[g.tape.IntN(3)]
		v := g.b.BitI(op, g.pick(p.tileI1), g.pick(p.tileI1), g.tileI1Ty)
		p.tileI1 = append(p.tileI1, v)

	case 6: // cmpf
		pred := g.pickPred()
		a, b := g.pick(p.tileF32), g.pick(p.tileF32)
		var v string
		if g.tape.Bool() {
			v = g.b.CmpF(pred, a, b, g.tileShape)
		} else {
			v = g.b.CmpFUnordered(pred, a, b, g.tileShape)
		}
		p.tileI1 = append(p.tileI1, v)

	case 7: // cmpi
		v := g.b.CmpI(g.pickPred(), g.pick(p.tileI32), g.pick(p.tileI32), g.tape.Bool(), g.tileShape)
		p.tileI1 = append(p.tileI1, v)

	case 8: // select on f32 or i32 tile
		cond := g.pick(p.tileI1)
		if g.tape.Bool() {
			v := g.b.Select(cond, g.pick(p.tileF32), g.pick(p.tileF32), g.tileF32Ty)
			p.tileF32 = append(p.tileF32, v)
		} else {
			v := g.b.Select(cond, g.pick(p.tileI32), g.pick(p.tileI32), g.tileI32Ty)
			p.tileI32 = append(p.tileI32, v)
		}

	case 9: // conversions: itof, ftoi (saturating), bitcast
		switch g.tape.IntN(4) {
		case 0:
			v := g.b.IToF(g.pick(p.tileI32), g.tape.Bool(), g.tileF32Ty)
			p.tileF32 = append(p.tileF32, v)
		case 1:
			v := g.b.FToI(g.pick(p.tileF32), g.tape.Bool(), g.tileI32Ty)
			p.tileI32 = append(p.tileI32, v)
		case 2:
			v := g.b.Bitcast(g.pick(p.tileF32), g.tileI32Ty)
			p.tileI32 = append(p.tileI32, v)
		default:
			v := g.b.Bitcast(g.pick(p.tileI32), g.tileF32Ty)
			p.tileF32 = append(p.tileF32, v)
		}

	case 10: // scalar arithmetic/compare/select + broadcast to tile
		g.emitScalarAndBroadcast(p)

	case 11: // constant tile
		if g.tape.Bool() {
			p.tileF32 = append(p.tileF32, g.b.ConstF32("cf", g.pickF32Const(), g.tileShape))
		} else {
			p.tileI32 = append(p.tileI32, g.b.ConstI32("ci", g.pickI32Const(), g.tileShape))
		}

	case 12: // additional load_view_tko (and optional fork+join_tokens) at top level
		if !allowLoop {
			g.emitScalarOp(p)
			return
		}
		tokIn := p.tokens[len(p.tokens)-1]
		if g.tape.Bool() {
			// Fork two loads from tokIn and join their resulting tokens.
			v1, t1 := g.emitLoadView(tokIn)
			v2, t2 := g.emitLoadView(tokIn)
			p.addLoaded(v1)
			p.addLoaded(v2)
			p.tokens[len(p.tokens)-1] = g.b.JoinTokens(t1, t2)
		} else {
			v, t := g.emitLoadView(tokIn)
			p.addLoaded(v)
			p.tokens[len(p.tokens)-1] = t
		}

	case 13: // scalar-only op (f32/i32/i1)
		g.emitScalarOp(p)

	case 14: // bounded cuda_tile.for loop with loop-carried tile accumulators
		g.emitForLoop(p)
	}
}

type loadedTile struct {
	name  string
	isF32 bool
}

func (p *valuePools) addLoaded(v loadedTile) {
	if v.isF32 {
		p.tileF32 = append(p.tileF32, v.name)
	} else {
		p.tileI32 = append(p.tileI32, v.name)
	}
}

func (g *fuzzGen) emitLoadView(tokIn string) (loadedTile, string) {
	switch g.tape.IntN(3) {
	case 0:
		v, t := g.b.LoadView(g.pvInF0, g.pvF32, g.idx, tokIn)
		return loadedTile{name: v, isF32: true}, t
	case 1:
		v, t := g.b.LoadView(g.pvInF1, g.pvF32, g.idx, tokIn)
		return loadedTile{name: v, isF32: true}, t
	default:
		v, t := g.b.LoadView(g.pvInI0, g.pvI32, g.idx, tokIn)
		return loadedTile{name: v, isF32: false}, t
	}
}

func (g *fuzzGen) emitScalarOp(p *valuePools) {
	switch g.tape.IntN(5) {
	case 0:
		op := []string{"addf", "subf", "mulf"}[g.tape.IntN(3)]
		v := g.b.BinaryF(op, g.pick(p.scalarF32), g.pick(p.scalarF32), g.scalF32Ty)
		p.scalarF32 = append(p.scalarF32, v)
	case 1:
		op := []string{"addi", "subi", "muli"}[g.tape.IntN(3)]
		v := g.b.WrapI(op, g.pick(p.scalarI32), g.pick(p.scalarI32), g.scalI32Ty)
		p.scalarI32 = append(p.scalarI32, v)
	case 2:
		op := []string{"andi", "ori", "xori"}[g.tape.IntN(3)]
		v := g.b.BitI(op, g.pick(p.scalarI32), g.pick(p.scalarI32), g.scalI32Ty)
		p.scalarI32 = append(p.scalarI32, v)
	case 3:
		v := g.b.CmpI(g.pickPred(), g.pick(p.scalarI32), g.pick(p.scalarI32), g.tape.Bool(), nil)
		p.scalarI1 = append(p.scalarI1, v)
	default:
		cond := g.pick(p.scalarI1)
		v := g.b.Select(cond, g.pick(p.scalarF32), g.pick(p.scalarF32), g.scalF32Ty)
		p.scalarF32 = append(p.scalarF32, v)
	}
}

func (g *fuzzGen) emitScalarAndBroadcast(p *valuePools) {
	unitShape := make([]int64, len(g.tileShape))
	for i := range unitShape {
		unitShape[i] = 1
	}
	if g.tape.Bool() {
		s := g.pick(p.scalarF32)
		r := g.b.Reshape(s, tileir.NewTile(unitShape, tileir.Float32))
		bc := g.b.Broadcast(r, g.tileF32Ty)
		p.tileF32 = append(p.tileF32, bc)
	} else {
		s := g.pick(p.scalarI32)
		r := g.b.Reshape(s, tileir.NewTile(unitShape, tileir.Int32))
		bc := g.b.Broadcast(r, g.tileI32Ty)
		p.tileI32 = append(p.tileI32, bc)
	}
}

func (g *fuzzGen) emitForLoop(p *valuePools) {
	g.loopsEmitted++
	trips := int64(1 + g.tape.IntN(4))
	initF := g.pick(p.tileF32)
	initI := g.pick(p.tileI32)
	bodyOps := 1 + g.tape.IntN(g.cfg.MaxLoopOps)

	res := g.b.For(
		trips,
		1,
		[]string{initF, initI},
		[]tileir.Type{g.tileF32Ty, g.tileI32Ty},
		func(_ string, carried []string) []string {
			inner := p.clone()
			inner.tileF32 = append(inner.tileF32, carried[0])
			inner.tileI32 = append(inner.tileI32, carried[1])
			for range bodyOps {
				g.emitStep(inner, false)
			}
			// Combine carried accumulators with fresh inner values so loop iterations do real work.
			nextF := g.b.BinaryF("addf", carried[0], inner.tileF32[len(inner.tileF32)-1], g.tileF32Ty)
			nextI := g.b.WrapI("addi", carried[1], inner.tileI32[len(inner.tileI32)-1], g.tileI32Ty)
			return []string{nextF, nextI}
		},
	)
	p.tileF32 = append(p.tileF32, res[0])
	p.tileI32 = append(p.tileI32, res[1])
}
