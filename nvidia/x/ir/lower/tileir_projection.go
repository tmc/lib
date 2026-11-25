package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// LowerNormalizedProjection lowers a normalized projection, an
// [egraph.Expr] whose Op is tile_rmsnorm_proj, tile_rmsnorm_qkv or
// tile_rmsnorm_qkv_split (or a fused_ alias) and whose Data is an
// [egraph.TileNormalizedProjection], to a Tile IR module with one entry
// function, name. An empty name means "NormalizedProjection".
//
// The parameters are X, W_norm, the projection weights (W_proj, W_qkv, or
// W_q, W_k and W_v), Out, the scalar f32 eps, and (when RuntimeK is set)
// scalar i64 K; see [egraph.TileNormalizedProjection] for the layout and
// launch grid. Each tile block computes 16 columns of one row. The
// reduction and projection passes emit cuda_tile.for loops over K in FP32,
// carrying accumulators and the memory token with no static unroll cap.
func LowerNormalizedProjection(e *egraph.Expr, name string) (*tileir.Module, error) {
	if e == nil {
		return nil, fmt.Errorf("tileirlower: nil normalized projection")
	}
	var weights []string
	switch e.Op {
	case "tile_rmsnorm_proj", "fused_rmsnorm_proj":
		weights = []string{"W_proj"}
	case "tile_rmsnorm_qkv", "fused_rmsnorm_qkv":
		weights = []string{"W_qkv"}
	case "tile_rmsnorm_qkv_split", "fused_rmsnorm_qkv_split":
		weights = []string{"W_q", "W_k", "W_v"}
	default:
		return nil, unsupported(e.Op, "Expr.Op", "not a normalized projection")
	}
	s, ok := e.Data.(egraph.TileNormalizedProjection)
	if !ok {
		return nil, fmt.Errorf("tileirlower: %s requires TileNormalizedProjection shape metadata in Expr.Data", e.Op)
	}
	if _, err := s.Grid(); err != nil {
		return nil, fmt.Errorf("tileirlower: %w", err)
	}
	if len(e.Children) != 3+len(weights) {
		return nil, fmt.Errorf("tileirlower: %s requires X, W_norm, eps and %d projection leaves", e.Op, len(weights))
	}
	for _, child := range e.Children {
		if child == nil || child.Op == "" || len(child.Children) != 0 || child.Data != nil && child.Data != child.Op {
			return nil, fmt.Errorf("tileirlower: normalized projection operands must be symbolic leaves; materialize composite or literal operands before lowering")
		}
	}
	if name == "" {
		name = "NormalizedProjection"
	}
	if len(name) > 128 {
		return nil, fmt.Errorf("tileirlower: normalized projection kernel identifier too long")
	}
	for i, c := range name {
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return nil, fmt.Errorf("tileirlower: invalid normalized projection kernel identifier %q", name)
		}
	}

	inDT := s.DType
	if inDT == egraph.DTypeUnknown {
		inDT = egraph.DTypeF32
	}
	outDT := s.OutputDType
	if outDT == egraph.DTypeUnknown {
		outDT = inDT
	}
	inElem, err := projElemType(inDT)
	if err != nil {
		return nil, unsupported(e.Op, "TileNormalizedProjection.DType", "%v", err)
	}
	outElem, err := projElemType(outDT)
	if err != nil {
		return nil, unsupported(e.Op, "TileNormalizedProjection.OutputDType", "%v", err)
	}

	var b tilebuild.Builder
	shape16 := []int64{16}
	ptrIn := tileir.NewTile(nil, tileir.NewPointer(inElem))
	vptrIn := tileir.NewTile(shape16, tileir.NewPointer(inElem))
	ptrOut := tileir.NewTile(nil, tileir.NewPointer(outElem))
	vptrOut := tileir.NewTile(shape16, tileir.NewPointer(outElem))
	f32x16 := tileir.NewTile(shape16, tileir.Float32)
	i64x16 := tileir.NewTile(shape16, tileir.Int64)
	mask16 := tileir.NewTile(shape16, tileir.Int1)
	scalarI := tileir.NewTile(nil, tileir.Int64)
	scalarF := tileir.NewTile(nil, tileir.Float32)

	names := append([]string{"X", "W_norm"}, weights...)
	names = append(names, "Out")
	var params []*tileir.Param
	for _, n := range names {
		p := ptrIn
		if n == "Out" {
			p = ptrOut
		}
		params = append(params, tilebuild.Param("%"+n, p))
	}
	params = append(params, tilebuild.Param("%eps", scalarF))
	if s.RuntimeK {
		params = append(params, tilebuild.Param("%K", scalarI))
	}

	bases := make(map[string]string, len(names))
	for _, n := range names {
		elem, vp := inElem, vptrIn
		if n == "Out" {
			elem, vp = outElem, vptrOut
		}
		one := b.Reshape("%"+n, tileir.NewTile(shape1, tileir.NewPointer(elem)))
		bases[n] = b.Broadcast(one, vp)
	}
	tok := b.MakeToken()
	bx, by, _ := b.BlockID()
	vec := func(v string, ty *tileir.TileType) string {
		one := b.Reshape(v, tileir.NewTile(shape1, ty.ElementType))
		return b.Broadcast(one, ty)
	}
	zeroIdx := b.ConstI64("zero", 0, shape16)
	row := vec(b.ExtI(by, false, scalarI), i64x16)
	block := vec(b.ExtI(bx, false, scalarI), i64x16)
	start := b.BinaryI("muli", block, b.ConstI64("w16", 16, shape16), i64x16)
	col := b.BinaryI("addi", start, b.Iota(16), i64x16)
	validCol := b.CmpI("less_than", col, b.ConstI64("n", int64(s.N), shape16), false, shape16)
	validRow := b.CmpI("less_than", row, b.ConstI64("m", int64(s.M), shape16), false, shape16)
	valid := b.BitI("andi", validCol, validRow, mask16)
	zero := b.ConstF32("zero", 0, shape16)
	padIn := zero
	if inElem.Kind() != tileir.KindFloat32 {
		padIn = constZeroOf(&b, inElem, shape16)
	}

	address := func(base, offset string) string {
		safe := b.Select(valid, offset, zeroIdx, i64x16)
		p := b.Name("ptr")
		vp := vptrIn
		if base == "Out" {
			vp = vptrOut
		}
		b.Emit([]string{p}, "offset", []string{bases[base], safe}, "", vp)
		return p
	}
	loadF32 := func(base, offset, t string) (string, string) {
		v, t := b.LoadMaskedOf(inElem, address(base, offset), valid, padIn, t, shape16)
		if inElem.Kind() != tileir.KindFloat32 {
			v = b.FToF(v, f32x16)
		}
		return v, t
	}

	kScalar := "%K"
	if !s.RuntimeK {
		kScalar = b.ConstI64("k", int64(s.K), nil)
	}
	kVec := vec(kScalar, i64x16)
	nVec := b.ConstI64("n", int64(s.N), shape16)
	rowBase := b.BinaryI("muli", row, kVec, i64x16)
	lo := b.ConstI64("lo", 0, nil)
	step1 := b.ConstI64("step", 1, nil)

	if s.PDLWait {
		tok = b.GridDependencyWait(tok)
	}

	out1 := b.ForRange(lo, kScalar, step1, scalarI, false, []string{zero, tok}, []tileir.Type{f32x16, tileir.Token}, func(kv string, carried []string) {
		sq, t := carried[0], carried[1]
		kTile := vec(kv, i64x16)
		xVal, t := loadF32("X", b.BinaryI("addi", rowBase, kTile, i64x16), t)
		sq = b.BinaryF("addf", sq, b.BinaryF("mulf", xVal, xVal, f32x16), f32x16)
		b.Continue(sq, t)
	})
	squares, tok := out1[0], out1[1]

	var kFloat string
	if s.RuntimeK {
		kFloat = vec(b.IToF(kScalar, true, scalarF), f32x16)
	} else {
		kFloat = b.ConstF32("kf", float32(s.K), shape16)
	}
	mean := b.BinaryF("divf", squares, kFloat, f32x16)
	denom := b.BinaryF("addf", mean, vec("%eps", f32x16), f32x16)
	inv := b.Rsqrt(denom, shape16)

	initVals := make([]string, len(weights)+1)
	initTypes := make([]tileir.Type, len(weights)+1)
	for j := range weights {
		initVals[j] = zero
		initTypes[j] = f32x16
	}
	initVals[len(weights)] = tok
	initTypes[len(weights)] = tileir.Token

	out2 := b.ForRange(lo, kScalar, step1, scalarI, false, initVals, initTypes, func(kv string, carried []string) {
		t := carried[len(weights)]
		kTile := vec(kv, i64x16)
		xVal, t := loadF32("X", b.BinaryI("addi", rowBase, kTile, i64x16), t)
		wnVal, t := loadF32("W_norm", kTile, t)
		h := b.BinaryF("mulf", b.BinaryF("mulf", xVal, inv, f32x16), wnVal, f32x16)
		wOff := b.BinaryI("addi", b.BinaryI("muli", kTile, nVec, i64x16), col, i64x16)
		next := make([]string, len(weights)+1)
		for j, w := range weights {
			wVal, t2 := loadF32(w, wOff, t)
			t = t2
			next[j] = b.BinaryF("addf", carried[j], b.BinaryF("mulf", h, wVal, f32x16), f32x16)
		}
		next[len(weights)] = t
		b.Continue(next...)
	})
	tok = out2[len(weights)]

	out := out2[0]
	if len(weights) == 3 {
		out = b.BinaryF("addf", out2[0], b.BinaryF("addf", out2[1], out2[2], f32x16), f32x16)
	}
	if outElem.Kind() != tileir.KindFloat32 {
		out = b.FToF(out, tileir.NewTile(shape16, outElem))
	}
	outOff := b.BinaryI("addi", b.BinaryI("muli", row, nVec, i64x16), col, i64x16)
	tok = b.StoreMasked(address("Out", outOff), out, valid, tok)
	if s.PDLTrigger {
		tok = b.GridDependencyLaunchDependents(tok)
	}
	b.Return()

	mod := &tileir.Module{
		Name:     "kernels",
		Producer: "hoppertileir_normalized_projection",
		Functions: []*tileir.Function{{
			Name:       name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: %s: %w", e.Op, err)
	}
	return mod, nil
}

func projElemType(dt egraph.DType) (tileir.Type, error) {
	switch dt {
	case egraph.DTypeF32:
		return tileir.Float32, nil
	case egraph.DTypeBF16:
		return tileir.BFloat16, nil
	case egraph.DTypeE4M3:
		return tileir.Float8E4M3, nil
	case egraph.DTypeE5M2:
		return tileir.Float8E5M2, nil
	default:
		return nil, fmt.Errorf("unsupported normalized projection dtype %v", dt)
	}
}
