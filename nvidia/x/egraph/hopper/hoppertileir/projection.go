package hoppertileir

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/tileir"
)

// LowerNormalizedProjection lowers a normalized projection, an
// [egraph.Expr] whose Op is tile_rmsnorm_proj, tile_rmsnorm_qkv or
// tile_rmsnorm_qkv_split (or a fused_ alias) and whose Data is an
// [egraph.TileNormalizedProjection], to a Tile IR module with one entry
// function, name. An empty name means "NormalizedProjection".
//
// The parameters are X, W_norm, the projection weights (W_proj, W_qkv, or
// W_q, W_k and W_v), Out, and the scalar f32 eps; see
// [egraph.TileNormalizedProjection] for the layout and launch grid. Each tile
// block computes 16 columns of one row. The reduction and the projections
// visit all K positions in order in FP32.
func LowerNormalizedProjection(e *egraph.Expr, name string) (*tileir.Module, error) {
	if e == nil {
		return nil, fmt.Errorf("hoppertileir: nil normalized projection")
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
		return nil, fmt.Errorf("hoppertileir: %s requires TileNormalizedProjection shape metadata in Expr.Data", e.Op)
	}
	if _, err := s.Grid(); err != nil {
		return nil, fmt.Errorf("hoppertileir: %w", err)
	}
	if len(e.Children) != 3+len(weights) {
		return nil, fmt.Errorf("hoppertileir: %s requires X, W_norm, eps and %d projection leaves", e.Op, len(weights))
	}
	for _, child := range e.Children {
		if child == nil || child.Op == "" || len(child.Children) != 0 || child.Data != nil && child.Data != child.Op {
			return nil, fmt.Errorf("hoppertileir: normalized projection operands must be symbolic leaves; materialize composite or literal operands before lowering")
		}
	}
	if name == "" {
		name = "NormalizedProjection"
	}
	if len(name) > 128 {
		return nil, fmt.Errorf("hoppertileir: normalized projection kernel identifier too long")
	}
	for i, c := range name {
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return nil, fmt.Errorf("hoppertileir: invalid normalized projection kernel identifier %q", name)
		}
	}

	const (
		nearest = "{rounding_mode = nearest_even}"
		noWrap  = "{overflow = no_signed_wrap}"
		weak    = "{memory_ordering_semantics = weak}"
	)
	fn := &tileir.Function{Name: name, Entry: true}
	serial := 0
	next := func() string {
		serial++
		return fmt.Sprintf("%%p%d", serial)
	}
	emit := func(code string, typ tileir.Type, operands []string, attrs string) string {
		v := next()
		fn.Operations = append(fn.Operations, &tileir.Operation{
			OpCode: "cuda_tile." + code, Results: []string{v}, TypeVal: typ, Operands: operands, Attributes: attrs,
		})
		return v
	}

	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	vptr := tileir.NewTile([]int64{16}, tileir.NewPointer(tileir.Float32))
	f := tileir.NewTile([]int64{16}, tileir.Float32)
	i := tileir.NewTile([]int64{16}, tileir.Int64)
	maskType := tileir.NewTile([]int64{16}, tileir.Int1)
	scalarI := tileir.NewTile(nil, tileir.Int64)
	scalarF := tileir.NewTile(nil, tileir.Float32)
	names := append([]string{"X", "W_norm"}, weights...)
	names = append(names, "Out")
	for _, n := range names {
		fn.Params = append(fn.Params, &tileir.Param{Name: "%" + n, TypeVal: ptr})
	}
	fn.Params = append(fn.Params, &tileir.Param{Name: "%eps", TypeVal: scalarF})
	bases := make(map[string]string)
	for _, n := range names {
		one := emit("reshape", tileir.NewTile([]int64{1}, ptr.ElementType), []string{"%" + n}, "")
		bases[n] = emit("broadcast", vptr, []string{one}, "")
	}
	token := emit("make_token", tileir.Token, nil, "")
	i32 := tileir.NewTile(nil, tileir.Int32)
	fn.Operations = append(fn.Operations, &tileir.Operation{OpCode: "cuda_tile.get_tile_block_id", Results: []string{"%bx", "%by", "%bz"}, TypeVal: tileir.NewFunction(nil, []tileir.Type{i32, i32, i32})})
	vec := func(v string, typ tileir.Type) string {
		t := typ.(*tileir.TileType)
		one := emit("reshape", tileir.NewTile([]int64{1}, t.ElementType), []string{v}, "")
		return emit("broadcast", typ, []string{one}, "")
	}
	index := func(n int64) string { return emit("constant", i, nil, fmt.Sprintf("{value = %d}", n)) }
	integer := func(code, a, c string) string { return emit(code, i, []string{a, c}, noWrap) }
	zeroIndex := index(0)
	row := vec(emit("exti", scalarI, []string{"%by"}, "{signedness = unsigned}"), i)
	block := vec(emit("exti", scalarI, []string{"%bx"}, "{signedness = unsigned}"), i)
	start := integer("muli", block, index(16))
	col := integer("addi", start, emit("iota", i, nil, ""))
	valid := emit("cmpi", maskType, []string{col, index(int64(s.N))}, "{comparison_predicate = less_than, signedness = unsigned}")
	rowValid := emit("cmpi", maskType, []string{row, index(int64(s.M))}, "{comparison_predicate = less_than, signedness = unsigned}")
	valid = emit("andi", maskType, []string{valid, rowValid}, "")
	constant := func(n float32) string { return emit("constant", f, nil, fmt.Sprintf("{value = %g}", n)) }
	zero := constant(0)
	floatOp := func(code, a, c string) string { return emit(code, f, []string{a, c}, nearest) }
	address := func(base, offset string) string {
		safe := emit("select", i, []string{valid, offset, zeroIndex}, "")
		return emit("offset", vptr, []string{bases[base], safe}, "")
	}
	load := func(base, offset string) string {
		p := address(base, offset)
		v := emit("load_ptr_tko", tileir.NewFunction(nil, []tileir.Type{f, tileir.Token}), []string{p, valid, zero, token}, weak)
		token = next()
		last := fn.Operations[len(fn.Operations)-1]
		last.Results = append(last.Results, token)
		return v
	}

	rowBase := integer("muli", row, index(int64(s.K)))
	xs := make([]string, s.K)
	squares := zero
	for k := range s.K {
		xs[k] = load("X", integer("addi", rowBase, index(int64(k))))
		squares = floatOp("addf", squares, floatOp("mulf", xs[k], xs[k]))
	}
	mean := floatOp("divf", squares, constant(float32(s.K)))
	inv := emit("rsqrt", f, []string{floatOp("addf", mean, vec("%eps", f))}, "")
	acc := make([]string, len(weights))
	for j := range acc {
		acc[j] = zero
	}
	for k, x := range xs {
		h := floatOp("mulf", floatOp("mulf", x, inv), load("W_norm", index(int64(k))))
		offset := integer("addi", index(int64(k)*int64(s.N)), col)
		for j, w := range weights {
			acc[j] = floatOp("addf", acc[j], floatOp("mulf", h, load(w, offset)))
		}
	}
	out := acc[0]
	if len(acc) == 3 {
		out = floatOp("addf", acc[0], floatOp("addf", acc[1], acc[2]))
	}
	offset := integer("addi", integer("muli", row, index(int64(s.N))), col)
	emit("store_ptr_tko", tileir.Token, []string{address("Out", offset), out, valid, token}, weak)
	fn.Operations = append(fn.Operations, &tileir.Operation{OpCode: "cuda_tile.return"})
	if len(fn.Operations) > maxRowOps {
		return nil, fmt.Errorf("hoppertileir: normalized projection exceeds %d operations", maxRowOps)
	}
	mod := &tileir.Module{Name: "kernels", Producer: "hoppertileir_normalized_projection", Functions: []*tileir.Function{fn}}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("hoppertileir: %s: %w", e.Op, err)
	}
	return mod, nil
}
