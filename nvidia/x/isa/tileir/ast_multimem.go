package tileir

import "slices"

// multimemOps returns the multimem operations of Tile IR 13.5: the
// load-reduce, the atomic reduction and the store through a partition
// view of multicast memory, which reach the copy of every device that
// maps it (Ops.td:5873-6260). Only sm_100, sm_103 and sm_107 have them
// (target.go, opChips).
func multimemOps() []astOp {
	return []astOp{
		{name: "multimem_load_reduce_view_tko", check: checkMultimemLoadReduce, groups: multimemGroups(0), attrs: multimemAttrs("multimem_load_reduce_view_tko", "weak", "relaxed", "acquire"), typed: checkMultimemReduction, region: outsideReduce},
		{name: "multimem_reduce_view_tko", check: checkMultimemWrite, groups: multimemGroups(1), attrs: multimemAttrs("multimem_reduce_view_tko", "relaxed", "release"), typed: checkMultimemReduction, region: outsideReduce},
		{name: "multimem_store_view_tko", check: checkMultimemWrite, groups: multimemGroups(1), attrs: multimemAttrs("multimem_store_view_tko", "weak", "relaxed", "release"), region: outsideReduce},
	}
}

// multimemOp reports whether name is a multimem operation.
func multimemOp(name string) bool {
	switch name {
	case "cuda_tile.multimem_load_reduce_view_tko", "cuda_tile.multimem_reduce_view_tko", "cuda_tile.multimem_store_view_tko":
		return true
	}
	return false
}

// multimemReductions are the reduction kinds of the multimem operations
// in the order of the vendor's MultimemReductionKind enumeration
// (AttrDefs.td:53-66), which is their encoding.
var multimemReductions = []string{"add", "min", "max", "and", "or", "xor", "umin", "umax"}

// multimemGroups returns the groups function of a multimem operation:
// the view, then values more plain operands (the tile of a reduction or
// a store), an index for each dimension of the view, and an optional
// token.
func multimemGroups(values int) func(result Type, operands []Type) ([]int, error) {
	return func(result Type, operands []Type) ([]int, error) {
		if len(operands) <= values {
			return nil, astUnsupported("multimem operand arity")
		}
		v, ok := operands[0].(*PartitionViewType)
		if !ok || v == nil || v.View == nil {
			return nil, astUnsupported("multimem access through %s, which is not a partition view", operands[0])
		}
		rank := len(v.TileShape)
		token := len(operands) - 1 - values - rank
		if token != 0 && token != 1 {
			return nil, astUnsupported("multimem access through a view of rank %d needs %d index operands and at most one token, got %d operands", rank, rank, len(operands))
		}
		if token == 1 && !astTokenType(operands[len(operands)-1]) {
			return nil, astUnsupported("multimem operand after the index operands must be a token")
		}
		sizes := []int{1}
		for range values {
			sizes = append(sizes, 1)
		}
		return append(sizes, rank, token), nil
	}
}

func checkMultimemLoadReduce(name string, result Type, operands, returns []Type) error {
	tuple, ok := result.(*FunctionType)
	if !ok || tuple == nil || len(tuple.Inputs) != 0 || len(tuple.Results) != 2 || !astTokenType(tuple.Results[1]) {
		return astUnsupported("%s results must be a tile and a token", name)
	}
	return checkMultimemAccess(name, 0, tuple.Results[0], operands)
}

func checkMultimemWrite(name string, result Type, operands, returns []Type) error {
	if !astTokenType(result) {
		return astUnsupported("%s result must be a token", name)
	}
	if len(operands) < 2 {
		return astUnsupported("multimem operand arity")
	}
	return checkMultimemAccess(name, 1, operands[1], operands)
}

// checkMultimemAccess checks the types of a multimem operation as its
// verifier does (CudaTile.cpp:1758-2024): a partition view of multicast
// memory, a scalar integer index for each of its dimensions, and a tile,
// loaded or written, of the type of its tiles, whose element is a 32-
// or 64-bit integer or f16, bf16, f32 or f64. A tile of floating-point
// elements is a multiple of four bytes, and a view of f16 or bf16 has
// exactly one stride that is statically one.
func checkMultimemAccess(name string, values int, tile Type, operands []Type) error {
	sizes, err := multimemGroups(values)(nil, operands)
	if err != nil {
		return err
	}
	view := operands[0].(*PartitionViewType)
	if view.View.Attr != "multicast" {
		return astUnsupported("%s through a view of a pointer that is not multicast", name)
	}
	if err := indexTiles("multimem index operands", operands[1+values:1+values+sizes[1+values]]); err != nil {
		return err
	}
	want := view.TileType()
	if !typeEqual(tile, want) {
		return astUnsupported("%s of %s through a view of tiles %s", name, tile, want)
	}
	n := int64(1)
	for _, d := range want.Shape {
		n *= d
	}
	switch k := want.ElementType.Kind(); k {
	case KindInt32, KindInt64:
	case KindFloat16, KindBFloat16, KindFloat32, KindFloat64:
		if n*int64(elementBits(k))%32 != 0 {
			return astUnsupported("%s of a tile of %d %s elements, which is not a multiple of four bytes", name, n, want.ElementType)
		}
		if (k == KindFloat16 || k == KindBFloat16) && countOnes(view.View.Strides) != 1 {
			return astUnsupported("%s through a view of %s needs exactly one stride statically one", name, want.ElementType)
		}
	default:
		return astUnsupported("%s of %s elements: must be i32, i64, f16, bf16, f32 or f64", name, want.ElementType)
	}
	return nil
}

func elementBits(k TypeKind) int {
	switch k {
	case KindFloat16, KindBFloat16:
		return 16
	case KindInt32, KindFloat32:
		return 32
	}
	return 64
}

func countOnes(dims []int64) int {
	n := 0
	for _, d := range dims {
		if d == 1 {
			n++
		}
	}
	return n
}

// multimemAttrs returns the attrs function of the multimem operation
// name, whose orderings are orderings. A weak one has no memory scope
// and every other one has one (CudaTile.cpp:1953, 2022; Ops.td:5906,
// 6060, 6191).
func multimemAttrs(name string, orderings ...string) func(attrs map[string]string, text string) error {
	return func(attrs map[string]string, text string) error {
		ordering := attrs["memory_ordering_semantics"]
		if !slices.Contains(orderings, ordering) {
			return astUnsupported("memory ordering %q of %s", ordering, name)
		}
		_, scoped := attrs["memory_scope"]
		if scoped == (ordering == "weak") {
			return astUnsupported("%s %s with memory scope %q: a weak ordering has no scope and every other ordering one", name, ordering, attrs["memory_scope"])
		}
		return nil
	}
}

// checkMultimemReduction refuses a reduction kind the element type does
// not work with (verifyMultimemReductionElementType,
// CudaTile.cpp:1782-1812): and, or, xor, umin and umax are for integers,
// min and max for integers and, in a load-reduce, f16 and bf16, and add
// for every element type.
func checkMultimemReduction(attrs map[string]string, result Type, operands []Type) error {
	view := operands[0].(*PartitionViewType)
	k := view.View.ElementType.Kind()
	float := k == KindFloat16 || k == KindBFloat16 || k == KindFloat32 || k == KindFloat64
	switch r := attrs["reduction"]; r {
	case "add":
	case "min", "max":
		if _, load := result.(*FunctionType); float && (!load || k != KindFloat16 && k != KindBFloat16) {
			return astUnsupported("multimem reduction %s of %s", r, view.View.ElementType)
		}
	case "and", "or", "xor", "umin", "umax":
		if float {
			return astUnsupported("multimem reduction %s of %s", r, view.View.ElementType)
		}
	default:
		return astUnsupported("multimem reduction %q", r)
	}
	return nil
}
