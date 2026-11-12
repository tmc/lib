package tileir

import "slices"

// atomicOps returns the atomic operations on tiles of pointers: the
// read-modify-write and the compare-and-swap. The reduction into a view,
// atomic_red_view_tko, is not encoded: its inbounds attribute is newer
// than the oldest version the encoder writes (Ops.td:797), so its bodies
// would differ between versions.
func atomicOps() []astOp {
	return []astOp{
		{name: "atomic_rmw_tko", check: checkAtomicRMW, groups: atomicGroups(2), attrs: checkAtomicAttrs, typed: checkAtomicMode, region: outsideReduce},
		{name: "atomic_cas_tko", check: checkAtomicCAS, groups: atomicGroups(3), attrs: checkAtomicAttrs, region: outsideReduce},
	}
}

// atomicOp reports whether name is an atomic operation on memory: one
// of the operations of the memory token chain, and a store.
func atomicOp(name string) bool {
	return name == "cuda_tile.atomic_rmw_tko" || name == "cuda_tile.atomic_cas_tko"
}

// atomicModes are the modes of an atomic read-modify-write in the order
// of the vendor's AtomicRMWMode enumeration (AttrDefs.td:907), which is
// their encoding. memoryScopes are likewise the memory scopes
// (AttrDefs.td:1120).
var (
	atomicModes  = []string{"and", "or", "xor", "add", "addf", "max", "min", "umax", "umin", "xchg"}
	memoryScopes = []string{"tl_blk", "device", "sys"}
)

// atomicGroups returns the groups function of an atomic operation, whose
// operands are plain operands, the pointers first, and then an optional
// mask and an optional token.
func atomicGroups(plain int) func(result Type, operands []Type) ([]int, error) {
	return func(result Type, operands []Type) ([]int, error) {
		rest := len(operands) - plain
		if rest < 0 || rest > 2 {
			return nil, astUnsupported("atomic operand arity")
		}
		sizes := make([]int, plain, plain+2)
		for i := range sizes {
			sizes[i] = 1
		}
		mask, token := 0, 0
		switch {
		case rest == 2:
			mask, token = 1, 1
		case rest == 1 && astTokenType(operands[plain]):
			token = 1
		case rest == 1:
			mask = 1
		}
		if token == 1 && !astTokenType(operands[len(operands)-1]) {
			return nil, astUnsupported("atomic operand after the mask must be a token")
		}
		return append(sizes, mask, token), nil
	}
}

// checkAtomic checks the types every atomic operation shares
// (CudaTile.cpp:2030-2064, 2162-2195): the pointers, values of the
// pointee type and the pointers' shape, an i1 mask of that shape, and
// the results, the old values and a token. It returns the kind of the
// pointee.
func checkAtomic(plain int, result Type, operands []Type) (TypeKind, error) {
	sizes, err := atomicGroups(plain)(result, operands)
	if err != nil {
		return 0, err
	}
	pointers, ok := operands[0].(*TileType)
	if !ok || pointers == nil {
		return 0, astUnsupported("atomic pointers must be a tile of pointers")
	}
	if err := checkMemoryPointer(pointers); err != nil {
		return 0, err
	}
	elem := pointeeKind(pointers)
	for _, v := range operands[1:plain] {
		if !matchingMemoryType(v, pointers, elem) {
			return 0, astUnsupported("atomic value must be a tile of the pointee type and the pointers' shape")
		}
	}
	if sizes[plain] == 1 && !matchingMemoryType(operands[plain], pointers, KindInt1) {
		return 0, astUnsupported("atomic mask must be an i1 tile of the pointers' shape")
	}
	tuple, ok := result.(*FunctionType)
	if !ok || tuple == nil || len(tuple.Inputs) != 0 || len(tuple.Results) != 2 || !matchingMemoryType(tuple.Results[0], pointers, elem) || !astTokenType(tuple.Results[1]) {
		return 0, astUnsupported("atomic results must be a tile of the pointee type and shape, and a token")
	}
	return elem, nil
}

func checkAtomicRMW(name string, result Type, operands, returns []Type) error {
	_, err := checkAtomic(2, result, operands)
	return err
}

// checkAtomicCAS admits the element types of a compare-and-swap: the
// integers and floating-point types of 32 and 64 bits
// (CudaTile.cpp:2178-2182).
func checkAtomicCAS(name string, result Type, operands, returns []Type) error {
	elem, err := checkAtomic(3, result, operands)
	if err != nil {
		return err
	}
	if w := bitWidth(elem); w != 32 && w != 64 {
		return astUnsupported("atomic_cas_tko of %s: only integers and floats of 32 or 64 bits", elem)
	}
	return nil
}

// checkAtomicAttrs refuses the memory orderings an atomic operation
// cannot have (SharedVerifiers.h:356): weak, which is no atomic ordering,
// and anything unknown.
func checkAtomicAttrs(attrs map[string]string, text string) error {
	switch ordering := attrs["memory_ordering_semantics"]; ordering {
	case "relaxed", "acquire", "release", "acq_rel":
	default:
		return astUnsupported("memory ordering %q of an atomic operation: must be relaxed, acquire, release or acq_rel", ordering)
	}
	if scope := attrs["memory_scope"]; !slices.Contains(memoryScopes, scope) {
		return astUnsupported("memory scope %q of an atomic operation", scope)
	}
	return nil
}

// checkAtomicMode refuses a mode of atomic_rmw_tko on an element type it
// does not work with (SharedVerifiers.h:312-352): the integer modes are
// for i32 and i64 only, addf for f16, bf16, f32 and f64, and xchg for
// integers and floats of 32 or 64 bits.
func checkAtomicMode(attrs map[string]string, result Type, operands []Type) error {
	mode := attrs["mode"]
	elem := pointeeKind(operands[0].(*TileType))
	switch mode {
	case "and", "or", "xor", "add", "max", "min", "umax", "umin":
		if elem != KindInt32 && elem != KindInt64 {
			return astUnsupported("atomic_rmw_tko mode %s of %s: works only with i32 and i64", mode, elem)
		}
	case "addf":
		if !baseFloat(elem) {
			return astUnsupported("atomic_rmw_tko mode addf of %s: works only with f16, bf16, f32 and f64", elem)
		}
	case "xchg":
		if w := bitWidth(elem); !memoryElement(elem) || w != 32 && w != 64 {
			return astUnsupported("atomic_rmw_tko mode xchg of %s: works only with integers and floats of 32 or 64 bits", elem)
		}
	default:
		return astUnsupported("atomic_rmw_tko mode %q", mode)
	}
	return nil
}
