package tileir

import "fmt"

// controlOps returns the region-free control flow operations.
func controlOps() []astOp {
	return []astOp{
		{name: "return", check: checkReturn, region: outsideRegion},
	}
}

// controlRegionOps returns the control flow operations with regions.
func controlRegionOps() []astRegionOp {
	return []astRegionOp{
		{name: "cuda_tile.for", term: "cuda_tile.continue", encode: encodeFor, decode: decodeFor},
	}
}

func checkReturn(name string, result Type, operands, returns []Type) error {
	if len(operands) != len(returns) {
		return astUnsupported("return arity differs from function signature")
	}
	for i := range returns {
		if !typeEqual(operands[i], returns[i]) {
			return astUnsupported("return type mismatch")
		}
	}
	return nil
}

// forTypes checks the operand and result types of cuda_tile.for and
// returns its block argument types and the types continue must carry.
// The bounds and step are scalar integer tiles of one type
// (Ops.td:2048-2136), the block takes the induction variable of that type
// first (CudaTile.cpp:3206-3216), and the init values, iteration values and
// results agree.
func forTypes(operands, results []Type) (args, carried []Type, err error) {
	if len(operands) != 3+len(results) {
		return nil, nil, astUnsupported("cuda_tile.for has %d operands, want %d", len(operands), 3+len(results))
	}
	bound, ok := operands[0].(*TileType)
	if !ok || bound == nil || len(bound.Shape) != 0 || !bound.ElementType.IsInt() {
		return nil, nil, astUnsupported("cuda_tile.for bounds must be scalar integer tiles")
	}
	if !typeEqual(operands[1], bound) || !typeEqual(operands[2], bound) {
		return nil, nil, astUnsupported("cuda_tile.for bounds and step differ in type")
	}
	for i, t := range results {
		// Loop-carried values may be any type but a view (Ops.td:2132-2135,
		// CudaTile.cpp:3115-3150); a token
		// carries the memory chain through the body.
		if !astTokenType(t) {
			if err := carriedType(t); err != nil {
				return nil, nil, err
			}
		}
		if !typeEqual(operands[3+i], t) {
			return nil, nil, astUnsupported("cuda_tile.for init value %d has type %s, result has %s", i, operands[3+i], t)
		}
	}
	return append([]Type{bound}, results...), results, nil
}

// encodeFor appends the attributes of cuda_tile.for: a flags varint that
// holds unsignedCmp, the only attribute.
func encodeFor(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
	args, carried, err := forTypes(operands, results)
	if err != nil {
		return nil, nil, nil, err
	}
	body, err = encodeASTAttrs(body, "cuda_tile.for", spec, attrs, nil, e.bm, e.version, nil)
	if err != nil {
		return nil, nil, nil, err
	}
	return body, args, carried, nil
}

// decodeFor reads the attributes and operands of cuda_tile.for into op.
func decodeFor(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	c := &d.c
	var flags uint64
	if spec.flagsAt(d.version) {
		if flags, err = c.uint(); err != nil || flags>>len(spec.Flags) != 0 {
			return nil, nil, fmt.Errorf("tileir: invalid operation flags")
		}
	}
	if flags != 0 {
		op.Attributes = "{unsignedCmp}"
	}
	count, err := c.uint()
	if err != nil {
		return nil, nil, err
	}
	var operands []Type
	if op.Operands, operands, err = d.operands(count); err != nil {
		return nil, nil, err
	}
	return forTypes(operands, results)
}
