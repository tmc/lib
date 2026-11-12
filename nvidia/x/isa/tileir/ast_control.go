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
		{name: "cuda_tile.for", term: "cuda_tile.continue", kind: regionFor, encode: encodeFor, decode: decodeFor},
		{name: "cuda_tile.loop", term: "cuda_tile.continue", kind: regionLoop, encode: encodeLoop, decode: decodeLoop},
		{name: "cuda_tile.if", term: "cuda_tile.yield", kind: regionIf, encode: encodeIf, decode: decodeIf},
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

// carriedTypes reports an error unless each of types may be carried by a
// loop or yielded by an if: a numeric tile, or a token, which carries the
// memory chain through the body. A view may be neither (Ops.td:2132-2135,
// 2655, 3272; CudaTile.cpp:3115-3150, 3640-3650).
func carriedTypes(types []Type) error {
	for _, t := range types {
		if astTokenType(t) {
			continue
		}
		if err := carriedType(t); err != nil {
			return err
		}
	}
	return nil
}

// loopTypes checks the operand and result types of cuda_tile.loop and
// returns its block argument types and the types continue must carry,
// which are both those of the init values (Ops.td:3239-3340,
// CudaTile.cpp:2404-2411). A break carries the result types, which this
// encoder requires to be the same: the vendor's printer writes a loop
// whose results differ from its iteration values, and nothing here needs
// one.
func loopTypes(operands, results []Type) (args, carried []Type, err error) {
	if len(operands) != len(results) {
		return nil, nil, astUnsupported("cuda_tile.loop has %d init values and %d results", len(operands), len(results))
	}
	if err := carriedTypes(results); err != nil {
		return nil, nil, err
	}
	for i, t := range results {
		if !typeEqual(operands[i], t) {
			return nil, nil, astUnsupported("cuda_tile.loop init value %d has type %s, result has %s", i, operands[i], t)
		}
	}
	return operands, operands, nil
}

// encodeLoop checks cuda_tile.loop, which has no attributes.
func encodeLoop(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
	if len(attrs) != 0 {
		return nil, nil, nil, astUnsupported("cuda_tile.loop has attributes")
	}
	args, carried, err := loopTypes(operands, results)
	if err != nil {
		return nil, nil, nil, err
	}
	return body, args, carried, nil
}

// decodeLoop reads the operands of cuda_tile.loop into op.
func decodeLoop(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	count, err := d.c.uint()
	if err != nil {
		return nil, nil, err
	}
	var operands []Type
	if op.Operands, operands, err = d.operands(count); err != nil {
		return nil, nil, err
	}
	return loopTypes(operands, results)
}

// ifTypes checks the operand and result types of cuda_tile.if and returns
// the types yield must carry, its results. The condition is a scalar i1
// tile, and the blocks take no arguments (Ops.td:2632-2690).
func ifTypes(operands, results []Type) (carried []Type, err error) {
	if len(operands) != 1 {
		return nil, astUnsupported("cuda_tile.if has %d operands, want 1", len(operands))
	}
	cond, ok := operands[0].(*TileType)
	if !ok || cond == nil || len(cond.Shape) != 0 || cond.ElementType.Kind() != KindInt1 {
		return nil, astUnsupported("cuda_tile.if condition must be a scalar i1 tile")
	}
	if err := carriedTypes(results); err != nil {
		return nil, err
	}
	return results, nil
}

// encodeIf checks cuda_tile.if, which has no attributes.
func encodeIf(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
	if len(attrs) != 0 {
		return nil, nil, nil, astUnsupported("cuda_tile.if has attributes")
	}
	carried, err := ifTypes(operands, results)
	if err != nil {
		return nil, nil, nil, err
	}
	return body, nil, carried, nil
}

// decodeIf reads the condition of cuda_tile.if into op. It is one plain
// operand, so no count precedes it.
func decodeIf(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	var operands []Type
	if op.Operands, operands, err = d.operands(1); err != nil {
		return nil, nil, err
	}
	carried, err = ifTypes(operands, results)
	return nil, carried, err
}
