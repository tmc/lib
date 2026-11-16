package tileir

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// memoryOps returns the token, pointer, view, load and store operations.
func memoryOps() []astOp {
	return append([]astOp{
		{name: "make_token", check: checkToken, region: outsideRegion},
		{name: "join_tokens", check: checkToken, region: outsideRegion},
		{name: "offset", check: checkOffset},
		{name: "alloca", check: checkPointerSource, typed: checkAllocaAttrs, region: outsideReduce},
		{name: "get_global", check: checkPointerSource},
		{name: "load_ptr_tko", check: checkMemoryOperands, region: outsideReduce},
		{name: "store_ptr_tko", check: checkMemoryOperands, region: outsideReduce},
	}, viewOps()...)
}

func checkToken(name string, result Type, operands, returns []Type) error {
	if !astTokenType(result) || (name == "join_tokens" && len(operands) == 0) {
		return astUnsupported("invalid token operation")
	}
	for _, t := range operands {
		if !astTokenType(t) {
			return astUnsupported("non-token join operand")
		}
	}
	return nil
}

func checkOffset(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 2 || !typeEqual(from, to) {
		return astUnsupported("pointer offset source/result mismatch")
	}
	if err := checkMemoryPointer(to); err != nil {
		return err
	}
	if !memoryElement(pointeeKind(to)) {
		return astUnsupported("memory pointer pointee must be a canonical integer, base float or public 8-bit float")
	}
	offset, ok := operands[1].(*TileType)
	if !ok || offset == nil || offset.ElementType.Kind() != KindInt64 || !sameASTShape(offset, to) {
		return astUnsupported("pointer offset needs same-shape i64 indices")
	}
	return nil
}

// checkPointerSource checks that alloca or get_global, which take no
// operands, returns a scalar pointer to an element that memory holds
// (Ops.td:274-318, 2515-2544).
func checkPointerSource(name string, result Type, operands, returns []Type) error {
	t, ok := result.(*TileType)
	if !ok || t == nil || len(t.Shape) != 0 || len(operands) != 0 {
		return astUnsupported("%s returns a scalar pointer and takes no operands", name)
	}
	return checkMemoryPointer(t)
}

// checkAllocaAttrs checks the attributes of alloca as the vendor's
// verifier does (SharedVerifiers.h:279-302): num_elem is at least 1, and
// alignment is a power of two no less than the size of the element in
// bytes. The vendor accepts num_elem 0; an allocation of nothing has no
// use here. The global attribute, which shares the memory with other
// tile threads, is not supported.
func checkAllocaAttrs(attrs map[string]string, result Type, operands []Type) error {
	if _, ok := attrs["global"]; ok {
		return astUnsupported("alloca global")
	}
	n, err := strconv.ParseInt(attrs["num_elem"], 10, 64)
	if err != nil || n < 1 {
		return astUnsupported("alloca num_elem %q is not a positive integer", attrs["num_elem"])
	}
	align, err := strconv.ParseInt(attrs["alignment"], 10, 64)
	if err != nil || align <= 0 || align&(align-1) != 0 {
		return astUnsupported("alloca alignment %q is not a power of two", attrs["alignment"])
	}
	size := int64(bitWidth(pointeeKind(result.(*TileType)))+7) / 8
	if align < size {
		return astUnsupported("alloca alignment %d is less than the %d bytes of an element", align, size)
	}
	return nil
}

func memoryOp(name string) bool {
	return name == "cuda_tile.load_ptr_tko" || name == "cuda_tile.store_ptr_tko"
}

// The generated table misses LoadOpBase's inherited AttrSizedOperandSegments.
// Ops.td:2978-3055/4763-4800 and BytecodeGen.cpp:250-396/510-521
// give optional attributes first, then optional operand groups, no group count.
func astOpSpec(name string) (opSpec, bool) {
	spec, ok := lookupOpSpec(name)
	if !memoryOp(name) {
		return spec, ok
	}
	spec.AttrSegments, spec.EncodeOperandCount = true, false
	spec.Flags = []flagBit{{Name: "memory_scope", Index: 1}, {Name: "optimization_hints", Index: 2}, {Name: "mask", Operand: true}}
	if name == "cuda_tile.load_ptr_tko" {
		spec.Flags = append(spec.Flags, flagBit{Name: "paddingValue", Operand: true}, flagBit{Name: "token", Operand: true})
	} else {
		spec.Flags = append(spec.Flags, flagBit{Name: "token", Operand: true})
	}
	return spec, ok
}

func checkMemoryPointer(t *TileType) error {
	p, ok := t.ElementType.(*PointerType)
	if !ok || p == nil || (len(t.Shape) != 0 && !encodableWidth(t.Shape)) || p.Attr != "" {
		return astUnsupported("memory pointer must be a scalar or bounded rank-one tile of pointers without classification")
	}
	if pointee, ok := p.Pointee.(PrimitiveType); !ok || (!memoryElement(pointee.kind) && !(pointee.kind == KindFloat4E2M1 && len(t.Shape) == 0)) || pointee.name != pointee.kind.String() {
		return astUnsupported("memory pointer pointee must be a canonical integer, base float, public 8-bit float or scalar f4E2M1FN")
	}
	return nil
}

// checkClassifiedPointer admits a scalar tile of a pointer with a
// classification, which only make_tensor_view takes: the vendor refuses
// a multicast pointer to load_ptr_tko, store_ptr_tko and the atomic
// operations (CudaTile.cpp:2037, 2169, 5039, 6593), and the encoder
// writes no other operation of one.
func checkClassifiedPointer(t *TileType) error {
	p := t.ElementType.(*PointerType)
	if len(t.Shape) != 0 || !slices.Contains(PtrAttrs, p.Attr) {
		return astUnsupported("pointer of classification %q must be a scalar of none, unicast or multicast", p.Attr)
	}
	return checkMemoryPointer(NewTile(nil, NewPointer(p.Pointee)))
}

// pointeeKind returns the kind of the element that the pointers of a
// tile accepted by checkMemoryPointer point to.
func pointeeKind(pointer *TileType) TypeKind {
	return pointer.ElementType.(*PointerType).Pointee.Kind()
}

// decodeMemoryPointer decodes a pointer type: its pointee and, from
// 13.4, its classification. The general structural decoder must not
// guess a default pointee for a malformed reference.
func decodeMemoryPointer(payload []byte, pool []Type, version BytecodeVersion) (Type, error) {
	c := astCursor{data: payload}
	flags, err := c.ptrAttrFlags(version)
	if err != nil {
		return nil, err
	}
	index, err := c.uint()
	if err != nil || index >= uint64(len(pool)) || pool[index] == nil {
		return nil, fmt.Errorf("tileir: invalid pointer type reference or payload")
	}
	p := NewPointer(pool[index])
	if p.Attr, err = c.ptrAttr(flags, version); err != nil {
		return nil, err
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: invalid pointer type reference or payload")
	}
	return p, nil
}

// ptrAttrFlags reads the optional-parameter bitfield of a pointer or a
// tensor view, if a file of version ver has one. Its one bit is that of
// the classification.
func (c *astCursor) ptrAttrFlags(ver BytecodeVersion) (uint64, error) {
	if !hasOptionalParamFlags(ver, ptrAttrSinceVersion) {
		return 0, nil
	}
	flags, err := c.uint()
	if err != nil {
		return 0, err
	}
	if flags>>1 != 0 {
		return 0, fmt.Errorf("tileir: invalid pointer type flags %#x", flags)
	}
	return flags, nil
}

// ptrAttr reads the classification of a pointer or a tensor view whose
// bitfield is flags.
func (c *astCursor) ptrAttr(flags uint64, ver BytecodeVersion) (string, error) {
	if flags == 0 {
		return "", nil
	}
	v, err := c.uint()
	if err != nil || v >= uint64(len(PtrAttrs)) {
		return "", fmt.Errorf("tileir: invalid pointer classification")
	}
	attr := PtrAttrs[v]
	if !versionAtLeast(ver, ptrAttrSince(attr)) {
		return "", fmt.Errorf("tileir: pointer classification %s in a version %s file", attr, ver)
	}
	return attr, nil
}

// Multiple result types use the AST's existing FunctionType tuple carrier:
// zero inputs, one type per result. This does not encode a function type as
// the operation result; each result gets its own type-pool reference.
func astResultTypes(op *Operation, count int) ([]Type, error) {
	if count == 1 {
		t, err := astResultType(op)
		if err != nil {
			return nil, err
		}
		return []Type{t}, nil
	}
	t, ok := op.TypeVal.(*FunctionType)
	if !ok && op.Type != "" {
		parsed, err := ParseType(op.Type)
		if err == nil {
			t, ok = parsed.(*FunctionType)
		}
	}
	if !ok || t == nil || len(t.Inputs) != 0 || len(t.Results) != count {
		return nil, astUnsupported("multiple result type tuple")
	}
	if op.Type != "" && op.Type != t.String() {
		return nil, astUnsupported("result tuple text mismatch")
	}
	for _, result := range t.Results {
		if err := checkASTType(result); err != nil {
			return nil, err
		}
	}
	return t.Results, nil
}

func resultTuple(types []Type) Type {
	if len(types) == 1 {
		return types[0]
	}
	return NewFunction(nil, types)
}

func scalarMemoryType(t Type, kind TypeKind) bool {
	tile, ok := t.(*TileType)
	return ok && tile != nil && len(tile.Shape) == 0 && tile.ElementType != nil && tile.ElementType.Kind() == kind
}

func memoryFlags(name string, operands []Type) (uint64, error) {
	required := 1
	if name == "cuda_tile.store_ptr_tko" {
		required = 2
	}
	if len(operands) < required {
		return 0, astUnsupported("memory operand arity")
	}
	pointer, ok := operands[0].(*TileType)
	if !ok || pointer == nil {
		return 0, astUnsupported("memory pointer type")
	}
	if err := checkMemoryPointer(pointer); err != nil {
		return 0, err
	}
	// The optional groups of a load are a mask, a padding value of the
	// loaded element type and a token; a store has no padding value. An
	// i1 operand of a load through pointers to i1 is taken as the mask.
	elem := pointeeKind(pointer)
	groups := []TypeKind{KindInt1, elem, KindToken}
	if required == 2 {
		groups = []TypeKind{KindInt1, KindToken}
	}
	if required == 2 && !matchingMemoryType(operands[1], pointer, elem) {
		return 0, astUnsupported("store value shape/type mismatch")
	}
	var flags uint64
	next := 0
	for _, operand := range operands[required:] {
		matched := false
		for next < len(groups) {
			group := next
			next++
			matches := matchingMemoryType(operand, pointer, groups[group])
			if groups[group] == KindToken {
				matches = astTokenType(operand)
			}
			if matches {
				flags |= 1 << (group + 2)
				matched = true
				break
			}
		}
		if !matched {
			return 0, astUnsupported("invalid or out-of-order optional memory operand")
		}
	}
	return flags, nil
}

func memoryOperandCount(name string, flags uint64) uint64 {
	n, groups := uint64(1), 3
	if name == "cuda_tile.store_ptr_tko" {
		n, groups = 2, 2
	}
	for i := 0; i < groups; i++ {
		if flags&(1<<(i+2)) != 0 {
			n++
		}
	}
	return n
}

func memoryOrderingAllowed(name string, value uint64) bool {
	// CudaTile.cpp:3956-3984/6082-6109: weak forbids scope; every
	// non-weak ordering requires scope. This slice has no scope encoding.
	return memoryOp(name) && value == 0
}

func encodeMemoryAttrs(body []byte, op *Operation, attrs map[string]string, values map[string]int, types []Type) ([]byte, error) {
	if len(attrs) != 1 {
		return nil, astUnsupported("memory scope, hints or unknown attributes")
	}
	ordering, exists := attrs["memory_ordering_semantics"]
	if !exists {
		return nil, astUnsupported("missing memory ordering")
	}
	index := -1
	for i, value := range astEnums["memory_ordering_semantics"] {
		if ordering == value {
			index = i
		}
	}
	if index < 0 || !memoryOrderingAllowed(op.OpCode, uint64(index)) {
		return nil, astUnsupported("invalid memory ordering for %s", op.OpCode)
	}
	var operands []Type
	for _, name := range op.Operands {
		index, ok := values[name]
		if !ok {
			return nil, astUnsupported("undefined memory operand %s", name)
		}
		operands = append(operands, types[index])
	}
	flags, err := memoryFlags(op.OpCode, operands)
	if err != nil {
		return nil, err
	}
	body = appendVarInt(body, flags)
	return appendVarInt(body, uint64(index)), nil
}

func checkMemoryOperands(name string, result Type, operands, returns []Type) error {
	if _, err := memoryFlags("cuda_tile."+name, operands); err != nil {
		return err
	}
	if name == "store_ptr_tko" {
		if !astTokenType(result) {
			return astUnsupported("store result must be token")
		}
		return nil
	}
	tuple, ok := result.(*FunctionType)
	if !ok || tuple == nil || len(tuple.Results) != 2 || !matchingMemoryType(tuple.Results[0], operands[0].(*TileType), pointeeKind(operands[0].(*TileType))) || !astTokenType(tuple.Results[1]) {
		return astUnsupported("load results must be a tile of the pointee type and shape, and a token")
	}
	return nil
}

func matchingMemoryType(t Type, pointer *TileType, kind TypeKind) bool {
	tile, ok := t.(*TileType)
	return ok && tile != nil && tile.ElementType != nil && tile.ElementType.Kind() == kind && sameASTShape(tile, pointer)
}

// Memory entries admit a single complete token chain, of which the
// atomic operations are part: each writes memory, as a store does.
// Optional wire groups are represented faithfully by the frame helpers,
// but an executable AST here requires every memory access to consume the
// preceding token. A
// cuda_tile.for or cuda_tile.loop whose body touches memory carries the
// chain: the current token is one of its init values, the body continues
// from the matching block argument and passes its last token to continue
// or break, and the loop's matching result becomes the current token. A
// cuda_tile.if whose branch touches memory yields the branch's last token,
// both branches at one position, and the matching result becomes the
// current token. The last operation of the body that touches memory is a
// store, or an operation whose regions hold one, and only the token it
// makes may be unused at the void kernel return.
func checkMemoryChain(ops []*Operation, inputs, returns []Type, entry bool) (string, error) {
	hasMemory := hasMemoryOps(ops)
	for _, input := range inputs {
		if tile, ok := input.(*TileType); ok {
			if _, ptr := tile.ElementType.(*PointerType); ptr && !hasMemory {
				return "", astUnsupported("pointer parameter without memory entry")
			}
		}
	}
	if !hasMemory {
		return "", nil
	}
	if !entry || len(returns) != 0 {
		return "", astUnsupported("memory route requires void kernel entry")
	}
	c := memoryChain{top: true}
	if err := c.block(ops); err != nil {
		return "", err
	}
	if !c.lastStore {
		return "", astUnsupported("memory entry without terminal store")
	}
	return c.current, nil
}

// memoryChain follows the memory token chain through a block.
type memoryChain struct {
	current   string // the token the next memory access must consume
	lastStore bool   // whether the last memory access was a store
	top       bool   // the block is the function body
}

func (c *memoryChain) block(ops []*Operation) error {
	for _, op := range ops {
		switch op.OpCode {
		case "cuda_tile.make_token":
			if c.current != "" {
				return astUnsupported("multiple initial memory tokens")
			}
			c.current = op.Results[0]
		case "cuda_tile.join_tokens":
			return astUnsupported("memory route requires one linear predecessor")
		case "cuda_tile.load_ptr_tko", "cuda_tile.store_ptr_tko", "cuda_tile.load_view_tko", "cuda_tile.store_view_tko",
			"cuda_tile.atomic_rmw_tko", "cuda_tile.atomic_cas_tko", "cuda_tile.atomic_red_view_tko",
			"cuda_tile.gdc_wait_tko", "cuda_tile.gdc_launch_dependents_tko",
			"cuda_tile.multimem_load_reduce_view_tko", "cuda_tile.multimem_reduce_view_tko", "cuda_tile.multimem_store_view_tko":
			if c.current == "" || len(op.Operands) == 0 || op.Operands[len(op.Operands)-1] != c.current {
				return astUnsupported("broken memory predecessor token")
			}
			c.current = op.Results[len(op.Results)-1]
			c.lastStore = memoryStore(op.OpCode)
		case "cuda_tile.print_tko":
			// A print follows the chain without being a memory access: it
			// is not a store, and the last access may precede it.
			if c.current == "" || len(op.Operands) == 0 || op.Operands[len(op.Operands)-1] != c.current {
				return astUnsupported("broken memory predecessor token")
			}
			c.current = op.Results[len(op.Results)-1]
		case "cuda_tile.for":
			if err := c.loop(op, op.Operands[3:], 1); err != nil {
				return err
			}
		case "cuda_tile.loop":
			if err := c.loop(op, op.Operands, 0); err != nil {
				return err
			}
		case "cuda_tile.if":
			if err := c.branch(op); err != nil {
				return err
			}
		case "cuda_tile.return":
			if len(op.Operands) != 0 || c.top && !c.lastStore {
				return astUnsupported("memory entry must end in store and void return")
			}
		}
	}
	return nil
}

// memoryStore reports whether the operation named name writes memory:
// a store, an atomic operation, a multimem reduction or store, or one of
// the grid dependency operations, which the vendor marks as writes.
func memoryStore(name string) bool {
	return name == "cuda_tile.store_ptr_tko" || name == "cuda_tile.store_view_tko" || atomicOp(name) || gridDependencyOp(name) ||
		name == "cuda_tile.multimem_reduce_view_tko" || name == "cuda_tile.multimem_store_view_tko"
}

// loop follows the chain through a cuda_tile.for or cuda_tile.loop with
// the init values init, whose block arguments are the iteration values
// after skip others. A token defined in the body has exactly one consumer
// there (astEncoder.region), so a body that touches memory must carry the
// current token and continue the last one it makes.
func (c *memoryChain) loop(op *Operation, init []string, skip int) error {
	i := -1
	if c.current != "" {
		i = slices.Index(init, c.current)
	}
	if i < 0 || i >= len(op.Results) {
		return nil
	}
	blk := op.Regions[0].Blocks[0]
	body := memoryChain{current: blk.Args[skip+i].Name}
	if err := body.block(blk.Operations); err != nil {
		return err
	}
	c.current = op.Results[i]
	if hasMemoryOps(blk.Operations) {
		c.lastStore = hasStore(blk.Operations)
	}
	return nil
}

// branch follows the chain through a cuda_tile.if. Each branch starts
// from the current token. A branch that yields hands its last token to
// the result at the same position, which becomes the current token, and
// the branches must agree on the position; one that leaves for a loop or
// returns ends its path.
func (c *memoryChain) branch(op *Operation) error {
	at, yields := -1, 0
	memory := false
	for _, r := range op.Regions {
		if r == nil || len(r.Blocks) == 0 {
			// No else branch: it yields nothing, the token included.
			if yields++; at >= 0 {
				return astUnsupported("branches of %s yield different memory tokens", op.OpCode)
			}
			continue
		}
		blk := r.Blocks[0]
		arm := memoryChain{current: c.current}
		if err := arm.block(blk.Operations); err != nil {
			return err
		}
		memory = memory || hasMemoryOps(blk.Operations)
		term := blk.Operations[len(blk.Operations)-1]
		if term.OpCode != "cuda_tile.yield" {
			continue
		}
		i := -1
		if arm.current != "" {
			i = slices.Index(term.Operands, arm.current)
		}
		if yields++; yields > 1 && i != at {
			return astUnsupported("branches of %s yield different memory tokens", op.OpCode)
		}
		at = i
	}
	if at >= 0 && at < len(op.Results) {
		c.current = op.Results[at]
	}
	if memory {
		c.lastStore = hasStore([]*Operation{op})
	}
	return nil
}

// hasStore reports whether ops, or the regions of any of them, contain a
// store.
func hasStore(ops []*Operation) bool {
	for _, op := range ops {
		if op == nil {
			continue
		}
		if memoryStore(op.OpCode) {
			return true
		}
		for _, r := range op.Regions {
			if r == nil {
				continue
			}
			for _, b := range r.Blocks {
				if b != nil && hasStore(b.Operations) {
					return true
				}
			}
		}
	}
	return false
}

// hasMemoryOps reports whether ops, or the regions of any of them, contain
// a load or store, through pointers or through a view.
func hasMemoryOps(ops []*Operation) bool {
	for _, op := range ops {
		if op == nil {
			continue
		}
		if memoryAccess(strings.TrimSpace(op.OpCode)) {
			return true
		}
		for _, r := range op.Regions {
			if r == nil {
				continue
			}
			for _, b := range r.Blocks {
				if b != nil && hasMemoryOps(b.Operations) {
					return true
				}
			}
		}
	}
	return false
}
