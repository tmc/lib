package tileir

import (
	"fmt"
	"slices"
	"strings"
)

// HazardKind describes the category of a static synchronization hazard.
type HazardKind int

const (
	HazardUnconsumedToken HazardKind = iota
	HazardUnsynchronizedRead
	HazardUnsynchronizedWrite
	HazardDanglingAsyncTransfer
	HazardImpureBody
)

// String returns the string representation of the hazard kind.
func (k HazardKind) String() string {
	switch k {
	case HazardUnconsumedToken:
		return "unconsumed_token"
	case HazardUnsynchronizedRead:
		return "unsynchronized_read"
	case HazardUnsynchronizedWrite:
		return "unsynchronized_write"
	case HazardDanglingAsyncTransfer:
		return "dangling_async_transfer"
	case HazardImpureBody:
		return "impure_body"
	default:
		return fmt.Sprintf("hazard(%d)", int(k))
	}
}

// TokenHazard represents a static synchronization hazard in Tile IR.
type TokenHazard struct {
	Op      *Operation
	Kind    HazardKind
	Message string
}

func (h TokenHazard) String() string {
	loc := ""
	if h.Op != nil && h.Op.Line > 0 {
		loc = fmt.Sprintf("line %d: ", h.Op.Line)
	}
	return fmt.Sprintf("tileir: %s%s: %s", loc, h.Kind, h.Message)
}

// ShapeError represents a tile dimension or rank mismatch.
type ShapeError struct {
	Op       *Operation
	Expected string
	Actual   string
	Reason   string
}

func (e ShapeError) String() string {
	loc := ""
	if e.Op != nil && e.Op.Line > 0 {
		loc = fmt.Sprintf("line %d: ", e.Op.Line)
	}
	return fmt.Sprintf("tileir: %sshape error: %s (expected %s, got %s)", loc, e.Reason, e.Expected, e.Actual)
}

// TypeError represents an element or tile type incompatibility.
type TypeError struct {
	Op       *Operation
	Expected string
	Actual   string
	Reason   string
}

func (e TypeError) String() string {
	loc := ""
	if e.Op != nil && e.Op.Line > 0 {
		loc = fmt.Sprintf("line %d: ", e.Op.Line)
	}
	return fmt.Sprintf("tileir: %stype error: %s (expected %s, got %s)", loc, e.Reason, e.Expected, e.Actual)
}

// VerifyTokens verifies token lifetimes, DAG dependencies, and memory coherence.
func (f *Function) VerifyTokens() []TokenHazard {
	if f == nil || len(f.Operations) == 0 {
		return nil
	}

	var hazards []TokenHazard

	// 1. Identify all tokens produced and where they are consumed.
	tokenProducers := make(map[string]*Operation)
	tokenConsumers := make(map[string][]*Operation)
	tokenDeps := make(map[string]map[string]bool) // tok -> set of predecessor tokens

	// Track async transfers and their output tokens
	type asyncTransfer struct {
		op       *Operation
		outToken string
	}
	var asyncTransfers []asyncTransfer

	// Track memory writes and reads by view/pointer
	type memAccess struct {
		op      *Operation
		view    string
		token   string
		isWrite bool
	}
	var memAccesses []memAccess

	// A view names the memory of the pointer it was made from:
	// make_tensor_view takes the pointer first and make_partition_view
	// takes the tensor view. Accesses through two views of one pointer
	// are accesses to the same memory.
	viewBase := make(map[string]string)
	base := func(name string) string {
		if b, ok := viewBase[name]; ok {
			return b
		}
		return name
	}

	isTokenType := func(t Type) bool {
		if t == nil {
			return false
		}
		return t.Kind() == KindToken
	}

	for _, op := range f.Operations {
		opCode := strings.ToLower(op.OpCode)
		cleanOp := strings.TrimPrefix(opCode, "cuda_tile.")

		// Determine tokens produced by this operation
		var producedTokens []string
		if cleanOp == "make_token" {
			for _, r := range op.Results {
				tokenProducers[r] = op
				producedTokens = append(producedTokens, r)
				tokenDeps[r] = make(map[string]bool)
			}
		} else if cleanOp == "join_tokens" {
			for _, r := range op.Results {
				tokenProducers[r] = op
				producedTokens = append(producedTokens, r)
				deps := make(map[string]bool)
				for _, inTok := range op.Operands {
					if strings.HasPrefix(inTok, "%") {
						deps[inTok] = true
						for pred := range tokenDeps[inTok] {
							deps[pred] = true
						}
					}
				}
				tokenDeps[r] = deps
			}
		} else {
			// Check if any results are tokens (e.g. from load_view_tko, store_view_tko)
			if fnType, ok := op.TypeVal.(*FunctionType); ok {
				for i, resType := range fnType.Results {
					if isTokenType(resType) && i < len(op.Results) {
						r := op.Results[i]
						tokenProducers[r] = op
						producedTokens = append(producedTokens, r)
						tokenDeps[r] = make(map[string]bool)
					}
				}
			} else if op.TypeVal != nil && isTokenType(op.TypeVal) {
				for _, r := range op.Results {
					tokenProducers[r] = op
					producedTokens = append(producedTokens, r)
					tokenDeps[r] = make(map[string]bool)
				}
			} else {
				// Fallback: result names starting with %tok
				for _, r := range op.Results {
					if strings.HasPrefix(r, "%tok") {
						tokenProducers[r] = op
						producedTokens = append(producedTokens, r)
						tokenDeps[r] = make(map[string]bool)
					}
				}
			}
		}

		// An operation with regions uses what the operations in them
		// use: a token that a branch or a loop body consumes is
		// consumed, and the token the operation yields follows it. The
		// body of a reduce or a scan has no memory effects
		// (CudaTile.cpp:6007-6024): an operation there that takes or
		// makes a token is a hazard, and consumes nothing.
		operands := op.Operands
		if len(op.Regions) > 0 {
			operands = append(append([]string(nil), operands...), regionOperands(op)...)
			isToken := func(name string) bool {
				_, ok := tokenProducers[name]
				return ok || strings.HasPrefix(name, "%tok")
			}
			for _, pure := range pureOps(op) {
				for _, inner := range impureOps(pure, isToken) {
					hazards = append(hazards, TokenHazard{
						Op:      inner,
						Kind:    HazardImpureBody,
						Message: fmt.Sprintf("%s in the body of the %s at line %d, which must have no memory effects", inner.OpCode, pure.OpCode, pure.Line),
					})
				}
			}
		}

		// Propagate predecessor dependencies to produced tokens
		for _, outTok := range producedTokens {
			if deps, ok := tokenDeps[outTok]; ok {
				for _, opnd := range operands {
					if _, isToken := tokenProducers[opnd]; isToken {
						deps[opnd] = true
						for pred := range tokenDeps[opnd] {
							deps[pred] = true
						}
					}
				}
			}
		}

		// Record consumed tokens
		for _, opnd := range operands {
			if strings.HasPrefix(opnd, "%") {
				if _, isTok := tokenProducers[opnd]; isTok || strings.HasPrefix(opnd, "%tok") {
					tokenConsumers[opnd] = append(tokenConsumers[opnd], op)
				}
			}
		}

		// A view or derived pointer names the underlying base memory.
		switch cleanOp {
		case "make_tensor_view", "make_partition_view", "make_strided_view", "make_gather_scatter_view",
			"offset", "reshape", "broadcast":
			if len(op.Operands) > 0 {
				for _, r := range op.Results {
					viewBase[r] = base(op.Operands[0])
				}
			}
			continue
		}

		// Track async transfers and pointer/view memory accesses
		if op.IsTMA() || cleanOp == "load_view_tko" || cleanOp == "store_view_tko" ||
			cleanOp == "load_ptr_tko" || cleanOp == "store_ptr_tko" ||
			cleanOp == "atomic_rmw_tko" || cleanOp == "atomic_cas_tko" || cleanOp == "atomic_red_view_tko" ||
			multimemOp("cuda_tile."+cleanOp) {
			outTok := ""
			if len(producedTokens) > 0 {
				outTok = producedTokens[0]
			}
			asyncTransfers = append(asyncTransfers, asyncTransfer{op: op, outToken: outTok})

			// Record memory access
			viewName := ""
			tokenName := ""
			isWrite := strings.Contains(cleanOp, "store") ||
				cleanOp == "atomic_rmw_tko" || cleanOp == "atomic_cas_tko" || cleanOp == "atomic_red_view_tko" ||
				cleanOp == "multimem_reduce_view_tko"

			// A store through a view made in this function names the
			// view second, after the tile, whatever the tile is called.
			if len(op.Operands) >= 2 && cleanOp == "store_view_tko" {
				if _, made := viewBase[op.Operands[1]]; made {
					viewName = op.Operands[1]
				}
			}
			// Pointer loads/stores/atomics, atomic reductions, and multimem
			// operations name the pointer or view first.
			if len(op.Operands) >= 1 && (cleanOp == "load_ptr_tko" || cleanOp == "store_ptr_tko" ||
				cleanOp == "atomic_rmw_tko" || cleanOp == "atomic_cas_tko" ||
				cleanOp == "atomic_red_view_tko" || multimemOp("cuda_tile."+cleanOp)) {
				viewName = op.Operands[0]
			}
			for _, opnd := range op.Operands {
				if strings.HasPrefix(opnd, "%tok") || (tokenProducers[opnd] != nil) {
					tokenName = opnd
				} else if viewName == "" && !strings.HasPrefix(opnd, "{") && !strings.HasPrefix(opnd, "<") {
					// In store_view_tko %val, %view, %tok, second non-token or named view is view
					if isWrite && len(op.Operands) >= 2 && opnd == op.Operands[0] && !strings.Contains(opnd, "view") {
						continue
					}
					viewName = opnd
				}
			}

			if viewName != "" {
				memAccesses = append(memAccesses, memAccess{
					op:      op,
					view:    base(viewName),
					token:   tokenName,
					isWrite: isWrite,
				})
			}
		}
	}

	// Rule 1: Token Linearity - every token created must be consumed or joined
	for tok, prodOp := range tokenProducers {
		consumers := tokenConsumers[tok]
		if len(consumers) == 0 {
			hazards = append(hazards, TokenHazard{
				Op:      prodOp,
				Kind:    HazardUnconsumedToken,
				Message: fmt.Sprintf("token %q is created but never consumed or joined", tok),
			})
		}
	}

	// Rule 2: RAW / WAR / WAW Hazards
	for i := 0; i < len(memAccesses); i++ {
		first := memAccesses[i]
		for j := i + 1; j < len(memAccesses); j++ {
			second := memAccesses[j]
			if first.view != second.view {
				continue
			}

			// If both are reads, no hazard
			if !first.isWrite && !second.isWrite {
				continue
			}

			// Check if second access synchronizes on first access
			// Second access's token must transitively depend on first access's completion
			syncs := false
			if second.token != "" {
				if first.op != nil && len(first.op.Results) > 0 {
					for _, res := range first.op.Results {
						if deps, ok := tokenDeps[second.token]; ok && (deps[res] || second.token == res) {
							syncs = true
							break
						}
					}
				}
			}

			if !syncs {
				if first.isWrite && !second.isWrite {
					// Read-After-Write (RAW) hazard
					hazards = append(hazards, TokenHazard{
						Op:      second.op,
						Kind:    HazardUnsynchronizedRead,
						Message: fmt.Sprintf("read of view %q without synchronizing on prior write at line %d", second.view, first.op.Line),
					})
				} else {
					// Write-After-Write or Write-After-Read
					hazards = append(hazards, TokenHazard{
						Op:      second.op,
						Kind:    HazardUnsynchronizedWrite,
						Message: fmt.Sprintf("write to view %q without synchronizing on prior access at line %d", second.view, first.op.Line),
					})
				}
			}
		}
	}

	// hasRealConsumer reports whether tok transitively reaches at least one
	// consumer other than an unconsumed join_tokens.
	var hasRealConsumer func(tok string, seen map[string]bool) bool
	hasRealConsumer = func(tok string, seen map[string]bool) bool {
		if seen[tok] {
			return false
		}
		seen[tok] = true
		for _, c := range tokenConsumers[tok] {
			clean := strings.TrimPrefix(strings.ToLower(c.OpCode), "cuda_tile.")
			if clean != "join_tokens" {
				return true
			}
			for _, r := range c.Results {
				if hasRealConsumer(r, seen) {
					return true
				}
			}
		}
		return false
	}

	// Rule 3: Dangling Async Transfers - async operations pending at return
	for _, transfer := range asyncTransfers {
		if transfer.outToken != "" {
			if !hasRealConsumer(transfer.outToken, make(map[string]bool)) {
				hazards = append(hazards, TokenHazard{
					Op:      transfer.op,
					Kind:    HazardDanglingAsyncTransfer,
					Message: fmt.Sprintf("asynchronous transfer %q at line %d has pending token %q that is not joined before return", transfer.op.OpCode, transfer.op.Line, transfer.outToken),
				})
			}
		}
	}

	return hazards
}

// regionOperands returns the operands of the operations in the regions
// of op, at any depth, but for the regions of a reduce or a scan.
func regionOperands(op *Operation) []string {
	if pureBody(op) {
		return nil
	}
	var operands []string
	for _, r := range op.Regions {
		for _, b := range r.Blocks {
			for _, inner := range b.Operations {
				operands = append(operands, inner.Operands...)
				operands = append(operands, regionOperands(inner)...)
			}
		}
	}
	return operands
}

// pureBody reports whether op is a reduce or a scan, whose body must be
// free of memory effects.
func pureBody(op *Operation) bool {
	name := strings.TrimPrefix(strings.ToLower(op.OpCode), "cuda_tile.")
	return name == "reduce" || name == "scan"
}

// pureOps returns op if it is a reduce or a scan, and otherwise those
// in its regions, at any depth.
func pureOps(op *Operation) []*Operation {
	if pureBody(op) {
		return []*Operation{op}
	}
	var pure []*Operation
	for _, r := range op.Regions {
		for _, b := range r.Blocks {
			for _, inner := range b.Operations {
				pure = append(pure, pureOps(inner)...)
			}
		}
	}
	return pure
}

// impureOps returns the operations in the regions of op, at any depth,
// that touch the memory token chain: one that makes or joins tokens, a
// load, a store or an atomic operation, or one with an operand that
// isToken reports to be a token.
func impureOps(op *Operation, isToken func(string) bool) []*Operation {
	var impure []*Operation
	for _, r := range op.Regions {
		for _, b := range r.Blocks {
			for _, inner := range b.Operations {
				name := strings.TrimPrefix(strings.ToLower(inner.OpCode), "cuda_tile.")
				if name == "make_token" || name == "join_tokens" || strings.HasSuffix(name, "_tko") || slices.ContainsFunc(inner.Operands, isToken) {
					impure = append(impure, inner)
				}
				impure = append(impure, impureOps(inner, isToken)...)
			}
		}
	}
	return impure
}

// VerifyShapes validates that tile shapes and dimensions are mathematically compatible.
func (f *Function) VerifyShapes() []ShapeError {
	if f == nil || len(f.Operations) == 0 {
		return nil
	}

	var errors []ShapeError

	// Build SSA value to Type map
	ssaTypes := make(map[string]Type)
	for _, p := range f.Params {
		if p.TypeVal != nil {
			ssaTypes[p.Name] = p.TypeVal
		}
	}

	for _, op := range f.Operations {
		cleanOp := strings.TrimPrefix(strings.ToLower(op.OpCode), "cuda_tile.")

		// Record types of results for downstream lookups
		if len(op.Results) > 0 && op.TypeVal != nil {
			if fnType, ok := op.TypeVal.(*FunctionType); ok {
				if len(fnType.Results) == len(op.Results) {
					for i, r := range op.Results {
						ssaTypes[r] = fnType.Results[i]
					}
				} else if len(fnType.Results) == 1 {
					ssaTypes[op.Results[0]] = fnType.Results[0]
				}
			} else {
				ssaTypes[op.Results[0]] = op.TypeVal
			}
		}

		// Verify Tensor Core MMA operations
		if op.IsMMA() || cleanOp == "mmaf" || cleanOp == "mmai" || cleanOp == "mmaf_scaled" {
			var typeA, typeB, typeC, typeSA, typeSB Type

			if fnType, ok := op.TypeVal.(*FunctionType); ok && len(fnType.Inputs) >= 2 {
				typeA = fnType.Inputs[0]
				typeB = fnType.Inputs[1]
				if len(fnType.Inputs) >= 3 {
					typeC = fnType.Inputs[2]
				}
				if len(fnType.Inputs) >= 5 {
					typeSA = fnType.Inputs[3]
					typeSB = fnType.Inputs[4]
				}
			} else {
				// Lookup via operands
				if len(op.Operands) >= 2 {
					typeA = ssaTypes[op.Operands[0]]
					typeB = ssaTypes[op.Operands[1]]
					if len(op.Operands) >= 3 {
						typeC = ssaTypes[op.Operands[2]]
					}
					if len(op.Operands) >= 5 {
						typeSA = ssaTypes[op.Operands[3]]
						typeSB = ssaTypes[op.Operands[4]]
					}
				}
			}

			if cleanOp == "mmaf_scaled" && len(op.Operands) != 5 {
				errors = append(errors, ShapeError{
					Op:       op,
					Expected: "5 operands (lhs, rhs, acc, lhs_scale, rhs_scale)",
					Actual:   fmt.Sprintf("%d operands", len(op.Operands)),
					Reason:   fmt.Sprintf("mmaf_scaled arity mismatch: got %d operands, want 5", len(op.Operands)),
				})
			}

			tileA, okA := typeA.(*TileType)
			tileB, okB := typeB.(*TileType)

			if okA && okB {
				if tileA.Rank() < 2 || tileB.Rank() < 2 {
					errors = append(errors, ShapeError{
						Op:       op,
						Expected: "rank-2 tile operands",
						Actual:   fmt.Sprintf("A rank %d, B rank %d", tileA.Rank(), tileB.Rank()),
						Reason:   "MMA operands must be 2D tiles",
					})
				} else {
					// The matrices are the last two dimensions: a tile of
					// rank three is a batch of them.
					a, b := tileA.Shape[tileA.Rank()-2:], tileB.Shape[tileB.Rank()-2:]
					kA := a[1]
					kB := b[0]
					mA := a[0]
					nB := b[1]

					if kA != kB {
						errors = append(errors, ShapeError{
							Op:       op,
							Expected: fmt.Sprintf("inner dimension K to match (%d)", kA),
							Actual:   fmt.Sprintf("A inner K=%d, B inner K=%d (A: %v, B: %v)", kA, kB, tileA.Shape, tileB.Shape),
							Reason:   fmt.Sprintf("MMA inner dimension mismatch: %d != %d", kA, kB),
						})
					}

					// Verify tile element types match (or compatible precision)
					if tileA.ElementType != nil && tileB.ElementType != nil && tileA.ElementType.Kind() != tileB.ElementType.Kind() {
						errors = append(errors, ShapeError{
							Op:       op,
							Expected: fmt.Sprintf("operand element types to match (%s)", tileA.ElementType),
							Actual:   fmt.Sprintf("A is %s, B is %s", tileA.ElementType, tileB.ElementType),
							Reason:   fmt.Sprintf("MMA operand tile type mismatch: %s != %s", tileA.ElementType, tileB.ElementType),
						})
					}

					// Verify accumulator shape if available
					if tileC, okC := typeC.(*TileType); okC && tileC.Rank() >= 2 {
						mC := tileC.Shape[tileC.Rank()-2]
						nC := tileC.Shape[tileC.Rank()-1]
						if mC != mA || nC != nB {
							errors = append(errors, ShapeError{
								Op:       op,
								Expected: fmt.Sprintf("accumulator shape [%d, %d]", mA, nB),
								Actual:   fmt.Sprintf("[%d, %d]", mC, nC),
								Reason:   fmt.Sprintf("MMA accumulator shape [%d, %d] does not match result dimensions [%d, %d]", mC, nC, mA, nB),
							})
						}
					}

					// Verify scale shapes and element/block-size rules for mmaf_scaled (CudaTile.cpp:2929-3063).
					tileSA, okSA := typeSA.(*TileType)
					tileSB, okSB := typeSB.(*TileType)
					if cleanOp == "mmaf_scaled" && okSA && okSB {
						rank := tileA.Rank()
						if tileSA.Rank() != rank || tileSB.Rank() != rank {
							errors = append(errors, ShapeError{
								Op:       op,
								Expected: fmt.Sprintf("scale rank %d", rank),
								Actual:   fmt.Sprintf("lhs_scale rank %d, rhs_scale rank %d", tileSA.Rank(), tileSB.Rank()),
								Reason:   fmt.Sprintf("mmaf_scaled scale rank mismatch: lhs_scale rank %d, rhs_scale rank %d, want %d", tileSA.Rank(), tileSB.Rank(), rank),
							})
						} else {
							if rank == 3 && (tileSA.Shape[0] != tileA.Shape[0] || tileSB.Shape[0] != tileB.Shape[0]) {
								errors = append(errors, ShapeError{
									Op:       op,
									Expected: fmt.Sprintf("batch extent %d", tileA.Shape[0]),
									Actual:   fmt.Sprintf("lhs_scale %v, rhs_scale %v", tileSA.Shape, tileSB.Shape),
									Reason:   fmt.Sprintf("mmaf_scaled scale batch mismatch: lhs_scale %v, rhs_scale %v", tileSA.Shape, tileSB.Shape),
								})
							}
							sa, sb := tileSA.Shape[rank-2:], tileSB.Shape[rank-2:]
							if sa[0] != mA || sb[1] != nB || sa[1] != sb[0] {
								errors = append(errors, ShapeError{
									Op:       op,
									Expected: fmt.Sprintf("lhs_scale [%d, Ks] and rhs_scale [Ks, %d]", mA, nB),
									Actual:   fmt.Sprintf("lhs_scale %v, rhs_scale %v", sa, sb),
									Reason:   fmt.Sprintf("mmaf_scaled scale shape mismatch: lhs_scale %v, rhs_scale %v for [%d, %d]x[%d, %d]", sa, sb, mA, kA, kB, nB),
								})
							} else if ks := sa[1]; ks <= 0 || kA%ks != 0 {
								errors = append(errors, ShapeError{
									Op:       op,
									Expected: fmt.Sprintf("scale K to divide %d", kA),
									Actual:   fmt.Sprintf("scale K=%d", ks),
									Reason:   fmt.Sprintf("mmaf_scaled K dimension %d is not a multiple of scale K dimension %d", kA, ks),
								})
							} else if tileSA.ElementType != nil && tileSB.ElementType != nil {
								if tileSA.ElementType.Kind() != tileSB.ElementType.Kind() {
									errors = append(errors, ShapeError{
										Op:       op,
										Expected: fmt.Sprintf("scale element types to match (%s)", tileSA.ElementType),
										Actual:   fmt.Sprintf("lhs_scale is %s, rhs_scale is %s", tileSA.ElementType, tileSB.ElementType),
										Reason:   fmt.Sprintf("mmaf_scaled scale type mismatch: %s != %s", tileSA.ElementType, tileSB.ElementType),
									})
								} else if tileA.ElementType != nil && !validMmaFScaledTypes(tileA.ElementType.Kind(), tileSA.ElementType.Kind(), kA/ks) {
									errors = append(errors, ShapeError{
										Op:       op,
										Expected: "supported (input, scale, V) combination",
										Actual:   fmt.Sprintf("input %s, scale %s, V=%d", tileA.ElementType, tileSA.ElementType, kA/ks),
										Reason:   fmt.Sprintf("mmaf_scaled unsupported combination of input %s, scale %s, and scale factor %d", tileA.ElementType, tileSA.ElementType, kA/ks),
									})
								}
							}
						}
					}
				}
			}
		}

		// Verify reshape operations
		if cleanOp == "reshape" {
			if len(op.Operands) > 0 {
				srcType := ssaTypes[op.Operands[0]]
				dstType := op.TypeVal
				if fnType, ok := op.TypeVal.(*FunctionType); ok {
					if len(fnType.Inputs) > 0 {
						srcType = fnType.Inputs[0]
					}
					if len(fnType.Results) > 0 {
						dstType = fnType.Results[0]
					}
				}
				srcTile, okSrc := srcType.(*TileType)
				dstTile, okDst := dstType.(*TileType)
				if okSrc && okDst {
					srcNum := srcTile.NumElements()
					dstNum := dstTile.NumElements()
					if srcNum != dstNum {
						errors = append(errors, ShapeError{
							Op:       op,
							Expected: fmt.Sprintf("%d elements", srcNum),
							Actual:   fmt.Sprintf("%d elements", dstNum),
							Reason:   fmt.Sprintf("reshape total elements mismatch: %d != %d", srcNum, dstNum),
						})
					}
				}
			}
		}
	}

	for _, op := range f.AllOperations() {
		cleanOp := strings.TrimPrefix(strings.ToLower(op.OpCode), "cuda_tile.")
		if cleanOp == "join_tokens" && len(op.Operands) < 2 {
			errors = append(errors, ShapeError{
				Op:       op,
				Expected: "at least 2 token operands",
				Actual:   fmt.Sprintf("%d operands", len(op.Operands)),
				Reason:   "join_tokens requires two or more tokens",
			})
		}
	}

	return errors
}

// Verify runs all static verifications (token hazards and shape errors) on the function.
func (f *Function) Verify() ([]TokenHazard, []ShapeError) {
	if f == nil {
		return nil, nil
	}
	return f.VerifyTokens(), f.VerifyShapes()
}

// VerifyTokens runs token hazard verification across all functions in the module.
func (m *Module) VerifyTokens() []TokenHazard {
	if m == nil {
		return nil
	}
	var hazards []TokenHazard
	for _, fn := range m.Functions {
		hazards = append(hazards, fn.VerifyTokens()...)
	}
	return hazards
}

// VerifyShapes runs shape verification across all functions in the module.
func (m *Module) VerifyShapes() []ShapeError {
	if m == nil {
		return nil
	}
	var errors []ShapeError
	for _, fn := range m.Functions {
		errors = append(errors, fn.VerifyShapes()...)
	}
	return errors
}

// Verify checks all functions in the module for token hazards and shape errors.
func (m *Module) Verify() ([]TokenHazard, []ShapeError) {
	if m == nil {
		return nil, nil
	}
	return m.VerifyTokens(), m.VerifyShapes()
}
