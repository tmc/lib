package lower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// PDLProgrammaticStreamAttr is the CUDA launch attribute required when
// launching producer and consumer Tile IR kernels connected by a PDL edge.
const PDLProgrammaticStreamAttr = "cudaLaunchAttributeProgrammaticStreamSerialization"

// PDLTileStage describes one producer or consumer kernel stage for
// [LowerPDLChain]. Exactly one of Matmul, Projection, or Module must be set.
type PDLTileStage struct {
	Name       string
	Matmul     *Matmul
	Projection *egraph.Expr
	Module     *tileir.Module
	Grid       [3]int
	Args       []string
}

// PDLTileStageArtifact holds the lowered Tile IR module, encoded 13.4+
// bytecode, and launch metadata for one stage of a [PDLTileChain].
type PDLTileStageArtifact struct {
	Stage           PDLStageDesc
	Module          *tileir.Module
	Bytecode        []byte
	LaunchAttribute string
}

// PDLTileChain holds the validated, lowered producer and consumer Tile IR
// modules connected by a Programmatic Dependent Launch edge.
type PDLTileChain struct {
	Edge     egraph.PDLEdgeSpec
	Producer PDLTileStageArtifact
	Consumer PDLTileStageArtifact
	Stages   []PDLStageDesc
}

// LowerPDLChain validates edge (requiring non-empty dep_tensors and
// BatchM <= MaxM, default 256), lowers prod with cuda_tile.gdc_launch_dependents_tko
// after its final store and cons with cuda_tile.gdc_wait_tko after preamble
// view/address setup and before its dependent loads, validates and encodes both
// modules to Tile IR 13.4+ bytecode, and populates [PDLStageDesc] launch
// metadata with cudaLaunchAttributeProgrammaticStreamSerialization.
func LowerPDLChain(prod, cons PDLTileStage, edge egraph.PDLEdgeSpec) (*PDLTileChain, error) {
	if err := edge.Validate(); err != nil {
		return nil, fmt.Errorf("tileirpdl: invalid pdl_edge: %w", err)
	}

	prodMod, prodName, prodGrid, err := lowerPDLStage(prod, false, true)
	if err != nil {
		return nil, fmt.Errorf("tileirpdl: producer: %w", err)
	}
	consMod, consName, consGrid, err := lowerPDLStage(cons, true, false)
	if err != nil {
		return nil, fmt.Errorf("tileirpdl: consumer: %w", err)
	}

	prodBC, err := validateAndEncodePDLModule(prodMod, "cuda_tile.gdc_launch_dependents_tko")
	if err != nil {
		return nil, fmt.Errorf("tileirpdl: producer %s: %w", prodName, err)
	}
	consBC, err := validateAndEncodePDLModule(consMod, "cuda_tile.gdc_wait_tko")
	if err != nil {
		return nil, fmt.Errorf("tileirpdl: consumer %s: %w", consName, err)
	}

	prodDesc := PDLStageDesc{
		Name:         prodName,
		Grid:         prodGrid,
		WaitStage:    0,
		TriggerStage: 1,
		Args:         slices.Clone(prod.Args),
	}
	consDesc := PDLStageDesc{
		Name:         consName,
		Grid:         consGrid,
		WaitStage:    1,
		TriggerStage: 0,
		Args:         slices.Clone(cons.Args),
	}

	return &PDLTileChain{
		Edge: edge.Clone(),
		Producer: PDLTileStageArtifact{
			Stage:           prodDesc,
			Module:          prodMod,
			Bytecode:        prodBC,
			LaunchAttribute: PDLProgrammaticStreamAttr,
		},
		Consumer: PDLTileStageArtifact{
			Stage:           consDesc,
			Module:          consMod,
			Bytecode:        consBC,
			LaunchAttribute: PDLProgrammaticStreamAttr,
		},
		Stages: []PDLStageDesc{prodDesc, consDesc},
	}, nil
}

func lowerPDLStage(st PDLTileStage, wait, trigger bool) (*tileir.Module, string, [3]int, error) {
	setCount := 0
	if st.Matmul != nil {
		setCount++
	}
	if st.Projection != nil {
		setCount++
	}
	if st.Module != nil {
		setCount++
	}
	if setCount != 1 {
		return nil, "", [3]int{}, fmt.Errorf("stage must specify exactly one of Matmul, Projection, or Module (got %d)", setCount)
	}

	switch {
	case st.Matmul != nil:
		m := *st.Matmul
		if st.Name != "" {
			m.Name = st.Name
		}
		if wait {
			m.PDLWait = true
		}
		if trigger {
			m.PDLTrigger = true
		}
		mod, err := LowerMatmul(m)
		if err != nil {
			return nil, "", [3]int{}, err
		}
		grid, err := m.Grid()
		if err != nil {
			return nil, "", [3]int{}, err
		}
		return mod, m.Name, grid, nil

	case st.Projection != nil:
		e := *st.Projection
		spec, ok := e.Data.(egraph.TileNormalizedProjection)
		if !ok {
			return nil, "", [3]int{}, fmt.Errorf("projection Expr.Data must be egraph.TileNormalizedProjection")
		}
		if wait {
			spec.PDLWait = true
		}
		if trigger {
			spec.PDLTrigger = true
		}
		e.Data = spec
		name := st.Name
		if name == "" {
			name = "NormalizedProjection"
		}
		mod, err := LowerNormalizedProjection(&e, name)
		if err != nil {
			return nil, "", [3]int{}, err
		}
		g32, err := spec.Grid()
		if err != nil {
			return nil, "", [3]int{}, err
		}
		grid := [3]int{int(g32[0]), int(g32[1]), int(g32[2])}
		return mod, name, grid, nil

	default:
		mod := st.Module
		var err error
		if wait {
			mod, err = InjectPDLWait(mod)
			if err != nil {
				return nil, "", [3]int{}, err
			}
		}
		if trigger {
			mod, err = InjectPDLTrigger(mod)
			if err != nil {
				return nil, "", [3]int{}, err
			}
		}
		name := st.Name
		if name == "" && len(mod.Functions) > 0 {
			name = mod.Functions[0].Name
		}
		return mod, name, st.Grid, nil
	}
}

func validateAndEncodePDLModule(mod *tileir.Module, wantOp string) ([]byte, error) {
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("check op table: %w", err)
	}
	if errs := mod.VerifyShapes(); len(errs) != 0 {
		return nil, fmt.Errorf("verify shapes: %v", errs[0])
	}
	if len(mod.Functions) == 0 {
		return nil, fmt.Errorf("module has no functions")
	}
	found := false
	for _, op := range mod.Functions[0].Operations {
		if op.OpCode == wantOp {
			found = true
			break
		}
	}
	if !found {
		return nil, fmt.Errorf("module missing required op %s", wantOp)
	}
	code, err := mod.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("encode bytecode: %w", err)
	}
	return code, nil
}

// InjectPDLTrigger returns a copy of mod with cuda_tile.gdc_launch_dependents_tko
// inserted immediately after the final memory store/atomic op and before
// cuda_tile.return in the entry function.
func InjectPDLTrigger(mod *tileir.Module) (*tileir.Module, error) {
	cloned, fn, err := cloneEntryModule(mod)
	if err != nil {
		return nil, err
	}
	for _, op := range fn.Operations {
		if op.OpCode == "cuda_tile.gdc_launch_dependents_tko" {
			return cloned, nil
		}
	}

	insertAfter := -1
	var tokIn string
	for i, op := range fn.Operations {
		if op.OpCode == "cuda_tile.return" {
			break
		}
		if t, ok := opResultToken(op); ok {
			insertAfter = i
			tokIn = t
		}
	}
	if insertAfter < 0 || tokIn == "" {
		return nil, fmt.Errorf("tileirpdl: no memory token producer found in %s", fn.Name)
	}

	trigTok := freshSSAName(fn.Operations, "%pdl_trig_tok")
	trigOp := &tileir.Operation{
		OpCode:   "cuda_tile.gdc_launch_dependents_tko",
		Results:  []string{trigTok},
		Operands: []string{tokIn},
		Type:     tileir.Token.String(),
		TypeVal:  tileir.Token,
	}
	ops := make([]*tileir.Operation, 0, len(fn.Operations)+1)
	ops = append(ops, fn.Operations[:insertAfter+1]...)
	ops = append(ops, trigOp)
	ops = append(ops, fn.Operations[insertAfter+1:]...)
	fn.Operations = ops
	if len(fn.Blocks) > 0 {
		fn.Blocks[0].Operations = ops
	}
	return cloned, nil
}

// InjectPDLWait returns a copy of mod with cuda_tile.gdc_wait_tko inserted
// before the first dependent operation, ordering every independent memory
// token chain in the entry function after the wait.
func InjectPDLWait(mod *tileir.Module) (*tileir.Module, error) {
	cloned, fn, err := cloneEntryModule(mod)
	if err != nil {
		return nil, err
	}
	for _, op := range fn.Operations {
		if op.OpCode == "cuda_tile.gdc_wait_tko" {
			return cloned, nil
		}
	}

	tokSet := make(map[string]bool)
	insertBefore := -1
	var tokIn string
	for i, op := range fn.Operations {
		if isDependentMemoryOp(op.OpCode) {
			if oper, ok := findTokenOperandDeep(op, tokSet); ok {
				insertBefore = i
				tokIn = oper
				break
			}
			roots := make(map[string]bool)
			collectTokenRoots(op, roots)
			if len(roots) != 0 {
				insertBefore = i
				break
			}
		}
		if t, ok := opResultToken(op); ok {
			tokSet[t] = true
		}
	}
	if insertBefore < 0 {
		return nil, fmt.Errorf("tileirpdl: no dependent load or loop consuming a memory token found in %s", fn.Name)
	}

	roots := make(map[string]bool)
	for _, op := range fn.Operations {
		collectTokenRoots(op, roots)
	}
	if tokIn != "" {
		roots[tokIn] = true
	}
	var seed *tileir.Operation
	if tokIn == "" {
		tokIn = freshSSAName(fn.Operations, "%pdl_seed_tok")
		seed = &tileir.Operation{
			OpCode: "cuda_tile.make_token", Results: []string{tokIn},
			Type: tileir.Token.String(), TypeVal: tileir.Token,
		}
	}
	waitTok := freshSSAName(fn.Operations, "%pdl_wait_tok")
	waitOp := &tileir.Operation{
		OpCode:   "cuda_tile.gdc_wait_tko",
		Results:  []string{waitTok},
		Operands: []string{tokIn},
		Type:     tileir.Token.String(),
		TypeVal:  tileir.Token,
	}
	for i := insertBefore; i < len(fn.Operations); i++ {
		replaceTokenRoots(fn.Operations[i], roots, waitTok)
	}
	ops := make([]*tileir.Operation, 0, len(fn.Operations)+2)
	ops = append(ops, fn.Operations[:insertBefore]...)
	if seed != nil {
		ops = append(ops, seed)
	}
	ops = append(ops, waitOp)
	ops = append(ops, fn.Operations[insertBefore:]...)
	fn.Operations = ops
	if len(fn.Blocks) > 0 {
		fn.Blocks[0].Operations = ops
	}
	return cloned, nil
}

func cloneEntryModule(mod *tileir.Module) (*tileir.Module, *tileir.Function, error) {
	if mod == nil || len(mod.Functions) == 0 {
		return nil, nil, fmt.Errorf("tileirpdl: nil or empty module")
	}
	cloned, err := tileir.ParseString(mod.String())
	if err != nil {
		return nil, nil, fmt.Errorf("tileirpdl: clone module: %w", err)
	}
	if len(cloned.Functions) == 0 {
		return nil, nil, fmt.Errorf("tileirpdl: cloned module has no functions")
	}
	return cloned, cloned.Functions[0], nil
}

func isDependentMemoryOp(opCode string) bool {
	switch opCode {
	case "cuda_tile.gdc_wait_tko":
		return false
	case "cuda_tile.load_view_tko", "cuda_tile.load_ptr_tko",
		"cuda_tile.store_view_tko", "cuda_tile.store_ptr_tko",
		"cuda_tile.atomic_rmw_tko", "cuda_tile.atomic_cas_tko", "cuda_tile.atomic_red_view_tko",
		"cuda_tile.for", "cuda_tile.if", "cuda_tile.loop",
		"cuda_tile.join_tokens":
		return true
	default:
		return strings.HasSuffix(opCode, "_tko")
	}
}

func opResultToken(op *tileir.Operation) (string, bool) {
	if op == nil || len(op.Results) == 0 {
		return "", false
	}
	ty := op.TypeVal
	if ty == nil && op.Type != "" {
		if parsed, err := tileir.ParseType(op.Type); err == nil {
			ty = parsed
		}
	}
	if ty == nil {
		return "", false
	}
	if ty.Kind() == tileir.KindToken {
		return op.Results[0], true
	}
	if fn, ok := ty.(*tileir.FunctionType); ok {
		for i, rt := range fn.Results {
			if rt.Kind() == tileir.KindToken && i < len(op.Results) {
				return op.Results[i], true
			}
		}
	}
	return "", false
}

func freshSSAName(ops []*tileir.Operation, base string) string {
	used := make(map[string]bool)
	var collect func([]*tileir.Operation)
	collect = func(list []*tileir.Operation) {
		for _, op := range list {
			for _, r := range op.Results {
				used[r] = true
			}
			for _, reg := range op.Regions {
				for _, blk := range reg.Blocks {
					collect(blk.Operations)
				}
			}
		}
	}
	collect(ops)
	if !used[base] {
		return base
	}
	for i := 1; ; i++ {
		cand := fmt.Sprintf("%s_%d", base, i)
		if !used[cand] {
			return cand
		}
	}
}

func findTokenOperandDeep(op *tileir.Operation, tokSet map[string]bool) (string, bool) {
	for _, oper := range op.Operands {
		if tokSet[oper] {
			return oper, true
		}
	}
	for _, reg := range op.Regions {
		for _, blk := range reg.Blocks {
			for _, child := range blk.Operations {
				if oper, ok := findTokenOperandDeep(child, tokSet); ok {
					return oper, true
				}
			}
		}
	}
	return "", false
}

func collectTokenRoots(op *tileir.Operation, roots map[string]bool) {
	if op.OpCode == "cuda_tile.make_token" {
		if tok, ok := opResultToken(op); ok {
			roots[tok] = true
		}
	}
	for _, reg := range op.Regions {
		for _, blk := range reg.Blocks {
			for _, child := range blk.Operations {
				collectTokenRoots(child, roots)
			}
		}
	}
}

func replaceTokenRoots(op *tileir.Operation, roots map[string]bool, newName string) {
	for i, oper := range op.Operands {
		if roots[oper] {
			op.Operands[i] = newName
		}
	}
	for _, reg := range op.Regions {
		for _, blk := range reg.Blocks {
			for _, child := range blk.Operations {
				replaceTokenRoots(child, roots, newName)
			}
		}
	}
}
