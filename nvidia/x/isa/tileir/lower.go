package tileir

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	rawnvrtc "github.com/tmc/lib/nvidia/nvrtc"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	host_shape "github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/ir/graph"
)

var (
	// ErrUnsupportedTileOp is returned when a semantic region contains an operation
	// that cannot be lowered to Tile IR.
	ErrUnsupportedTileOp = errors.New("tileir: unsupported operation for tile lowering")

	// ErrInvalidHeader is returned when Tile C++ source violates the pinned contract.
	ErrInvalidHeader = errors.New("tileir: invalid tile c++ header: requires #include \"cuda_tile.h\"")

	// ErrInvalidTileGlobal is returned when Tile C++ source lacks __tile_global__.
	ErrInvalidTileGlobal = errors.New("tileir: tile c++ kernel must be marked __tile_global__")

	// ErrInvalidCompileFlags is returned when required NVRTC flags are missing or illegal.
	ErrInvalidCompileFlags = errors.New("tileir: invalid tile compilation flags")

	// ErrTileCompilerUnsupported is returned by CompileSemanticTile when the
	// loaded NVRTC predates tile-only compilation. NVRTC 13.0 through 13.2
	// reject the --tile-only option.
	ErrTileCompilerUnsupported = errors.New("tileir: NVRTC does not support tile-only compilation")
)

// LowerOptions configures the translation of a validated graph.Snapshot to a Module.
type LowerOptions struct {
	KernelName string
	TileM      int64
	TileN      int64
	TileK      int64

	// LineInfo embeds graph file and line coordinates in Tile IR and
	// requests --lineinfo from AssembleSemanticMemory. It has no effect
	// on Tile C++ source or compilation.
	LineInfo bool
}

// LoweringResult bundles the translated Module AST, ABI schema, and source attribution.
type LoweringResult struct {
	Module *Module
	Schema kernel.Schema
	Source string
	// Grid is the standalone launch grid for a bound pointer-memory region.
	// Legacy analysis lowerings leave it zero; their launch policy is external.
	Grid [3]uint32
	// Memory binds a pointer-memory module to its source/ABI map.
	// It is nil for legacy analysis and C++ lowerings.
	Memory *SemanticMemoryBinding
	// Vector describes the logical extent and launch of a vector memory route.
	Vector *SemanticVectorLayout
}

// LowerSemanticRegion lowers a validated semantic region to a typed Tile IR Module.
// Pointer-memory lowerings retain node identities and source locations in
// LoweringResult.Memory. Analysis lowerings retain them in the module itself.
func LowerSemanticRegion(snap *graph.Snapshot, opts LowerOptions) (*LoweringResult, error) {
	if snap == nil {
		return nil, errors.New("tileir: nil snapshot")
	}
	if singletonMemoryCandidate(snap) && singletonMemoryOptions(opts) {
		return LowerSemanticMemory(snap, opts)
	}
	if vectorMemoryCandidate(snap) && snap.Inputs()[0].Shape[0] != 1 && vectorMemoryOptions(opts) {
		return LowerSemanticVector(snap, opts)
	}
	if matmulMemoryCandidate(snap) && matmulMemoryOptions(opts) {
		return LowerSemanticMatMul(snap, opts)
	}
	for _, n := range snap.Nodes() {
		if n.Kind == graph.KindReduce {
			return lowerReductionRegion(snap, opts)
		}
	}

	kernelName := opts.KernelName
	if kernelName == "" {
		kernelName = "tile_kernel"
	}
	tileM := opts.TileM
	if tileM <= 0 {
		tileM = 16
	}
	tileN := opts.TileN
	if tileN <= 0 {
		tileN = 16
	}
	tileK := opts.TileK
	if tileK <= 0 {
		tileK = 16
	}

	mod := &Module{
		Name:      kernelName + "_mod",
		Producer:  "lib/nvidia/x/tileir",
		Locations: make(map[string]Location),
	}

	fn := &Function{
		Name:  kernelName,
		Entry: true,
	}

	var schemaParams []kernel.Param
	paramTypes := make(map[string]Type)

	// Build parameters from external inputs and outputs
	inputs := snap.Inputs()
	for i, inp := range inputs {
		pName := fmt.Sprintf("%%arg%d", i)
		ptxType := ptxTypeFromDataType(inp.Type)

		schemaParams = append(schemaParams, kernel.Param{
			Name:      inp.Name,
			Type:      ptxType,
			ByteWidth: 8, // Device pointer
			Alignment: 8,
			IsPointer: true,
		})

		elemType := primitiveTypeFromDataType(inp.Type)
		ptrType := NewPointer(elemType)
		fn.Params = append(fn.Params, &Param{
			Name:    pName,
			Type:    ptrType.String(),
			TypeVal: ptrType,
		})
		paramTypes[inp.Name] = ptrType
	}

	outputs := snap.Outputs()
	for j, out := range outputs {
		pName := fmt.Sprintf("%%arg%d", len(inputs)+j)
		ptxType := ptxTypeFromDataType(out.Type)

		outParamName := out.Name
		if outParamName == "" {
			outParamName = fmt.Sprintf("out%d", j)
		}
		schemaParams = append(schemaParams, kernel.Param{
			Name:      outParamName,
			Type:      ptxType,
			ByteWidth: 8,
			Alignment: 8,
			IsPointer: true,
		})

		elemType := primitiveTypeFromDataType(out.Type)
		ptrType := NewPointer(elemType)
		fn.Params = append(fn.Params, &Param{
			Name:    pName,
			Type:    ptrType.String(),
			TypeVal: ptrType,
		})
		paramTypes[outParamName] = ptrType
	}

	schema, err := kernel.NewSchema(schemaParams...)
	if err != nil {
		return nil, fmt.Errorf("tileir: failed to construct ABI schema: %w", err)
	}

	// Validate admitted operations
	// Allowed: KindInput, KindConstant, KindBinary (add, mul, sub, div), KindUnary (relu, neg), KindMatMul
	for _, node := range snap.Nodes() {
		if node.Kind == graph.KindInput {
			continue
		}
		switch node.Kind {
		case graph.KindConstant:
			// Admitted
		case graph.KindBinary:
			switch strings.ToLower(node.Op) {
			case "add", "mul", "sub", "div":
				// Admitted
			default:
				return nil, fmt.Errorf("%w: binary op %q (node %d)", ErrUnsupportedTileOp, node.Op, node.ID)
			}
		case graph.KindUnary:
			switch strings.ToLower(node.Op) {
			case "relu", "neg":
				// Admitted
			default:
				return nil, fmt.Errorf("%w: unary op %q (node %d)", ErrUnsupportedTileOp, node.Op, node.ID)
			}
		case graph.KindMatMul:
			// Admitted
		default:
			return nil, fmt.Errorf("%w: node %s (kind %v, op %q)", ErrUnsupportedTileOp, node.Name, node.Kind, node.Op)
		}
	}

	// Emit Tile IR operations
	// 1. Initial token: %tok0 = cuda_tile.make_token : !cuda_tile.token
	tokCounter := 0
	initialTok := fmt.Sprintf("%%tok%d", tokCounter)
	fn.Operations = append(fn.Operations, &Operation{
		Line:     len(fn.Operations) + 1,
		Results:  []string{initialTok},
		OpCode:   "cuda_tile.make_token",
		Type:     "!cuda_tile.token",
		TypeVal:  TokenType{},
		Operands: nil,
	})
	currentTok := initialTok

	// Map each cudair node to its resulting Tile IR SSA value
	nodeSSA := make(map[int]string)
	nodeTypes := make(map[int]Type)
	locCounter := 0

	lines := semanticLines{fn: fn}
	recordLoc := func(n *graph.Node, output bool) (string, Location) {
		if opts.LineInfo {
			return "", lines.location(n.SourceLoc, output)
		}
		if n.SourceLoc.File == "" {
			return "", Location{}
		}
		locCounter++
		locKey := fmt.Sprintf("loc%d", locCounter)
		loc := Location{File: n.SourceLoc.File, Line: n.SourceLoc.Line, Column: 1, Scope: n.SourceLoc.Function}
		mod.Locations[locKey] = loc
		return "#" + locKey, loc
	}

	// 2. Load input arguments via load_view_tko
	for i, inp := range inputs {
		argSSA := fmt.Sprintf("%%arg%d", i)
		valSSA := fmt.Sprintf("%%v%d", inp.ID)
		tokCounter++
		nextTok := fmt.Sprintf("%%tok%d", tokCounter)

		elemType := primitiveTypeFromDataType(inp.Type)
		var shape []int64
		if len(inp.Shape) >= 2 {
			shape = []int64{tileM, tileN}
		} else if len(inp.Shape) == 1 {
			shape = []int64{tileM}
		} else {
			shape = []int64{1}
		}
		tileType := NewTile(shape, elemType)

		locRef, loc := recordLoc(inp, false)
		fn.Operations = append(fn.Operations, &Operation{
			Line:       len(fn.Operations) + 1,
			Results:    []string{valSSA, nextTok},
			OpCode:     "cuda_tile.load_view_tko",
			Operands:   []string{argSSA, currentTok},
			Type:       fmt.Sprintf("(%s, !cuda_tile.token)", tileType.String()),
			TypeVal:    tileType,
			Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, inp.ID, inp.Name),
			LocRef:     locRef,
			Loc:        loc,
		})
		currentTok = nextTok
		nodeSSA[inp.ID] = valSSA
		nodeTypes[inp.ID] = tileType
	}

	// 3. Lower interior nodes in topological order
	for _, node := range snap.Nodes() {
		if node.Kind == graph.KindInput {
			continue
		}

		locRef, nodeLoc := recordLoc(node, false)

		switch node.Kind {
		case graph.KindConstant:
			resSSA := fmt.Sprintf("%%cst_%d", node.ID)
			elemType := primitiveTypeFromDataType(node.Type)
			tileType := NewTile([]int64{tileM, tileN}, elemType)

			fn.Operations = append(fn.Operations, &Operation{
				Line:       len(fn.Operations) + 1,
				Results:    []string{resSSA},
				OpCode:     "cuda_tile.constant",
				Type:       tileType.String(),
				TypeVal:    tileType,
				Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, node.ID, node.Name),
				LocRef:     locRef,
				Loc:        nodeLoc,
			})
			nodeSSA[node.ID] = resSSA
			nodeTypes[node.ID] = tileType

		case graph.KindBinary:
			if len(node.Inputs) < 2 {
				return nil, fmt.Errorf("tileir: binary op %d has < 2 inputs", node.ID)
			}
			lhsSSA := nodeSSA[node.Inputs[0].ID]
			rhsSSA := nodeSSA[node.Inputs[1].ID]
			resSSA := fmt.Sprintf("%%b%d", node.ID)

			opName := "cuda_tile.addf"
			switch strings.ToLower(node.Op) {
			case "add":
				opName = "cuda_tile.addf"
			case "mul":
				opName = "cuda_tile.mulf"
			case "sub":
				opName = "cuda_tile.subf"
			case "div":
				opName = "cuda_tile.divf"
			}

			tileType := nodeTypes[node.Inputs[0].ID]
			if tileType == nil {
				tileType = NewTile([]int64{tileM, tileN}, primitiveTypeFromDataType(node.Type))
			}

			fn.Operations = append(fn.Operations, &Operation{
				Line:       len(fn.Operations) + 1,
				Results:    []string{resSSA},
				OpCode:     opName,
				Operands:   []string{lhsSSA, rhsSSA},
				Type:       tileType.String(),
				TypeVal:    tileType,
				Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, node.ID, node.Name),
				LocRef:     locRef,
				Loc:        nodeLoc,
			})
			nodeSSA[node.ID] = resSSA
			nodeTypes[node.ID] = tileType

		case graph.KindUnary:
			if len(node.Inputs) < 1 {
				return nil, fmt.Errorf("tileir: unary op %d has no input", node.ID)
			}
			inSSA := nodeSSA[node.Inputs[0].ID]
			resSSA := fmt.Sprintf("%%u%d", node.ID)

			tileType := nodeTypes[node.Inputs[0].ID]
			if tileType == nil {
				tileType = NewTile([]int64{tileM, tileN}, primitiveTypeFromDataType(node.Type))
			}

			switch strings.ToLower(node.Op) {
			case "relu":
				// relu(x) -> max_f(x, 0)
				cstSSA := fmt.Sprintf("%%cst_zero_%d", node.ID)
				fn.Operations = append(fn.Operations, &Operation{
					Line:       len(fn.Operations) + 1,
					Results:    []string{cstSSA},
					OpCode:     "cuda_tile.constant",
					Type:       tileType.String(),
					TypeVal:    tileType,
					Attributes: `{value = 0.0}`,
					LocRef:     locRef,
					Loc:        nodeLoc,
				})
				fn.Operations = append(fn.Operations, &Operation{
					Line:       len(fn.Operations) + 1,
					Results:    []string{resSSA},
					OpCode:     "cuda_tile.maxf",
					Operands:   []string{inSSA, cstSSA},
					Type:       tileType.String(),
					TypeVal:    tileType,
					Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, node.ID, node.Name),
					LocRef:     locRef,
					Loc:        nodeLoc,
				})
			case "neg":
				fn.Operations = append(fn.Operations, &Operation{
					Line:       len(fn.Operations) + 1,
					Results:    []string{resSSA},
					OpCode:     "cuda_tile.negf",
					Operands:   []string{inSSA},
					Type:       tileType.String(),
					TypeVal:    tileType,
					Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, node.ID, node.Name),
					LocRef:     locRef,
					Loc:        nodeLoc,
				})
			}
			nodeSSA[node.ID] = resSSA
			nodeTypes[node.ID] = tileType

		case graph.KindMatMul:
			if len(node.Inputs) < 2 {
				return nil, fmt.Errorf("tileir: matmul op %d has < 2 inputs", node.ID)
			}
			aSSA := nodeSSA[node.Inputs[0].ID]
			bSSA := nodeSSA[node.Inputs[1].ID]
			resSSA := fmt.Sprintf("%%mma%d", node.ID)

			accType := NewTile([]int64{tileM, tileN}, Float32)
			cstSSA := fmt.Sprintf("%%cst_mma_%d", node.ID)

			fn.Operations = append(fn.Operations, &Operation{
				Line:       len(fn.Operations) + 1,
				Results:    []string{cstSSA},
				OpCode:     "cuda_tile.constant",
				Type:       accType.String(),
				TypeVal:    accType,
				Attributes: `{value = 0.0}`,
				LocRef:     locRef,
				Loc:        nodeLoc,
			})

			fn.Operations = append(fn.Operations, &Operation{
				Line:       len(fn.Operations) + 1,
				Results:    []string{resSSA},
				OpCode:     "cuda_tile.mmaf",
				Operands:   []string{aSSA, bSSA, cstSSA},
				Type:       accType.String(),
				TypeVal:    accType,
				Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, node.ID, node.Name),
				LocRef:     locRef,
				Loc:        nodeLoc,
			})
			nodeSSA[node.ID] = resSSA
			nodeTypes[node.ID] = accType
		}
	}

	// 4. Store outputs via store_view_tko
	for j, out := range outputs {
		outArgSSA := fmt.Sprintf("%%arg%d", len(inputs)+j)
		valSSA := nodeSSA[out.ID]
		if valSSA == "" {
			return nil, fmt.Errorf("tileir: missing SSA result for output %s (node %d)", out.Name, out.ID)
		}
		tokCounter++
		nextTok := fmt.Sprintf("%%tok%d", tokCounter)

		locRef, loc := recordLoc(out, true)
		fn.Operations = append(fn.Operations, &Operation{
			Line:       len(fn.Operations) + 1,
			Results:    []string{nextTok},
			OpCode:     "cuda_tile.store_view_tko",
			Operands:   []string{valSSA, outArgSSA, currentTok},
			Type:       "!cuda_tile.token",
			TypeVal:    TokenType{},
			Attributes: fmt.Sprintf(`{semantic_id = %d, name = %q}`, out.ID, out.Name),
			LocRef:     locRef,
			Loc:        loc,
		})
		currentTok = nextTok
	}

	// 5. Final return operation
	fn.Operations = append(fn.Operations, &Operation{
		Line:     len(fn.Operations) + 1,
		OpCode:   "cuda_tile.return",
		Operands: []string{currentTok},
	})

	mod.Functions = append(mod.Functions, fn)

	// Verify the generated Tile IR module for token linearity and shape coherence
	hazards, shapes := fn.Verify()
	if len(hazards) > 0 {
		return nil, fmt.Errorf("tileir: lowering produced token hazards: %v", hazards)
	}
	if len(shapes) > 0 {
		return nil, fmt.Errorf("tileir: lowering produced shape errors: %v", shapes)
	}

	source, _, err := GenerateSemanticTileCPP(snap, opts)
	if err != nil {
		return nil, err
	}

	return &LoweringResult{
		Module: mod,
		Schema: schema,
		Source: source,
	}, nil
}

// GeneratePinnedTileCPP returns a deliberately unbuildable declaration. Shapes
// alone do not specify computation; use GenerateSemanticTileCPP for executable source.
func GeneratePinnedTileCPP(kernelName string, params []kernel.Param, tileM, tileN, tileK int64) string {
	var b strings.Builder
	b.WriteString("// Pinned Tile C++ contract: requires cuda_tile.h, __tile_global__, C++20\n")
	b.WriteString("#include \"cuda_tile.h\"\n\n")
	b.WriteString(fmt.Sprintf("extern \"C\" __tile_global__ void %s(\n", kernelName))

	for i, p := range params {
		comma := ","
		if i == len(params)-1 {
			comma = ""
		}
		cppType := "float*"
		if p.Type == "f16" {
			cppType = "__half*"
		} else if p.Type == "bf16" {
			cppType = "__nv_bfloat16*"
		}
		b.WriteString(fmt.Sprintf("    %s %s%s\n", cppType, p.Name, comma))
	}
	b.WriteString(") {\n")
	b.WriteString("#error shape-only declaration has no semantic body; use GenerateSemanticTileCPP\n")
	b.WriteString(fmt.Sprintf("    // Static tile parameters: TileM=%d, TileN=%d, TileK=%d\n", tileM, tileN, tileK))
	b.WriteString("}\n")
	return b.String()
}

// ValidateTileCPPSource verifies that a Tile C++ source strictly adheres to the pinned contract.
func ValidateTileCPPSource(src string) error {
	// Forbid hallucinated headers
	if strings.Contains(src, "<cuda/tiles.hpp>") || strings.Contains(src, "\"cuda/tiles.hpp\"") {
		return fmt.Errorf("%w: hallucinated header detected", ErrInvalidHeader)
	}
	if !strings.Contains(src, `#include "cuda_tile.h"`) && !strings.Contains(src, `#include <cuda_tile.h>`) {
		return fmt.Errorf("%w: missing required #include \"cuda_tile.h\"", ErrInvalidHeader)
	}
	if !strings.Contains(src, "__tile_global__") {
		return fmt.Errorf("%w: kernel missing __tile_global__ marker", ErrInvalidTileGlobal)
	}
	return nil
}

// ValidateTileCompileFlags ensures that NVRTC compilation options strictly adhere to
// the two-tier Option Splitting Model:
// Source flags (--enable-tile, --tile-only, --tilebc or --tilecubin, --std=c++20)
// are passed strictly to NVRTC; offline flags (-maxrregcount, -Xptxas, -O3) are forbidden.
func ValidateTileCompileFlags(flags []string) error {
	hasEnableTile := false
	hasTileOnly := false
	hasTileOutput := false
	hasStdCPP20 := false

	for _, f := range flags {
		if f == "--enable-tile" {
			hasEnableTile = true
		}
		if f == "--tile-only" {
			hasTileOnly = true
		}
		if f == "--tilebc" || f == "--tilecubin" {
			hasTileOutput = true
		}
		if f == "--std=c++20" || strings.HasPrefix(f, "-std=c++20") {
			hasStdCPP20 = true
		}

		// Reject offline/ptxas flags passed to NVRTC phase
		if strings.HasPrefix(f, "-maxrregcount") || strings.HasPrefix(f, "--maxrregcount") ||
			strings.HasPrefix(f, "-Xptxas") || strings.HasPrefix(f, "-O3") {
			return fmt.Errorf("%w: offline flag %q forbidden in NVRTC compile phase", ErrInvalidCompileFlags, f)
		}
	}

	if !hasEnableTile {
		return fmt.Errorf("%w: missing required --enable-tile flag", ErrInvalidCompileFlags)
	}
	if !hasTileOnly {
		return fmt.Errorf("%w: missing required --tile-only flag", ErrInvalidCompileFlags)
	}
	if !hasTileOutput {
		return fmt.Errorf("%w: missing required --tilebc or --tilecubin flag", ErrInvalidCompileFlags)
	}
	if !hasStdCPP20 {
		return fmt.Errorf("%w: missing required --std=c++20 flag", ErrInvalidCompileFlags)
	}

	return nil
}

// checkTileCompiler reports whether NVRTC major.minor accepts --tile-only.
func checkTileCompiler(major, minor int) error {
	if major < 13 || major == 13 && minor < 3 {
		return fmt.Errorf("%w: NVRTC %d.%d, need 13.3 or later", ErrTileCompilerUnsupported, major, minor)
	}
	return nil
}

func primitiveTypeFromDataType(dt graph.DataType) Type {
	switch dt {
	case graph.Float16:
		return Float16
	case graph.BFloat16:
		return BFloat16
	case graph.Int32:
		return Int32
	case graph.Int64:
		return Int64
	case graph.Uint8, graph.Int8:
		return Int8
	case graph.Float32:
		fallthrough
	default:
		return Float32
	}
}

func ptxTypeFromDataType(dt graph.DataType) string {
	switch dt {
	case graph.Float16:
		return "f16"
	case graph.BFloat16:
		return "bf16"
	case graph.Int32:
		return "s32"
	case graph.Int64:
		return "s64"
	case graph.Uint8:
		return "u8"
	case graph.Int8:
		return "s8"
	case graph.Float32:
		fallthrough
	default:
		return "f32"
	}
}

// GenerateSemanticTileCPP emits a CUDA 13.4 Tile C++ reference kernel and its
// pointer ABI from the existing semantic snapshot. Launch one tile block per
// output element (the largest output when there are several). The finite
// Float32 subset includes pointwise arithmetic, scalar constants, row-major
// matmul, and rank-one/two sum, max and mean reductions. Reductions are bounded
// to 64 terms and preserve their sequential accumulation order.
//
// This path emits actual loads, arithmetic and stores. It does not use the
// incomplete AST bytecode encoder, does not promise tensor-core execution,
// and does not qualify NaN, infinity, signed-zero or reassociation behavior.
func GenerateSemanticTileCPP(snap *graph.Snapshot, opts LowerOptions) (string, kernel.Schema, error) {
	if snap == nil || len(snap.Nodes()) == 0 || len(snap.Nodes()) > 256 {
		return "", kernel.Schema{}, errors.New("tileir: missing snapshot or node budget exceeded")
	}
	name := opts.KernelName
	if name == "" {
		name = "tile_kernel"
	}
	for i, c := range name {
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return "", kernel.Schema{}, errors.New("tileir: invalid kernel identifier")
		}
	}
	if len(name) > 128 {
		return "", kernel.Schema{}, errors.New("tileir: kernel identifier too long")
	}
	counts := make(map[int]int)
	for _, n := range snap.Nodes() {
		if n.Type != graph.Float32 || n.Layout != host_shape.LayoutRowMajor || len(n.Shape) > 2 || n.Effect != graph.EffectReadOnly {
			return "", kernel.Schema{}, fmt.Errorf("%w: type, layout, rank or effect at node %d", ErrUnsupportedTileOp, n.ID)
		}
		count := 1
		for _, d := range n.Shape {
			if d <= 0 || d > (1<<20)/count {
				return "", kernel.Schema{}, errors.New("tileir: shape exceeds reference source budget")
			}
			count *= d
		}
		if len(n.Strides) != 0 && !host_shape.IsContiguousRowMajor(n.Shape, n.Strides) {
			return "", kernel.Schema{}, fmt.Errorf("%w: noncontiguous strides", ErrUnsupportedTileOp)
		}
		counts[n.ID] = count
	}
	inputs, outputs := snap.Inputs(), snap.Outputs()
	if len(outputs) == 0 {
		return "", kernel.Schema{}, errors.New("tileir: missing semantic outputs")
	}
	params := make([]kernel.Param, 0, len(inputs)+len(outputs))
	args := make(map[int]string)
	var b strings.Builder
	b.WriteString("#include \"cuda_tile.h\"\nextern \"C\" __tile_global__ void " + name + "(")
	for i, n := range append(append([]*graph.Node(nil), inputs...), outputs...) {
		if i > 0 {
			b.WriteString(", ")
		}
		arg := fmt.Sprintf("arg%d", i)
		b.WriteString("float* " + arg)
		if i < len(inputs) {
			args[n.ID] = arg
		}
		paramName := n.Name
		if paramName == "" {
			paramName = arg
		}
		params = append(params, kernel.Param{Name: paramName, Type: "f32", ByteWidth: 8, Alignment: 8, IsPointer: true})
	}
	b.WriteString(") {\n  namespace ct = ::cuda::tiles;\n  auto idx = ct::bid().x;\n")
	schema, err := kernel.NewSchema(params...)
	if err != nil {
		return "", kernel.Schema{}, err
	}
	calls := 0
	var expr func(*graph.Node, string, int) (string, error)
	expr = func(n *graph.Node, index string, depth int) (string, error) {
		calls++
		if calls > 4096 || depth > 128 || len(index) > 4096 {
			return "", errors.New("tileir: expression expansion budget exceeded")
		}
		if _, ok := counts[n.ID]; !ok {
			return "", errors.New("tileir: input outside snapshot")
		}
		child := func(i int, ix string) (string, error) {
			if i >= len(n.Inputs) {
				return "", errors.New("tileir: missing semantic operand")
			}
			return expr(n.Inputs[i], ix, depth+1)
		}
		combine := func(op, a, c string) string { return "ct::" + op + "(" + a + ", " + c + ")" }
		switch n.Kind {
		case graph.KindInput:
			arg, ok := args[n.ID]
			if !ok {
				return "", errors.New("tileir: unbound semantic input")
			}
			return arg + "[" + index + "]", nil
		case graph.KindConstant:
			if len(n.ConstValues) != 1 || counts[n.ID] != 1 || math.IsNaN(float64(n.ConstValues[0])) || math.IsInf(float64(n.ConstValues[0]), 0) {
				return "", fmt.Errorf("%w: nonfinite or nonscalar constant", ErrUnsupportedTileOp)
			}
			s := strconv.FormatFloat(float64(n.ConstValues[0]), 'g', -1, 32)
			if !strings.ContainsAny(s, ".eE") {
				s += ".0"
			}
			return s + "f", nil
		case graph.KindBinary, graph.KindUnary:
			arity := 1
			if n.Kind == graph.KindBinary {
				arity = 2
			}
			if len(n.Inputs) != arity {
				return "", errors.New("tileir: invalid operand count")
			}
			values := make([]string, arity)
			for i, in := range n.Inputs {
				ix := index
				if counts[in.ID] == 1 {
					ix = "0"
				} else if len(in.Shape) != len(n.Shape) || !sameTileShape(in.Shape, n.Shape) {
					return "", fmt.Errorf("%w: nonscalar broadcasting", ErrUnsupportedTileOp)
				}
				v, e := child(i, ix)
				if e != nil {
					return "", e
				}
				values[i] = v
			}
			switch n.Op {
			case "add", "sub", "mul", "div":
				if arity != 2 {
					break
				}
				return combine(n.Op, values[0], values[1]), nil
			case "neg":
				if arity == 1 {
					return "(-(" + values[0] + "))", nil
				}
			case "relu":
				if arity == 1 {
					return combine("max", values[0], "0.0f"), nil
				}
			}
		case graph.KindReduce:
			if len(n.Inputs) != 1 || len(n.Axes) != 1 {
				return "", fmt.Errorf("%w: reduction arity", ErrUnsupportedTileOp)
			}
			in := n.Inputs[0]
			axis := n.Axes[0]
			if axis < 0 || axis >= len(in.Shape) || in.Shape[axis] > 64 {
				return "", fmt.Errorf("%w: reduction axis or term budget", ErrUnsupportedTileOp)
			}
			wantShape := append([]int(nil), in.Shape[:axis]...)
			wantShape = append(wantShape, in.Shape[axis+1:]...)
			if len(wantShape) == 0 {
				wantShape = []int{1}
			}
			if !sameTileShape(n.Shape, wantShape) {
				return "", errors.New("tileir: inconsistent reduction output shape")
			}
			if n.Op != "sum" && n.Op != "max" && n.Op != "mean" {
				break
			}
			var value string
			for k := 0; k < in.Shape[axis]; k++ {
				ix := strconv.Itoa(k)
				if len(in.Shape) == 2 {
					if axis == 1 {
						ix = fmt.Sprintf("((%s)*%d+%d)", index, in.Shape[1], k)
					} else {
						ix = fmt.Sprintf("(%d+%s)", k*in.Shape[1], index)
					}
				}
				v, e := child(0, ix)
				if e != nil {
					return "", e
				}
				if k == 0 {
					value = v
				} else {
					op := "add"
					if n.Op == "max" {
						op = "max"
					}
					value = combine(op, value, v)
				}
			}
			if n.Op == "mean" {
				value = combine("div", value, fmt.Sprintf("%d.0f", in.Shape[axis]))
			}
			return value, nil
		case graph.KindMatMul:
			if len(n.Inputs) != 2 || len(n.Inputs[0].Shape) != 2 || len(n.Inputs[1].Shape) != 2 {
				return "", fmt.Errorf("%w: matmul ranks", ErrUnsupportedTileOp)
			}
			a, c := n.Inputs[0], n.Inputs[1]
			terms, cols := a.Shape[1], c.Shape[1]
			if !sameTileShape(n.Shape, []int{a.Shape[0], cols}) {
				return "", errors.New("tileir: inconsistent matmul output shape")
			}
			if terms != c.Shape[0] || terms > 64 {
				return "", fmt.Errorf("%w: matmul term budget", ErrUnsupportedTileOp)
			}
			value := "0.0f"
			for k := 0; k < terms; k++ {
				lhs, e := child(0, fmt.Sprintf("((%s)/%d*%d+%d)", index, cols, terms, k))
				if e != nil {
					return "", e
				}
				rhs, e := child(1, fmt.Sprintf("(%d+(%s)%%%d)", k*cols, index, cols))
				if e != nil {
					return "", e
				}
				value = combine("add", value, combine("mul", lhs, rhs))
			}
			return value, nil
		}
		return "", fmt.Errorf("%w: node %d op %q", ErrUnsupportedTileOp, n.ID, n.Op)
	}
	for i, n := range outputs {
		value, err := expr(n, "idx", 0)
		if err != nil {
			return "", kernel.Schema{}, err
		}
		fmt.Fprintf(&b, "  if (idx < %d) arg%d[idx] = %s;\n", counts[n.ID], len(inputs)+i, value)
		if b.Len() > 1<<20 {
			return "", kernel.Schema{}, errors.New("tileir: source byte budget exceeded")
		}
	}
	b.WriteString("}\n")
	return b.String(), schema, nil
}

func sameTileShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// CompileSemanticTile compiles the bounded semantic Tile C++ source through
// NVRTC into an authentic Tile IR artifact. It returns the successful compiler
// log; failed compilation diagnostics remain in the wrapped error.
// Compilation does not create a device context or execute a
// kernel; loading, output oracles and hardware qualification remain separate.
// The selected NVRTC library and headers must support CUDA 13.3 Tile C++.
// An NVRTC older than 13.3 is refused with ErrTileCompilerUnsupported
// before compilation; NVRTC_LIB_PATH selects the library.
func CompileSemanticTile(ctx context.Context, snap *graph.Snapshot, opts LowerOptions, major, minor int) (*kernel.Artifact, string, error) {
	if ctx == nil || major < 8 || major > 99 || minor < 0 || minor > 9 {
		return nil, "", errors.New("tileir: missing compile context or invalid target")
	}
	if err := ctx.Err(); err != nil {
		return nil, "", err
	}
	source, schema, err := compileTileSource(snap, opts)
	if err != nil {
		return nil, "", err
	}
	compilerMajor, compilerMinor, err := rawnvrtc.Version()
	if err != nil {
		return nil, "", fmt.Errorf("tileir: compiler version: %w", err)
	}
	if err := checkTileCompiler(int(compilerMajor), int(compilerMinor)); err != nil {
		return nil, "", fmt.Errorf("%w (%s)", err, rawnvrtc.Path())
	}
	options := []nvrtc.Option{nvrtc.WithArch(major, minor), nvrtc.WithFlag("--std=c++20"), nvrtc.WithOutput(nvrtc.OutputTileIR), nvrtc.WithToolkitIncludes(), nvrtc.WithNoCache()}
	flags, err := nvrtc.CompileFlags(options...)
	if err != nil {
		return nil, "", err
	}
	compiled, err := nvrtc.CompileContext(ctx, source, options...)
	if err != nil {
		return nil, "", fmt.Errorf("tileir: compile semantic source: %w", err)
	}
	name := opts.KernelName
	if name == "" {
		name = "tile_kernel"
	}
	artifact, err := compiled.ToArtifact(name, schema, fmt.Sprintf("sm_%d%d", major, minor))
	if err != nil {
		return nil, compiled.Log(), err
	}
	spec := artifact.Spec()
	spec.Toolchain = fmt.Sprintf("nvrtc %d.%d", compilerMajor, compilerMinor)
	// WithOutput adds this flag inside Compile after CompileFlags resolves includes.
	spec.CompilerOpts = append(append([]string(nil), flags...), rawnvrtc.FlagTileOnly)
	artifact, err = kernel.NewArtifactFromSpec(spec)
	return artifact, compiled.Log(), err
}
