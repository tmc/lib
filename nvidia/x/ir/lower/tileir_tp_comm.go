package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// TileIRMultimemVersion is the Tile IR bytecode version (13.5) required for
// cuda_tile.multimem_*_view_tko operations on Blackwell NVSwitch (sm_100/sm_103/sm_107).
var TileIRMultimemVersion = tileir.BytecodeVersion{Major: 13, Minor: 5}

// CollectiveDescriptorRecord records the lowered collective metadata, NCCL/GIN
// descriptors, and optional PDL launch stages produced by C2 TP lowering.
type CollectiveDescriptorRecord struct {
	Strategy      string // "local_only", "standalone", "pdl_chained", "gemm_multimem_epilogue", "gin_put_signal"
	Op            string
	Comm          egraph.CommAttr
	OperationDesc ncclx.OperationDescriptor
	MulticastBuf  bool
	PDLStages     []PDLStageDesc
	GINDescriptor *ncclx.GinDescriptor
	GINDescBytes  []byte
	GINPutSpec    *egraph.GINSignalSpec
	GINWaitSpec   *egraph.GINSignalSpec
	TileIRVersion tileir.BytecodeVersion
}

// TPCollectiveArtifact holds the lowered Tile IR module(s), encoded bytecode,
// launch grids, and structured collective descriptor record for a C2 TP term.
type TPCollectiveArtifact struct {
	Strategy          string
	Module            *tileir.Module
	Bytecode          []byte
	Grid              [3]int
	Descriptor        CollectiveDescriptorRecord
	SecondaryModule   *tileir.Module
	SecondaryBytecode []byte
	SecondaryGrid     [3]int
}

// LowerGemmMultimemEpilogue lowers a row-parallel GEMM fused with an NVLink
// multimem reduction epilogue to a Tile IR 13.5 module emitting
// cuda_tile.multimem_reduce_view_tko (relaxed, sys, reduction = add) into a
// multicast %C tensor view, and encodes it to Tile IR 13.5 bytecode.
//
// It honors m.PDLWait and m.PDLTrigger for C1 PDL composability.
func LowerGemmMultimemEpilogue(m Matmul, comm egraph.CommAttr) (*TPCollectiveArtifact, error) {
	if !comm.SupportsMultimem() {
		return nil, fmt.Errorf("tileirtp: gemm_multimem_epilogue requires world_size > 1, HasMultimem, and multimem-capable target (got world=%d, has_multimem=%v, target=%q)",
			comm.Group.WorldSize, comm.HasMultimem, comm.Target)
	}
	if comm.Reduction != "sum" {
		return nil, fmt.Errorf("tileirtp: gemm_multimem_epilogue only supports sum reduction, got %q", comm.Reduction)
	}
	m, err := m.norm()
	if err != nil {
		return nil, err
	}
	if m.SplitK > 1 {
		return nil, unsupported(m.Name, "Matmul.SplitK", "gemm_multimem_epilogue does not combine with SplitK=%d", m.SplitK)
	}
	if m.Scale != nil && m.Scale.IsScaled() {
		return nil, unsupported(m.Name, "Matmul.Scale", "gemm_multimem_epilogue currently supports unscaled F32/BF16/F16")
	}

	inDType := F32
	if m.Scale != nil {
		inDType = FromEGraphDType(m.Scale.DataDType)
	}
	outDType := m.OutputDType
	if outDType == 0 {
		outDType = F32
	}
	if outDType != F32 && outDType != BF16 && outDType != F16 {
		return nil, unsupported(m.Name, "Matmul.OutputDType", "multimem_reduce add requires F32, BF16, or F16, got %v", outDType)
	}
	inElem, ok := inDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.Scale", "unsupported input dtype %v", inDType)
	}
	outElem, ok := outDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", outDType)
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)
	i64Scalar := tileir.NewTile(nil, tileir.Int64)

	mcPtrTy := tileir.NewTile(nil, &tileir.PointerType{Pointee: outElem, Attr: "multicast"})
	params := []*tileir.Param{
		tilebuild.Param("%C", mcPtrTy),
		tilebuild.Param("%A", ptrOf(inElem)),
		tilebuild.Param("%B", ptrOf(inElem)),
	}
	if m.RuntimeK {
		params = append(params, tilebuild.Param("%K", i64Scalar))
	}

	tok := b.MakeToken()
	bx, by, _ := b.BlockID()

	bm, bn, bk := int64(m.BM), int64(m.BN), int64(m.BK)
	f322d := tileir.NewTile([]int64{bm, bn}, tileir.Float32)
	out2d := tileir.NewTile([]int64{bm, bn}, outElem)

	aPtr := "%A"
	bPtr := "%B"
	if m.SliceOffset > 0 {
		bPtr = b.OffsetPtrOf(inElem, bPtr, b.ConstI64("slice_off", m.SliceOffset, nil), nil)
	}

	var aShape, aStrides, bShape, bStrides, bTileShape []int64
	var dynA, dynB []string
	if m.RuntimeK {
		aShape = []int64{int64(m.M), tileir.DynamicDim}
		aStrides = []int64{tileir.DynamicDim, 1}
		dynA = []string{"%K", "%K"}
		if m.TransposeB {
			bShape = []int64{int64(m.N), tileir.DynamicDim}
			bStrides = []int64{tileir.DynamicDim, 1}
			bTileShape = []int64{bn, bk}
			dynB = []string{"%K", "%K"}
		} else {
			bShape = []int64{tileir.DynamicDim, int64(m.N)}
			bStrides = []int64{int64(m.N), 1}
			bTileShape = []int64{bk, bn}
			dynB = []string{"%K"}
		}
	} else {
		aShape = []int64{int64(m.M), int64(m.K)}
		aStrides = []int64{int64(m.K), 1}
		if m.TransposeB {
			bShape = []int64{int64(m.N), int64(m.K)}
			bStrides = []int64{int64(m.K), 1}
			bTileShape = []int64{bn, bk}
		} else {
			bShape = []int64{int64(m.K), int64(m.N)}
			bStrides = []int64{int64(m.N), 1}
			bTileShape = []int64{bk, bn}
		}
	}

	tvA := &tileir.TensorViewType{Shape: aShape, Strides: aStrides, ElementType: inElem}
	pvA := &tileir.PartitionViewType{TileShape: []int64{bm, bk}, View: tvA, Padding: tileir.PadZero}
	pviewA := b.MakePartitionView(b.MakeTensorView(aPtr, tvA, dynA), pvA)

	tvB := &tileir.TensorViewType{Shape: bShape, Strides: bStrides, ElementType: inElem}
	pvB := &tileir.PartitionViewType{TileShape: bTileShape, View: tvB, Padding: tileir.PadZero}
	pviewB := b.MakePartitionView(b.MakeTensorView(bPtr, tvB, dynB), pvB)

	// Multicast output tensor view for fused NVLS epilogue reduction.
	tvC := &tileir.TensorViewType{
		Shape:       []int64{int64(m.M), int64(m.N)},
		Strides:     []int64{int64(m.N), 1},
		ElementType: outElem,
		Attr:        "multicast",
	}
	pvC := &tileir.PartitionViewType{TileShape: []int64{bm, bn}, View: tvC}
	pviewC := b.MakePartitionView(b.MakeTensorView("%C", tvC, nil), pvC)

	acc0 := b.ConstF32("acc", 0, []int64{bm, bn})
	bkScalar := b.ConstI64("bk", bk, nil)

	if m.PDLWait {
		tok = b.GridDependencyWait(tok)
	}

	step := func(startScalar, sum, tok string) (string, string) {
		kTile64 := b.DivI(startScalar, bkScalar, false, i64Scalar)
		kTile32 := b.TruncI(kTile64, i32Scalar)
		var a2d, b2d string
		a2d, tok = b.LoadView(pviewA, pvA, []string{bx, kTile32}, tok)
		if m.TransposeB {
			var bRaw string
			bRaw, tok = b.LoadView(pviewB, pvB, []string{by, kTile32}, tok)
			b2d = b.Permute(bRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
		} else {
			b2d, tok = b.LoadView(pviewB, pvB, []string{kTile32, by}, tok)
		}
		next := b.Name("mma")
		b.Emit([]string{next}, "mmaf", []string{a2d, b2d, sum}, "", f322d)
		return next, tok
	}

	sum := acc0
	switch {
	case m.Unroll:
		for k0 := int64(0); k0 < int64(m.K); k0 += bk {
			sum, tok = step(b.ConstI64("k0", k0, nil), sum, tok)
		}
	case m.RuntimeK:
		lo := b.ConstI64("lo", 0, nil)
		out := b.ForRange(lo, "%K", bkScalar, i64Scalar, false, []string{sum, tok}, []tileir.Type{f322d, tileir.Token}, func(k0 string, carried []string) {
			next, t := step(k0, carried[0], carried[1])
			b.Continue(next, t)
		})
		sum, tok = out[0], out[1]
	default:
		out := b.For(int64(m.K), bk, []string{sum, tok}, []tileir.Type{f322d, tileir.Token}, func(k0 string, carried []string) []string {
			next, t := step(k0, carried[0], carried[1])
			return []string{next, t}
		})
		sum, tok = out[0], out[1]
	}

	outVal := sum
	if outElem.Kind() != tileir.KindFloat32 {
		outVal = b.FToF(sum, out2d)
	}
	tok = b.MultimemReduce(tilebuild.Ordering{Semantics: "relaxed", Scope: "sys"}, "add", pviewC, outVal, []string{bx, by}, tok)
	if m.PDLTrigger {
		tok = b.GridDependencyLaunchDependents(tok)
	}
	b.Return()

	mod := &tileir.Module{
		Name: m.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       m.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	bc, err := validateAndEncodeTileIR(mod, TileIRMultimemVersion, "cuda_tile.multimem_reduce_view_tko")
	if err != nil {
		return nil, fmt.Errorf("tileirtp: gemm_multimem_epilogue %s: %w", m.Name, err)
	}
	grid, err := m.Grid()
	if err != nil {
		return nil, err
	}
	opDesc, err := comm.OperationDescriptor()
	if err != nil {
		return nil, err
	}
	opDesc.Topology = ncclx.TopologyNVSwitchMulticast

	return &TPCollectiveArtifact{
		Strategy: "gemm_multimem_epilogue",
		Module:   mod,
		Bytecode: bc,
		Grid:     grid,
		Descriptor: CollectiveDescriptorRecord{
			Strategy:      "gemm_multimem_epilogue",
			Op:            egraph.OpGemmMultimemEpilogue,
			Comm:          comm,
			OperationDesc: opDesc,
			MulticastBuf:  true,
			TileIRVersion: TileIRMultimemVersion,
		},
	}, nil
}

// LowerMultimemAllReduce lowers a standalone multimem_allreduce kernel to
// Tile IR 13.5 emitting cuda_tile.multimem_load_reduce_view_tko + store_view_tko
// with optional PDL wait/trigger synchronization.
func LowerMultimemAllReduce(name string, rows, cols, bm, bn int, dtype DType, comm egraph.CommAttr, pdlWait, pdlTrigger bool) (*TPCollectiveArtifact, error) {
	if !comm.SupportsMultimem() {
		return nil, fmt.Errorf("tileirtp: multimem_allreduce requires multimem-capable CommAttr")
	}
	if name == "" {
		name = "MultimemAllReduce"
	}
	if rows < 1 || cols < 1 {
		return nil, fmt.Errorf("tileirtp: invalid shape %dx%d", rows, cols)
	}
	if bm == 0 {
		bm = 16
	}
	if bn == 0 {
		bn = 64
	}
	if dtype == 0 {
		dtype = F32
	}
	elem, ok := dtype.TileIRType()
	if !ok {
		return nil, fmt.Errorf("tileirtp: unsupported dtype %v", dtype)
	}

	var b tilebuild.Builder
	mcPtrTy := tileir.NewTile(nil, &tileir.PointerType{Pointee: elem, Attr: "multicast"})
	params := []*tileir.Param{
		tilebuild.Param("%M", mcPtrTy),
		tilebuild.Param("%Out", ptrOf(elem)),
	}

	tok := b.MakeToken()
	bx, by, _ := b.BlockID()

	tvM := &tileir.TensorViewType{
		Shape:       []int64{int64(rows), int64(cols)},
		Strides:     []int64{int64(cols), 1},
		ElementType: elem,
		Attr:        "multicast",
	}
	pvM := &tileir.PartitionViewType{TileShape: []int64{int64(bm), int64(bn)}, View: tvM}
	pviewM := b.MakePartitionView(b.MakeTensorView("%M", tvM, nil), pvM)

	tvOut := &tileir.TensorViewType{
		Shape:       []int64{int64(rows), int64(cols)},
		Strides:     []int64{int64(cols), 1},
		ElementType: elem,
	}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{int64(bm), int64(bn)}, View: tvOut, Padding: tileir.PadZero}
	pviewOut := b.MakePartitionView(b.MakeTensorView("%Out", tvOut, nil), pvOut)

	if pdlWait {
		tok = b.GridDependencyWait(tok)
	}
	val, tok := b.MultimemLoadReduce(tilebuild.Ordering{Semantics: "relaxed", Scope: "sys"}, "add", pviewM, pvM, []string{bx, by}, tok)
	tok = b.StoreView(pviewOut, val, []string{bx, by}, tok)
	if pdlTrigger {
		tok = b.GridDependencyLaunchDependents(tok)
	}
	b.Return()

	mod := &tileir.Module{
		Name: name + "_module",
		Functions: []*tileir.Function{{
			Name:       name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	bc, err := validateAndEncodeTileIR(mod, TileIRMultimemVersion, "cuda_tile.multimem_load_reduce_view_tko")
	if err != nil {
		return nil, fmt.Errorf("tileirtp: multimem_allreduce %s: %w", name, err)
	}
	grid := [3]int{(rows + bm - 1) / bm, (cols + bn - 1) / bn, 1}
	opDesc, err := comm.OperationDescriptor()
	if err != nil {
		return nil, err
	}
	opDesc.Topology = ncclx.TopologyNVSwitchMulticast

	return &TPCollectiveArtifact{
		Strategy: "multimem_allreduce",
		Module:   mod,
		Bytecode: bc,
		Grid:     grid,
		Descriptor: CollectiveDescriptorRecord{
			Strategy:      "multimem_allreduce",
			Op:            egraph.OpMultimemAllReduce,
			Comm:          comm,
			OperationDesc: opDesc,
			MulticastBuf:  true,
			TileIRVersion: TileIRMultimemVersion,
		},
	}, nil
}

// LowerGINPutSignal lowers a GEMM with overlapped NCCL GIN device-initiated
// put/signal + wait/reduce into a Tile IR GEMM module and a structured
// [CollectiveDescriptorRecord] carrying the encoded 32-byte [ncclx.GinDescriptor].
func LowerGINPutSignal(m Matmul, putSpec, waitSpec egraph.GINSignalSpec) (*TPCollectiveArtifact, error) {
	if err := putSpec.Validate(); err != nil {
		return nil, fmt.Errorf("tileirtp: invalid gin_put_signal spec: %w", err)
	}
	if err := waitSpec.Validate(); err != nil {
		return nil, fmt.Errorf("tileirtp: invalid gin_wait_signal spec: %w", err)
	}
	mod, err := LowerMatmul(m)
	if err != nil {
		return nil, fmt.Errorf("tileirtp: gin gemm: %w", err)
	}
	bc, err := validateAndEncodeTileIR(mod, tileir.DefaultBytecodeVersion, "")
	if err != nil {
		return nil, fmt.Errorf("tileirtp: gin gemm encode: %w", err)
	}
	grid, err := m.Grid()
	if err != nil {
		return nil, err
	}
	ginDesc := putSpec.ToGinDescriptor()
	ginBytes, err := ginDesc.Bytes()
	if err != nil {
		return nil, fmt.Errorf("tileirtp: encode gin descriptor: %w", err)
	}
	dtype := putSpec.DType
	if dtype == "" {
		dtype = "f32"
	}
	elemBytes := uint64(4)
	if dtype == "bf16" || dtype == "f16" {
		elemBytes = 2
	}
	count := putSpec.Bytes / elemBytes
	if count == 0 {
		count = uint64(m.M * m.N)
	}
	comm := egraph.CommAttr{
		Group:       putSpec.Group,
		Topology:    ncclx.TopologyNVLink,
		EffectToken: putSpec.EffectToken,
		Reduction:   "sum",
		DType:       dtype,
		Count:       count,
		HasGIN:      true,
	}
	opDesc, err := comm.OperationDescriptor()
	if err != nil {
		return nil, err
	}

	putCopy := putSpec
	waitCopy := waitSpec
	return &TPCollectiveArtifact{
		Strategy: "gin_put_signal",
		Module:   mod,
		Bytecode: bc,
		Grid:     grid,
		Descriptor: CollectiveDescriptorRecord{
			Strategy:      "gin_put_signal",
			Op:            egraph.OpGINPutSignal,
			Comm:          comm,
			OperationDesc: opDesc,
			GINDescriptor: &ginDesc,
			GINDescBytes:  ginBytes,
			GINPutSpec:    &putCopy,
			GINWaitSpec:   &waitCopy,
			TileIRVersion: tileir.DefaultBytecodeVersion,
		},
	}, nil
}

// LowerTPCollectiveExpr lowers an extracted C2 e-graph expression
// (gemm_multimem_epilogue, gin_wait_signal/gin_put_signal, pdl_edge,
// stream_edge, or local matmul/gemm for TP=1) into Tile IR module(s),
// bytecode, and a structured [CollectiveDescriptorRecord].
func LowerTPCollectiveExpr(expr *egraph.Expr, m Matmul) (*TPCollectiveArtifact, error) {
	if expr == nil {
		return nil, fmt.Errorf("tileirtp: nil expression")
	}
	switch expr.Op {
	case egraph.OpGemmMultimemEpilogue:
		parsed, err := egraph.ParseGemmMultimemEpilogue(expr)
		if err != nil {
			return nil, err
		}
		return LowerGemmMultimemEpilogue(m, parsed.Attr)

	case egraph.OpGINWaitSignal:
		waitParsed, err := egraph.ParseGINWaitSignal(expr)
		if err != nil {
			return nil, err
		}
		putParsed, err := egraph.ParseGINPutSignal(waitParsed.Input)
		if err != nil {
			return nil, err
		}
		return LowerGINPutSignal(m, putParsed.Spec, waitParsed.Spec)

	case egraph.OpPDLEdge:
		edge, err := egraph.ParsePDLEdge(expr)
		if err != nil {
			return nil, err
		}
		return lowerTwoStageTPCollective(m, edge.Consumer, &edge.Spec)

	case egraph.OpStreamEdge:
		edge, err := egraph.ParseStreamEdge(expr)
		if err != nil {
			return nil, err
		}
		return lowerTwoStageTPCollective(m, edge.Consumer, nil)

	case "matmul", "gemm":
		mod, err := LowerMatmul(m)
		if err != nil {
			return nil, err
		}
		bc, err := validateAndEncodeTileIR(mod, tileir.DefaultBytecodeVersion, "")
		if err != nil {
			return nil, err
		}
		grid, err := m.Grid()
		if err != nil {
			return nil, err
		}
		return &TPCollectiveArtifact{
			Strategy: "local_only",
			Module:   mod,
			Bytecode: bc,
			Grid:     grid,
			Descriptor: CollectiveDescriptorRecord{
				Strategy:      "local_only",
				Op:            expr.Op,
				TileIRVersion: tileir.DefaultBytecodeVersion,
			},
		}, nil

	default:
		return nil, fmt.Errorf("tileirtp: unsupported TP collective expression op %q", expr.Op)
	}
}

func lowerTwoStageTPCollective(m Matmul, consumer *egraph.Expr, pdl *egraph.PDLEdgeSpec) (*TPCollectiveArtifact, error) {
	if consumer == nil {
		return nil, fmt.Errorf("tileirtp: nil collective consumer")
	}
	prod := m
	strategy := "standalone"
	if pdl != nil {
		prod.PDLTrigger = true
		strategy = "pdl_chained"
	}
	prodMod, err := LowerMatmul(prod)
	if err != nil {
		return nil, fmt.Errorf("tileirtp: producer matmul: %w", err)
	}
	wantProdOp := ""
	if pdl != nil {
		wantProdOp = "cuda_tile.gdc_launch_dependents_tko"
	}
	prodBC, err := validateAndEncodeTileIR(prodMod, tileir.DefaultBytecodeVersion, wantProdOp)
	if err != nil {
		return nil, fmt.Errorf("tileirtp: producer encode: %w", err)
	}
	prodGrid, err := prod.Grid()
	if err != nil {
		return nil, err
	}

	art := &TPCollectiveArtifact{
		Strategy: strategy,
		Module:   prodMod,
		Bytecode: prodBC,
		Grid:     prodGrid,
	}

	switch consumer.Op {
	case egraph.OpNCCLAllReduce:
		parsed, err := egraph.ParseNCCLAllReduce(consumer)
		if err != nil {
			return nil, err
		}
		opDesc, err := parsed.Attr.OperationDescriptor()
		if err != nil {
			return nil, err
		}
		rec := CollectiveDescriptorRecord{
			Strategy:      strategy,
			Op:            consumer.Op,
			Comm:          parsed.Attr,
			OperationDesc: opDesc,
			TileIRVersion: tileir.DefaultBytecodeVersion,
		}
		if pdl != nil {
			rec.PDLStages = []PDLStageDesc{
				{Name: prod.Name, Grid: prodGrid, WaitStage: 0, TriggerStage: 1},
				{Name: "nccl_allreduce", Grid: [3]int{1, 1, 1}, WaitStage: 1, TriggerStage: 0},
			}
		}
		art.Descriptor = rec
		return art, nil

	case egraph.OpMultimemAllReduce:
		parsed, err := egraph.ParseMultimemAllReduce(consumer)
		if err != nil {
			return nil, err
		}
		consArt, err := LowerMultimemAllReduce(
			prod.Name+"_multimem_ar",
			prod.M, prod.N, prod.BM, prod.BN,
			prod.OutputDType, parsed.Attr,
			pdl != nil, false,
		)
		if err != nil {
			return nil, err
		}
		art.SecondaryModule = consArt.Module
		art.SecondaryBytecode = consArt.Bytecode
		art.SecondaryGrid = consArt.Grid
		rec := consArt.Descriptor
		rec.Strategy = strategy
		if pdl != nil {
			rec.PDLStages = []PDLStageDesc{
				{Name: prod.Name, Grid: prodGrid, WaitStage: 0, TriggerStage: 1},
				{Name: prod.Name + "_multimem_ar", Grid: consArt.Grid, WaitStage: 1, TriggerStage: 0},
			}
		}
		art.Descriptor = rec
		return art, nil

	default:
		return nil, fmt.Errorf("tileirtp: unsupported two-stage consumer op %q", consumer.Op)
	}
}

func validateAndEncodeTileIR(mod *tileir.Module, ver tileir.BytecodeVersion, wantOp string) ([]byte, error) {
	if err := mod.CheckOpTableVersion(ver); err != nil {
		return nil, fmt.Errorf("check op table: %w", err)
	}
	if errs := mod.VerifyShapes(); len(errs) != 0 {
		return nil, fmt.Errorf("verify shapes: %v", errs[0])
	}
	if wantOp != "" {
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
	}
	return mod.EncodeBytecodeVersion(ver)
}
