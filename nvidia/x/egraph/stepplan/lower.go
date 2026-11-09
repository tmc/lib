package stepplan

import (
	"fmt"
	"hash/fnv"

	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/egraph/expertparallel"
	"github.com/tmc/lib/nvidia/x/egraph/tensorparallel"
	"github.com/tmc/lib/nvidia/x/stepdesc"
)

// PlanConfig specifies the model, schedule, partition, placement, live policy
// theta bindings, and buckets to lower via [LowerPlan].
type PlanConfig struct {
	Name      string
	ConfigID  string
	Model     ModelDims
	Schedule  ScheduleSpec
	Partition PartitionSpec
	Placement PlacementSpec
	Theta     ThetaRef
	Buckets   []BucketKey
	WarmSet   []BucketKey
}

// GraphKey identifies a captured CUDA Graph shape in a lowered step descriptor.
type GraphKey struct {
	PaddedRows   int
	OutputRows   int
	SingleRows   int
	Tiles        bool
	SubstepKind  string
	PartitionSMs int
}

// Hash returns the deterministic 64-bit FNV-1a digest of k used as
// [stepdesc.Header.GraphKey].
func (k GraphKey) Hash() uint64 {
	h := fnv.New64a()
	fmt.Fprintf(h, "graph:rows=%d:out=%d:single=%d:tiles=%t:kind=%q:sms=%d",
		k.PaddedRows, k.OutputRows, k.SingleRows, k.Tiles, k.SubstepKind, k.PartitionSMs)
	return h.Sum64()
}

// PartitionSlice describes the spatial SM slice and stream assigned to one
// substep.
type PartitionSlice struct {
	Stream       int
	SMs          int
	TotalSMs     int
	GreenContext bool
}

// KVTransferDesc describes an inter-group KV cache transfer emitted by a
// disaggregated prefill->decode substep.
type KVTransferDesc struct {
	SrcGroup string
	DstGroup string
	SrcRank  int
	DstRank  int
	ReqID    uint64
	StartPos int
	NumPos   int
	Bytes    int
}

// RowDescriptor describes a single decode or prompt token row in a serving
// step.
type RowDescriptor struct {
	ReqID      uint64
	SeqID      uint32
	TokenID    int32
	Pos        int32
	Slot       int32
	IsPrompt   bool
	EmitOutput bool
}

// StepDescriptor is the per-substep runtime descriptor produced by [LowerStep].
// It embeds a validated [*stepdesc.Descriptor] (the Lane 69 / Lane 82 binary
// wire contract) alongside the step-plan extension fields required for spatial
// SM partitioning, multi-substep layer slicing, cross-group KV transfers, and
// TP/EP replicated rank participation.
type StepDescriptor struct {
	Desc            *stepdesc.Descriptor
	Epoch           uint64
	StepID          uint64
	SubstepIndex    int
	SubstepCount    int
	DeadlineNS      uint64
	ActiveRanksMask uint64
	DPRankTokens    []int
	TPRanks         int
	EPRanks         int
	GraphKey        GraphKey
	AbortWordOffset uint32
	Partition       PartitionSlice
	LayerLo         int
	LayerHi         int
	KVTransfers     []KVTransferDesc
	Rows            []RowDescriptor
}

// StepInput holds the per-step runtime inputs bound by [LowerStep].
type StepInput struct {
	Epoch           uint64
	StepID          uint64
	NowNS           uint64
	DecodeRows      int
	PromptRows      int
	PaddedRows      int
	OutputRows      int
	SingleRows      int
	Tiles           bool
	GraphHit        bool
	Correlate       bool
	Trace           bool
	AbortCode       uint32
	AbortWordOffset uint32
	DPRankTokens    []int
	Rows            []RowDescriptor
	Theta           ThetaValues
}

// LaunchOp describes one lowered kernel launch, barrier, memset, or collective
// operation in a serving step.
type LaunchOp struct {
	Stage  string
	Kernel string
	Layer  int
	Rank   int
	Stream int
	SMs    int
	Rows   int
	Grid   [3]uint32
	Block  [3]uint32
	DType  string
}

// LaunchDiff records a mismatch at one index between two [LaunchOp] sequences.
type LaunchDiff struct {
	Index int
	Field string
	Got   string
	Want  string
}

// DiffLaunchOps compares got against want element-by-element and returns all
// mismatches. An empty slice indicates an exact match.
func DiffLaunchOps(got, want []LaunchOp) []LaunchDiff {
	var diffs []LaunchDiff
	if len(got) != len(want) {
		diffs = append(diffs, LaunchDiff{
			Index: -1,
			Field: "len",
			Got:   fmt.Sprintf("%d", len(got)),
			Want:  fmt.Sprintf("%d", len(want)),
		})
	}
	n := min(len(got), len(want))
	for i := 0; i < n; i++ {
		g, w := got[i], want[i]
		if g.Stage != w.Stage {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Stage", Got: g.Stage, Want: w.Stage})
		}
		if g.Kernel != w.Kernel {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Kernel", Got: g.Kernel, Want: w.Kernel})
		}
		if g.Layer != w.Layer {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Layer", Got: fmt.Sprintf("%d", g.Layer), Want: fmt.Sprintf("%d", w.Layer)})
		}
		if g.Rank != w.Rank {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Rank", Got: fmt.Sprintf("%d", g.Rank), Want: fmt.Sprintf("%d", w.Rank)})
		}
		if g.Stream != w.Stream {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Stream", Got: fmt.Sprintf("%d", g.Stream), Want: fmt.Sprintf("%d", w.Stream)})
		}
		if g.SMs != w.SMs {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "SMs", Got: fmt.Sprintf("%d", g.SMs), Want: fmt.Sprintf("%d", w.SMs)})
		}
		if g.Rows != w.Rows {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Rows", Got: fmt.Sprintf("%d", g.Rows), Want: fmt.Sprintf("%d", w.Rows)})
		}
		if g.Grid != w.Grid {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Grid", Got: fmt.Sprintf("%v", g.Grid), Want: fmt.Sprintf("%v", w.Grid)})
		}
		if g.Block != w.Block {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "Block", Got: fmt.Sprintf("%v", g.Block), Want: fmt.Sprintf("%v", w.Block)})
		}
		if g.DType != w.DType {
			diffs = append(diffs, LaunchDiff{Index: i, Field: "DType", Got: g.DType, Want: w.DType})
		}
	}
	return diffs
}

// LowerPlan constructs a validated [*Plan] from cfg, building the canonical
// e-graph expression and lowered substep/kernel sequences for every configured
// bucket and computing the deterministic [Plan.PlanHash].
//
// When 0 < [ScheduleSpec.LayerSlice] < [ModelDims.Layers], sequential
// ([ScheduleSeqDecodePrefill], [ScheduleSeqPrefillDecode]) and parallel
// ([ScheduleParSplit]) schedules interleave decode and prefill substeps across
// each [lo, hi) layer slice. Any runtime that binds and executes those
// interleaved substeps must maintain a per-substep residual buffer across
// slice boundaries (whereas today's serveStep in examples/llama-infer allocates
// a single shared s.x buffer).
func LowerPlan(cfg PlanConfig) (*Plan, error) {
	model := cfg.Model.normalized()
	if err := model.Validate(); err != nil {
		return nil, err
	}
	sched := cfg.Schedule
	if sched.Kind == "" {
		sched.Kind = ScheduleMixed
	}
	part := cfg.Partition
	if part.TotalSMs <= 0 {
		part.TotalSMs = 58
		part.DecodeSMs = 58
	}
	place := cfg.Placement
	if place.Group == "" {
		place.Group = "gpu0"
	}
	if place.TP <= 0 {
		place.TP = 1
	}
	if place.EP <= 0 {
		place.EP = 1
	}
	if place.DP <= 0 {
		place.DP = 1
	}
	if place.Ranks <= 0 {
		if place.Disaggregated {
			place.Ranks = 2
		} else {
			place.Ranks = place.TP * place.EP * place.DP
		}
	}
	if len(cfg.Buckets) == 0 {
		return nil, fmt.Errorf("stepplan: LowerPlan requires at least one bucket: %w", ErrUnsupported)
	}

	p := &Plan{
		Name:      cfg.Name,
		ConfigID:  cfg.ConfigID,
		Model:     model,
		Schedule:  sched,
		Partition: part,
		Placement: place,
		Theta:     cfg.Theta,
		WarmSet:   append([]BucketKey(nil), cfg.WarmSet...),
		Buckets:   make([]BucketPlan, 0, len(cfg.Buckets)),
	}

	for _, bk := range cfg.Buckets {
		bp, err := lowerBucket(model, sched, part, place, bk)
		if err != nil {
			return nil, err
		}
		p.Buckets = append(p.Buckets, bp)
	}
	p.PlanHash = p.ComputeHash()
	if err := p.Validate(); err != nil {
		return nil, err
	}
	return p, nil
}

func lowerBucket(model ModelDims, sched ScheduleSpec, part PartitionSpec, place PlacementSpec, key BucketKey) (BucketPlan, error) {
	b := NewBuilder()
	rootID, err := buildBucketIR(b, model, sched, part, place, key)
	if err != nil {
		return BucketPlan{}, err
	}
	expr, err := extractCanonicalExpr(b.G, rootID)
	if err != nil {
		return BucketPlan{}, err
	}

	var substeps []LoweredSubstep
	switch {
	case place.TP > 1:
		ops, err := lowerTPOps(model, place.TP, place.Fusion, key)
		if err != nil {
			return BucketPlan{}, err
		}
		substeps = []LoweredSubstep{{
			Index:    0,
			Count:    1,
			Kind:     "tp",
			Group:    place.Group,
			Stream:   0,
			SMs:      part.TotalSMs,
			TotalSMs: part.TotalSMs,
			LayerLo:  0,
			LayerHi:  model.Layers,
			Key:      key,
			Kernels:  ops,
		}}

	case place.EP > 1:
		ops, err := lowerEPOps(model, place.EP, key)
		if err != nil {
			return BucketPlan{}, err
		}
		substeps = []LoweredSubstep{{
			Index:    0,
			Count:    1,
			Kind:     "ep",
			Group:    place.Group,
			Stream:   0,
			SMs:      part.TotalSMs,
			TotalSMs: part.TotalSMs,
			LayerLo:  0,
			LayerHi:  model.Layers,
			Key:      key,
			Kernels:  ops,
		}}

	case place.Disaggregated:
		substeps = lowerDisaggregatedSubsteps(model, part, place, key)

	case sched.Kind == ScheduleSeqDecodePrefill:
		substeps = lowerSequentialSubsteps(model, sched, part, place, key, true)

	case sched.Kind == ScheduleSeqPrefillDecode:
		substeps = lowerSequentialSubsteps(model, sched, part, place, key, false)

	case sched.Kind == ScheduleParSplit:
		if part.TotalSMs <= 1 || part.DecodeSMs <= 0 || part.PrefillSMs <= 0 || part.DecodeSMs+part.PrefillSMs != part.TotalSMs {
			return BucketPlan{}, fmt.Errorf("stepplan: invalid par_split partition %+v: %w", part, ErrUnsupported)
		}
		substeps = lowerParSplitSubsteps(model, sched, part, place, key)

	default:
		substeps = lowerMixedSubsteps(model, sched, part, place, key)
	}

	var allKernels []LaunchOp
	for i := range substeps {
		substeps[i].Index = i
		substeps[i].Count = len(substeps)
		allKernels = append(allKernels, substeps[i].Kernels...)
	}

	return BucketPlan{
		Key:      key,
		Expr:     expr,
		Substeps: substeps,
		Kernels:  allKernels,
	}, nil
}

func buildBucketIR(b *Builder, model ModelDims, sched ScheduleSpec, part PartitionSpec, place PlacementSpec, key BucketKey) (egraph.Id, error) {
	mRows := max(1, key.DecodeRows)
	pRows := max(1, key.PromptRows)
	ctx := max(1, key.PaddedRows)
	stepID := b.Step(mRows, key.PromptRows, ctx)

	var workID egraph.Id
	switch {
	case place.TP > 1:
		lb := b.LayerBlock(stepID)
		fusion := "none"
		if place.Fusion == tensorparallel.FuseReduceAdd {
			fusion = "red.add"
		}
		sh := b.Shard("tp", place.TP, fusion, lb)
		if place.Fusion == tensorparallel.FuseReduceAdd {
			workID = sh
		} else {
			workID = b.ShardAllReduce(place.TP, sh)
		}
		return b.Place(place.Group, place.TP, place.EP, place.DP, workID), nil

	case place.EP > 1:
		disp := b.EPDispatch(place.EP, stepID)
		sh := b.Shard("ep", place.EP, "none", disp)
		comb := b.EPCombine(place.EP, sh)
		return b.Place(place.Group, place.TP, place.EP, place.DP, comb), nil

	case place.Disaggregated:
		pf := b.Prefill(3, 0, pRows)
		pfPlace := b.Place(place.PrefillGroup, 1, 1, 1, pf)
		bytesPerRow := place.KVBytesPerRow
		if bytesPerRow <= 0 {
			bytesPerRow = 64
		}
		xfer := b.KVXfer(pfPlace, place.PrefillGroup, place.DecodeGroup, 3, 0, pRows, pRows*bytesPerRow)
		dec := b.DecodeSlot(3, pRows)
		decPlace := b.Place(place.DecodeGroup, 1, 1, 1, dec)
		return b.Seq(xfer, decPlace), nil
	}

	decID := b.Decode(mRows, ctx)
	prefID := b.Prefill(2, 0, pRows)

	switch sched.Kind {
	case ScheduleSeqDecodePrefill:
		workID = b.Seq(decID, prefID)
	case ScheduleSeqPrefillDecode:
		workID = b.Seq(prefID, decID)
	case ScheduleParSplit:
		pA := b.Part(part.DecodeSMs)
		pB := b.Part(part.PrefillSMs)
		workID = b.Par(pA, decID, pB, prefID)
	default:
		workID = b.Mixed(decID, prefID)
	}

	if sched.LayerSlice > 0 && sched.LayerSlice < model.Layers {
		cur := workID
		for lo := 0; lo < model.Layers; lo += sched.LayerSlice {
			hi := min(lo+sched.LayerSlice, model.Layers)
			cur = b.LayerSlice(lo, hi, cur)
		}
		workID = cur
	} else {
		workID = b.LayerSlice(0, model.Layers, workID)
	}

	return b.Place(place.Group, place.TP, place.EP, place.DP, workID), nil
}

func extractCanonicalExpr(g *egraph.EGraph, root egraph.Id) (*egraph.Expr, error) {
	g.Rebuild()
	seen := make(map[egraph.Id]bool)
	var build func(id egraph.Id) *egraph.Expr
	build = func(id egraph.Id) *egraph.Expr {
		cid := g.Find(id)
		ec := g.Class(cid)
		if ec == nil || len(ec.Nodes) == 0 {
			return &egraph.Expr{Op: fmt.Sprintf("eclass_%d", cid)}
		}
		n := ec.Nodes[0]
		if seen[cid] {
			return &egraph.Expr{Op: n.Op}
		}
		seen[cid] = true
		defer func() { seen[cid] = false }()
		children := make([]*egraph.Expr, len(n.Children))
		for i, c := range n.Children {
			children[i] = build(c)
		}
		return &egraph.Expr{Op: n.Op, Children: children}
	}
	return build(root), nil
}

func lowerMixedSubsteps(model ModelDims, sched ScheduleSpec, part PartitionSpec, place PlacementSpec, key BucketKey) []LoweredSubstep {
	sliceSpan := model.Layers
	if sched.LayerSlice > 0 && sched.LayerSlice < model.Layers {
		sliceSpan = sched.LayerSlice
	}
	var subs []LoweredSubstep
	for lo := 0; lo < model.Layers; lo += sliceSpan {
		hi := min(lo+sliceSpan, model.Layers)
		ops := lowerServeOpsRange(model, key, 0, part.TotalSMs, lo, hi)
		subs = append(subs, LoweredSubstep{
			Kind:         "mixed",
			Group:        place.Group,
			Stream:       0,
			SMs:          part.TotalSMs,
			TotalSMs:     part.TotalSMs,
			GreenContext: part.GreenContext,
			LayerLo:      lo,
			LayerHi:      hi,
			Key:          key,
			Kernels:      ops,
		})
	}
	return subs
}

func lowerSequentialSubsteps(model ModelDims, sched ScheduleSpec, part PartitionSpec, place PlacementSpec, key BucketKey, decodeFirst bool) []LoweredSubstep {
	sliceSpan := model.Layers
	if sched.LayerSlice > 0 && sched.LayerSlice < model.Layers {
		sliceSpan = sched.LayerSlice
	}
	decRows := max(1, key.DecodeRows)
	prefRows := max(1, key.PromptRows)
	decKey := BucketKey{
		DecodeRows: decRows,
		PromptRows: 0,
		PaddedRows: ServeRows(decRows),
		OutputRows: decRows,
		SingleRows: decRows,
		Tiles:      false,
	}
	prefPad := ServeRows(prefRows)
	prefTiles := model.TiledPrefill && prefRows >= 2 && prefPad%2 == 0
	prefSingle := prefRows
	if prefTiles {
		prefSingle = 0
	}
	prefKey := BucketKey{
		DecodeRows: 0,
		PromptRows: prefRows,
		PaddedRows: prefPad,
		OutputRows: 1,
		SingleRows: prefSingle,
		Tiles:      prefTiles,
	}
	var subs []LoweredSubstep
	for lo := 0; lo < model.Layers; lo += sliceSpan {
		hi := min(lo+sliceSpan, model.Layers)
		decSub := LoweredSubstep{
			Kind:         "decode",
			Group:        place.Group,
			Stream:       0,
			SMs:          part.TotalSMs,
			TotalSMs:     part.TotalSMs,
			GreenContext: part.GreenContext,
			LayerLo:      lo,
			LayerHi:      hi,
			Key:          decKey,
			Kernels:      lowerServeOpsRange(model, decKey, 0, part.TotalSMs, lo, hi),
		}
		prefSub := LoweredSubstep{
			Kind:         "prefill",
			Group:        place.Group,
			Stream:       0,
			SMs:          part.TotalSMs,
			TotalSMs:     part.TotalSMs,
			GreenContext: part.GreenContext,
			LayerLo:      lo,
			LayerHi:      hi,
			Key:          prefKey,
			Kernels:      lowerServeOpsRange(model, prefKey, 0, part.TotalSMs, lo, hi),
		}
		if decodeFirst {
			subs = append(subs, decSub, prefSub)
		} else {
			subs = append(subs, prefSub, decSub)
		}
	}
	return subs
}

func lowerParSplitSubsteps(model ModelDims, sched ScheduleSpec, part PartitionSpec, place PlacementSpec, key BucketKey) []LoweredSubstep {
	sliceSpan := model.Layers
	if sched.LayerSlice > 0 && sched.LayerSlice < model.Layers {
		sliceSpan = sched.LayerSlice
	}
	decRows := max(1, key.DecodeRows)
	prefRows := max(1, key.PromptRows)
	decKey := BucketKey{
		DecodeRows: decRows,
		PromptRows: 0,
		PaddedRows: ServeRows(decRows),
		OutputRows: decRows,
		SingleRows: decRows,
		Tiles:      false,
	}
	prefPad := ServeRows(prefRows)
	prefTiles := model.TiledPrefill && prefRows >= 2 && prefPad%2 == 0
	prefSingle := prefRows
	if prefTiles {
		prefSingle = 0
	}
	prefKey := BucketKey{
		DecodeRows: 0,
		PromptRows: prefRows,
		PaddedRows: prefPad,
		OutputRows: 1,
		SingleRows: prefSingle,
		Tiles:      prefTiles,
	}
	var subs []LoweredSubstep
	for lo := 0; lo < model.Layers; lo += sliceSpan {
		hi := min(lo+sliceSpan, model.Layers)
		subs = append(subs,
			LoweredSubstep{
				Kind:         "decode",
				Group:        place.Group,
				Stream:       0,
				SMs:          part.DecodeSMs,
				TotalSMs:     part.TotalSMs,
				GreenContext: part.GreenContext,
				LayerLo:      lo,
				LayerHi:      hi,
				Key:          decKey,
				Kernels:      lowerServeOpsRange(model, decKey, 0, part.DecodeSMs, lo, hi),
			},
			LoweredSubstep{
				Kind:         "prefill",
				Group:        place.Group,
				Stream:       1,
				SMs:          part.PrefillSMs,
				TotalSMs:     part.TotalSMs,
				GreenContext: part.GreenContext,
				LayerLo:      lo,
				LayerHi:      hi,
				Key:          prefKey,
				Kernels:      lowerServeOpsRange(model, prefKey, 1, part.PrefillSMs, lo, hi),
			},
		)
	}
	return subs
}

func lowerDisaggregatedSubsteps(model ModelDims, part PartitionSpec, place PlacementSpec, key BucketKey) []LoweredSubstep {
	prefRows := max(1, key.PromptRows)
	decRows := max(1, key.DecodeRows)
	prefPad := ServeRows(prefRows)
	prefTiles := model.TiledPrefill && prefRows >= 2 && prefPad%2 == 0
	prefSingle := prefRows
	if prefTiles {
		prefSingle = 0
	}
	prefKey := BucketKey{
		DecodeRows: 0,
		PromptRows: prefRows,
		PaddedRows: prefPad,
		OutputRows: 1,
		SingleRows: prefSingle,
		Tiles:      prefTiles,
	}
	decKey := BucketKey{
		DecodeRows: decRows,
		PromptRows: 0,
		PaddedRows: ServeRows(decRows),
		OutputRows: decRows,
		SingleRows: decRows,
		Tiles:      false,
	}
	xferOp := LaunchOp{
		Stage:  "kvxfer",
		Kernel: "cudaMemcpyPeerAsync",
		Layer:  -1,
		Rank:   0,
		Stream: 0,
		SMs:    part.TotalSMs,
		Rows:   prefRows,
		Grid:   [3]uint32{uint32(prefRows), 1, 1},
		Block:  [3]uint32{1, 1, 1},
		DType:  model.DType,
	}
	decOps := lowerServeOpsRange(model, decKey, 0, part.TotalSMs, 0, model.Layers)
	for i := range decOps {
		decOps[i].Rank = 1
	}
	return []LoweredSubstep{
		{
			Kind:     "prefill",
			Group:    place.PrefillGroup,
			Stream:   0,
			SMs:      part.TotalSMs,
			TotalSMs: part.TotalSMs,
			LayerLo:  0,
			LayerHi:  model.Layers,
			Key:      prefKey,
			Kernels:  lowerServeOpsRange(model, prefKey, 0, part.TotalSMs, 0, model.Layers),
		},
		{
			Kind:     "kvxfer",
			Group:    place.PrefillGroup + "->" + place.DecodeGroup,
			Stream:   0,
			SMs:      part.TotalSMs,
			TotalSMs: part.TotalSMs,
			LayerLo:  0,
			LayerHi:  model.Layers,
			Key:      BucketKey{PromptRows: prefRows, PaddedRows: prefRows},
			Kernels:  []LaunchOp{xferOp},
		},
		{
			Kind:     "decode",
			Group:    place.DecodeGroup,
			Stream:   0,
			SMs:      part.TotalSMs,
			TotalSMs: part.TotalSMs,
			LayerLo:  0,
			LayerHi:  model.Layers,
			Key:      decKey,
			Kernels:  decOps,
		},
	}
}

// LowerServeOps lowers one serving bucket shape key directly into the ordered
// kernel launch sequence of examples/llama-infer/serve_cuda.go:ops(sh).
func LowerServeOps(model ModelDims, key BucketKey) []LaunchOp {
	m := model.normalized()
	return lowerServeOpsRange(m, key, 0, 0, 0, m.Layers)
}

func lowerServeOpsRange(model ModelDims, key BucketKey, stream, sms, layerLo, layerHi int) []LaunchOp {
	m := max(1, key.PaddedRows)
	mo := key.OutputRows
	ms := key.SingleRows
	tiles := key.Tiles
	fp8 := model.DType == "fp8"
	dtype := model.DType

	splits := min(16, max(1, 512/(model.KVHeads*m)))
	if fp8 {
		splits = 1
	}
	normKernel := "ServeRMSNorm"
	if fp8 {
		normKernel = "ServeRMSNormFP8"
	}
	normBlock := [3]uint32{uint32(model.Hidden / 8), 1, 1}
	attnKernel := "ServeAttention8"
	if model.Heads/model.KVHeads <= 4 {
		attnKernel = "ServeAttention4"
	}
	swigluKernel := "ServeSwiGLU"
	swigluGrid := [3]uint32{uint32((model.Intermediate/4 + 255) / 256), uint32(m), 1}
	swigluBlock := [3]uint32{256, 1, 1}
	if fp8 {
		swigluKernel = "ServeSwiGLUFP8"
		swigluGrid = [3]uint32{uint32(m), 1, 1}
		swigluBlock = [3]uint32{256, 1, 1}
	}

	var ops []LaunchOp
	if layerLo == 0 {
		ops = append(ops, LaunchOp{
			Stage:  "embed",
			Kernel: "ServeEmbed",
			Layer:  -1,
			Stream: stream,
			SMs:    sms,
			Rows:   m,
			Grid:   [3]uint32{uint32(m), 1, 1},
			Block:  [3]uint32{256, 1, 1},
			DType:  dtype,
		})
	}

	for i := layerLo; i < layerHi; i++ {
		ops = append(ops,
			LaunchOp{
				Stage:  "norm",
				Kernel: normKernel,
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  normBlock,
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "qkv",
				Kernel: "cublaslt:qkv",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "rope-store",
				Kernel: "ServeRoPEStore",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{uint32(model.Heads * model.HeadDim / 2), 1, 1},
				DType:  dtype,
			},
		)
		if ms > 0 {
			ops = append(ops, LaunchOp{
				Stage:  "attention",
				Kernel: attnKernel,
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   ms,
				Grid:   [3]uint32{uint32(model.KVHeads), uint32(ms), uint32(splits)},
				Block:  [3]uint32{128, 1, 1},
				DType:  dtype,
			})
			if splits > 1 {
				ops = append(ops, LaunchOp{
					Stage:  "attention-combine",
					Kernel: "ServeAttentionCombine",
					Layer:  i,
					Stream: stream,
					SMs:    sms,
					Rows:   ms,
					Grid:   [3]uint32{uint32(model.KVHeads), uint32(ms), 1},
					Block:  [3]uint32{128, 1, 1},
					DType:  dtype,
				})
			}
		}
		if tiles {
			ops = append(ops, LaunchOp{
				Stage:  "tile-attention",
				Kernel: "ServePrefillAttention",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(model.KVHeads), uint32(m / 2), 1},
				Block:  [3]uint32{128, 1, 1},
				DType:  dtype,
			})
		}
		if fp8 {
			ops = append(ops, LaunchOp{
				Stage:  "attn-quant",
				Kernel: "ServeQuantRowsBF16ToFP8",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{256, 1, 1},
				DType:  dtype,
			})
		}
		ops = append(ops,
			LaunchOp{
				Stage:  "o",
				Kernel: "cublaslt:o",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "norm",
				Kernel: normKernel,
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  normBlock,
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "gate-up",
				Kernel: "cublaslt:gate-up",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "swiglu",
				Kernel: swigluKernel,
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   swigluGrid,
				Block:  swigluBlock,
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "down",
				Kernel: "cublaslt:down",
				Layer:  i,
				Stream: stream,
				SMs:    sms,
				Rows:   m,
				Grid:   [3]uint32{uint32(m), 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			},
		)
	}

	if layerHi == model.Layers && mo > 0 {
		ops = append(ops,
			LaunchOp{
				Stage:  "final-norm",
				Kernel: normKernel,
				Layer:  -1,
				Stream: stream,
				SMs:    sms,
				Rows:   mo,
				Grid:   [3]uint32{uint32(mo), 1, 1},
				Block:  normBlock,
				DType:  dtype,
			},
			LaunchOp{
				Stage:  "lm-head",
				Kernel: "cublaslt:lm-head",
				Layer:  -1,
				Stream: stream,
				SMs:    sms,
				Rows:   mo,
				Grid:   [3]uint32{uint32(mo), 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			},
		)
		if fp8 && model.ScaleLogits {
			ops = append(ops, LaunchOp{
				Stage:  "scale-logits",
				Kernel: "ServeScaleLogitsFP8",
				Layer:  -1,
				Stream: stream,
				SMs:    sms,
				Rows:   mo,
				Grid:   [3]uint32{uint32((model.Vocab/4 + 255) / 256), uint32(mo), 1},
				Block:  [3]uint32{256, 1, 1},
				DType:  dtype,
			})
		}
		ops = append(ops, LaunchOp{
			Stage:  "argmax",
			Kernel: "ServeArgmax",
			Layer:  -1,
			Stream: stream,
			SMs:    sms,
			Rows:   mo,
			Grid:   [3]uint32{uint32(mo), 1, 1},
			Block:  [3]uint32{256, 1, 1},
			DType:  dtype,
		})
	}
	return ops
}

func hopperPlanKernelName(k cudalower.PlanKernel) string {
	switch {
	case k.GEMM != nil:
		return fmt.Sprintf("%s<%d>", k.GEMM.Name, k.M)
	case k.Tile != nil:
		return k.Tile.Name
	case k.MMA != nil:
		return k.MMA.Name
	case k.UMMA != nil:
		return k.UMMA.Name
	case k.Quant != nil:
		return k.Quant.Name
	case k.Row != nil:
		return k.Row.Name
	default:
		return ""
	}
}

func hopperPlanKernelGrid(k cudalower.PlanKernel) (grid, block [3]uint32, err error) {
	var g, b [3]int
	switch {
	case k.GEMM != nil:
		g, b, err = k.GEMM.Grid()
	case k.Tile != nil:
		g, b = k.Tile.Grid(k.M, 1)
	case k.MMA != nil:
		g, b, err = k.MMA.Grid()
	case k.UMMA != nil:
		g, b = k.UMMA.Grid(k.M)
	case k.Quant != nil:
		g, b = k.Quant.Grid(k.M)
	case k.Row != nil:
		g, b = k.Row.Grid(k.Rows)
	}
	if err != nil {
		return [3]uint32{}, [3]uint32{}, err
	}
	return [3]uint32{uint32(g[0]), uint32(g[1]), uint32(g[2])},
		[3]uint32{uint32(b[0]), uint32(b[1]), uint32(b[2])}, nil
}

func compileHopperPlan(name string, b *cudalower.Builder, root egraph.Id) (*cudalower.Plan, error) {
	e, err := cudalower.Optimize(b.G, root)
	if err != nil {
		return nil, err
	}
	p, err := cudalower.CompileFor(e, name, cudalower.F32, "")
	if err != nil {
		return nil, err
	}
	p.FuseTails()
	return p, nil
}

// lowerTPOps lowers a tensor-parallel step into the exact per-rank kernel,
// memset, barrier, and AllReduce sequence of examples/nvidia/llama-infer/tp.go:tpDecoder.step().
func lowerTPOps(model ModelDims, tp int, fusion tensorparallel.Fusion, key BucketKey) ([]LaunchOp, error) {
	rows := max(1, key.PaddedRows)
	tpPlan, err := tensorparallel.Shard(tensorparallel.Layer{
		Hidden:       model.Hidden,
		Heads:        model.Heads,
		KVHeads:      model.KVHeads,
		HeadDim:      model.HeadDim,
		Intermediate: model.Intermediate,
		Eps:          model.Eps,
		QKVBias:      model.QKVBias,
		Rows:         rows,
		QKVOut:       cudalower.BF16,
		AttnDType:    cudalower.F32,
	}, tensorparallel.Options{TP: tp, Fusion: fusion})
	if err != nil {
		return nil, fmt.Errorf("stepplan: lower tp=%d: %w", tp, err)
	}

	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.F32, rows, model.Hidden)
	norm := b.Cast(cudalower.BF16, b.RMSNorm(x, b.Input("norm", cudalower.F32, model.Hidden), model.Hidden, model.Eps))
	headPlan, err := compileHopperPlan("tp_head", b, b.MatMul(norm, b.Input("lm_head", cudalower.BF16, model.Vocab, model.Hidden)))
	if err != nil {
		return nil, fmt.Errorf("stepplan: lower tp head: %w", err)
	}

	local := tpPlan.Local
	b = cudalower.NewBuilder()
	qcastPlan, err := compileHopperPlan("tp_qcast", b, b.Cast(cudalower.F32, b.Input("q", cudalower.BF16, rows, local.Heads*model.HeadDim)))
	if err != nil {
		return nil, fmt.Errorf("stepplan: lower tp qcast: %w", err)
	}

	rope := cudalower.QKNormRoPEKVAppend{
		Name:     "tp_rope_kv",
		NumHeads: local.Heads,
		KVHeads:  local.KVHeads,
		HeadDim:  model.HeadDim,
		PageSize: 1,
		MaxPages: 1,
		DType:    cudalower.BF16,
	}
	rg, rb := rope.Grid(rows)
	ropeGrid := [3]uint32{uint32(rg[0]), uint32(rg[1]), uint32(rg[2])}
	ropeBlock := [3]uint32{uint32(rb[0]), uint32(rb[1]), uint32(rb[2])}

	sdpa := cudalower.SM120PagedAttention{
		Name:       "tp_sdpa",
		NumQHeads:  local.Heads,
		NumKVHeads: local.KVHeads,
		HeadDim:    model.HeadDim,
		PageSize:   model.PageSize,
		MaxPages:   (model.MaxSeqLen + model.PageSize - 1) / model.PageSize,
		SeqLen:     model.MaxSeqLen,
		KVFormat:   cudalower.WeightBF16,
		Splits:     model.AttnSplits,
	}
	sg := sdpa.Grid(rows)
	sb := sdpa.Block()
	sdpaGrid := [3]uint32{uint32(sg[0]), uint32(sg[1]), uint32(sg[2])}
	sdpaBlock := [3]uint32{uint32(sb[0]), uint32(sb[1]), uint32(sb[2])}
	hasCombine := sdpa.WorkspaceFloats(rows) > 0
	var combGrid, combBlock [3]uint32
	if hasCombine {
		cg, cb := sdpa.CombineGrid(rows)
		combGrid = [3]uint32{uint32(cg[0]), uint32(cg[1]), uint32(cg[2])}
		combBlock = [3]uint32{uint32(cb[0]), uint32(cb[1]), uint32(cb[2])}
	}

	fused := fusion == tensorparallel.FuseReduceAdd
	dtype := model.DType
	var ops []LaunchOp

	appendPlanKernels := func(stage string, layer, rank int, p *cudalower.Plan) error {
		for _, pk := range p.Kernels {
			kg, kb, err := hopperPlanKernelGrid(pk)
			if err != nil {
				return err
			}
			ops = append(ops, LaunchOp{
				Stage:  stage,
				Kernel: hopperPlanKernelName(pk),
				Layer:  layer,
				Rank:   rank,
				Stream: rank,
				Rows:   rows,
				Grid:   kg,
				Block:  kb,
				DType:  dtype,
			})
		}
		return nil
	}

	// 1. Embedding gather (rank 0 only when fused since ranks share x; all ranks when unfused).
	for r := 0; r < tp; r++ {
		if fused && r > 0 {
			break
		}
		ops = append(ops, LaunchOp{
			Stage:  "embed",
			Kernel: "llama_embed_gather",
			Layer:  -1,
			Rank:   r,
			Stream: r,
			Rows:   rows,
			Grid:   [3]uint32{1, 1, 1},
			Block:  [3]uint32{256, 1, 1},
			DType:  dtype,
		})
	}

	// 2. Per-layer attention + OProj + reduction + FFN + reduction.
	for i := 0; i < model.Layers; i++ {
		if fused {
			ops = append(ops,
				LaunchOp{
					Stage:  "memset",
					Kernel: "memset:h",
					Layer:  i,
					Rank:   0,
					Stream: 0,
					Rows:   rows,
					Grid:   [3]uint32{1, 1, 1},
					Block:  [3]uint32{1, 1, 1},
					DType:  dtype,
				},
				LaunchOp{
					Stage:  "barrier",
					Kernel: "rankgroup:barrier",
					Layer:  i,
					Rank:   -1,
					Stream: 0,
					Rows:   rows,
					Grid:   [3]uint32{1, 1, 1},
					Block:  [3]uint32{1, 1, 1},
					DType:  dtype,
				},
			)
		}
		for r := 0; r < tp; r++ {
			rp := tpPlan.Ranks[r]
			if err := appendPlanKernels("attn-in", i, r, rp.AttnIn); err != nil {
				return nil, err
			}
			ops = append(ops, LaunchOp{
				Stage:  "rope",
				Kernel: rope.Name,
				Layer:  i,
				Rank:   r,
				Stream: r,
				Rows:   rows,
				Grid:   ropeGrid,
				Block:  ropeBlock,
				DType:  dtype,
			})
			if err := appendPlanKernels("qcast", i, r, qcastPlan); err != nil {
				return nil, err
			}
			ops = append(ops, LaunchOp{
				Stage:  "sdpa",
				Kernel: sdpa.Name,
				Layer:  i,
				Rank:   r,
				Stream: r,
				Rows:   rows,
				Grid:   sdpaGrid,
				Block:  sdpaBlock,
				DType:  dtype,
			})
			if hasCombine {
				ops = append(ops, LaunchOp{
					Stage:  "sdpa-combine",
					Kernel: sdpa.Name + "_combine",
					Layer:  i,
					Rank:   r,
					Stream: r,
					Rows:   rows,
					Grid:   combGrid,
					Block:  combBlock,
					DType:  dtype,
				})
			}
			if err := appendPlanKernels("oproj", i, r, rp.OProj); err != nil {
				return nil, err
			}
		}
		if fused {
			ops = append(ops, LaunchOp{
				Stage:  "barrier",
				Kernel: "rankgroup:barrier",
				Layer:  i,
				Rank:   -1,
				Stream: 0,
				Rows:   rows,
				Grid:   [3]uint32{1, 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			})
		} else {
			ops = append(ops, LaunchOp{
				Stage:  "allreduce",
				Kernel: "allreduce:attn",
				Layer:  i,
				Rank:   -1,
				Stream: 0,
				Rows:   rows,
				Grid:   [3]uint32{uint32(tp), 1, 1},
				Block:  [3]uint32{256, 1, 1},
				DType:  dtype,
			})
		}

		if fused {
			ops = append(ops,
				LaunchOp{
					Stage:  "memset",
					Kernel: "memset:x",
					Layer:  i,
					Rank:   0,
					Stream: 0,
					Rows:   rows,
					Grid:   [3]uint32{1, 1, 1},
					Block:  [3]uint32{1, 1, 1},
					DType:  dtype,
				},
				LaunchOp{
					Stage:  "barrier",
					Kernel: "rankgroup:barrier",
					Layer:  i,
					Rank:   -1,
					Stream: 0,
					Rows:   rows,
					Grid:   [3]uint32{1, 1, 1},
					Block:  [3]uint32{1, 1, 1},
					DType:  dtype,
				},
			)
		}
		for r := 0; r < tp; r++ {
			rp := tpPlan.Ranks[r]
			if err := appendPlanKernels("ffn", i, r, rp.FFN); err != nil {
				return nil, err
			}
		}
		if fused {
			ops = append(ops, LaunchOp{
				Stage:  "barrier",
				Kernel: "rankgroup:barrier",
				Layer:  i,
				Rank:   -1,
				Stream: 0,
				Rows:   rows,
				Grid:   [3]uint32{1, 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  dtype,
			})
		} else {
			ops = append(ops, LaunchOp{
				Stage:  "allreduce",
				Kernel: "allreduce:ffn",
				Layer:  i,
				Rank:   -1,
				Stream: 0,
				Rows:   rows,
				Grid:   [3]uint32{uint32(tp), 1, 1},
				Block:  [3]uint32{256, 1, 1},
				DType:  dtype,
			})
		}
	}

	// 3. Final norm + LM head + argmax on rank 0.
	if err := appendPlanKernels("head", -1, 0, headPlan); err != nil {
		return nil, err
	}
	ops = append(ops, LaunchOp{
		Stage:  "argmax",
		Kernel: "ArgmaxLogits",
		Layer:  -1,
		Rank:   0,
		Stream: 0,
		Rows:   rows,
		Grid:   [3]uint32{1, 1, 1},
		Block:  [3]uint32{256, 1, 1},
		DType:  dtype,
	})
	return ops, nil
}

// lowerEPOps lowers an expert-parallel MoE step into the stage sequence of
// nvidia/x/egraph/expertparallel.Plan.Stages().
func lowerEPOps(model ModelDims, ep int, key BucketKey) ([]LaunchOp, error) {
	rows := max(ep, key.PaddedRows)
	if rows%ep != 0 {
		rows = ((rows + ep - 1) / ep) * ep
	}
	experts := model.Experts
	if experts <= 0 {
		experts = 32 * max(1, ep/2)
		if experts < 32 {
			experts = 32
		}
	}
	topK := model.TopK
	if topK <= 0 {
		topK = 4
	}
	shared := model.SharedInter
	if shared < 0 {
		shared = 0
	}
	epPlan, err := expertparallel.New(expertparallel.Config{
		Ranks:       ep,
		Tokens:      rows,
		Hidden:      model.Hidden,
		Inter:       model.Intermediate,
		Experts:     experts,
		TopK:        topK,
		SharedInter: shared,
		Eps:         model.Eps,
	}, "ep_moe")
	if err != nil {
		return nil, fmt.Errorf("stepplan: lower ep=%d: %w", ep, err)
	}
	stages := epPlan.Stages()
	colls, err := epPlan.Collectives("ep_comm", 1, 0)
	if err != nil {
		return nil, fmt.Errorf("stepplan: lower ep=%d collectives: %w", ep, err)
	}
	var ops []LaunchOp
	for l := 0; l < model.Layers; l++ {
		collIdx := 0
		for _, st := range stages {
			stream := 0
			if st.Side {
				stream = 1
			}
			kern := "ep_moe_" + st.Name
			if st.Collective && collIdx < len(colls) {
				c := colls[collIdx]
				collIdx++
				kern = fmt.Sprintf("collective:%s:world=%d:dtype=%s", c.Operation, c.WorldSize, c.DType)
			}
			ops = append(ops, LaunchOp{
				Stage:  st.Name,
				Kernel: kern,
				Layer:  l,
				Rank:   -1,
				Stream: stream,
				Rows:   rows,
				Grid:   [3]uint32{uint32(max(1, st.Kernels)), uint32(rows), 1},
				Block:  [3]uint32{256, 1, 1},
				DType:  model.DType,
			})
		}
	}
	return ops, nil
}

// LowerStep binds runtime step inputs onto plan, returning one validated
// [StepDescriptor] (including its wire-encodable [*stepdesc.Descriptor]) and
// one ordered [LaunchOp] slice per substep.
//
// When plan uses 0 < [ScheduleSpec.LayerSlice] < [ModelDims.Layers] with a
// sequential ([ScheduleSeqDecodePrefill], [ScheduleSeqPrefillDecode]) or
// parallel ([ScheduleParSplit]) schedule, the returned substeps interleave
// decode and prefill across each [LayerLo, LayerHi) slice; any runtime that
// binds them needs a per-substep residual buffer (whereas today's serveStep in
// examples/llama-infer has a single shared s.x buffer).
func LowerStep(plan *Plan, step StepInput) ([]StepDescriptor, [][]LaunchOp, error) {
	if err := plan.Validate(); err != nil {
		return nil, nil, err
	}
	padded := step.PaddedRows
	if padded <= 0 {
		padded = ServeRows(max(1, step.DecodeRows+step.PromptRows))
	}
	lookupKey := BucketKey{
		DecodeRows: step.DecodeRows,
		PromptRows: step.PromptRows,
		PaddedRows: padded,
		OutputRows: step.OutputRows,
		SingleRows: step.SingleRows,
		Tiles:      step.Tiles,
	}
	bp, ok := plan.LookupBucket(lookupKey)
	var substeps []LoweredSubstep
	if ok {
		substeps = bp.Substeps
	} else {
		synthesized, err := lowerBucket(plan.Model, plan.Schedule, plan.Partition, plan.Placement, lookupKey)
		if err != nil {
			return nil, nil, err
		}
		substeps = synthesized.Substeps
	}

	theta := BindTheta(plan.Theta, step.Theta)
	var deadlineNS uint64
	if theta.StepBudgetNS > 0 {
		deadlineNS = step.NowNS + theta.StepBudgetNS
	}

	// Dynamic PD role switching (C11): when theta activates disaggregation and
	// the step has prompt rows, switch substeps to the disaggregated pipeline.
	if theta.DisaggregatedActive && plan.Placement.PrefillGroup != "" && plan.Placement.DecodeGroup != "" && step.PromptRows > 0 {
		substeps = lowerDisaggregatedSubsteps(plan.Model, plan.Partition, plan.Placement, lookupKey)
		for i := range substeps {
			substeps[i].Index = i
			substeps[i].Count = len(substeps)
		}
	}

	outDescs := make([]StepDescriptor, 0, len(substeps))
	outOps := make([][]LaunchOp, 0, len(substeps))

	for idx, sub := range substeps {
		subKey := sub.Key
		if len(substeps) == 1 && sub.Kind == "mixed" {
			subKey = lookupKey
		}
		graphHit := step.GraphHit && plan.Schedule.CUDAGraph && plan.InWarmSet(subKey) && sub.Kind != "kvxfer"

		var ops []LaunchOp
		if graphHit {
			ops = []LaunchOp{{
				Stage:  "graph_launch",
				Kernel: "cudaGraphLaunch",
				Layer:  -1,
				Rank:   0,
				Stream: sub.Stream,
				SMs:    sub.SMs,
				Rows:   subKey.PaddedRows,
				Grid:   [3]uint32{1, 1, 1},
				Block:  [3]uint32{1, 1, 1},
				DType:  plan.Model.DType,
			}}
		} else if len(substeps) == 1 && sub.Kind == "mixed" && !ok {
			ops = lowerServeOpsRange(plan.Model, subKey, sub.Stream, sub.SMs, sub.LayerLo, sub.LayerHi)
		} else if len(substeps) == 1 && sub.Kind == "mixed" && subKey != sub.Key {
			ops = lowerServeOpsRange(plan.Model, subKey, sub.Stream, sub.SMs, sub.LayerLo, sub.LayerHi)
		} else {
			ops = append([]LaunchOp(nil), sub.Kernels...)
		}

		sms := sub.SMs
		if sms <= 0 {
			sms = plan.Partition.TotalSMs
		}
		if theta.DecodeSMs > 0 && sub.Kind == "decode" && plan.Schedule.Kind == ScheduleParSplit {
			sms = theta.DecodeSMs
		}
		gk := GraphKey{
			PaddedRows:   subKey.PaddedRows,
			OutputRows:   subKey.OutputRows,
			SingleRows:   subKey.SingleRows,
			Tiles:        subKey.Tiles,
			SubstepKind:  sub.Kind,
			PartitionSMs: sms,
		}

		subRows := buildSubstepRows(step, sub, subKey)
		wireDesc, activeMask, dpTokens, err := buildStepdescDescriptor(plan, step, sub, subKey, subRows, gk, deadlineNS, graphHit)
		if err != nil {
			return nil, nil, err
		}

		var xfers []KVTransferDesc
		if sub.Kind == "kvxfer" {
			pRows := max(1, subKey.PromptRows)
			bPerRow := plan.Placement.KVBytesPerRow
			if bPerRow <= 0 {
				bPerRow = 64
			}
			xfers = []KVTransferDesc{{
				SrcGroup: plan.Placement.PrefillGroup,
				DstGroup: plan.Placement.DecodeGroup,
				SrcRank:  0,
				DstRank:  1,
				ReqID:    1,
				StartPos: 0,
				NumPos:   pRows,
				Bytes:    pRows * bPerRow,
			}}
		}

		sd := StepDescriptor{
			Desc:            wireDesc,
			Epoch:           step.Epoch,
			StepID:          step.StepID,
			SubstepIndex:    idx,
			SubstepCount:    len(substeps),
			DeadlineNS:      deadlineNS,
			ActiveRanksMask: activeMask,
			DPRankTokens:    dpTokens,
			TPRanks:         plan.Placement.TP,
			EPRanks:         plan.Placement.EP,
			GraphKey:        gk,
			AbortWordOffset: step.AbortWordOffset,
			Partition: PartitionSlice{
				Stream:       sub.Stream,
				SMs:          sms,
				TotalSMs:     plan.Partition.TotalSMs,
				GreenContext: sub.GreenContext,
			},
			LayerLo:     sub.LayerLo,
			LayerHi:     sub.LayerHi,
			KVTransfers: xfers,
			Rows:        subRows,
		}
		outDescs = append(outDescs, sd)
		outOps = append(outOps, ops)
	}
	return outDescs, outOps, nil
}

func buildSubstepRows(step StepInput, sub LoweredSubstep, subKey BucketKey) []RowDescriptor {
	if sub.Kind == "kvxfer" {
		return nil
	}
	if len(step.Rows) > 0 {
		switch sub.Kind {
		case "decode":
			var out []RowDescriptor
			for _, r := range step.Rows {
				if !r.IsPrompt {
					out = append(out, r)
				}
			}
			if len(out) > 0 {
				return out
			}
		case "prefill":
			var out []RowDescriptor
			for _, r := range step.Rows {
				if r.IsPrompt {
					out = append(out, r)
				}
			}
			if len(out) > 0 {
				return out
			}
		default:
			return append([]RowDescriptor(nil), step.Rows...)
		}
	}
	total := subKey.DecodeRows + subKey.PromptRows
	if total <= 0 {
		total = max(1, subKey.PaddedRows)
	}
	rows := make([]RowDescriptor, total)
	emitted := 0
	for i := 0; i < total; i++ {
		isPrompt := i >= subKey.DecodeRows
		emit := false
		if !isPrompt && emitted < subKey.OutputRows {
			emit = true
			emitted++
		} else if i == total-1 && emitted < subKey.OutputRows {
			emit = true
			emitted++
		}
		rows[i] = RowDescriptor{
			ReqID:      uint64(i + 1),
			SeqID:      uint32(i + 1),
			TokenID:    int32(100 + i),
			Pos:        int32(i),
			Slot:       int32(i),
			IsPrompt:   isPrompt,
			EmitOutput: emit,
		}
	}
	return rows
}

func buildStepdescDescriptor(
	plan *Plan,
	step StepInput,
	sub LoweredSubstep,
	subKey BucketKey,
	subRows []RowDescriptor,
	gk GraphKey,
	deadlineNS uint64,
	graphHit bool,
) (*stepdesc.Descriptor, uint64, []int, error) {
	d := &stepdesc.Descriptor{
		Header: stepdesc.Header{
			Epoch:      step.Epoch,
			StepID:     step.StepID,
			DeadlineNs: int64(deadlineNS),
			GraphKey:   gk.Hash(),
			Abort:      step.AbortCode,
		},
	}
	if !graphHit {
		d.Flags |= stepdesc.Eager
	}
	if step.Correlate {
		d.Flags |= stepdesc.Correlate
	}
	if step.Trace {
		d.Flags |= stepdesc.Trace
	}

	d.Rows = make([]stepdesc.Row, len(subRows))
	for i, r := range subRows {
		d.Rows[i] = stepdesc.Row{
			Token: r.TokenID,
			Pos:   r.Pos,
			Slot:  r.Slot,
			Seq:   r.SeqID,
		}
		if r.EmitOutput && len(d.Outputs) < stepdesc.MaxOutputs {
			d.Outputs = append(d.Outputs, uint32(i))
		}
	}
	if len(d.Outputs) == 0 && len(d.Rows) > 0 && subKey.OutputRows > 0 {
		limit := min(subKey.OutputRows, len(d.Rows))
		for i := 0; i < limit; i++ {
			d.Outputs = append(d.Outputs, uint32(i))
		}
	}

	ranks := max(1, plan.Placement.Ranks)
	var activeMask uint64
	var dpTokens []int

	switch {
	case plan.Placement.Disaggregated || (sub.Group == plan.Placement.PrefillGroup || sub.Group == plan.Placement.DecodeGroup):
		targetRank := 0
		if sub.Group == plan.Placement.DecodeGroup {
			targetRank = 1
		}
		activeMask = 1 << targetRank
		d.SetActive(targetRank, uint32(len(d.Rows)))
		dpTokens = []int{len(d.Rows)}

	case plan.Placement.DP > 1:
		dp := plan.Placement.DP
		dpTokens = make([]int, dp)
		if len(step.DPRankTokens) > 0 {
			if len(step.DPRankTokens) != dp {
				return nil, 0, nil, fmt.Errorf("stepplan: DPRankTokens len %d != dp %d: %w",
					len(step.DPRankTokens), dp, ErrUnsupported)
			}
			sum := 0
			for _, c := range step.DPRankTokens {
				if c < 0 {
					return nil, 0, nil, fmt.Errorf("stepplan: negative DPRankTokens entry %d: %w", c, ErrUnsupported)
				}
				sum += c
			}
			if sum != len(d.Rows) {
				return nil, 0, nil, fmt.Errorf("stepplan: DPRankTokens sum %d != rows %d: %w",
					sum, len(d.Rows), ErrUnsupported)
			}
			copy(dpTokens, step.DPRankTokens)
		} else {
			base := len(d.Rows) / dp
			rem := len(d.Rows) % dp
			for r := 0; r < dp; r++ {
				dpTokens[r] = base
				if r < rem {
					dpTokens[r]++
				}
			}
		}
		for r := 0; r < dp; r++ {
			activeMask |= 1 << r
			d.SetActive(r, uint32(dpTokens[r]))
		}

	default:
		if len(step.DPRankTokens) > 0 {
			if len(step.DPRankTokens) != 1 || step.DPRankTokens[0] != len(d.Rows) {
				return nil, 0, nil, fmt.Errorf("stepplan: DPRankTokens %v invalid for dp=1 with %d rows: %w",
					step.DPRankTokens, len(d.Rows), ErrUnsupported)
			}
		}
		for r := 0; r < ranks && r < 64; r++ {
			activeMask |= 1 << r
		}
		// stepdesc.Descriptor.Validate requires sum(RankTokens) == len(Rows) across
		// active ranks in the header. When TP>1 or EP>1 replicates the M rows across
		// ranks, rank 0 carries the canonical row count in Header.RankTokens while
		// StepDescriptor.ActiveRanksMask, TPRanks, and EPRanks carry the full
		// multi-rank participation topology.
		d.SetActive(0, uint32(len(d.Rows)))
		dpTokens = []int{len(d.Rows)}
	}

	if err := d.Validate(); err != nil {
		return nil, 0, nil, fmt.Errorf("stepplan: invalid stepdesc.Descriptor: %w", err)
	}
	return d, activeMask, dpTokens, nil
}
