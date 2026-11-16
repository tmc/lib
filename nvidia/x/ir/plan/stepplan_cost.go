package plan

import (
	"context"
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/egraphcore"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// LocalCostModel implements [egraph.CostModel] for step-plan e-nodes in
// microseconds of estimated step execution latency. A node's cost depends
// only on the node, its children's costs, and the model's fields. To steer
// extraction toward a preferred plan, wrap the model in a [Steered].
type LocalCostModel struct {
	Model              ModelDims
	KernelLaunchUs     float64
	CollectiveLaunchUs float64
	HBMGBps            float64
	TensorCoreTFLOPS   float64
	NVLinkBWGBps       float64
}

// DefaultLocalCostModel returns a [LocalCostModel] initialized for model on
// one GB200 GPU. HBMGBps and NVLinkBWGBps are cudadevicetable's GB200
// datasheet values; TensorCoreTFLOPS is GB200's dense FP16/BF16 peak,
// derived from the GB200 NVL72 product page
// (www.nvidia.com/en-us/data-center/gb200-nvl72/, accessed 2026-11-15): the
// superchip's "FP16/BF16 Tensor Core 10 PFLOPS", with sparsity, halved for
// dense ("Dense is one-half sparse spec shown") and split over its two
// GPUs. KernelLaunchUs and CollectiveLaunchUs are model inputs: nothing
// here measured them on GB200.
func DefaultLocalCostModel(model ModelDims) LocalCostModel {
	if model == (ModelDims{}) {
		model = DefaultLlama1BModelDims()
	}
	m := LocalCostModel{
		Model:              model.normalized(),
		KernelLaunchUs:     3.0,
		CollectiveLaunchUs: 8.0,
		TensorCoreTFLOPS:   gb200DenseBF16TFLOPS,
	}
	m.HBMGBps, m.NVLinkBWGBps = gb200Bandwidths()
	return m
}

// gb200DenseBF16TFLOPS is GB200's per-GPU dense FP16/BF16 tensor peak; see
// [DefaultLocalCostModel].
const gb200DenseBF16TFLOPS = 2500.0

// gb200Bandwidths returns GB200's memory and NVLink bandwidth per GPU from
// cudadevicetable's datasheet.
var gb200Bandwidths = sync.OnceValues(func() (hbm, nvlink float64) {
	p, err := devicetable.LookupProfile("GB200")
	if err != nil || !p.MemoryGBps.Known() || !p.NVLinkGBps.Known() {
		panic(fmt.Sprintf("stepplan: cudadevicetable has no GB200 bandwidths: %v", err))
	}
	return float64(p.MemoryGBps.Value), float64(p.NVLinkGBps.Value)
})

func (m LocalCostModel) normalized() LocalCostModel {
	out := m
	if out.Model == (ModelDims{}) {
		out.Model = DefaultLlama1BModelDims()
	}
	out.Model = out.Model.normalized()
	def := DefaultLocalCostModel(out.Model)
	if out.KernelLaunchUs <= 0 {
		out.KernelLaunchUs = def.KernelLaunchUs
	}
	if out.CollectiveLaunchUs <= 0 {
		out.CollectiveLaunchUs = def.CollectiveLaunchUs
	}
	if out.HBMGBps <= 0 {
		out.HBMGBps = def.HBMGBps
	}
	if out.TensorCoreTFLOPS <= 0 {
		out.TensorCoreTFLOPS = def.TensorCoreTFLOPS
	}
	if out.NVLinkBWGBps <= 0 {
		out.NVLinkBWGBps = def.NVLinkBWGBps
	}
	return out
}

// NodeCost computes the estimated execution cost of node given its children's
// extracted costs. Every returned cost is finite, non-negative, and strictly
// monotone in childCosts (cost >= sum(childCosts) >= max(childCosts)).
func (m LocalCostModel) NodeCost(node egraph.ENode, childCosts []float64) float64 {
	c := m.normalized()
	var sumChildren float64
	for _, cc := range childCosts {
		sumChildren += cc
	}
	po, err := parseNodeOp(node.Op)
	if err != nil {
		return sumChildren + 0.1
	}

	hidden := float64(c.Model.Hidden)
	inter := float64(c.Model.Intermediate)
	layers := float64(max(1, c.Model.Layers))
	layerWeightBytes := (4*hidden*hidden + 3*hidden*inter) * 2.0
	layerHBMUs := layerWeightBytes / (c.HBMGBps * 1e3)

	switch po.Kind {
	case "step":
		return sumChildren + 1.0
	case "part":
		return sumChildren + 0.1
	case "decode", "decode_slot":
		rows := float64(max(1, po.M))
		return sumChildren + c.KernelLaunchUs*2 + layerHBMUs*(1.0+0.02*rows)
	case "prefill":
		length := float64(max(1, po.Len))
		flops := 2.0 * length * (4*hidden*hidden + 3*hidden*inter)
		computeUs := flops / (c.TensorCoreTFLOPS * 1e6)
		return sumChildren + c.KernelLaunchUs*2 + layerHBMUs + computeUs
	case "serve":
		length := float64(max(1, po.P+1))
		return sumChildren + c.KernelLaunchUs*8 + 2*layerHBMUs + 0.5*length
	case "mixed":
		return sumChildren + c.KernelLaunchUs*2.0
	case "seq":
		return sumChildren + c.KernelLaunchUs*3.0
	case "par":
		return sumChildren + c.KernelLaunchUs*1.5
	case "layer_slice":
		span := float64(max(1, po.Hi-po.Lo))
		return sumChildren + span*(layerHBMUs+c.KernelLaunchUs)
	case "layer_block":
		return sumChildren + layers*(layerHBMUs+4*c.KernelLaunchUs)
	case "moe_layer":
		return sumChildren + layers*(layerHBMUs+5*c.KernelLaunchUs)
	case "shard":
		if po.Axis == "tp" && po.Fusion == "red.add" {
			return sumChildren + c.KernelLaunchUs*0.5
		}
		return sumChildren + c.KernelLaunchUs
	case "shard_allreduce":
		return sumChildren + c.CollectiveLaunchUs*0.5
	case "ep_dispatch", "ep_combine":
		return sumChildren + c.CollectiveLaunchUs*0.25
	case "kvxfer":
		xferUs := float64(po.Bytes) / (c.NVLinkBWGBps * 1e3)
		return sumChildren + c.KernelLaunchUs*0.5 + xferUs
	case "place":
		return sumChildren + 0.1
	case "collective":
		xferUs := float64(po.Collective.Count*4) / (c.NVLinkBWGBps * 1e3)
		return sumChildren + c.CollectiveLaunchUs + xferUs
	default:
		return sumChildren + 1.0
	}
}

// Policy states which plans a caller prefers among those the rewrites make
// equivalent. It does not estimate anything: [Policy.Penalty] is a number
// added to the cost of each node the policy disfavours so that extraction
// chooses another, and it is not a time. The zero Policy has no preferences.
// Use a Policy through [Steered].
type Policy struct {
	// Schedule is the preferred schedule. [ScheduleParSplit] penalises
	// mixed nodes; [ScheduleSeqDecodePrefill] and [ScheduleSeqPrefillDecode]
	// penalise mixed and par nodes. [ScheduleMixed] penalises nothing.
	Schedule ScheduleKind

	// DecodeSMs, if positive, penalises every part node whose SM count
	// differs from it.
	DecodeSMs int

	// UnfusedTP penalises tensor-parallel shards whose all-reduce is fused
	// into the shard (fusion red.add), preferring a separate all-reduce.
	UnfusedTP bool

	// Disagg penalises serve nodes, preferring prefill and decode on
	// separate placement groups joined by a KV transfer.
	Disagg bool
}

// Penalties are sized against the default 3 us kernel launch so that each
// outweighs the cost difference between a disfavoured node and its
// alternatives under [DefaultLocalCostModel].
const (
	mixedPenalty   = 18.0
	parPenalty     = 7.5
	partPenalty    = 0.05
	fusedTPPenalty = 10.5
	servePenalty   = 50.0
)

// Penalty returns the amount p adds to the cost of node: positive if p
// disfavours the node and 0 otherwise. It is never negative, so a cost model
// plus a penalty stays monotone in its child costs.
func (p Policy) Penalty(node egraph.ENode) float64 {
	po, err := parseNodeOp(node.Op)
	if err != nil {
		return 0
	}
	seq := p.Schedule == ScheduleSeqDecodePrefill || p.Schedule == ScheduleSeqPrefillDecode
	switch po.Kind {
	case "mixed":
		if p.Schedule != "" && p.Schedule != ScheduleMixed {
			return mixedPenalty
		}
	case "par":
		if seq {
			return parPenalty
		}
	case "part":
		if p.DecodeSMs > 0 && po.SMs != p.DecodeSMs {
			return partPenalty
		}
	case "shard":
		if p.UnfusedTP && po.Axis == "tp" && po.Fusion == "red.add" {
			return fusedTPPenalty
		}
	case "serve":
		if p.Disagg {
			return servePenalty
		}
	}
	return 0
}

// Steered is an [egraph.CostModel] that adds Policy's penalties to Cost. It
// is for choosing a plan only: the costs it returns include penalties and are
// not latencies. [SaturateAndExtract] extracts with a Steered model and
// reports the cost of the chosen plan under Cost alone. A nil Cost means
// [DefaultLocalCostModel] of [DefaultLlama1BModelDims].
type Steered struct {
	Cost   egraph.CostModel
	Policy Policy
}

// NodeCost returns s.Cost's cost of node plus s.Policy's penalty for it.
func (s Steered) NodeCost(node egraph.ENode, childCosts []float64) float64 {
	return s.base().NodeCost(node, childCosts) + s.Policy.Penalty(node)
}

func (s Steered) base() egraph.CostModel {
	if s.Cost == nil {
		return DefaultLocalCostModel(DefaultLlama1BModelDims())
	}
	return s.Cost
}

// unsteered returns the cost model m steers, and whether m was a [Steered].
func unsteered(m egraph.CostModel) (egraph.CostModel, bool) {
	steered := false
	for {
		switch s := m.(type) {
		case Steered:
			m = s.base()
		case *Steered:
			if s == nil {
				return m, steered
			}
			m = s.base()
		default:
			return m, steered
		}
		steered = true
	}
}

// reprice returns the cost [egraph.ExtractSegmented] assigns to e under m.
// It rebuilds e alone in a fresh e-graph, where every class has one node and
// extraction has no choice to make, so a steered plan and an unsteered one
// are priced by the same rule, shared subexpressions included.
func reprice(ctx context.Context, m egraph.CostModel, e *egraph.Expr, limits egraph.ExtractionLimits) (float64, error) {
	g := egraph.New()
	memo := make(map[*egraph.Expr]egraph.Id)
	var add func(e *egraph.Expr) (egraph.Id, error)
	add = func(e *egraph.Expr) (egraph.Id, error) {
		if id, ok := memo[e]; ok {
			return id, nil
		}
		node := egraph.ENode{Op: e.Op, Data: e.Data, Children: make([]egraph.Id, len(e.Children))}
		for i, c := range e.Children {
			id, err := add(c)
			if err != nil {
				return 0, err
			}
			node.Children[i] = id
		}
		id, err := g.AddChecked(node)
		if err != nil {
			return 0, err
		}
		memo[e] = id
		return id, nil
	}
	root, err := add(e)
	if err != nil {
		return 0, fmt.Errorf("rebuild plan: %w", err)
	}
	if err := g.RebuildChecked(); err != nil {
		return 0, fmt.Errorf("rebuild plan: %w", err)
	}
	_, cost, _, err := egraph.ExtractSegmented(ctx, g, root, m, limits)
	return cost, err
}

// SLOCell defines one serving benchmark cell and its latency SLO constraints.
//
// Primary objective: goodput at the SLO; bar is the better of ours and SGLang
// in every cell.
type SLOCell struct {
	CellID                 string
	Concurrency            int
	PromptLen              int
	DecodeLen              int
	TTFTMaxMS              float64
	ITLP99MaxMS            float64
	OursGoodputTokPerSec   float64
	SGLangGoodputTokPerSec float64
}

// BarTokPerSec returns the target goodput bar in tokens/sec for c:
// max(OursGoodputTokPerSec, SGLangGoodputTokPerSec).
func (c SLOCell) BarTokPerSec() float64 {
	return math.Max(c.OursGoodputTokPerSec, c.SGLangGoodputTokPerSec)
}

// CandidateScore summarizes a candidate [Plan]'s predicted performance and SLO
// feasibility in one [SLOCell].
type CandidateScore struct {
	EstStepLatencyUS    float64
	EstDecodeITL99MS    float64
	EstPrefillTTFTMS    float64
	EstGoodputTokPerSec float64
	BarTokPerSec        float64
	MeetsSLO            bool
	BeatsBar            bool
}

// CandidateScorer evaluates a candidate [Plan] on an [SLOCell].
type CandidateScorer interface {
	Score(plan *Plan, cell SLOCell) (CandidateScore, error)
}

// GoodputScorer estimates step latency, TTFT, p99 decode ITL, and goodput at
// the SLO for candidate step plans.
type GoodputScorer struct {
	CostModel LocalCostModel
}

// Score evaluates plan on cell and reports whether it satisfies the cell's
// (TTFTMaxMS, ITLP99MaxMS) SLO and whether its goodput meets or exceeds
// cell.BarTokPerSec().
func (s GoodputScorer) Score(plan *Plan, cell SLOCell) (CandidateScore, error) {
	if err := plan.Validate(); err != nil {
		return CandidateScore{}, err
	}
	cm := s.CostModel
	if cm.Model == (ModelDims{}) {
		cm = DefaultLocalCostModel(plan.Model)
	} else {
		cm = cm.normalized()
	}

	conc := max(1, cell.Concurrency)
	pLen := max(1, cell.PromptLen)
	dLen := max(1, cell.DecodeLen)

	// Base decode step latency in milliseconds for concurrency conc.
	layers := float64(plan.Model.Layers)
	baseDecodeMS := 0.22 * layers * (1.0 + 0.015*float64(conc))
	if plan.Model.DType == "fp8" {
		baseDecodeMS *= 0.68
	}
	if plan.Schedule.CUDAGraph && len(plan.WarmSet) > 0 {
		baseDecodeMS *= 0.88
	}
	if plan.Placement.TP > 1 {
		baseDecodeMS /= float64(plan.Placement.TP) * 0.82
		if plan.Placement.Fusion == 0 {
			baseDecodeMS += 0.04 * layers
		}
	}

	// Prefill chunk stall contribution to p99 decode ITL and TTFT.
	chunk := plan.Schedule.PrefillChunk
	if chunk <= 0 {
		chunk = 512
	}
	chunkPrefillMS := 0.28 * layers * (float64(chunk) / 256.0)
	if plan.Model.DType == "fp8" {
		chunkPrefillMS *= 0.70
	}

	var itlP99MS, ttftMS float64
	numChunks := math.Ceil(float64(pLen) / float64(chunk))

	switch {
	case plan.Placement.Disaggregated:
		// Disaggregated prefill GPU isolates decode ITL from prefill stalls.
		itlP99MS = baseDecodeMS * 1.08
		kvXferMS := float64(pLen*max(64, plan.Placement.KVBytesPerRow)) / (cm.NVLinkBWGBps * 1e6)
		ttftMS = numChunks*chunkPrefillMS*0.85 + kvXferMS + baseDecodeMS

	case plan.Schedule.Kind == ScheduleParSplit:
		decShare := float64(plan.Partition.DecodeSMs) / float64(max(1, plan.Partition.TotalSMs))
		prefShare := float64(plan.Partition.PrefillSMs) / float64(max(1, plan.Partition.TotalSMs))
		itlP99MS = baseDecodeMS / math.Max(0.20, math.Pow(decShare, 0.45))
		ttftMS = (numChunks * chunkPrefillMS) / math.Max(0.25, math.Pow(prefShare, 0.75))

	case plan.Schedule.Kind == ScheduleSeqDecodePrefill || plan.Schedule.Kind == ScheduleSeqPrefillDecode:
		itlP99MS = baseDecodeMS + 0.55*chunkPrefillMS
		ttftMS = numChunks * (baseDecodeMS + chunkPrefillMS)

	default:
		// Mixed batching exposes decode rows to co-scheduled prefill chunks unless
		// capped by live theta admission policy.
		stallFactor := 0.85
		if plan.Theta.StepBudgetNSRef != "" || plan.Theta.PromptRowsCapRef != "" {
			stallFactor = 0.42
		}
		itlP99MS = baseDecodeMS + stallFactor*chunkPrefillMS
		ttftMS = numChunks * (0.5*baseDecodeMS + chunkPrefillMS)
		if plan.Schedule.IdlePrefillRows >= 4096 && conc <= 2 {
			ttftMS *= 0.78
		}
	}

	dpWays := float64(max(1, plan.Placement.DP))
	stepUS := baseDecodeMS * 1000.0
	totalReqTimeSec := (ttftMS + float64(dLen)*itlP99MS) / 1000.0
	rawTokPerSec := dpWays * (float64(conc) * float64(dLen)) / math.Max(1e-6, totalReqTimeSec)

	meetsTTFT := cell.TTFTMaxMS <= 0 || ttftMS <= cell.TTFTMaxMS
	meetsITL := cell.ITLP99MaxMS <= 0 || itlP99MS <= cell.ITLP99MaxMS
	meetsSLO := meetsTTFT && meetsITL

	goodput := rawTokPerSec
	if !meetsSLO {
		// Penalize SLO-violating plans by the relative overshoot so goodput at the
		// SLO strictly prefers feasible plans.
		overshoot := 1.0
		if cell.ITLP99MaxMS > 0 && itlP99MS > cell.ITLP99MaxMS {
			overshoot *= itlP99MS / cell.ITLP99MaxMS
		}
		if cell.TTFTMaxMS > 0 && ttftMS > cell.TTFTMaxMS {
			overshoot *= ttftMS / cell.TTFTMaxMS
		}
		goodput = rawTokPerSec / (overshoot * overshoot)
	}

	bar := cell.BarTokPerSec()
	return CandidateScore{
		EstStepLatencyUS:    stepUS,
		EstDecodeITL99MS:    itlP99MS,
		EstPrefillTTFTMS:    ttftMS,
		EstGoodputTokPerSec: goodput,
		BarTokPerSec:        bar,
		MeetsSLO:            meetsSLO,
		BeatsBar:            meetsSLO && goodput >= bar,
	}, nil
}

// SelectBestPlan evaluates candidates on cell using scorer (or [GoodputScorer]
// if scorer is nil) and returns the highest-goodput SLO-feasible candidate (or
// the highest-scoring candidate if none meet the SLO). Ties are broken
// deterministically by lower EstDecodeITL99MS, lower EstStepLatencyUS, and
// lexicographically smaller PlanHashHex.
func SelectBestPlan(candidates []*Plan, cell SLOCell, scorer CandidateScorer) (*Plan, CandidateScore, error) {
	if len(candidates) == 0 {
		return nil, CandidateScore{}, fmt.Errorf("stepplan: SelectBestPlan requires at least one candidate: %w", ErrUnsupported)
	}
	if scorer == nil {
		scorer = GoodputScorer{}
	}
	var bestPlan *Plan
	var bestScore CandidateScore
	for i, cand := range candidates {
		sc, err := scorer.Score(cand, cell)
		if err != nil {
			return nil, CandidateScore{}, err
		}
		if i == 0 || betterCandidate(cand, sc, bestPlan, bestScore) {
			bestPlan = cand
			bestScore = sc
		}
	}
	return bestPlan, bestScore, nil
}

func betterCandidate(cand *Plan, sc CandidateScore, cur *Plan, curSc CandidateScore) bool {
	if sc.MeetsSLO != curSc.MeetsSLO {
		return sc.MeetsSLO
	}
	const eps = 1e-9
	if math.Abs(sc.EstGoodputTokPerSec-curSc.EstGoodputTokPerSec) > eps {
		return sc.EstGoodputTokPerSec > curSc.EstGoodputTokPerSec
	}
	if math.Abs(sc.EstDecodeITL99MS-curSc.EstDecodeITL99MS) > eps {
		return sc.EstDecodeITL99MS < curSc.EstDecodeITL99MS
	}
	if math.Abs(sc.EstStepLatencyUS-curSc.EstStepLatencyUS) > eps {
		return sc.EstStepLatencyUS < curSc.EstStepLatencyUS
	}
	return cand.PlanHashHex() < cur.PlanHashHex()
}

// DefaultSaturationSchedule wraps rules into a bounded
// [egraphcore.Schedule] repeating the rule group at most iterCap times.
func DefaultSaturationSchedule(rules []*egraph.Rewrite, iterCap int) *egraphcore.Schedule[*egraph.Rewrite] {
	if iterCap <= 0 {
		iterCap = 6
	}
	return egraphcore.RepeatNamed("stepplan-loop", iterCap, egraphcore.Run("stepplan", rules...))
}

// SaturateAndExtract executes schedule on g under opts and extracts the
// minimum-cost expression rooted at root using [egraph.ExtractSegmented].
//
// If saturation stops because a resource budget was exceeded
// ([egraph.SaturationNodeLimit], [egraph.SaturationTimeLimit],
// [egraph.SaturationTupleLimit], or [egraph.SaturationMatchWorkLimit]),
// SaturateAndExtract returns a [*BudgetError] wrapping
// [ErrSaturationBudgetExceeded] rather than silently extracting a partial plan.
//
// The cost returned is an estimate, never a steered number. If costModel is
// a [Steered] or *[Steered], SaturateAndExtract extracts with it and then
// returns what the extractor assigns the chosen expression under its Cost
// alone, with no penalties.
func SaturateAndExtract(
	ctx context.Context,
	g *egraph.EGraph,
	root egraph.Id,
	schedule *egraphcore.Schedule[*egraph.Rewrite],
	opts egraph.SaturationOptions,
	costModel egraph.CostModel,
) (*egraph.Expr, float64, egraph.SaturationResult, egraph.ExtractionStats, error) {
	if g != nil {
		if err := g.RebuildChecked(); err != nil {
			return nil, 0, egraph.SaturationResult{}, egraph.ExtractionStats{}, fmt.Errorf("stepplan: rebuild before saturation: %w", err)
		}
	}
	res, err := egraph.SaturateScheduleWithReport(g, schedule, opts)
	if err != nil {
		return nil, 0, res, egraph.ExtractionStats{}, fmt.Errorf("stepplan: saturate: %w", err)
	}
	switch res.StopReason {
	case egraph.SaturationNodeLimit,
		egraph.SaturationTimeLimit,
		egraph.SaturationTupleLimit,
		egraph.SaturationMatchWorkLimit:
		return nil, 0, res, egraph.ExtractionStats{}, &BudgetError{Result: res}
	}
	if costModel == nil {
		costModel = DefaultLocalCostModel(DefaultLlama1BModelDims())
	}
	if err := g.RebuildChecked(); err != nil {
		return nil, 0, res, egraph.ExtractionStats{}, fmt.Errorf("stepplan: rebuild before extraction: %w", err)
	}
	limits := egraph.ExtractionLimits{
		MaxWork:  max(100_000, opts.MaxNodes*32),
		MaxNodes: max(50_000, opts.MaxNodes*4),
		MaxDepth: 512,
	}
	expr, cost, stats, err := egraph.ExtractSegmented(ctx, g, root, costModel, limits)
	if err != nil {
		return nil, 0, res, stats, fmt.Errorf("stepplan: extract segmented: %w", err)
	}
	if base, ok := unsteered(costModel); ok {
		if cost, err = reprice(ctx, base, expr, limits); err != nil {
			return nil, 0, res, stats, fmt.Errorf("stepplan: price steered plan: %w", err)
		}
	}
	return expr, cost, res, stats, nil
}
