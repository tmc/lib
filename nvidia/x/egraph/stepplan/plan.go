package stepplan

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/tensorparallel"
)

// ErrUnsupported marks an invalid or unsupported step-plan IR shape, partition
// ratio, sharding degree, or lowering configuration. It wraps
// [cudaerrors.ErrUnsupported].
var ErrUnsupported = fmt.Errorf("stepplan: unsupported configuration: %w", cudaerrors.ErrUnsupported)

// ErrSaturationBudgetExceeded marks equivalence saturation that stopped at a
// node, time, tuple, or match-work budget rather than reaching a fixed point or
// completing its schedule.
var ErrSaturationBudgetExceeded = errors.New("stepplan: saturation budget exceeded")

// BudgetError wraps an [egraph.SaturationResult] that stopped because a
// configured saturation resource limit was reached.
type BudgetError struct {
	Result egraph.SaturationResult
}

// Reason returns the underlying saturation stop reason.
func (e *BudgetError) Reason() egraph.SaturationStopReason {
	if e == nil {
		return 0
	}
	return e.Result.StopReason
}

func (e *BudgetError) Error() string {
	if e == nil {
		return ErrSaturationBudgetExceeded.Error()
	}
	msg := fmt.Sprintf("%s: reason=%s nodes=%d iterations=%d",
		ErrSaturationBudgetExceeded.Error(), e.Result.StopReason, e.Result.Nodes, e.Result.Iterations)
	if e.Result.StopRule != "" {
		msg += fmt.Sprintf(" rule=%q", e.Result.StopRule)
	}
	if e.Result.StopRun != "" {
		msg += fmt.Sprintf(" run=%s", e.Result.StopRun)
	}
	return msg
}

func (e *BudgetError) Unwrap() error {
	return ErrSaturationBudgetExceeded
}

// ModelDims describes the structural dimensions and precision of a transformer
// or MoE model for step-plan construction, cost estimation, and launch
// lowering.
type ModelDims struct {
	Layers       int
	Hidden       int
	Intermediate int
	Heads        int
	KVHeads      int
	HeadDim      int
	Vocab        int
	MaxSeqLen    int
	PageSize     int
	DType        string // "bf16" or "fp8"
	ScaleLogits  bool
	TiledPrefill bool
	Experts      int
	TopK         int
	SharedInter  int
	QKVBias      bool
	Eps          float32
	AttnSplits   int // optional override for TP attention splits; 0 uses default
}

// DefaultLlama1BModelDims returns the canonical Llama-3.2-1B-Instruct BF16
// serving dimensions used in Lane 58 L4 traces.
func DefaultLlama1BModelDims() ModelDims {
	return ModelDims{
		Layers:       16,
		Hidden:       2048,
		Intermediate: 8192,
		Heads:        32,
		KVHeads:      8,
		HeadDim:      64,
		Vocab:        128256,
		MaxSeqLen:    4096,
		PageSize:     16,
		DType:        "bf16",
		TiledPrefill: true,
		Eps:          1e-5,
	}
}

func (m ModelDims) normalized() ModelDims {
	out := m
	if out.HeadDim == 0 && out.Heads > 0 && out.Hidden > 0 && out.Hidden%out.Heads == 0 {
		out.HeadDim = out.Hidden / out.Heads
	}
	if out.PageSize == 0 {
		out.PageSize = 16
	}
	if out.MaxSeqLen == 0 {
		out.MaxSeqLen = 4096
	}
	if out.DType == "" {
		out.DType = "bf16"
	}
	out.DType = strings.ToLower(out.DType)
	if out.Eps == 0 {
		out.Eps = 1e-5
	}
	return out
}

// Validate checks that m has positive dimensions and supported precision.
func (m ModelDims) Validate() error {
	m = m.normalized()
	if m.Layers <= 0 || m.Hidden <= 0 || m.Intermediate <= 0 || m.Heads <= 0 || m.KVHeads <= 0 || m.HeadDim <= 0 || m.Vocab <= 0 || m.MaxSeqLen <= 0 || m.PageSize <= 0 {
		return fmt.Errorf("stepplan: invalid model dimensions %+v: %w", m, ErrUnsupported)
	}
	if m.Heads%m.KVHeads != 0 {
		return fmt.Errorf("stepplan: heads %d not divisible by kv heads %d: %w", m.Heads, m.KVHeads, ErrUnsupported)
	}
	switch m.DType {
	case "bf16", "fp8":
	default:
		return fmt.Errorf("stepplan: unsupported model dtype %q: %w", m.DType, ErrUnsupported)
	}
	if m.Experts < 0 || m.TopK < 0 || m.SharedInter < 0 {
		return fmt.Errorf("stepplan: negative MoE dimensions: %w", ErrUnsupported)
	}
	if m.Experts > 0 && m.TopK <= 0 {
		return fmt.Errorf("stepplan: MoE experts=%d requires positive topK: %w", m.Experts, ErrUnsupported)
	}
	return nil
}

// ScheduleKind identifies the temporal or spatial composition of decode and
// prefill work within one serving step.
type ScheduleKind string

const (
	ScheduleMixed            ScheduleKind = "mixed"
	ScheduleSeqDecodePrefill ScheduleKind = "seq_decode_prefill"
	ScheduleSeqPrefillDecode ScheduleKind = "seq_prefill_decode"
	ScheduleParSplit         ScheduleKind = "par_split"
)

// ScheduleSpec configures step-level chunking, layer slicing, and CUDA Graph
// capture behavior.
type ScheduleSpec struct {
	Kind            ScheduleKind
	PrefillChunk    int
	IdlePrefillRows int
	LayerSlice      int
	CUDAGraph       bool
}

// PartitionSpec configures spatial SM partitioning across streams or green
// contexts on one GPU.
type PartitionSpec struct {
	TotalSMs     int
	DecodeSMs    int
	PrefillSMs   int
	GreenContext bool
}

// PlacementSpec configures multi-rank tensor, expert, and data parallelism and
// optional disaggregated prefill/decode groups.
type PlacementSpec struct {
	Group         string
	Ranks         int
	TP            int
	EP            int
	DP            int
	Fusion        tensorparallel.Fusion
	Disaggregated bool
	PrefillGroup  string
	DecodeGroup   string
	KVBytesPerRow int
}

// ThetaRef holds symbolic names of live runtime policy parameters theta. Live
// policy values do not alter token equivalence and are resolved at step time
// via [BindTheta] rather than embedded as e-graph nodes.
type ThetaRef struct {
	StepBudgetNSRef    string
	StepBudgetMultRef  string
	PromptRowsCapRef   string
	IdlePrefillCapRef  string
	BurstCoalesceNSRef string
	SMRatioRef         string
	PDRoleThresholdRef string
}

// ThetaValues is a concrete per-step snapshot of live runtime policy theta.
type ThetaValues struct {
	StepBudgetNS        uint64
	StepBudgetMult      float64
	PromptRowsCap       int
	IdlePrefillCap      int
	BurstCoalesceNS     uint64
	DecodeSMs           int
	DisaggregatedActive bool
	PendingPrompts      int
	PDRoleThreshold     int
}

// BindTheta resolves vals through ref, zeroing fields not referenced by ref
// when ref declares explicit bindings, and computing effective deadline and
// disaggregation flags.
func BindTheta(ref ThetaRef, vals ThetaValues) ThetaValues {
	var out ThetaValues
	if ref.StepBudgetNSRef != "" || ref == (ThetaRef{}) {
		out.StepBudgetNS = vals.StepBudgetNS
	}
	if ref.StepBudgetMultRef != "" {
		out.StepBudgetMult = vals.StepBudgetMult
		if out.StepBudgetNS > 0 && out.StepBudgetMult > 0 {
			out.StepBudgetNS = uint64(float64(out.StepBudgetNS) * out.StepBudgetMult)
		}
	}
	if ref.PromptRowsCapRef != "" {
		out.PromptRowsCap = vals.PromptRowsCap
	}
	if ref.IdlePrefillCapRef != "" {
		out.IdlePrefillCap = vals.IdlePrefillCap
	}
	if ref.BurstCoalesceNSRef != "" {
		out.BurstCoalesceNS = vals.BurstCoalesceNS
	}
	if ref.SMRatioRef != "" {
		out.DecodeSMs = vals.DecodeSMs
	}
	if ref.PDRoleThresholdRef != "" {
		out.PendingPrompts = vals.PendingPrompts
		out.PDRoleThreshold = vals.PDRoleThreshold
		out.DisaggregatedActive = vals.DisaggregatedActive
		if vals.PDRoleThreshold > 0 && vals.PendingPrompts >= vals.PDRoleThreshold {
			out.DisaggregatedActive = true
		}
	}
	return out
}

// BucketKey identifies a padded serving step shape.
type BucketKey struct {
	DecodeRows int
	PromptRows int
	PaddedRows int
	OutputRows int
	SingleRows int
	Tiles      bool
}

// LoweredSubstep describes one temporal substep or concurrent spatial partition
// within a lowered [BucketPlan].
type LoweredSubstep struct {
	Index        int
	Count        int
	Kind         string // "mixed", "decode", "prefill", "kvxfer", "tp", "ep"
	Group        string
	Stream       int
	SMs          int
	TotalSMs     int
	GreenContext bool
	LayerLo      int
	LayerHi      int
	Key          BucketKey
	Kernels      []LaunchOp
}

// BucketPlan holds the extracted e-graph expression and lowered kernel sequence
// for one [BucketKey].
type BucketPlan struct {
	Key      BucketKey
	Expr     *egraph.Expr
	Substeps []LoweredSubstep
	Kernels  []LaunchOp
}

// Plan is the unified step-plan representation shared across stepplan, Lane 72
// (buckets, warm set, per-bucket kernel list, deterministic hash), and Lane 67
// (explicit schedule, partition, placement, and symbolic theta references).
type Plan struct {
	Name      string
	ConfigID  string
	Model     ModelDims
	Schedule  ScheduleSpec
	Partition PartitionSpec
	Placement PlacementSpec
	Theta     ThetaRef
	WarmSet   []BucketKey
	Buckets   []BucketPlan
	PlanHash  [32]byte
}

// ComputeHash returns the deterministic SHA-256 digest covering every
// structural field of p: Name, ConfigID, Model, Schedule, Partition, Placement,
// Theta, WarmSet, and Buckets (including Expr fingerprints, Substeps, and
// Kernels).
func (p *Plan) ComputeHash() [32]byte {
	if p == nil {
		return [32]byte{}
	}
	h := sha256.New()
	m := p.Model.normalized()
	fmt.Fprintf(h, "stepplan:v1\n")
	fmt.Fprintf(h, "name:%q config:%q\n", p.Name, p.ConfigID)
	fmt.Fprintf(h, "model:layers=%d hidden=%d inter=%d heads=%d kv=%d hd=%d vocab=%d maxseq=%d page=%d dtype=%q scale_logits=%t tiled=%t experts=%d topk=%d shared=%d bias=%t eps=%g splits=%d\n",
		m.Layers, m.Hidden, m.Intermediate, m.Heads, m.KVHeads, m.HeadDim, m.Vocab, m.MaxSeqLen, m.PageSize,
		m.DType, m.ScaleLogits, m.TiledPrefill, m.Experts, m.TopK, m.SharedInter, m.QKVBias, m.Eps, m.AttnSplits)
	fmt.Fprintf(h, "schedule:kind=%q chunk=%d idle=%d slice=%d graph=%t\n",
		p.Schedule.Kind, p.Schedule.PrefillChunk, p.Schedule.IdlePrefillRows, p.Schedule.LayerSlice, p.Schedule.CUDAGraph)
	fmt.Fprintf(h, "partition:total=%d decode=%d prefill=%d green=%t\n",
		p.Partition.TotalSMs, p.Partition.DecodeSMs, p.Partition.PrefillSMs, p.Partition.GreenContext)
	fmt.Fprintf(h, "placement:group=%q ranks=%d tp=%d ep=%d dp=%d fusion=%s disagg=%t prefill_group=%q decode_group=%q kv_bytes=%d\n",
		p.Placement.Group, p.Placement.Ranks, p.Placement.TP, p.Placement.EP, p.Placement.DP,
		p.Placement.Fusion.String(), p.Placement.Disaggregated, p.Placement.PrefillGroup, p.Placement.DecodeGroup, p.Placement.KVBytesPerRow)
	fmt.Fprintf(h, "theta:budget=%q mult=%q prompt_cap=%q idle_cap=%q burst=%q sm_ratio=%q pd_role=%q\n",
		p.Theta.StepBudgetNSRef, p.Theta.StepBudgetMultRef, p.Theta.PromptRowsCapRef, p.Theta.IdlePrefillCapRef,
		p.Theta.BurstCoalesceNSRef, p.Theta.SMRatioRef, p.Theta.PDRoleThresholdRef)
	fmt.Fprintf(h, "warmset:%d\n", len(p.WarmSet))
	for i, wk := range p.WarmSet {
		fmt.Fprintf(h, "warm[%d]:%+v\n", i, wk)
	}
	fmt.Fprintf(h, "buckets:%d\n", len(p.Buckets))
	for i, b := range p.Buckets {
		fp := ""
		if b.Expr != nil {
			fp = b.Expr.Fingerprint()
		}
		fmt.Fprintf(h, "bucket[%d]:key=%+v expr=%s substeps=%d kernels=%d\n",
			i, b.Key, fp, len(b.Substeps), len(b.Kernels))
		for j, sub := range b.Substeps {
			fmt.Fprintf(h, "  sub[%d]:idx=%d/%d kind=%q group=%q stream=%d sms=%d/%d green=%t layers=[%d,%d) key=%+v kernels=%d\n",
				j, sub.Index, sub.Count, sub.Kind, sub.Group, sub.Stream, sub.SMs, sub.TotalSMs, sub.GreenContext,
				sub.LayerLo, sub.LayerHi, sub.Key, len(sub.Kernels))
		}
		for j, k := range b.Kernels {
			fmt.Fprintf(h, "  kern[%d]:stage=%q kern=%q layer=%d rank=%d stream=%d sms=%d rows=%d grid=%v block=%v dtype=%q\n",
				j, k.Stage, k.Kernel, k.Layer, k.Rank, k.Stream, k.SMs, k.Rows, k.Grid, k.Block, k.DType)
		}
	}
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out
}

// PlanHashHex returns the lowercase hexadecimal representation of [Plan.PlanHash].
func (p *Plan) PlanHashHex() string {
	if p == nil {
		return ""
	}
	return hex.EncodeToString(p.PlanHash[:])
}

// LookupBucket finds a bucket in p matching k, first by exact BucketKey and
// then by runtime serving shape (PaddedRows, OutputRows, SingleRows, Tiles).
func (p *Plan) LookupBucket(k BucketKey) (*BucketPlan, bool) {
	if p == nil {
		return nil, false
	}
	for i := range p.Buckets {
		if p.Buckets[i].Key == k {
			return &p.Buckets[i], true
		}
	}
	for i := range p.Buckets {
		bk := p.Buckets[i].Key
		if bk.PaddedRows == k.PaddedRows && bk.OutputRows == k.OutputRows && bk.SingleRows == k.SingleRows && bk.Tiles == k.Tiles {
			return &p.Buckets[i], true
		}
	}
	return nil, false
}

// InWarmSet reports whether k is pre-captured in p.WarmSet, matching either by
// exact BucketKey or by runtime graph shape (PaddedRows, OutputRows,
// SingleRows, Tiles).
func (p *Plan) InWarmSet(k BucketKey) bool {
	if p == nil {
		return false
	}
	for _, wk := range p.WarmSet {
		if wk == k {
			return true
		}
		if wk.PaddedRows == k.PaddedRows && wk.OutputRows == k.OutputRows && wk.SingleRows == k.SingleRows && wk.Tiles == k.Tiles {
			return true
		}
	}
	return false
}

// Validate checks structural invariants on p, including model dimensions,
// schedule/partition/placement consistency, and PlanHash integrity.
func (p *Plan) Validate() error {
	if p == nil {
		return fmt.Errorf("stepplan: nil plan: %w", ErrUnsupported)
	}
	if err := p.Model.Validate(); err != nil {
		return err
	}
	switch p.Schedule.Kind {
	case ScheduleMixed, ScheduleSeqDecodePrefill, ScheduleSeqPrefillDecode, ScheduleParSplit:
	default:
		return fmt.Errorf("stepplan: invalid schedule kind %q: %w", p.Schedule.Kind, ErrUnsupported)
	}
	if p.Schedule.Kind == ScheduleParSplit {
		if p.Partition.TotalSMs <= 1 || p.Partition.DecodeSMs <= 0 || p.Partition.PrefillSMs <= 0 || p.Partition.DecodeSMs+p.Partition.PrefillSMs != p.Partition.TotalSMs {
			return fmt.Errorf("stepplan: invalid spatial partition %+v: %w", p.Partition, ErrUnsupported)
		}
	}
	if p.Placement.TP < 1 || p.Placement.EP < 1 || p.Placement.DP < 1 || p.Placement.Ranks < 1 {
		return fmt.Errorf("stepplan: invalid placement degrees %+v: %w", p.Placement, ErrUnsupported)
	}
	if !p.Placement.Disaggregated && p.Placement.Ranks != p.Placement.TP*p.Placement.EP*p.Placement.DP {
		return fmt.Errorf("stepplan: placement ranks %d != tp(%d)*ep(%d)*dp(%d): %w",
			p.Placement.Ranks, p.Placement.TP, p.Placement.EP, p.Placement.DP, ErrUnsupported)
	}
	if p.Placement.Disaggregated && (p.Placement.PrefillGroup == "" || p.Placement.DecodeGroup == "" || p.Placement.Ranks < 2) {
		return fmt.Errorf("stepplan: disaggregated placement requires >=2 ranks and named prefill/decode groups: %w", ErrUnsupported)
	}
	if len(p.Buckets) == 0 {
		return fmt.Errorf("stepplan: plan has no buckets: %w", ErrUnsupported)
	}
	if got := p.ComputeHash(); p.PlanHash != ([32]byte{}) && p.PlanHash != got {
		return fmt.Errorf("stepplan: plan hash mismatch: have %x, want %x", p.PlanHash, got)
	}
	return nil
}

// ServeRows returns the padded row width for a serving step of n rows, matching
// examples/llama-infer/serve_plan_cache.go:serveRows.
func ServeRows(n int) int {
	for _, w := range [...]int{1, 2, 4, 8, 16, 24, 32, 48, 64, 68, 72, 80} {
		if n <= w {
			return w
		}
	}
	return (n + 31) / 32 * 32
}

// ServeWidths returns every distinct padded width [ServeRows] can return for
// 1..maxRows, matching examples/llama-infer/serve_plan_cache.go:serveWidths.
func ServeWidths(maxRows int) []int {
	var ws []int
	for n := 1; n <= maxRows; n++ {
		if w := ServeRows(n); len(ws) == 0 || ws[len(ws)-1] != w {
			ws = append(ws, w)
		}
	}
	return ws
}
