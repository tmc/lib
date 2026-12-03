package egraph

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/nccl"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
)

const (
	// OpAllReduce is the canonical unscheduled all-reduce operator:
	// (allreduce input) carrying optional CommAttr metadata in Data.
	OpAllReduce = "allreduce"

	// OpNCCLAllReduce is the standalone host-launched NCCL all-reduce operator:
	// (nccl_allreduce input) carrying CommAttr metadata in Data.
	OpNCCLAllReduce = "nccl_allreduce"

	// OpMultimemAllReduce is the NVLink Switch (NVLS) hardware multicast
	// all-reduce operator: (multimem_allreduce input) carrying CommAttr in Data.
	OpMultimemAllReduce = "multimem_allreduce"

	// OpGemmMultimemEpilogue fuses a row-parallel GEMM with an NVLink multimem
	// all-reduce reduction in the GEMM epilogue:
	// (gemm_multimem_epilogue a b) carrying CommAttr metadata in Data.
	OpGemmMultimemEpilogue = "gemm_multimem_epilogue"

	// OpGINPutSignal is the NCCL GIN device-initiated RMA put+signal operator:
	// (gin_put_signal input) carrying GINSignalSpec metadata in Data.
	OpGINPutSignal = "gin_put_signal"

	// OpGINWaitSignal is the NCCL GIN device-initiated signal wait + reduce
	// operator: (gin_wait_signal input) carrying GINSignalSpec metadata in Data.
	OpGINWaitSignal = "gin_wait_signal"
)

// RankGroup identifies the communicator, generation, parallelism axis, and
// rank membership of a collective operation.
type RankGroup struct {
	Comm      string
	Gen       uint64
	Axis      string
	WorldSize int
	Rank      int
}

// Validate checks communicator identity, generation, world size, and rank bounds.
func (g RankGroup) Validate() error {
	if strings.TrimSpace(g.Comm) == "" {
		return fmt.Errorf("egraph: rank group communicator required")
	}
	if g.Gen == 0 {
		return fmt.Errorf("egraph: rank group generation must be non-zero")
	}
	if g.WorldSize < 1 {
		return fmt.Errorf("egraph: rank group world size %d must be >= 1", g.WorldSize)
	}
	if g.Rank < 0 || g.Rank >= g.WorldSize {
		return fmt.Errorf("egraph: rank %d outside world size %d", g.Rank, g.WorldSize)
	}
	return nil
}

// CommAttr carries communicator, topology, effect ordering, and hardware
// capability metadata for TP collective terms.
type CommAttr struct {
	Group       RankGroup
	Topology    ncclx.TopologyRequirement
	EffectToken uint64
	Reduction   string // "sum"
	DType       string // "bf16", "f16", "f32"
	Count       uint64
	Target      string // e.g. "sm_103a"
	HasMultimem bool
	HasGIN      bool
}

// Validate checks the rank group, topology, effect token, reduction, dtype, and count.
func (a CommAttr) Validate() error {
	if err := a.Group.Validate(); err != nil {
		return err
	}
	if a.Topology < ncclx.TopologyAny || a.Topology > ncclx.TopologyRDMA {
		return fmt.Errorf("egraph: invalid collective topology %d", a.Topology)
	}
	if a.EffectToken == 0 {
		return fmt.Errorf("egraph: collective effect token must be non-zero")
	}
	switch a.Reduction {
	case "sum":
	case "":
		return fmt.Errorf("egraph: collective reduction required")
	default:
		return fmt.Errorf("egraph: unsupported collective reduction %q", a.Reduction)
	}
	if a.DType == "" || a.Count == 0 {
		return fmt.Errorf("egraph: collective dtype and count required")
	}
	dtype, ok := collectiveDataTypes[strings.ToLower(a.DType)]
	if !ok {
		return fmt.Errorf("egraph: unsupported collective dtype %q", a.DType)
	}
	if a.Count > uint64(^uint(0)>>1)/uint64(dtype.SizeBytes()) {
		return fmt.Errorf("egraph: collective payload overflows runtime int")
	}
	return nil
}

// SupportsMultimemArch reports whether target supports Tile IR 13.5 / NVLS
// multimem reductions (Blackwell datacenter NVSwitch chips sm_100, sm_103, sm_107,
// including GB300 sm_103a).
func SupportsMultimemArch(target string) bool {
	s := strings.ToLower(strings.TrimSpace(target))
	s = strings.TrimPrefix(s, "sm_")
	s = strings.TrimSuffix(s, "a")
	s = strings.TrimSuffix(s, "f")
	if s == "" {
		return false
	}
	ver, err := strconv.Atoi(s)
	if err != nil {
		return false
	}
	switch ver {
	case 100, 103, 107:
		return true
	default:
		return false
	}
}

// SupportsMultimem reports whether NVLink multimem fusion is legal for a:
// world size > 1, HasMultimem enabled, and a multimem-capable SM target (e.g. sm_103a).
func (a CommAttr) SupportsMultimem() bool {
	return a.Validate() == nil && a.Group.WorldSize > 1 && a.HasMultimem && SupportsMultimemArch(a.Target)
}

// SupportsGIN reports whether NCCL GIN device-initiated put/signal is legal for a.
func (a CommAttr) SupportsGIN() bool {
	return a.Validate() == nil && a.Group.WorldSize > 1 && a.HasGIN
}

// SameEpoch reports whether two CommAttrs refer to the same ordered collective epoch.
func (a CommAttr) SameEpoch(other CommAttr) bool {
	return a.Group.Comm == other.Group.Comm &&
		a.Group.Gen == other.Group.Gen &&
		a.Group.Axis == other.Group.Axis &&
		a.Group.WorldSize == other.Group.WorldSize &&
		a.Reduction == other.Reduction &&
		strings.EqualFold(a.DType, other.DType) &&
		a.Count == other.Count &&
		a.EffectToken == other.EffectToken
}

// CanRewriteTPCollective reports whether rewriting a collective with before
// into after preserves rank participation, ordering epoch, reduction semantics,
// dtype, and payload count.
func CanRewriteTPCollective(before, after CommAttr) bool {
	return before.Validate() == nil && after.Validate() == nil &&
		before.SameEpoch(after) && before.Group.Rank == after.Group.Rank
}

// OperationDescriptor converts a validated CommAttr to the ncclx runtime contract.
func (a CommAttr) OperationDescriptor() (ncclx.OperationDescriptor, error) {
	if err := a.Validate(); err != nil {
		return ncclx.OperationDescriptor{}, err
	}
	return ncclx.OperationDescriptor{
		Kind:      ncclx.KindAllReduce,
		DataType:  collectiveDataTypes[strings.ToLower(a.DType)],
		Count:     int(a.Count),
		Root:      0,
		Reduction: ncclx.ReductionSum,
		Topology:  a.Topology,
		InPlace:   true,
	}, nil
}

// GINSignalSpec describes a device-initiated NCCL GIN RMA put+signal or
// signal wait operation.
type GINSignalSpec struct {
	Group        RankGroup
	WindowIndex  int
	ContextIndex int
	Signal0      uint32
	SignalCount  int
	Counter0     uint32
	CounterCount int
	Barrier      uint32
	SignalValue  uint64
	Bytes        uint64
	DType        string
	EffectToken  uint64
}

// Validate checks that s has a valid rank group (world size > 1), non-negative
// GIN descriptor indices, positive signal/byte counts, and a non-zero effect token.
func (s GINSignalSpec) Validate() error {
	if err := s.Group.Validate(); err != nil {
		return err
	}
	if s.Group.WorldSize < 2 {
		return fmt.Errorf("egraph: gin signal requires world size >= 2, got %d", s.Group.WorldSize)
	}
	if s.WindowIndex < 0 {
		return fmt.Errorf("egraph: gin negative window index %d", s.WindowIndex)
	}
	if s.ContextIndex < 0 {
		return fmt.Errorf("egraph: gin negative context index %d", s.ContextIndex)
	}
	if s.SignalCount < 1 {
		return fmt.Errorf("egraph: gin signal count %d must be >= 1", s.SignalCount)
	}
	if s.CounterCount < 0 {
		return fmt.Errorf("egraph: gin negative counter count %d", s.CounterCount)
	}
	if s.Bytes == 0 {
		return fmt.Errorf("egraph: gin payload bytes must be > 0")
	}
	if s.EffectToken == 0 {
		return fmt.Errorf("egraph: gin effect token must be non-zero")
	}
	if s.DType != "" {
		if _, ok := collectiveDataTypes[strings.ToLower(s.DType)]; !ok {
			return fmt.Errorf("egraph: unsupported gin dtype %q", s.DType)
		}
	}
	return nil
}

// EffectiveSignalValue returns SignalValue if non-zero, or 1 otherwise.
func (s GINSignalSpec) EffectiveSignalValue() uint64 {
	if s.SignalValue == 0 {
		return 1
	}
	return s.SignalValue
}

// ToGinDescriptor converts s into an [ncclx.GinDescriptor] ready for 32-byte
// device encoding via [ncclx.GinDescriptor.Bytes].
func (s GINSignalSpec) ToGinDescriptor() ncclx.GinDescriptor {
	return ncclx.GinDescriptor{
		WindowIndex:  s.WindowIndex,
		Context:      s.ContextIndex,
		Signal0:      nccl.GinSignal(s.Signal0),
		SignalCount:  s.SignalCount,
		Counter0:     nccl.GinCounter(s.Counter0),
		CounterCount: s.CounterCount,
		GinBarrier:   nccl.GinBarrierHandle{Signal0: nccl.GinSignal(s.Barrier)},
	}
}

// NCCLAllReduceExpr is the parsed view of (nccl_allreduce input).
type NCCLAllReduceExpr struct {
	Input *Expr
	Attr  CommAttr
}

// MultimemAllReduceExpr is the parsed view of (multimem_allreduce input).
type MultimemAllReduceExpr struct {
	Input *Expr
	Attr  CommAttr
}

// GemmMultimemEpilogueExpr is the parsed view of (gemm_multimem_epilogue a b).
type GemmMultimemEpilogueExpr struct {
	A    *Expr
	B    *Expr
	Attr CommAttr
}

// GINPutSignalExpr is the parsed view of (gin_put_signal input).
type GINPutSignalExpr struct {
	Input *Expr
	Spec  GINSignalSpec
}

// GINWaitSignalExpr is the parsed view of (gin_wait_signal input).
type GINWaitSignalExpr struct {
	Input *Expr
	Spec  GINSignalSpec
}

// NewNCCLAllReduceNode constructs a validated (nccl_allreduce input) ENode.
func NewNCCLAllReduceNode(input Id, attr CommAttr) (ENode, error) {
	if err := attr.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpNCCLAllReduce, Children: []Id{input}, Data: attr}, nil
}

// NewNCCLAllReduceExpr constructs a validated (nccl_allreduce input) Expr.
func NewNCCLAllReduceExpr(input *Expr, attr CommAttr) (*Expr, error) {
	if input == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil input", OpNCCLAllReduce)
	}
	if err := attr.Validate(); err != nil {
		return nil, err
	}
	return &Expr{Op: OpNCCLAllReduce, Data: attr, Children: []*Expr{input}}, nil
}

// AddNCCLAllReduce validates attr and inserts (nccl_allreduce input) into g.
func AddNCCLAllReduce(g *EGraph, input Id, attr CommAttr) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewNCCLAllReduceNode(input, attr)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseNCCLAllReduce decomposes and validates a (nccl_allreduce input) Expr.
func ParseNCCLAllReduce(expr *Expr) (*NCCLAllReduceExpr, error) {
	if expr == nil || expr.Op != OpNCCLAllReduce || len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpNCCLAllReduce)
	}
	attr, ok := expr.Data.(CommAttr)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing CommAttr metadata", OpNCCLAllReduce)
	}
	if err := attr.Validate(); err != nil {
		return nil, err
	}
	return &NCCLAllReduceExpr{Input: expr.Children[0], Attr: attr}, nil
}

// NewMultimemAllReduceNode constructs a validated (multimem_allreduce input) ENode.
func NewMultimemAllReduceNode(input Id, attr CommAttr) (ENode, error) {
	if !attr.SupportsMultimem() {
		return ENode{}, fmt.Errorf("egraph: %s requires world_size > 1, HasMultimem, and multimem-capable target (got world=%d, has_multimem=%v, target=%q)",
			OpMultimemAllReduce, attr.Group.WorldSize, attr.HasMultimem, attr.Target)
	}
	return ENode{Op: OpMultimemAllReduce, Children: []Id{input}, Data: attr}, nil
}

// NewMultimemAllReduceExpr constructs a validated (multimem_allreduce input) Expr.
func NewMultimemAllReduceExpr(input *Expr, attr CommAttr) (*Expr, error) {
	if input == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil input", OpMultimemAllReduce)
	}
	if !attr.SupportsMultimem() {
		return nil, fmt.Errorf("egraph: %s requires world_size > 1, HasMultimem, and multimem-capable target", OpMultimemAllReduce)
	}
	return &Expr{Op: OpMultimemAllReduce, Data: attr, Children: []*Expr{input}}, nil
}

// AddMultimemAllReduce validates attr and inserts (multimem_allreduce input) into g.
func AddMultimemAllReduce(g *EGraph, input Id, attr CommAttr) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewMultimemAllReduceNode(input, attr)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseMultimemAllReduce decomposes and validates a (multimem_allreduce input) Expr.
func ParseMultimemAllReduce(expr *Expr) (*MultimemAllReduceExpr, error) {
	if expr == nil || expr.Op != OpMultimemAllReduce || len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpMultimemAllReduce)
	}
	attr, ok := expr.Data.(CommAttr)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing CommAttr metadata", OpMultimemAllReduce)
	}
	if !attr.SupportsMultimem() {
		return nil, fmt.Errorf("egraph: %s CommAttr does not support multimem", OpMultimemAllReduce)
	}
	return &MultimemAllReduceExpr{Input: expr.Children[0], Attr: attr}, nil
}

// NewGemmMultimemEpilogueNode constructs a validated (gemm_multimem_epilogue a b) ENode.
func NewGemmMultimemEpilogueNode(a, b Id, attr CommAttr) (ENode, error) {
	if !attr.SupportsMultimem() {
		return ENode{}, fmt.Errorf("egraph: %s requires world_size > 1, HasMultimem, and multimem-capable target (got world=%d, has_multimem=%v, target=%q)",
			OpGemmMultimemEpilogue, attr.Group.WorldSize, attr.HasMultimem, attr.Target)
	}
	return ENode{Op: OpGemmMultimemEpilogue, Children: []Id{a, b}, Data: attr}, nil
}

// NewGemmMultimemEpilogueExpr constructs a validated (gemm_multimem_epilogue a b) Expr.
func NewGemmMultimemEpilogueExpr(a, b *Expr, attr CommAttr) (*Expr, error) {
	if a == nil || b == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil operands", OpGemmMultimemEpilogue)
	}
	if !attr.SupportsMultimem() {
		return nil, fmt.Errorf("egraph: %s requires world_size > 1, HasMultimem, and multimem-capable target", OpGemmMultimemEpilogue)
	}
	return &Expr{Op: OpGemmMultimemEpilogue, Data: attr, Children: []*Expr{a, b}}, nil
}

// AddGemmMultimemEpilogue validates attr and inserts (gemm_multimem_epilogue a b) into g.
func AddGemmMultimemEpilogue(g *EGraph, a, b Id, attr CommAttr) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewGemmMultimemEpilogueNode(a, b, attr)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseGemmMultimemEpilogue decomposes and validates a (gemm_multimem_epilogue a b) Expr.
func ParseGemmMultimemEpilogue(expr *Expr) (*GemmMultimemEpilogueExpr, error) {
	if expr == nil || expr.Op != OpGemmMultimemEpilogue || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpGemmMultimemEpilogue)
	}
	attr, ok := expr.Data.(CommAttr)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing CommAttr metadata", OpGemmMultimemEpilogue)
	}
	if !attr.SupportsMultimem() {
		return nil, fmt.Errorf("egraph: %s CommAttr does not support multimem", OpGemmMultimemEpilogue)
	}
	return &GemmMultimemEpilogueExpr{A: expr.Children[0], B: expr.Children[1], Attr: attr}, nil
}

// NewGINPutSignalNode constructs a validated (gin_put_signal input) ENode.
func NewGINPutSignalNode(input Id, spec GINSignalSpec) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpGINPutSignal, Children: []Id{input}, Data: spec}, nil
}

// NewGINPutSignalExpr constructs a validated (gin_put_signal input) Expr.
func NewGINPutSignalExpr(input *Expr, spec GINSignalSpec) (*Expr, error) {
	if input == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil input", OpGINPutSignal)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &Expr{Op: OpGINPutSignal, Data: spec, Children: []*Expr{input}}, nil
}

// AddGINPutSignal validates spec and inserts (gin_put_signal input) into g.
func AddGINPutSignal(g *EGraph, input Id, spec GINSignalSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewGINPutSignalNode(input, spec)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseGINPutSignal decomposes and validates a (gin_put_signal input) Expr.
func ParseGINPutSignal(expr *Expr) (*GINPutSignalExpr, error) {
	if expr == nil || expr.Op != OpGINPutSignal || len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpGINPutSignal)
	}
	spec, ok := expr.Data.(GINSignalSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing GINSignalSpec metadata", OpGINPutSignal)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &GINPutSignalExpr{Input: expr.Children[0], Spec: spec}, nil
}

// NewGINWaitSignalNode constructs a validated (gin_wait_signal input) ENode.
func NewGINWaitSignalNode(input Id, spec GINSignalSpec) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{Op: OpGINWaitSignal, Children: []Id{input}, Data: spec}, nil
}

// NewGINWaitSignalExpr constructs a validated (gin_wait_signal input) Expr.
func NewGINWaitSignalExpr(input *Expr, spec GINSignalSpec) (*Expr, error) {
	if input == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil input", OpGINWaitSignal)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &Expr{Op: OpGINWaitSignal, Data: spec, Children: []*Expr{input}}, nil
}

// AddGINWaitSignal validates spec and inserts (gin_wait_signal input) into g.
func AddGINWaitSignal(g *EGraph, input Id, spec GINSignalSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewGINWaitSignalNode(input, spec)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseGINWaitSignal decomposes and validates a (gin_wait_signal input) Expr.
func ParseGINWaitSignal(expr *Expr) (*GINWaitSignalExpr, error) {
	if expr == nil || expr.Op != OpGINWaitSignal || len(expr.Children) != 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpGINWaitSignal)
	}
	spec, ok := expr.Data.(GINSignalSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing GINSignalSpec metadata", OpGINWaitSignal)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &GINWaitSignalExpr{Input: expr.Children[0], Spec: spec}, nil
}

// TPCollectiveConfig parameterizes C2 TP collective rewrite rules over
// (allreduce (matmul ?a ?b)) and (allreduce (gemm ?a ?b)).
type TPCollectiveConfig struct {
	Comm   CommAttr
	GIN    GINSignalSpec
	PDL    PDLEdgeSpec
	Stream StreamEdgeSpec
}

// TPCollectiveRules returns equality-saturation rewrite rules for TP row-parallel
// GEMM + all-reduce patterns, populating the e-class with all legal strategies:
//   - TP == 1: eliminates the redundant collective, rewriting directly to (matmul ?a ?b) / (gemm ?a ?b).
//   - TP > 1 (a) standalone: (stream_edge (matmul ?a ?b) (nccl_allreduce <dep>)).
//   - TP > 1 (b) PDL-chained (when PDL.Eligible()): (pdl_edge (matmul ?a ?b) (nccl_allreduce <dep>)),
//     plus (pdl_edge (matmul ?a ?b) (multimem_allreduce <dep>)) when multimem is supported.
//   - TP > 1 (c1) fused multimem epilogue (when Comm.SupportsMultimem()):
//     (gemm_multimem_epilogue ?a ?b).
//   - TP > 1 (c2) overlapped GIN put/signal epilogue (when Comm.SupportsGIN() && GIN.Validate() == nil):
//     (gin_wait_signal (gin_put_signal (matmul ?a ?b))).
//
// Rules preserve sum-reduction semantics and effect ordering; no cross-epoch
// reordering or non-sum fusion is emitted.
func TPCollectiveRules(cfgs ...TPCollectiveConfig) []*Rewrite {
	cfg := defaultTPCollectiveConfig()
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}

	gemmOps := []string{"matmul", "gemm"}
	// WorldSize == 1: all-reduce is an identity op; eliminate it cleanly.
	if cfg.Comm.Group.WorldSize == 1 {
		var rules []*Rewrite
		for _, gop := range gemmOps {
			for _, aop := range []string{OpAllReduce, OpNCCLAllReduce} {
				rules = append(rules, &Rewrite{
					Name: fmt.Sprintf("tp1_elide_%s_%s", aop, gop),
					LHS:  Pat(aop, Pat(gop, Var("?a"), Var("?b"))),
					RHS:  Pat(gop, Var("?a"), Var("?b")),
				})
			}
		}
		return rules
	}

	if err := cfg.Comm.Validate(); err != nil {
		return nil
	}
	if cfg.Comm.Reduction != "sum" {
		return nil
	}

	depName := "partial_c"
	if len(cfg.PDL.DepTensors) > 0 && strings.TrimSpace(cfg.PDL.DepTensors[0]) != "" {
		depName = cfg.PDL.DepTensors[0]
	}

	ncclAttr := cfg.Comm
	if ncclAttr.Topology == ncclx.TopologyAny {
		ncclAttr.Topology = ncclx.TopologyNVLink
	}
	mmAttr := cfg.Comm
	mmAttr.Topology = ncclx.TopologyNVSwitchMulticast

	pdlEligible := cfg.PDL.Eligible()
	multimemOK := mmAttr.SupportsMultimem()
	ginOK := cfg.Comm.SupportsGIN() && cfg.GIN.Validate() == nil

	var rules []*Rewrite
	for _, gop := range gemmOps {
		prod := Pat(gop, Var("?a"), Var("?b"))

		ncclCons := Pat(OpNCCLAllReduce, Pat(depName))
		ncclCons.HasData = true
		ncclCons.Data = ncclAttr

		mmCons := Pat(OpMultimemAllReduce, Pat(depName))
		mmCons.HasData = true
		mmCons.Data = mmAttr

		for _, aop := range []string{OpAllReduce, OpNCCLAllReduce} {
			lhs := Pat(aop, prod)

			// (a) Standalone serialized GEMM + NCCL all-reduce.
			streamPat := Pat(OpStreamEdge, prod, ncclCons)
			streamPat.HasData = true
			streamPat.Data = cfg.Stream
			rules = append(rules, &Rewrite{
				Name: fmt.Sprintf("tp_standalone_%s_%s", aop, gop),
				LHS:  lhs,
				RHS:  streamPat,
			})

			// (b) PDL-chained GEMM -> all-reduce (compatible with C1 pdl_edge).
			if pdlEligible {
				pdlNCCL := Pat(OpPDLEdge, prod, ncclCons)
				pdlNCCL.HasData = true
				pdlNCCL.Data = cfg.PDL.Clone()
				rules = append(rules, &Rewrite{
					Name: fmt.Sprintf("tp_pdl_nccl_%s_%s", aop, gop),
					LHS:  lhs,
					RHS:  pdlNCCL,
				})

				if multimemOK {
					pdlMM := Pat(OpPDLEdge, prod, mmCons)
					pdlMM.HasData = true
					pdlMM.Data = cfg.PDL.Clone()
					rules = append(rules, &Rewrite{
						Name: fmt.Sprintf("tp_pdl_multimem_%s_%s", aop, gop),
						LHS:  lhs,
						RHS:  pdlMM,
					})
				}
			}

			// (c1) Fused GEMM + NVLink multimem epilogue (sm_103a / NVLS).
			if multimemOK {
				fusedMM := Pat(OpGemmMultimemEpilogue, Var("?a"), Var("?b"))
				fusedMM.HasData = true
				fusedMM.Data = mmAttr
				rules = append(rules, &Rewrite{
					Name: fmt.Sprintf("tp_fuse_multimem_%s_%s", aop, gop),
					LHS:  lhs,
					RHS:  fusedMM,
				})
			}

			// (c2) Overlapped NCCL GIN device-initiated put/signal epilogue.
			if ginOK {
				putPat := Pat(OpGINPutSignal, prod)
				putPat.HasData = true
				putPat.Data = cfg.GIN

				waitPat := Pat(OpGINWaitSignal, putPat)
				waitPat.HasData = true
				waitPat.Data = cfg.GIN

				rules = append(rules, &Rewrite{
					Name: fmt.Sprintf("tp_gin_put_signal_%s_%s", aop, gop),
					LHS:  lhs,
					RHS:  waitPat,
				})
			}
		}
	}
	return rules
}

func defaultTPCollectiveConfig() TPCollectiveConfig {
	return TPCollectiveConfig{
		Comm: CommAttr{
			Group:       RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
			Topology:    ncclx.TopologyNVSwitchMulticast,
			EffectToken: 1,
			Reduction:   "sum",
			DType:       "bf16",
			Count:       32 * 4096,
			Target:      "sm_103a",
			HasMultimem: true,
			HasGIN:      true,
		},
		GIN: GINSignalSpec{
			Group:       RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
			WindowIndex: 0,
			SignalCount: 4,
			SignalValue: 1,
			Bytes:       32 * 4096 * 2,
			DType:       "bf16",
			EffectToken: 1,
		},
		PDL: PDLEdgeSpec{
			DepTensors:   []string{"partial_c"},
			PreambleWork: true,
			MaxM:         DefaultPDLMaxM,
			BatchM:       32,
		},
		Stream: StreamEdgeSpec{Stream: "s0"},
	}
}

// Calibrated 4xGB300 (sm_103a, NVLink5, HBM3e) timing defaults (nanoseconds).
const (
	defaultGB300ComputeTFLOPs    = 2500.0
	defaultGB300HBMBandwidthGBs  = 8000.0
	defaultGB300NVLink5GBs       = 900.0
	defaultMultimemLatencyNs     = 1200.0
	defaultGINPutSignalLatencyNs = 1650.0
	defaultGINWaitSignalNs       = 250.0
	defaultNCCLStartupNs         = 3500.0
	illegalCollectivePenaltyNs   = 1e7
)

// TPCollectiveCostModel extends [LaunchChoiceCostModel] to price TP decode
// strategies on 4xGB300 (sm_103a, NVLink5) in nanoseconds:
//   - (a) standalone gemm + nccl_allreduce via stream_edge,
//   - (b) PDL-chained gemm -> allreduce via pdl_edge,
//   - (c1) fused gemm_multimem_epilogue (NVLink5 NVLS hardware reduction),
//   - (c2) overlapped gin_put_signal + gin_wait_signal (device-initiated RMA).
//
// All node costs are finite, non-negative, and strictly monotone in childCosts.
// Illegal strategies (e.g. multimem when !HasMultimem, TPSize <= 1, or
// unsupported target; PDL when M > MaxM) receive a large penalty so extraction
// always falls back to the lowest-latency legal strategy.
type TPCollectiveCostModel struct {
	Launch LaunchChoiceCostModel

	// Problem shape and hardware configuration.
	M, N, K     int
	ElemBytes   int    // default 2 (BF16)
	TPSize      int    // default 4
	Target      string // default "sm_103a"
	HasMultimem bool
	HasGIN      bool

	// Calibrated hardware parameters (zero uses 4xGB300 NVLink5 defaults).
	ComputeTFLOPs        float64
	HBMBandwidthGBs      float64
	NVLinkBandwidthGBs   float64
	MultimemLatencyNs    float64
	GINPutLatencyNs      float64
	GINWaitLatencyNs     float64
	NCCLStartupNs        float64
	MultimemRegPenaltyNs float64
}

func (m TPCollectiveCostModel) resolved() (tp, elemBytes int, target string, tflops, hbmGBs, nvlinkGBs, mmLat, ginPutLat, ginWaitLat, ncclLat float64) {
	tp = m.TPSize
	if tp <= 0 {
		tp = 4
	}
	elemBytes = m.ElemBytes
	if elemBytes <= 0 {
		elemBytes = 2
	}
	target = m.Target
	if strings.TrimSpace(target) == "" {
		target = "sm_103a"
	}
	tflops = m.ComputeTFLOPs
	if tflops <= 0 {
		tflops = defaultGB300ComputeTFLOPs
	}
	hbmGBs = m.HBMBandwidthGBs
	if hbmGBs <= 0 {
		hbmGBs = defaultGB300HBMBandwidthGBs
	}
	nvlinkGBs = m.NVLinkBandwidthGBs
	if nvlinkGBs <= 0 {
		nvlinkGBs = defaultGB300NVLink5GBs
	}
	mmLat = m.MultimemLatencyNs
	if mmLat <= 0 {
		mmLat = defaultMultimemLatencyNs
	}
	ginPutLat = m.GINPutLatencyNs
	if ginPutLat <= 0 {
		ginPutLat = defaultGINPutSignalLatencyNs
	}
	ginWaitLat = m.GINWaitLatencyNs
	if ginWaitLat <= 0 {
		ginWaitLat = defaultGINWaitSignalNs
	}
	ncclLat = m.NCCLStartupNs
	if ncclLat <= 0 {
		ncclLat = defaultNCCLStartupNs
	}
	return tp, elemBytes, target, tflops, hbmGBs, nvlinkGBs, mmLat, ginPutLat, ginWaitLat, ncclLat
}

func (m TPCollectiveCostModel) payloadBytes(elemBytes int) float64 {
	rows, cols := m.M, m.N
	if rows <= 0 {
		rows = 32
	}
	if cols <= 0 {
		cols = 4096
	}
	return float64(rows * cols * elemBytes)
}

func (m TPCollectiveCostModel) gemmComputeNs(tp, elemBytes int, tflops, hbmGBs float64) float64 {
	rows, cols, k := m.M, m.N, m.K
	if rows <= 0 {
		rows = 32
	}
	if cols <= 0 {
		cols = 4096
	}
	if k <= 0 {
		k = 4096
	}
	kLocal := (k + tp - 1) / tp
	flops := 2.0 * float64(rows) * float64(cols) * float64(kLocal)
	// TFLOPs = 1e12 FLOP/s = 1e3 FLOP/ns.
	computeNs := flops / (tflops * 1e3)
	// GB/s = bytes/ns.
	memBytes := float64(rows*kLocal+kLocal*cols+rows*cols) * float64(elemBytes)
	memNs := memBytes / hbmGBs
	if computeNs > memNs {
		return computeNs
	}
	return memNs
}

// NodeCost computes the monotone nanosecond latency cost of n given childCosts.
func (m TPCollectiveCostModel) NodeCost(n ENode, childCosts []float64) float64 {
	stdLaunch, pdlGap, baseDRAMRT, overlap := m.Launch.params()
	tp, elemBytes, target, tflops, hbmGBs, nvlinkGBs, mmLat, ginPutLat, ginWaitLat, ncclLat := m.resolved()
	payload := m.payloadBytes(elemBytes)
	dramRT := baseDRAMRT + (2.0*payload)/hbmGBs
	gemmNs := m.gemmComputeNs(tp, elemBytes, tflops, hbmGBs)

	var childSum float64
	for _, c := range childCosts {
		childSum += c
	}

	multimemLegal := tp > 1 && m.HasMultimem && SupportsMultimemArch(target)
	if attr, ok := n.Data.(CommAttr); ok {
		if !attr.SupportsMultimem() {
			multimemLegal = false
		}
	}
	ginLegal := tp > 1 && m.HasGIN
	if spec, ok := n.Data.(GINSignalSpec); ok {
		if spec.Validate() != nil {
			ginLegal = false
		}
	}

	var local float64
	switch n.Op {
	case "matmul", "gemm":
		local = stdLaunch + gemmNs
	case OpAllReduce:
		if tp <= 1 {
			// Unelided allreduce at TP=1 still costs slightly more than plain matmul.
			local = stdLaunch
		} else {
			transferNs := 2.0 * float64(tp-1) / float64(tp) * payload / nvlinkGBs
			local = stdLaunch + ncclLat + transferNs
			if len(childCosts) > 0 && childCosts[0] > 0 {
				// Unscheduled nest: price above explicit stream_edge so extraction
				// materializes a launch/collective strategy.
				local += dramRT + 500.0
			}
		}
	case OpNCCLAllReduce:
		if tp <= 1 {
			local = stdLaunch
		} else {
			transferNs := 2.0 * float64(tp-1) / float64(tp) * payload / nvlinkGBs
			local = stdLaunch + ncclLat + transferNs
			if len(childCosts) > 0 && childCosts[0] > 0 {
				local += dramRT + 500.0
			}
		}
	case OpMultimemAllReduce:
		if !multimemLegal {
			local = illegalCollectivePenaltyNs
		} else {
			transferNs := payload / nvlinkGBs
			local = stdLaunch + mmLat + transferNs
		}
	case OpGemmMultimemEpilogue:
		if !multimemLegal {
			local = illegalCollectivePenaltyNs
		} else {
			transferNs := payload / nvlinkGBs
			// Single launch, zero intermediate DRAM round-trip, hardware NVLS reduction.
			local = stdLaunch + gemmNs + mmLat + transferNs + m.MultimemRegPenaltyNs
		}
	case OpGINPutSignal:
		if !ginLegal {
			local = illegalCollectivePenaltyNs
		} else {
			// Overlapped device-initiated RMA put+signal from GEMM epilogue:
			// no second host kernel launch, no intermediate DRAM round-trip.
			transferNs := float64(tp-1) / float64(tp) * payload / nvlinkGBs
			local = ginPutLat + transferNs
		}
	case OpGINWaitSignal:
		if !ginLegal {
			local = illegalCollectivePenaltyNs
		} else {
			local = ginWaitLat
		}
	case OpStreamEdge:
		// Producer and consumer each include their own stdLaunch; stream_edge
		// adds the intermediate DRAM round-trip between the two kernels.
		local = dramRT
	case OpPDLEdge:
		spec, ok := n.Data.(PDLEdgeSpec)
		mOK := m.M <= 0 || m.M <= spec.EffectiveMaxM()
		if ok && spec.Eligible() && mOK {
			// PDL hides (stdLaunch - pdlGap) of launch latency plus consumer
			// preamble overlap, while still paying the intermediate DRAM round-trip.
			saved := (stdLaunch - pdlGap) + overlap
			edgeCost := dramRT - saved
			if edgeCost < 0 {
				edgeCost = 0
			}
			local = edgeCost
		} else {
			// Ineligible PDL must not beat stream_edge.
			local = dramRT + 500.0
		}
	default:
		if len(childCosts) == 0 {
			local = 0
		} else {
			local = m.Launch.NodeCost(n, nil)
		}
	}

	return math.Round((local+childSum)*100) / 100
}
