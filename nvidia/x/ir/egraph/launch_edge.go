package egraph

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

const (
	// OpPDLEdge is the canonical Programmatic Dependent Launch edge operator:
	// (pdl_edge prod cons) carrying PDLEdgeSpec metadata in Data.
	OpPDLEdge = "pdl_edge"

	// OpStreamEdge is the canonical serialized stream launch edge operator:
	// (stream_edge prod cons) carrying StreamEdgeSpec metadata in Data.
	OpStreamEdge = "stream_edge"

	// OpGraphNode is the canonical CUDA Graph capture/replay node operator:
	// (graph_node op deps...) carrying GraphNodeSpec metadata in Data.
	OpGraphNode = "graph_node"

	// DefaultPDLMaxM is the default upper bound on batch size M for
	// Programmatic Dependent Launch eligibility. Above M=256, kernels are
	// compute-bound and PDL launch-gap hiding no longer pays off.
	DefaultPDLMaxM = 256
)

// PDLEdgeSpec describes a Programmatic Dependent Launch dependency edge between
// a producer kernel and a consumer kernel.
type PDLEdgeSpec struct {
	// DepTensors lists the intermediate tensor names written by the producer
	// and consumed after griddepcontrol.wait. Must be non-empty.
	DepTensors []string

	// PreambleWork reports whether the consumer has producer-independent
	// preamble work (view setup, weight preload, address computation) to
	// overlap before griddepcontrol.wait.
	PreambleWork bool

	// MaxM is the maximum batch size M eligible for PDL. Zero defaults to
	// DefaultPDLMaxM (256).
	MaxM int

	// BatchM is the batch size M of the producer/consumer stage.
	BatchM int
}

// Clone returns a copy of s with a cloned DepTensors slice.
func (s PDLEdgeSpec) Clone() PDLEdgeSpec {
	s.DepTensors = slices.Clone(s.DepTensors)
	return s
}

// EffectiveMaxM returns s.MaxM if positive, or DefaultPDLMaxM (256) otherwise.
func (s PDLEdgeSpec) EffectiveMaxM() int {
	if s.MaxM <= 0 {
		return DefaultPDLMaxM
	}
	return s.MaxM
}

// Validate enforces that DepTensors is non-empty with no blank names, MaxM is
// non-negative, and BatchM is in [1, EffectiveMaxM()].
func (s PDLEdgeSpec) Validate() error {
	if len(s.DepTensors) == 0 {
		return fmt.Errorf("egraph: %s requires at least one dep_tensor", OpPDLEdge)
	}
	for i, name := range s.DepTensors {
		if strings.TrimSpace(name) == "" {
			return fmt.Errorf("egraph: %s dep_tensor[%d] must not be empty", OpPDLEdge, i)
		}
	}
	if s.MaxM < 0 {
		return fmt.Errorf("egraph: %s MaxM %d must be non-negative", OpPDLEdge, s.MaxM)
	}
	maxM := s.EffectiveMaxM()
	if s.BatchM < 1 {
		return fmt.Errorf("egraph: %s BatchM %d must be >= 1", OpPDLEdge, s.BatchM)
	}
	if s.BatchM > maxM {
		return fmt.Errorf("egraph: %s BatchM %d exceeds MaxM %d", OpPDLEdge, s.BatchM, maxM)
	}
	return nil
}

// Eligible reports whether s satisfies Validate and has consumer PreambleWork
// available to overlap under PDL.
func (s PDLEdgeSpec) Eligible() bool {
	return s.Validate() == nil && s.PreambleWork
}

// CheckEligibility validates s (including non-empty dep_tensors and the
// BatchM <= MaxM gate) and then delegates target, effect, and resource checks
// to [mega.CheckEligibility].
func (s PDLEdgeSpec) CheckEligibility(target string, producer, consumer mega.KernelDesc) mega.Eligibility {
	if err := s.Validate(); err != nil {
		return mega.Eligibility{
			Eligible:       false,
			Policy:         mega.PolicyStandardFallback,
			FallbackReason: err.Error(),
			TargetArch:     strings.ToLower(strings.TrimSpace(target)),
		}
	}
	return mega.CheckEligibility(target, producer, consumer)
}

// StreamEdgeSpec describes a standard serialized kernel launch edge on a CUDA stream.
type StreamEdgeSpec struct {
	Stream string
}

// Validate checks that s is well-formed. An empty Stream denotes the default stream.
func (s StreamEdgeSpec) Validate() error { return nil }

// GraphNodeSpec describes a CUDA Graph capture/replay node.
type GraphNodeSpec struct {
	ID string
}

// Validate checks that s carries a non-empty node ID.
func (s GraphNodeSpec) Validate() error {
	if strings.TrimSpace(s.ID) == "" {
		return fmt.Errorf("egraph: %s requires a non-empty ID", OpGraphNode)
	}
	return nil
}

// PDLEdge is the parsed view of (pdl_edge prod cons).
type PDLEdge struct {
	Producer *Expr
	Consumer *Expr
	Spec     PDLEdgeSpec
}

// StreamEdge is the parsed view of (stream_edge prod cons).
type StreamEdge struct {
	Producer *Expr
	Consumer *Expr
	Spec     StreamEdgeSpec
}

// GraphNode is the parsed view of (graph_node op deps...).
type GraphNode struct {
	Op   *Expr
	Deps []*Expr
	Spec GraphNodeSpec
}

// NewPDLEdgeNode constructs a validated (pdl_edge prod cons) ENode.
func NewPDLEdgeNode(prod, cons Id, spec PDLEdgeSpec) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	return ENode{
		Op:       OpPDLEdge,
		Children: []Id{prod, cons},
		Data:     spec.Clone(),
	}, nil
}

// NewPDLEdgeExpr constructs a validated (pdl_edge prod cons) Expr.
func NewPDLEdgeExpr(prod, cons *Expr, spec PDLEdgeSpec) (*Expr, error) {
	if prod == nil || cons == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil producer and consumer", OpPDLEdge)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &Expr{
		Op:       OpPDLEdge,
		Data:     spec.Clone(),
		Children: []*Expr{prod, cons},
	}, nil
}

// AddPDLEdge validates spec and inserts (pdl_edge prod cons) into g.
func AddPDLEdge(g *EGraph, prod, cons Id, spec PDLEdgeSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewPDLEdgeNode(prod, cons, spec)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParsePDLEdge decomposes and validates a (pdl_edge prod cons) expression.
func ParsePDLEdge(expr *Expr) (*PDLEdge, error) {
	if expr == nil || expr.Op != OpPDLEdge || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpPDLEdge)
	}
	spec, ok := expr.Data.(PDLEdgeSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing PDLEdgeSpec metadata", OpPDLEdge)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &PDLEdge{
		Producer: expr.Children[0],
		Consumer: expr.Children[1],
		Spec:     spec.Clone(),
	}, nil
}

// NewStreamEdgeNode constructs a (stream_edge prod cons) ENode.
func NewStreamEdgeNode(prod, cons Id, spec StreamEdgeSpec) ENode {
	return ENode{
		Op:       OpStreamEdge,
		Children: []Id{prod, cons},
		Data:     spec,
	}
}

// NewStreamEdgeExpr constructs a (stream_edge prod cons) Expr.
func NewStreamEdgeExpr(prod, cons *Expr, spec StreamEdgeSpec) (*Expr, error) {
	if prod == nil || cons == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil producer and consumer", OpStreamEdge)
	}
	return &Expr{
		Op:       OpStreamEdge,
		Data:     spec,
		Children: []*Expr{prod, cons},
	}, nil
}

// AddStreamEdge inserts (stream_edge prod cons) into g.
func AddStreamEdge(g *EGraph, prod, cons Id, spec StreamEdgeSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	return g.Add(NewStreamEdgeNode(prod, cons, spec)), nil
}

// ParseStreamEdge decomposes a (stream_edge prod cons) expression.
func ParseStreamEdge(expr *Expr) (*StreamEdge, error) {
	if expr == nil || expr.Op != OpStreamEdge || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpStreamEdge)
	}
	var spec StreamEdgeSpec
	if expr.Data != nil {
		var ok bool
		spec, ok = expr.Data.(StreamEdgeSpec)
		if !ok {
			return nil, fmt.Errorf("egraph: %s has invalid metadata type %T", OpStreamEdge, expr.Data)
		}
	}
	return &StreamEdge{
		Producer: expr.Children[0],
		Consumer: expr.Children[1],
		Spec:     spec,
	}, nil
}

// NewGraphNode constructs a validated (graph_node op deps...) ENode.
func NewGraphNode(op Id, spec GraphNodeSpec, deps ...Id) (ENode, error) {
	if err := spec.Validate(); err != nil {
		return ENode{}, err
	}
	children := make([]Id, 0, 1+len(deps))
	children = append(children, op)
	children = append(children, deps...)
	return ENode{
		Op:       OpGraphNode,
		Children: children,
		Data:     spec,
	}, nil
}

// NewGraphNodeExpr constructs a validated (graph_node op deps...) Expr.
func NewGraphNodeExpr(op *Expr, spec GraphNodeSpec, deps ...*Expr) (*Expr, error) {
	if op == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil op", OpGraphNode)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	for i, d := range deps {
		if d == nil {
			return nil, fmt.Errorf("egraph: %s dep %d is nil", OpGraphNode, i)
		}
	}
	children := make([]*Expr, 0, 1+len(deps))
	children = append(children, op)
	children = append(children, deps...)
	return &Expr{
		Op:       OpGraphNode,
		Data:     spec,
		Children: children,
	}, nil
}

// AddGraphNode validates spec and inserts (graph_node op deps...) into g.
func AddGraphNode(g *EGraph, op Id, spec GraphNodeSpec, deps ...Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	node, err := NewGraphNode(op, spec, deps...)
	if err != nil {
		return 0, err
	}
	return g.Add(node), nil
}

// ParseGraphNode decomposes and validates a (graph_node op deps...) expression.
func ParseGraphNode(expr *Expr) (*GraphNode, error) {
	if expr == nil || expr.Op != OpGraphNode || len(expr.Children) < 1 || expr.Children[0] == nil {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpGraphNode)
	}
	for i, ch := range expr.Children[1:] {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s dep %d is nil", OpGraphNode, i)
		}
	}
	spec, ok := expr.Data.(GraphNodeSpec)
	if !ok {
		return nil, fmt.Errorf("egraph: %s missing GraphNodeSpec metadata", OpGraphNode)
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &GraphNode{
		Op:   expr.Children[0],
		Deps: expr.Children[1:],
		Spec: spec,
	}, nil
}

// LaunchStructureConfig parameterizes the 3-way launch structure rewrite rules
// (fused vs pdl_edge vs stream_edge).
type LaunchStructureConfig struct {
	// PDL specifies the PDLEdgeSpec metadata attached to emitted pdl_edge
	// nodes. A pdl_edge rule is emitted only when PDL.Eligible() holds
	// (DepTensors non-empty, 1 <= BatchM <= MaxM, and PreambleWork == true).
	PDL PDLEdgeSpec

	// Stream specifies the StreamEdgeSpec metadata attached to emitted
	// stream_edge nodes.
	Stream StreamEdgeSpec

	// Fusible controls whether monolithic fusion rules (fused_*) are included
	// in the same e-class alongside launch edges.
	Fusible bool
}

// LaunchStructureRules returns 3-way equality saturation rewrite rules that
// populate a producer-consumer e-class with:
//   - (stream_edge prod cons) for separate serialized kernel launches,
//   - (pdl_edge prod cons) when PDL is eligible (DepTensors non-empty,
//     BatchM <= MaxM, PreambleWork == true), and
//   - (fused_* ...) when Fusible is true.
//
// When called with no config, defaults to DepTensors=["act"], PreambleWork=true,
// MaxM=256, BatchM=1, and Fusible=true.
func LaunchStructureRules(cfgs ...LaunchStructureConfig) []*Rewrite {
	cfg := LaunchStructureConfig{
		PDL: PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			MaxM:         DefaultPDLMaxM,
			BatchM:       1,
		},
		Fusible: true,
	}
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}
	depName := "act"
	if len(cfg.PDL.DepTensors) > 0 && strings.TrimSpace(cfg.PDL.DepTensors[0]) != "" {
		depName = cfg.PDL.DepTensors[0]
	}

	type pairRule struct {
		name     string
		lhs      *Pattern
		prod     *Pattern
		cons     *Pattern
		fusedRHS *Pattern
	}
	pairs := []pairRule{
		{
			name:     "matmul_matmul",
			lhs:      Pat("matmul", Pat("matmul", Var("?x"), Var("?w1")), Var("?w2")),
			prod:     Pat("matmul", Var("?x"), Var("?w1")),
			cons:     Pat("matmul", Pat(depName), Var("?w2")),
			fusedRHS: Pat("fused_matmul_pipeline", Var("?x"), Var("?w1"), Var("?w2")),
		},
		{
			name:     "rmsnorm_matmul",
			lhs:      Pat("matmul", Pat("rmsnorm", Var("?x"), Var("?w_norm"), Var("?eps")), Var("?w_proj")),
			prod:     Pat("rmsnorm", Var("?x"), Var("?w_norm"), Var("?eps")),
			cons:     Pat("matmul", Pat(depName), Var("?w_proj")),
			fusedRHS: Pat("fused_rmsnorm_proj", Var("?x"), Var("?w_norm"), Var("?eps"), Var("?w_proj")),
		},
		{
			name:     "gemv_gemv",
			lhs:      Pat("gemv", Pat("gemv", Var("?x"), Var("?w1")), Var("?w2")),
			prod:     Pat("gemv", Var("?x"), Var("?w1")),
			cons:     Pat("gemv", Pat(depName), Var("?w2")),
			fusedRHS: Pat("fused_gemv_pipeline", Var("?x"), Var("?w1"), Var("?w2")),
		},
		{
			name:     "rmsnorm_gemv",
			lhs:      Pat("gemv", Pat("rmsnorm", Var("?x"), Var("?w_norm"), Var("?eps")), Var("?w_proj")),
			prod:     Pat("rmsnorm", Var("?x"), Var("?w_norm"), Var("?eps")),
			cons:     Pat("gemv", Pat(depName), Var("?w_proj")),
			fusedRHS: Pat("fused_rmsnorm_gemv", Var("?x"), Var("?w_norm"), Var("?eps"), Var("?w_proj")),
		},
	}

	pdlEligible := cfg.PDL.Eligible()
	var rules []*Rewrite
	for _, p := range pairs {
		// 1. Always saturate the serialized stream_edge alternative.
		streamPat := Pat(OpStreamEdge, p.prod, p.cons)
		streamPat.HasData = true
		streamPat.Data = cfg.Stream
		rules = append(rules, &Rewrite{
			Name: "launch_stream_" + p.name,
			LHS:  p.lhs,
			RHS:  streamPat,
		})

		// 2. Saturate pdl_edge when eligible (M <= MaxM, non-empty DepTensors, PreambleWork).
		if pdlEligible {
			pdlPat := Pat(OpPDLEdge, p.prod, p.cons)
			pdlPat.HasData = true
			pdlPat.Data = cfg.PDL.Clone()
			rules = append(rules, &Rewrite{
				Name: "launch_pdl_" + p.name,
				LHS:  p.lhs,
				RHS:  pdlPat,
			})
		}

		// 3. Saturate monolithic fused alternative when fusible.
		if cfg.Fusible && p.fusedRHS != nil {
			rules = append(rules, &Rewrite{
				Name: "launch_fuse_" + p.name,
				LHS:  p.lhs,
				RHS:  p.fusedRHS,
			})
		}
	}
	return rules
}

// Calibrated launch-structure timing constants (nanoseconds).
const (
	defaultStandardLaunchNs  = 736.0
	defaultPDLLaunchGapNs    = 336.0
	defaultDRAMRoundTripNs   = 1500.0
	defaultPreambleOverlapNs = 400.0
	defaultOpComputeNs       = 1000.0
	defaultGraphNodeLaunchNs = 200.0
)

// LaunchChoiceCostModel prices fused kernels, Programmatic Dependent Launch
// edges (pdl_edge), serialized stream launches (stream_edge), and CUDA Graph
// nodes (graph_node) in nanoseconds.
//
// All node costs are finite, non-negative, and strictly monotone in child costs:
//   - Fused: 1 launch + compute + optional register-pressure/unfusible penalty (0 DRAM round-trip).
//   - Eligible pdl_edge (M <= MaxM, non-empty dep_tensors, PreambleWork):
//     first launch + PDL gap (~336 ns) + DRAM round-trip - preamble overlap discount.
//   - Ineligible pdl_edge (M > MaxM or no PreambleWork): penalized above stream_edge.
//   - stream_edge: 2 standard launches (~736 ns each) + full DRAM round-trip.
type LaunchChoiceCostModel struct {
	StandardLaunchNs          float64
	PDLLaunchGapNs            float64
	DRAMRoundTripNs           float64
	PreambleOverlapNs         float64
	RegisterPressurePenaltyNs float64
	Unfusible                 bool
}

func (m LaunchChoiceCostModel) params() (stdLaunch, pdlGap, dramRT, overlap float64) {
	stdLaunch = m.StandardLaunchNs
	if stdLaunch <= 0 {
		stdLaunch = defaultStandardLaunchNs
	}
	pdlGap = m.PDLLaunchGapNs
	if pdlGap <= 0 {
		pdlGap = defaultPDLLaunchGapNs
	}
	dramRT = m.DRAMRoundTripNs
	if dramRT <= 0 {
		dramRT = defaultDRAMRoundTripNs
	}
	overlap = m.PreambleOverlapNs
	if overlap <= 0 {
		overlap = defaultPreambleOverlapNs
	}
	return stdLaunch, pdlGap, dramRT, overlap
}

// NodeCost computes the monotone nanosecond cost of n given childCosts.
func (m LaunchChoiceCostModel) NodeCost(n ENode, childCosts []float64) float64 {
	stdLaunch, pdlGap, dramRT, overlap := m.params()
	var childSum float64
	for _, c := range childCosts {
		childSum += c
	}

	var local float64
	switch {
	case len(childCosts) == 0:
		// Input leaves incur no launch or compute cost.
		local = 0
	case strings.HasPrefix(n.Op, "fused_"):
		// Single kernel launch, zero intermediate DRAM round-trip.
		local = stdLaunch + 2*defaultOpComputeNs + m.RegisterPressurePenaltyNs
		if m.Unfusible {
			local += 10000.0
		}
	case n.Op == OpPDLEdge:
		spec, ok := n.Data.(PDLEdgeSpec)
		if ok && spec.Eligible() {
			edgeCost := stdLaunch + pdlGap + dramRT - overlap
			if edgeCost < 0 {
				edgeCost = 0
			}
			local = edgeCost
		} else {
			// Ineligible PDL (M > MaxM, empty dep_tensors, or no preamble work)
			// must not beat a standard serialized stream_edge.
			local = 2*stdLaunch + dramRT + 500.0
		}
	case n.Op == OpStreamEdge:
		local = 2*stdLaunch + dramRT
	case n.Op == OpGraphNode:
		local = defaultGraphNodeLaunchNs
	default:
		local = defaultOpComputeNs
		// An unscheduled producer-consumer nest (e.g. (matmul (matmul x w1) w2))
		// has a non-leaf first operand (childCosts[0] > 0); price it above an
		// explicit stream_edge so extraction materializes a launch decision.
		if len(childCosts) > 0 && childCosts[0] > 0 {
			local += 2*stdLaunch + dramRT + 500.0
		}
	}

	return math.Round((local+childSum)*100) / 100
}
