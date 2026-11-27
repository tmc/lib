package egraph

import (
	"fmt"
	"strconv"
)

// M5 fusion and MoE operator names in the V1 e-graph vocabulary.
const (
	// OpAddRMSNorm fuses residual addition with RMSNorm:
	// (add_rmsnorm x res w eps :sum_precision bf16|fp32 :reduction_order xor_shuffle_32_strided|tree)
	// producing (tuple norm_out residual_out).
	OpAddRMSNorm = "add_rmsnorm"

	// OpTuple bundles multiple tensor results: (tuple a b ...).
	OpTuple = "tuple"

	// OpProj selects the i-th element of a tuple result: (proj tup i).
	OpProj = "proj"

	// OpLinear represents a linear projection: (linear x w).
	OpLinear = "linear"

	// OpQKVProj represents a fused QKV projection: (qkv_proj x w_qkv).
	OpQKVProj = "qkv_proj"

	// OpFusedAddRMSNormLinear is the fused prologue+GEMM form of
	// add_rmsnorm -> linear/matmul:
	// (fused_add_rmsnorm_linear x res w eps w_proj :sum_precision sp :reduction_order ro).
	OpFusedAddRMSNormLinear = "fused_add_rmsnorm_linear"

	// OpFusedAddRMSNormQKV is the fused prologue+QKV projection form of
	// add_rmsnorm -> qkv_proj:
	// (fused_add_rmsnorm_qkv x res w eps w_qkv :sum_precision sp :reduction_order ro).
	OpFusedAddRMSNormQKV = "fused_add_rmsnorm_qkv"

	// OpSwiGLU computes silu(gate) * up: (swiglu gate up).
	OpSwiGLU = "swiglu"

	// OpGateUpMatmul computes paired gate and up projections:
	// (gate_up_matmul x w_gate w_up).
	OpGateUpMatmul = "gate_up_matmul"

	// OpFusedGateUpSwiGLU fuses gate/up projections with SwiGLU activation
	// without materializing intermediate gate/up tensors in HBM:
	// (fused_gate_up_swiglu x w_gate w_up).
	OpFusedGateUpSwiGLU = "fused_gate_up_swiglu"

	// OpGroupedMatmul dispatches MoE matrix multiplications across active
	// experts with expert_offsets and expert_ids:
	// (grouped_matmul x w expert_offsets expert_ids :num_experts E :dtype bf16|mxfp8).
	OpGroupedMatmul = "grouped_matmul"

	// OpGroupedMatmulLoop is the lowered tensor_view expert-loop form of
	// grouped_matmul:
	// (grouped_matmul_loop x_view w_view expert_offsets expert_ids :num_experts E :dtype bf16|mxfp8).
	OpGroupedMatmulLoop = "grouped_matmul_loop"

	// OpRouterTopK selects top-k MoE experts from router logits.
	OpRouterTopK = "router_topk"

	// OpExpertAlign aligns routed token indices into expert-grouped offsets.
	OpExpertAlign = "expert_align"
)

// RMSNormSumPrecision controls whether residual addition (x + res) is rounded
// to BF16 before RMSNorm (stock PL20 default) or kept in FP32 throughout.
type RMSNormSumPrecision string

const (
	// SumPrecisionBF16 rounds x + res to BF16 before RMSNorm, matching unfused
	// ATen BF16 add + FlashInfer CuTe-DSL RMSNormKernel.
	SumPrecisionBF16 RMSNormSumPrecision = "bf16"

	// SumPrecisionFP32 keeps x + res in FP32 during RMSNorm before storing
	// BF16(sum) to residual_out.
	SumPrecisionFP32 RMSNormSumPrecision = "fp32"
)

// RMSNormReductionOrder records the warp/block reduction order used for
// RMSNorm sum-of-squares.
type RMSNormReductionOrder string

const (
	// ReductionOrderXorShuffle32Strided is the default PL20 reduction order
	// matching 32-thread strided xor-shuffle (1..16).
	ReductionOrderXorShuffle32Strided RMSNormReductionOrder = "xor_shuffle_32_strided"

	// ReductionOrderTree is a balanced tree reduction order.
	ReductionOrderTree RMSNormReductionOrder = "tree"
)

// AddRMSNormSpec holds precision and reduction-order attributes for add_rmsnorm.
// Zero-value fields default to SumPrecisionBF16 and ReductionOrderXorShuffle32Strided.
type AddRMSNormSpec struct {
	SumPrecision   RMSNormSumPrecision
	ReductionOrder RMSNormReductionOrder
}

// DefaultAddRMSNormSpec returns the stock PL20 add_rmsnorm specification.
func DefaultAddRMSNormSpec() AddRMSNormSpec {
	return AddRMSNormSpec{
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: ReductionOrderXorShuffle32Strided,
	}
}

// Normalize fills empty fields with stock PL20 defaults.
func (s AddRMSNormSpec) Normalize() AddRMSNormSpec {
	if s.SumPrecision == "" {
		s.SumPrecision = SumPrecisionBF16
	}
	if s.ReductionOrder == "" {
		s.ReductionOrder = ReductionOrderXorShuffle32Strided
	}
	return s
}

// Validate checks that s carries supported precision and reduction-order values.
func (s AddRMSNormSpec) Validate() error {
	s = s.Normalize()
	switch s.SumPrecision {
	case SumPrecisionBF16, SumPrecisionFP32:
	default:
		return fmt.Errorf("egraph: unsupported add_rmsnorm sum_precision %q", s.SumPrecision)
	}
	switch s.ReductionOrder {
	case ReductionOrderXorShuffle32Strided, ReductionOrderTree:
	default:
		return fmt.Errorf("egraph: unsupported add_rmsnorm reduction_order %q", s.ReductionOrder)
	}
	return nil
}

// AddRMSNormExpr is the parsed view of an add_rmsnorm expression.
type AddRMSNormExpr struct {
	X    *Expr
	Res  *Expr
	W    *Expr
	Eps  *Expr
	Spec AddRMSNormSpec
}

// NewAddRMSNormExpr constructs
// (add_rmsnorm x res w eps :sum_precision <sp> :reduction_order <ro>).
func NewAddRMSNormExpr(x, res, w, eps *Expr, spec AddRMSNormSpec) (*Expr, error) {
	if x == nil || res == nil || w == nil || eps == nil {
		return nil, fmt.Errorf("egraph: %s operands must not be nil", OpAddRMSNorm)
	}
	spec = spec.Normalize()
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return NewNodeExpr(
		OpAddRMSNorm,
		x, res, w, eps,
		NewLeafNode(":sum_precision"),
		NewLeafNode(string(spec.SumPrecision)),
		NewLeafNode(":reduction_order"),
		NewLeafNode(string(spec.ReductionOrder)),
	), nil
}

// AddAddRMSNorm inserts an add_rmsnorm node into g.
func AddAddRMSNorm(g *EGraph, x, res, w, eps Id, spec AddRMSNormSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	spec = spec.Normalize()
	if err := spec.Validate(); err != nil {
		return 0, err
	}
	spKey := g.Add(NewLeaf(":sum_precision"))
	spVal := g.Add(NewLeaf(string(spec.SumPrecision)))
	roKey := g.Add(NewLeaf(":reduction_order"))
	roVal := g.Add(NewLeaf(string(spec.ReductionOrder)))
	return g.Add(NewNode(OpAddRMSNorm, x, res, w, eps, spKey, spVal, roKey, roVal)), nil
}

// ParseAddRMSNorm decomposes an add_rmsnorm expression.
func ParseAddRMSNorm(expr *Expr) (*AddRMSNormExpr, error) {
	if expr == nil || expr.Op != OpAddRMSNorm || len(expr.Children) != 8 {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpAddRMSNorm)
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s child %d is nil", OpAddRMSNorm, i)
		}
	}
	if expr.Children[4].Op != ":sum_precision" || expr.Children[6].Op != ":reduction_order" {
		return nil, fmt.Errorf("egraph: %s missing precision/reduction_order attributes", OpAddRMSNorm)
	}
	spec := AddRMSNormSpec{
		SumPrecision:   RMSNormSumPrecision(expr.Children[5].Op),
		ReductionOrder: RMSNormReductionOrder(expr.Children[7].Op),
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	return &AddRMSNormExpr{
		X:    expr.Children[0],
		Res:  expr.Children[1],
		W:    expr.Children[2],
		Eps:  expr.Children[3],
		Spec: spec,
	}, nil
}

// NewProjExpr constructs (proj tup index).
func NewProjExpr(tup *Expr, index int) (*Expr, error) {
	if tup == nil {
		return nil, fmt.Errorf("egraph: %s tuple operand is nil", OpProj)
	}
	if index < 0 {
		return nil, fmt.Errorf("egraph: %s index %d must be non-negative", OpProj, index)
	}
	return NewNodeExpr(OpProj, tup, NewLeafNode(strconv.Itoa(index))), nil
}

// AddProj inserts (proj tup index) into g.
func AddProj(g *EGraph, tup Id, index int) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if index < 0 {
		return 0, fmt.Errorf("egraph: %s index %d must be non-negative", OpProj, index)
	}
	idxID := g.Add(NewLeaf(strconv.Itoa(index)))
	return g.Add(NewNode(OpProj, tup, idxID)), nil
}

// ParseProj decomposes (proj tup index).
func ParseProj(expr *Expr) (*Expr, int, error) {
	if expr == nil || expr.Op != OpProj || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, 0, fmt.Errorf("egraph: invalid %s expression", OpProj)
	}
	idx, err := strconv.Atoi(expr.Children[1].Op)
	if err != nil || idx < 0 {
		return nil, 0, fmt.Errorf("egraph: %s invalid index %q", OpProj, expr.Children[1].Op)
	}
	return expr.Children[0], idx, nil
}

// NewSwiGLUExpr constructs (swiglu gate up).
func NewSwiGLUExpr(gate, up *Expr) (*Expr, error) {
	if gate == nil || up == nil {
		return nil, fmt.Errorf("egraph: %s operands must not be nil", OpSwiGLU)
	}
	return NewNodeExpr(OpSwiGLU, gate, up), nil
}

// AddSwiGLU inserts (swiglu gate up) into g.
func AddSwiGLU(g *EGraph, gate, up Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	return g.Add(NewNode(OpSwiGLU, gate, up)), nil
}

// ParseSwiGLU decomposes (swiglu gate up).
func ParseSwiGLU(expr *Expr) (gate, up *Expr, err error) {
	if expr == nil || expr.Op != OpSwiGLU || len(expr.Children) != 2 || expr.Children[0] == nil || expr.Children[1] == nil {
		return nil, nil, fmt.Errorf("egraph: invalid %s expression", OpSwiGLU)
	}
	return expr.Children[0], expr.Children[1], nil
}

// NewGateUpMatmulExpr constructs (gate_up_matmul x w_gate w_up).
func NewGateUpMatmulExpr(x, wGate, wUp *Expr) (*Expr, error) {
	if x == nil || wGate == nil || wUp == nil {
		return nil, fmt.Errorf("egraph: %s operands must not be nil", OpGateUpMatmul)
	}
	return NewNodeExpr(OpGateUpMatmul, x, wGate, wUp), nil
}

// AddGateUpMatmul inserts (gate_up_matmul x w_gate w_up) into g.
func AddGateUpMatmul(g *EGraph, x, wGate, wUp Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	return g.Add(NewNode(OpGateUpMatmul, x, wGate, wUp)), nil
}

// GroupedMatmulExpr is the parsed view of a grouped_matmul expression.
type GroupedMatmulExpr struct {
	X             *Expr
	W             *Expr
	ExpertOffsets *Expr
	ExpertIDs     *Expr
	NumExperts    int
	DTypeTag      string // "bf16" or "mxfp8"
}

func groupedMatmulDTypeTag(spec ScaleSpec) (string, error) {
	if err := spec.Validate(); err != nil {
		return "", err
	}
	if !spec.IsScaled() && spec.DataDType == DTypeBF16 {
		return "bf16", nil
	}
	if spec.IsScaled() && (spec.DataDType == DTypeE4M3 || spec.DataDType == DTypeE5M2) && spec.ScaleDType == DTypeUE8M0 && spec.BlockSize == 32 {
		return "mxfp8", nil
	}
	return "", fmt.Errorf("egraph: %s supports bf16 or mxfp8, got %v/%v", OpGroupedMatmul, spec.DataDType, spec.ScaleDType)
}

// NewGroupedMatmulExpr constructs
// (grouped_matmul x w expert_offsets expert_ids :num_experts E :dtype bf16|mxfp8).
func NewGroupedMatmulExpr(x, w, expertOffsets, expertIDs *Expr, numExperts int, spec ScaleSpec) (*Expr, error) {
	if x == nil || w == nil || expertOffsets == nil || expertIDs == nil {
		return nil, fmt.Errorf("egraph: %s operands must not be nil", OpGroupedMatmul)
	}
	if numExperts <= 0 {
		return nil, fmt.Errorf("egraph: %s numExperts %d must be positive", OpGroupedMatmul, numExperts)
	}
	tag, err := groupedMatmulDTypeTag(spec)
	if err != nil {
		return nil, err
	}
	return NewNodeExpr(
		OpGroupedMatmul,
		x, w, expertOffsets, expertIDs,
		NewLeafNode(":num_experts"),
		NewLeafNode(strconv.Itoa(numExperts)),
		NewLeafNode(":dtype"),
		NewLeafNode(tag),
	), nil
}

// AddGroupedMatmul inserts a grouped_matmul node into g.
func AddGroupedMatmul(g *EGraph, x, w, expertOffsets, expertIDs Id, numExperts int, spec ScaleSpec) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	if numExperts <= 0 {
		return 0, fmt.Errorf("egraph: %s numExperts %d must be positive", OpGroupedMatmul, numExperts)
	}
	tag, err := groupedMatmulDTypeTag(spec)
	if err != nil {
		return 0, err
	}
	eKey := g.Add(NewLeaf(":num_experts"))
	eVal := g.Add(NewLeaf(strconv.Itoa(numExperts)))
	dtKey := g.Add(NewLeaf(":dtype"))
	dtVal := g.Add(NewLeaf(tag))
	return g.Add(NewNode(OpGroupedMatmul, x, w, expertOffsets, expertIDs, eKey, eVal, dtKey, dtVal)), nil
}

// ParseGroupedMatmul decomposes a grouped_matmul expression.
func ParseGroupedMatmul(expr *Expr) (*GroupedMatmulExpr, error) {
	if expr == nil || expr.Op != OpGroupedMatmul || len(expr.Children) != 8 {
		return nil, fmt.Errorf("egraph: invalid %s expression", OpGroupedMatmul)
	}
	for i, ch := range expr.Children {
		if ch == nil {
			return nil, fmt.Errorf("egraph: %s child %d is nil", OpGroupedMatmul, i)
		}
	}
	if expr.Children[4].Op != ":num_experts" || expr.Children[6].Op != ":dtype" {
		return nil, fmt.Errorf("egraph: %s missing num_experts/dtype attributes", OpGroupedMatmul)
	}
	numE, err := strconv.Atoi(expr.Children[5].Op)
	if err != nil || numE <= 0 {
		return nil, fmt.Errorf("egraph: %s invalid num_experts %q", OpGroupedMatmul, expr.Children[5].Op)
	}
	tag := expr.Children[7].Op
	if tag != "bf16" && tag != "mxfp8" {
		return nil, fmt.Errorf("egraph: %s unsupported dtype %q", OpGroupedMatmul, tag)
	}
	return &GroupedMatmulExpr{
		X:             expr.Children[0],
		W:             expr.Children[1],
		ExpertOffsets: expr.Children[2],
		ExpertIDs:     expr.Children[3],
		NumExperts:    numE,
		DTypeTag:      tag,
	}, nil
}

// M5FusionRules returns the M5 decode fusion and grouped-MoE rewrite rules:
//   - add_rmsnorm -> linear / qkv_proj / matmul fusion (preserving sum_precision and reduction_order)
//   - silu(gate) * up -> swiglu canonicalization
//   - gate_up_matmul -> swiglu fusion (including non-copying slice_view paired weights)
//   - grouped_matmul [E,N,K] vs [E,K,N] tensor_view dispatch loop lowering
func M5FusionRules() []*Rewrite {
	addRMS := Pat(OpAddRMSNorm,
		Var("?x"), Var("?res"), Var("?w"), Var("?eps"),
		Pat(":sum_precision"), Var("?sp"),
		Pat(":reduction_order"), Var("?ro"),
	)
	normOut := Pat(OpProj, addRMS, Pat("0"))

	return []*Rewrite{
		// 1. (linear (proj (add_rmsnorm ...) 0) w_proj) -> (fused_add_rmsnorm_linear ...)
		{
			Name: "fuse_add_rmsnorm_proj_linear",
			LHS:  Pat(OpLinear, normOut, Var("?w_proj")),
			RHS: Pat(OpFusedAddRMSNormLinear,
				Var("?x"), Var("?res"), Var("?w"), Var("?eps"), Var("?w_proj"),
				Pat(":sum_precision"), Var("?sp"),
				Pat(":reduction_order"), Var("?ro"),
			),
		},
		// 2. (qkv_proj (proj (add_rmsnorm ...) 0) w_qkv) -> (fused_add_rmsnorm_qkv ...)
		{
			Name: "fuse_add_rmsnorm_proj_qkv",
			LHS:  Pat(OpQKVProj, normOut, Var("?w_qkv")),
			RHS: Pat(OpFusedAddRMSNormQKV,
				Var("?x"), Var("?res"), Var("?w"), Var("?eps"), Var("?w_qkv"),
				Pat(":sum_precision"), Var("?sp"),
				Pat(":reduction_order"), Var("?ro"),
			),
		},
		// 3. (matmul (proj (add_rmsnorm ...) 0) w_proj) -> (fused_add_rmsnorm_linear ...)
		{
			Name: "fuse_add_rmsnorm_proj_matmul",
			LHS:  Pat("matmul", normOut, Var("?w_proj")),
			RHS: Pat(OpFusedAddRMSNormLinear,
				Var("?x"), Var("?res"), Var("?w"), Var("?eps"), Var("?w_proj"),
				Pat(":sum_precision"), Var("?sp"),
				Pat(":reduction_order"), Var("?ro"),
			),
		},
		// 4. Direct (linear (add_rmsnorm ...) w_proj) -> (fused_add_rmsnorm_linear ...)
		{
			Name: "fuse_add_rmsnorm_linear",
			LHS:  Pat(OpLinear, addRMS, Var("?w_proj")),
			RHS: Pat(OpFusedAddRMSNormLinear,
				Var("?x"), Var("?res"), Var("?w"), Var("?eps"), Var("?w_proj"),
				Pat(":sum_precision"), Var("?sp"),
				Pat(":reduction_order"), Var("?ro"),
			),
		},
		// 5. Direct (qkv_proj (add_rmsnorm ...) w_qkv) -> (fused_add_rmsnorm_qkv ...)
		{
			Name: "fuse_add_rmsnorm_qkv",
			LHS:  Pat(OpQKVProj, addRMS, Var("?w_qkv")),
			RHS: Pat(OpFusedAddRMSNormQKV,
				Var("?x"), Var("?res"), Var("?w"), Var("?eps"), Var("?w_qkv"),
				Pat(":sum_precision"), Var("?sp"),
				Pat(":reduction_order"), Var("?ro"),
			),
		},
		// 6. Canonicalize silu(gate) * up -> (swiglu gate up).
		{
			Name: "canonicalize_swiglu_lhs",
			LHS:  Pat("mul", Pat("silu", Var("?gate")), Var("?up")),
			RHS:  Pat(OpSwiGLU, Var("?gate"), Var("?up")),
		},
		// 7. Canonicalize up * silu(gate) -> (swiglu gate up).
		{
			Name: "canonicalize_swiglu_rhs",
			LHS:  Pat("mul", Var("?up"), Pat("silu", Var("?gate"))),
			RHS:  Pat(OpSwiGLU, Var("?gate"), Var("?up")),
		},
		// 8. Fuse separate gate/up matmuls + swiglu.
		{
			Name: "fuse_gate_up_matmul_swiglu",
			LHS: Pat(OpSwiGLU,
				Pat("matmul", Var("?x"), Var("?w_gate")),
				Pat("matmul", Var("?x"), Var("?w_up")),
			),
			RHS: Pat(OpFusedGateUpSwiGLU, Var("?x"), Var("?w_gate"), Var("?w_up")),
		},
		// 9. Fuse explicit gate_up_matmul tuple projections + swiglu.
		{
			Name: "fuse_gate_up_proj_swiglu",
			LHS: Pat(OpSwiGLU,
				Pat(OpProj, Pat(OpGateUpMatmul, Var("?x"), Var("?w_gate"), Var("?w_up")), Pat("0")),
				Pat(OpProj, Pat(OpGateUpMatmul, Var("?x"), Var("?w_gate"), Var("?w_up")), Pat("1")),
			),
			RHS: Pat(OpFusedGateUpSwiGLU, Var("?x"), Var("?w_gate"), Var("?w_up")),
		},
		// 10. Fuse non-copying paired w1 slice_view gate/up matmuls + swiglu.
		{
			Name: "fuse_gate_up_slice_view_swiglu",
			LHS: Pat(OpSwiGLU,
				Pat("matmul", Var("?x"), Pat(OpSliceView, Var("?w1"), Var("?off_g"), Var("?ext"))),
				Pat("matmul", Var("?x"), Pat(OpSliceView, Var("?w1"), Var("?off_u"), Var("?ext"))),
			),
			RHS: Pat(OpFusedGateUpSwiGLU,
				Var("?x"),
				Pat(OpSliceView, Var("?w1"), Var("?off_g"), Var("?ext")),
				Pat(OpSliceView, Var("?w1"), Var("?off_u"), Var("?ext")),
			),
		},
		// 11. Grouped MoE matmul with [E,N,K]:(N*K,K,1) -> transposed tensor_view loop.
		{
			Name: "grouped_matmul_enk_transpose",
			LHS: Pat(OpGroupedMatmul,
				Var("?x"),
				Pat(OpLayoutView, Var("?w"), Pat(LayoutMoEENK)),
				Var("?offsets"),
				Var("?ids"),
				Pat(":num_experts"), Var("?e"),
				Pat(":dtype"), Var("?dt"),
			),
			RHS: Pat(OpGroupedMatmulLoop,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("true")),
				Var("?offsets"),
				Var("?ids"),
				Pat(":num_experts"), Var("?e"),
				Pat(":dtype"), Var("?dt"),
			),
		},
		// 12. Grouped MoE matmul with [E,K,N]:(K*N,N,1) -> non-transposed tensor_view loop.
		{
			Name: "grouped_matmul_ekn",
			LHS: Pat(OpGroupedMatmul,
				Var("?x"),
				Pat(OpLayoutView, Var("?w"), Pat(LayoutMoEEKN)),
				Var("?offsets"),
				Var("?ids"),
				Pat(":num_experts"), Var("?e"),
				Pat(":dtype"), Var("?dt"),
			),
			RHS: Pat(OpGroupedMatmulLoop,
				Pat(OpMakeTensorView, Var("?x")),
				Pat(OpMakeTensorView, Var("?w"), Pat(":transpose"), Pat("false")),
				Var("?offsets"),
				Var("?ids"),
				Pat(":num_experts"), Var("?e"),
				Pat(":dtype"), Var("?dt"),
			),
		},
	}
}

type m5FusionCostModel struct{}

// M5FusionCostModel returns a CostModel that prices M5 fused kernels strictly
// below their unfused multi-kernel equivalents (reflecting eliminated HBM
// intermediate traffic) so extraction selects fused forms deterministically.
func M5FusionCostModel() CostModel {
	return m5FusionCostModel{}
}

func (m5FusionCostModel) NodeCost(node ENode, childCosts []float64) float64 {
	var sum float64
	for _, c := range childCosts {
		sum += c
	}
	switch node.Op {
	case OpFusedAddRMSNormLinear, OpFusedAddRMSNormQKV:
		return sum + 4.0
	case OpFusedGateUpSwiGLU:
		return sum + 4.0
	case OpGroupedMatmulLoop:
		return sum + 4.0
	case OpSwiGLU:
		return sum + 3.0
	case OpAddRMSNorm, OpGateUpMatmul, OpGroupedMatmul:
		return sum + 12.0
	case OpLinear, OpQKVProj, "matmul":
		return sum + 10.0
	case "silu", "mul":
		return sum + 5.0
	case OpMakeTensorView, OpSliceView, OpAssumeAligned, OpProj:
		return sum + 0.5
	case OpLayoutView:
		return sum + 2.0
	default:
		return sum + 1.0
	}
}
