package egraph

import "fmt"

const (
	// OpTranspose represents a 2D matrix transpose: (transpose x).
	OpTranspose = "transpose"

	// OpScaledMatmul represents a block-scaled matrix multiplication with
	// explicit data and scale-factor operands:
	// (scaled_matmul a b sa sb).
	OpScaledMatmul = "scaled_matmul"
)

// MaxSwapABM is the largest M dimension for which Swap-AB (C^T = B^T @ A^T)
// is considered beneficial for small-M decode on sm_103a (GB300).
const MaxSwapABM = 32

// SwapABEligible reports whether a matmul of logical shape [M, K] x [K, N]
// benefits from Swap-AB (C^T = B^T @ A^T) so that N maps onto the hardware
// MMA BM dimension (>= 64 for BF16, >= 128 for MXFP8) and small M maps onto BN.
func SwapABEligible(m, n int) bool {
	return m > 0 && m <= MaxSwapABM && n > m
}

// NewTransposeExpr constructs (transpose x).
func NewTransposeExpr(x *Expr) (*Expr, error) {
	if x == nil {
		return nil, fmt.Errorf("egraph: %s operand is nil", OpTranspose)
	}
	return NewNodeExpr(OpTranspose, x), nil
}

// AddTranspose inserts (transpose x) into g.
func AddTranspose(g *EGraph, x Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	return g.Add(NewNode(OpTranspose, x)), nil
}

// NewScaledMatmulExpr constructs (scaled_matmul a b sa sb).
func NewScaledMatmulExpr(a, b, sa, sb *Expr) (*Expr, error) {
	if a == nil || b == nil || sa == nil || sb == nil {
		return nil, fmt.Errorf("egraph: %s requires non-nil a, b, sa, sb operands", OpScaledMatmul)
	}
	return NewNodeExpr(OpScaledMatmul, a, b, sa, sb), nil
}

// AddScaledMatmul inserts (scaled_matmul a b sa sb) into g.
func AddScaledMatmul(g *EGraph, a, b, sa, sb Id) (Id, error) {
	if g == nil {
		return 0, fmt.Errorf("egraph: nil graph")
	}
	return g.Add(NewNode(OpScaledMatmul, a, b, sa, sb)), nil
}

// SwapABRules returns e-graph rewrite rules implementing the algebraic Swap-AB
// identity (C = A @ B <-> C^T = B^T @ A^T) for both unscaled (BF16/FP32) and
// block-scaled (MXFP8/NVFP4) matrix multiplications, preserving scale-tensor
// correspondence (SA pairs with A^T and SB pairs with B^T) and tensor_view
// transpose flags.
func SwapABRules() []*Rewrite {
	return []*Rewrite{
		// 1. Standard matmul (BF16 / FP32 / FP8):
		//    (matmul ?a ?b) <-> (transpose (matmul (transpose ?b) (transpose ?a)))
		MustRewrite("swap_ab_matmul_fwd",
			"(matmul ?a ?b)",
			"(transpose (matmul (transpose ?b) (transpose ?a)))"),
		MustRewrite("swap_ab_matmul_rev",
			"(transpose (matmul (transpose ?b) (transpose ?a)))",
			"(matmul ?a ?b)"),

		// 2. Block-scaled matmul (MXFP8 / NVFP4):
		//    Preserves scale-tensor semantics: B^T uses SB^T and A^T uses SA^T.
		MustRewrite("swap_ab_scaled_matmul_fwd",
			"(scaled_matmul ?a ?b ?sa ?sb)",
			"(transpose (scaled_matmul (transpose ?b) (transpose ?a) (transpose ?sb) (transpose ?sa)))"),
		MustRewrite("swap_ab_scaled_matmul_rev",
			"(transpose (scaled_matmul (transpose ?b) (transpose ?a) (transpose ?sb) (transpose ?sa)))",
			"(scaled_matmul ?a ?b ?sa ?sb)"),

		// 3. Double-transpose involution so bidirectional Swap-AB saturation
		//    converges cleanly without unbounded transpose chains.
		MustRewrite("transpose_involutive",
			"(transpose (transpose ?x))",
			"?x"),

		// 4. Tensor-view MMA Swap-AB:
		//    When B is already stored transposed [N,K]:(K,1) (:transpose true),
		//    swapping makes B^T contiguous without a register transpose on B.
		{
			Name: "swap_ab_tile_mma_view_nk",
			LHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?a")),
				Pat(OpMakeTensorView, Var("?b"), Pat(":transpose"), Pat("true")),
			),
			RHS: Pat(OpTranspose,
				Pat(OpTileMMAView,
					Pat(OpMakeTensorView, Var("?b")),
					Pat(OpMakeTensorView, Var("?a"), Pat(":transpose"), Pat("true")),
				),
			),
		},
		//    When B is stored [K,N]:(N,1) (:transpose false), both B^T and A^T
		//    transpose in registers and C^T transposes on store.
		{
			Name: "swap_ab_tile_mma_view_kn",
			LHS: Pat(OpTileMMAView,
				Pat(OpMakeTensorView, Var("?a")),
				Pat(OpMakeTensorView, Var("?b"), Pat(":transpose"), Pat("false")),
			),
			RHS: Pat(OpTranspose,
				Pat(OpTileMMAView,
					Pat(OpMakeTensorView, Var("?b"), Pat(":transpose"), Pat("true")),
					Pat(OpMakeTensorView, Var("?a"), Pat(":transpose"), Pat("true")),
				),
			),
		},
	}
}
