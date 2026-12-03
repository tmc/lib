package egraph_test

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// The Tile IR lowering of normalized projections, and its tests against a
// float64 oracle, are in package tileirlower. These tests cover the CUDA Tile
// C++ that GenerateDeclarativeTile emits.

func normalizedFixture(op string, shape egraph.TileNormalizedProjection) *egraph.Expr {
	names := []string{"x", "norm", "eps", "projection"}
	if strings.HasSuffix(op, "qkv_split") {
		names = []string{"x", "norm", "eps", "query", "key", "value"}
	}
	expr := &egraph.Expr{Op: op, Data: shape}
	for _, n := range names {
		expr.Children = append(expr.Children, egraph.NewLeafNode(n))
	}
	return expr
}

func TestNormalizedProjectionAdmission(t *testing.T) {
	s := egraph.TileNormalizedProjection{M: 2, N: 17, K: 65}
	for _, tc := range []struct {
		name   string
		change func(*egraph.Expr, *egraph.CodegenOptions)
	}{
		{"no shape", func(e *egraph.Expr, _ *egraph.CodegenOptions) { e.Data = nil }},
		{"zero K", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 1, N: 1, K: 0}
		}},
		{"excessive K", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 1024, N: 1, K: 1 << 52}
		}},
		{"grid y limit", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 65536, N: 1, K: 1}
		}},
		{"negative M", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: -1, N: 1, K: 1}
		}},
		{"excessive size", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 1 << 20, N: 2, K: 1}
		}},
		{"dtype", func(_ *egraph.Expr, o *egraph.CodegenOptions) { o.Precision = "f16" }},
		{"non-f32 spec DType", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65, DType: egraph.DTypeBF16}
		}},
		{"non-f32 spec OutputDType", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65, OutputDType: egraph.DTypeE4M3}
		}},
		{"PDLWait unsupported in C++", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65, PDLWait: true}
		}},
		{"PDLTrigger unsupported in C++", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Data = egraph.TileNormalizedProjection{M: 2, N: 17, K: 65, PDLTrigger: true}
		}},
		{"missing operand", func(e *egraph.Expr, _ *egraph.CodegenOptions) { e.Children = e.Children[:3] }},
		{"composite operand", func(e *egraph.Expr, _ *egraph.CodegenOptions) {
			e.Children[0].Children = []*egraph.Expr{{Op: "nested"}}
		}},
		{"literal epsilon", func(e *egraph.Expr, _ *egraph.CodegenOptions) { e.Children[2] = egraph.NewLeafNode(0.1) }},
		{"identifier", func(_ *egraph.Expr, o *egraph.CodegenOptions) { o.KernelName = "bad-name" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			e := normalizedFixture("tile_rmsnorm_proj", s)
			var opts egraph.CodegenOptions
			tc.change(e, &opts)
			if _, err := egraph.GenerateDeclarativeTile(e, opts); err == nil {
				t.Fatal("invalid source contract accepted")
			}
		})
	}
	for _, op := range []string{"tile_rmsnorm_gemv_swiglu", "fused_rmsnorm_swiglu", "tile_rmsnorm_swiglu", "fused_rmsnorm_gemv_swiglu"} {
		e := &egraph.Expr{Op: op}
		if egraph.IsLowerableTileOp(op) {
			t.Fatalf("incomplete composite %s advertised", op)
		}
		if _, err := egraph.GenerateDeclarativeTile(e, egraph.CodegenOptions{}); err == nil || !strings.Contains(err.Error(), "full-row RMS") {
			t.Fatalf("composite diagnostic: %v", err)
		}
	}
}

func TestNormalizedProjectionABISource(t *testing.T) {
	s := egraph.TileNormalizedProjection{M: 3, N: 65, K: 17}
	expr := normalizedFixture("tile_rmsnorm_qkv_split", s)
	source, err := egraph.GenerateDeclarativeTile(expr, egraph.CodegenOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, token := range []string{"ct::rsqrt(", "ct::store_masked(", "ct::bid().y", "ct::select(", "(const float* __restrict__ X, const float* __restrict__ W_norm, const float* __restrict__ W_q, const float* __restrict__ W_k, const float* __restrict__ W_v, float* __restrict__ Out, float eps)", "W_norm +", "W_q +", "W_k +", "W_v +"} {
		if !strings.Contains(source, token) {
			t.Fatalf("source missing %s", token)
		}
	}
	grid, err := s.Grid()
	if err != nil || grid != [3]uint32{5, 3, 1} {
		t.Fatalf("grid %v %v", grid, err)
	}
}

func TestNormalizedProjectionCompositeRefusal(t *testing.T) {
	for _, op := range []string{"tile_swiglu", "fused_swiglu"} {
		norm := egraph.NewNodeExpr("rmsnorm", egraph.NewLeafNode("x"), egraph.NewLeafNode("norm"), egraph.NewLeafNode("eps"))
		for _, input := range []*egraph.Expr{norm, egraph.NewNodeExpr("gemv", norm, egraph.NewLeafNode("projection")), egraph.NewNodeExpr("matmul", norm, egraph.NewLeafNode("projection")), normalizedFixture("tile_rmsnorm_proj", egraph.TileNormalizedProjection{M: 2, N: 17, K: 65})} {
			composite := egraph.NewNodeExpr(op, input, egraph.NewLeafNode("gate"), egraph.NewLeafNode("up"), egraph.NewLeafNode("down"))
			if _, err := egraph.GenerateDeclarativeTile(composite, egraph.CodegenOptions{}); err == nil || !strings.Contains(err.Error(), "full-row RMS") {
				t.Fatalf("composite admission: %v", err)
			}
		}
	}
}
