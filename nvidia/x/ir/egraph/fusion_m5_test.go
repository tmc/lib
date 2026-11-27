package egraph

import (
	"strings"
	"testing"
)

func TestAddRMSNormSpecDefaultsAndValidation(t *testing.T) {
	def := DefaultAddRMSNormSpec()
	if def.SumPrecision != SumPrecisionBF16 {
		t.Fatalf("default SumPrecision = %q, want %q", def.SumPrecision, SumPrecisionBF16)
	}
	if def.ReductionOrder != ReductionOrderXorShuffle32Strided {
		t.Fatalf("default ReductionOrder = %q, want %q", def.ReductionOrder, ReductionOrderXorShuffle32Strided)
	}
	if err := (AddRMSNormSpec{}).Validate(); err != nil {
		t.Fatalf("zero AddRMSNormSpec Validate() = %v, want nil", err)
	}
	if err := (AddRMSNormSpec{SumPrecision: SumPrecisionFP32, ReductionOrder: ReductionOrderTree}).Validate(); err != nil {
		t.Fatalf("fp32/tree Validate() = %v, want nil", err)
	}
	if err := (AddRMSNormSpec{SumPrecision: "fp16"}).Validate(); err == nil {
		t.Fatal("expected error for unsupported sum_precision")
	}
	if err := (AddRMSNormSpec{ReductionOrder: "warp_scan"}).Validate(); err == nil {
		t.Fatal("expected error for unsupported reduction_order")
	}

	expr, err := NewAddRMSNormExpr(NewLeafNode("x"), NewLeafNode("res"), NewLeafNode("w"), NewLeafNode("1e-6"), AddRMSNormSpec{})
	if err != nil {
		t.Fatalf("NewAddRMSNormExpr: %v", err)
	}
	parsed, err := ParseAddRMSNorm(expr)
	if err != nil {
		t.Fatalf("ParseAddRMSNorm: %v", err)
	}
	if parsed.Spec != def {
		t.Fatalf("parsed Spec = %+v, want %+v", parsed.Spec, def)
	}
}

func TestM5FusionRulesAddRMSNorm(t *testing.T) {
	for _, tc := range []struct {
		name     string
		projOp   string
		wantOp   string
		spec     AddRMSNormSpec
		wantPrec string
	}{
		{
			name:     "default_bf16_qkv",
			projOp:   OpQKVProj,
			wantOp:   OpFusedAddRMSNormQKV,
			spec:     AddRMSNormSpec{}, // defaults to bf16 + xor_shuffle_32_strided
			wantPrec: "bf16",
		},
		{
			name:     "fp32_linear",
			projOp:   OpLinear,
			wantOp:   OpFusedAddRMSNormLinear,
			spec:     AddRMSNormSpec{SumPrecision: SumPrecisionFP32, ReductionOrder: ReductionOrderXorShuffle32Strided},
			wantPrec: "fp32",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := New()
			x := g.Add(NewLeaf("x"))
			res := g.Add(NewLeaf("res"))
			w := g.Add(NewLeaf("w_norm"))
			eps := g.Add(NewLeaf("1e-6"))
			wProj := g.Add(NewLeaf("w_proj"))

			normTup, err := AddAddRMSNorm(g, x, res, w, eps, tc.spec)
			if err != nil {
				t.Fatalf("AddAddRMSNorm: %v", err)
			}
			normOut, err := AddProj(g, normTup, 0)
			if err != nil {
				t.Fatalf("AddProj: %v", err)
			}
			root := g.Add(NewNode(tc.projOp, normOut, wProj))

			Saturate(g, M5FusionRules(), 5)
			best, _, err := ExtractBest(g, root, M5FusionCostModel())
			if err != nil {
				t.Fatalf("ExtractBest: %v", err)
			}
			if best.Op != tc.wantOp {
				t.Fatalf("extracted op = %q (%s), want %q", best.Op, best.String(), tc.wantOp)
			}
			s := best.String()
			if !strings.Contains(s, ":sum_precision "+tc.wantPrec) {
				t.Fatalf("extracted expr %q missing :sum_precision %s", s, tc.wantPrec)
			}
			if !strings.Contains(s, ":reduction_order xor_shuffle_32_strided") {
				t.Fatalf("extracted expr %q missing :reduction_order xor_shuffle_32_strided", s)
			}
		})
	}
}

func TestM5FusionRulesSwiGLU(t *testing.T) {
	t.Run("silu_mul_separate_matmuls", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		wg := g.Add(NewLeaf("w_gate"))
		wu := g.Add(NewLeaf("w_up"))

		gate := g.Add(NewNode("matmul", x, wg))
		up := g.Add(NewNode("matmul", x, wu))
		siluGate := g.Add(NewNode("silu", gate))
		root := g.Add(NewNode("mul", siluGate, up))

		Saturate(g, M5FusionRules(), 5)
		best, _, err := ExtractBest(g, root, M5FusionCostModel())
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != OpFusedGateUpSwiGLU {
			t.Fatalf("extracted op = %q (%s), want %q", best.Op, best.String(), OpFusedGateUpSwiGLU)
		}
	})

	t.Run("paired_slice_view_w1", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		w1 := g.Add(NewLeaf("w1"))

		wg, err := AddSliceView(g, w1, 0, 1920)
		if err != nil {
			t.Fatalf("AddSliceView gate: %v", err)
		}
		wu, err := AddSliceView(g, w1, 1920, 1920)
		if err != nil {
			t.Fatalf("AddSliceView up: %v", err)
		}
		gate := g.Add(NewNode("matmul", x, wg))
		up := g.Add(NewNode("matmul", x, wu))
		root, err := AddSwiGLU(g, gate, up)
		if err != nil {
			t.Fatalf("AddSwiGLU: %v", err)
		}

		Saturate(g, M5FusionRules(), 5)
		best, _, err := ExtractBest(g, root, M5FusionCostModel())
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != OpFusedGateUpSwiGLU {
			t.Fatalf("extracted op = %q (%s), want %q", best.Op, best.String(), OpFusedGateUpSwiGLU)
		}
		if !strings.Contains(best.String(), OpSliceView) {
			t.Fatalf("extracted expr %q lost non-copying slice_view", best.String())
		}
	})

	t.Run("explicit_gate_up_matmul_tuple", func(t *testing.T) {
		g := New()
		x := g.Add(NewLeaf("x"))
		wg := g.Add(NewLeaf("w_gate"))
		wu := g.Add(NewLeaf("w_up"))

		gu, err := AddGateUpMatmul(g, x, wg, wu)
		if err != nil {
			t.Fatalf("AddGateUpMatmul: %v", err)
		}
		p0, err := AddProj(g, gu, 0)
		if err != nil {
			t.Fatalf("AddProj 0: %v", err)
		}
		p1, err := AddProj(g, gu, 1)
		if err != nil {
			t.Fatalf("AddProj 1: %v", err)
		}
		root, err := AddSwiGLU(g, p0, p1)
		if err != nil {
			t.Fatalf("AddSwiGLU: %v", err)
		}

		Saturate(g, M5FusionRules(), 5)
		best, _, err := ExtractBest(g, root, M5FusionCostModel())
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != OpFusedGateUpSwiGLU {
			t.Fatalf("extracted op = %q (%s), want %q", best.Op, best.String(), OpFusedGateUpSwiGLU)
		}
	})
}

func TestM5FusionRulesGroupedMatmul(t *testing.T) {
	for _, tc := range []struct {
		name      string
		layout    string
		spec      ScaleSpec
		wantDT    string
		wantTrans string
	}{
		{
			name:      "bf16_enk_transpose",
			layout:    LayoutMoEENK,
			spec:      ScaleSpecBF16(),
			wantDT:    "bf16",
			wantTrans: "true",
		},
		{
			name:      "mxfp8_ekn_nontranspose",
			layout:    LayoutMoEEKN,
			spec:      ScaleSpecMXFP8(ScaleStorageFlat, ScaleVec1X),
			wantDT:    "mxfp8",
			wantTrans: "false",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			expr, err := NewGroupedMatmulExpr(
				NewLeafNode("x"), NewLeafNode("w"),
				NewLeafNode("offsets"), NewLeafNode("ids"),
				8, tc.spec,
			)
			if err != nil {
				t.Fatalf("NewGroupedMatmulExpr: %v", err)
			}
			parsed, err := ParseGroupedMatmul(expr)
			if err != nil {
				t.Fatalf("ParseGroupedMatmul: %v", err)
			}
			if parsed.NumExperts != 8 || parsed.DTypeTag != tc.wantDT {
				t.Fatalf("parsed = %+v, want E=8 dtype=%s", parsed, tc.wantDT)
			}

			g := New()
			x := g.Add(NewLeaf("x"))
			w := g.Add(NewLeaf("w"))
			wView, err := AddLayoutView(g, w, tc.layout)
			if err != nil {
				t.Fatalf("AddLayoutView: %v", err)
			}
			offsets := g.Add(NewLeaf("expert_offsets"))
			ids := g.Add(NewLeaf("expert_ids"))

			root, err := AddGroupedMatmul(g, x, wView, offsets, ids, 8, tc.spec)
			if err != nil {
				t.Fatalf("AddGroupedMatmul: %v", err)
			}

			Saturate(g, M5FusionRules(), 5)
			best, _, err := ExtractBest(g, root, M5FusionCostModel())
			if err != nil {
				t.Fatalf("ExtractBest: %v", err)
			}
			if best.Op != OpGroupedMatmulLoop {
				t.Fatalf("extracted op = %q (%s), want %q", best.Op, best.String(), OpGroupedMatmulLoop)
			}
			s := best.String()
			if !strings.Contains(s, ":transpose "+tc.wantTrans) {
				t.Fatalf("extracted expr %q missing :transpose %s", s, tc.wantTrans)
			}
			if !strings.Contains(s, ":dtype "+tc.wantDT) {
				t.Fatalf("extracted expr %q missing :dtype %s", s, tc.wantDT)
			}
		})
	}
}
