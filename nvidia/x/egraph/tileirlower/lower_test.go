package tileirlower

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

func TestLower(t *testing.T) {
	tests := []struct {
		k       cudalower.RowKernel
		wantOps []string
	}{
		{rmsNormKernel("rmsnorm_f32", 64, 1e-5), []string{"make_token", "get_tile_block_id", "iota", "load_ptr_tko", "reduce", "yield", "mulf", "rsqrt", "store_ptr_tko", "return"}},
		{residualRMSNormKernel("residual_rmsnorm_f32", 64, 1e-5), []string{"make_token", "load_ptr_tko", "addf", "reduce", "mulf", "store_ptr_tko", "return"}},
		{swiGLUKernel("swiglu_f32", 64), []string{"make_token", "load_ptr_tko", "negf", "exp", "divf", "mulf", "store_ptr_tko", "return"}},
	}
	for _, tc := range tests {
		t.Run(tc.k.Name, func(t *testing.T) {
			mod, err := Lower(cudalower.PlanKernel{Row: &tc.k})
			if err != nil {
				t.Fatal(err)
			}
			if len(mod.Functions) != 1 || mod.Functions[0].Name != tc.k.Name || !mod.Functions[0].Entry {
				t.Fatalf("want one entry function %s, got %d functions", tc.k.Name, len(mod.Functions))
			}
			text := mod.String()
			for _, op := range tc.wantOps {
				if !strings.Contains(text, "cuda_tile."+op) {
					t.Errorf("no cuda_tile.%s in:\n%s", op, text)
				}
			}
			parsed, err := tileir.ParseString(text)
			if err != nil {
				t.Fatalf("parse: %v\n%s", err, text)
			}
			want, err := mod.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			got, err := parsed.EncodeBytecode()
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Errorf("bytecode differs after print and parse (%d vs %d bytes)", len(got), len(want))
			}
		})
	}
}

func TestLowerRefuses(t *testing.T) {
	row := func(f func(*cudalower.RowKernel)) cudalower.PlanKernel {
		k := rmsNormKernel("norm", 256, 1e-5)
		f(&k)
		return cudalower.PlanKernel{Row: &k}
	}
	tile := cudalower.TileGEMM{Name: "g", N: 64, K: 64, BM: 64, BN: 64, Stages: 2, Weight: cudalower.WeightBF16, Out: cudalower.F32}
	skinny := cudalower.SkinnyGEMM{Name: "s", N: 64, K: 64, MaxM: 4, Weight: cudalower.WeightBF16, Out: cudalower.F32}
	tests := []struct {
		name  string
		k     cudalower.PlanKernel
		field string
	}{
		{"cluster", row(func(k *cudalower.RowKernel) { k.Cluster = true }), "RowKernel.Cluster"},
		{"slots", row(func(k *cudalower.RowKernel) {
			k.Slots = 2
			k.SlotIDs = "ids"
			k.Inputs = append(k.Inputs, cudalower.RowTensor{Name: "ids", DType: cudalower.I32, Kind: cudalower.RowScalar})
		}), "RowKernel.Slots"},
		{"bf16 output", row(func(k *cudalower.RowKernel) { k.Outputs[0].DType = cudalower.BF16 }), "RowTensor.DType"},
		{"group", row(func(k *cudalower.RowKernel) { k.Inputs[0].Group = 2 }), "RowTensor.Group"},
		{"row stride", row(func(k *cudalower.RowKernel) { k.Inputs[0].RowStride = 512 }), "RowTensor.RowStride"},
		{"padded", row(func(k *cudalower.RowKernel) { k.Inputs[0].Padded = 100 }), "RowTensor.Padded"},
		{"index", row(func(k *cudalower.RowKernel) { k.Outputs[0].Index = "idx" }), "RowTensor.Index"},
		{"tile gemm", cudalower.PlanKernel{Tile: &tile}, "PlanKernel.Tile"},
		{"skinny gemm", cudalower.PlanKernel{GEMM: &skinny}, "PlanKernel.GEMM"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Lower(tt.k)
			var ue *UnsupportedError
			if !errors.As(err, &ue) || ue.Field != tt.field {
				t.Fatalf("Lower = %v, want UnsupportedError for %s", err, tt.field)
			}
		})
	}
	if _, err := Lower(cudalower.PlanKernel{}); err == nil || errors.Is(err, ErrUnsupported) {
		t.Errorf("Lower(empty) = %v, want a non-ErrUnsupported error", err)
	}
}

func TestLowerPlan(t *testing.T) {
	norm := rmsNormKernel("step0_rmsnorm", 64, 1e-5)
	glu := swiGLUKernel("step1_swiglu", 64)
	plan := &cudalower.Plan{Name: "rmsnorm_swiglu", Kernels: []cudalower.PlanKernel{{Row: &norm}, {Row: &glu}}}
	mods, err := LowerPlan(plan)
	if err != nil {
		t.Fatal(err)
	}
	if len(mods) != 2 || mods[0].Functions[0].Name != norm.Name || mods[1].Functions[0].Name != glu.Name {
		t.Fatalf("got %d modules, want modules for %s and %s in order", len(mods), norm.Name, glu.Name)
	}

	// A plan compiled from an egraph term has a GEMM, which has no lowering.
	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.BF16, 4, 256)
	w := b.Input("w", cudalower.BF16, 64, 256)
	nw := b.Input("norm_w", cudalower.F32, 64)
	mm := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(cudalower.MustLambda("(mul $0 $0)"), mm))
	normed := b.Map(cudalower.MustLambda("(mul (mul $0 (rsqrt (add (div $1 64) 1e-5))) $2)"), mm, ss, nw)
	expr, err := cudalower.Optimize(b.G, normed)
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := cudalower.Compile(expr, "gemm_norm", cudalower.F32)
	if err != nil {
		t.Fatal(err)
	}
	if mods, err := LowerPlan(compiled); !errors.Is(err, ErrUnsupported) || mods != nil {
		t.Fatalf("LowerPlan(compiled) = %d modules, %v; want nil, ErrUnsupported", len(mods), err)
	}
}

func TestVerify(t *testing.T) {
	ctx := context.Background()
	for _, k := range []cudalower.RowKernel{
		rmsNormKernel("rmsnorm_f32", 64, 1e-5),
		residualRMSNormKernel("residual_rmsnorm_f32", 64, 1e-5),
		swiGLUKernel("swiglu_f32", 64),
	} {
		t.Run(k.Name, func(t *testing.T) {
			rep, err := Verify(ctx, rowKernel(k, 4))
			skipNoCompiler(t, err)
			if err != nil {
				t.Fatal(err)
			}
			if rep.Elements != 4*64 {
				t.Fatalf("compared %d elements, want %d", rep.Elements, 4*64)
			}
		})
	}
	tile := cudalower.TileGEMM{Name: "g", N: 64, K: 64}
	if _, err := Verify(ctx, cudalower.PlanKernel{Tile: &tile, M: 4}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("Verify(GEMM) = %v, want ErrUnsupported", err)
	}
	if _, err := Verify(ctx, rowKernel(rmsNormKernel("norm", 64, 1e-5), 0)); err == nil {
		t.Error("Verify with 0 rows succeeded")
	}
}
