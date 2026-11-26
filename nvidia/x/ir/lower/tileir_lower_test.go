package lower

import (
	"bytes"
	"context"
	"errors"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"strings"
	"testing"
)

func TestLower(t *testing.T) {
	tests := []struct {
		k       RowKernel
		wantOps []string
	}{
		{rmsNormKernel("rmsnorm_f32", 64, 1e-5), []string{"make_token", "get_tile_block_id", "iota", "load_ptr_tko", "reduce", "yield", "mulf", "rsqrt", "store_ptr_tko", "return"}},
		{residualRMSNormKernel("residual_rmsnorm_f32", 64, 1e-5), []string{"make_token", "load_ptr_tko", "addf", "reduce", "mulf", "store_ptr_tko", "return"}},
		{swiGLUKernel("swiglu_f32", 64), []string{"make_token", "load_ptr_tko", "negf", "exp", "divf", "mulf", "store_ptr_tko", "return"}},
	}
	for _, tc := range tests {
		t.Run(tc.k.Name, func(t *testing.T) {
			mod, err := LowerTileIR(PlanKernel{Row: &tc.k})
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
	row := func(f func(*RowKernel)) PlanKernel {
		k := rmsNormKernel("norm", 256, 1e-5)
		f(&k)
		return PlanKernel{Row: &k}
	}
	tile := TileGEMM{Name: "g", N: 64, K: 64, BM: 64, BN: 64, Stages: 2, Weight: WeightBF16, Out: F32}
	skinny := SkinnyGEMM{Name: "s", N: 64, K: 64, MaxM: 4, Weight: WeightBF16, Out: F32}
	tests := []struct {
		name  string
		k     PlanKernel
		field string
	}{
		{"cluster", row(func(k *RowKernel) { k.Cluster = true }), "RowKernel.Cluster"},
		{"slots", row(func(k *RowKernel) {
			k.Slots = 2
			k.SlotIDs = "ids"
			k.Inputs = append(k.Inputs, RowTensor{Name: "ids", DType: I32, Kind: RowScalar})
		}), "RowKernel.Slots"},
		{"e2m1 output", row(func(k *RowKernel) { k.Outputs[0].DType = E2M1 }), "RowTensor.DType"},
		{"group", row(func(k *RowKernel) { k.Inputs[0].Group = 2 }), "RowTensor.Group"},
		{"row stride", row(func(k *RowKernel) { k.Inputs[0].RowStride = 512 }), "RowTensor.RowStride"},
		{"padded", row(func(k *RowKernel) { k.Inputs[0].Padded = 100 }), "RowTensor.Padded"},
		{"index", row(func(k *RowKernel) { k.Outputs[0].Index = "idx" }), "RowTensor.Index"},
		{"tile gemm", PlanKernel{Tile: &tile}, "PlanKernel.Tile"},
		{"skinny gemm", PlanKernel{GEMM: &skinny}, "PlanKernel.GEMM"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := LowerTileIR(tt.k)
			var ue *UnsupportedError
			if !errors.As(err, &ue) || ue.Field != tt.field {
				t.Fatalf("LowerTileIR = %v, want UnsupportedError for %s", err, tt.field)
			}
		})
	}
	if _, err := LowerTileIR(PlanKernel{}); err == nil || errors.Is(err, ErrTileIRUnsupported) {
		t.Errorf("LowerTileIR(empty) = %v, want a non-ErrTileIRUnsupported error", err)
	}
}

func TestLowerPlan(t *testing.T) {
	norm := rmsNormKernel("step0_rmsnorm", 64, 1e-5)
	glu := swiGLUKernel("step1_swiglu", 64)
	plan := &Plan{Name: "rmsnorm_swiglu", Kernels: []PlanKernel{{Row: &norm}, {Row: &glu}}}
	mods, err := LowerPlan(plan)
	if err != nil {
		t.Fatal(err)
	}
	if len(mods) != 2 || mods[0].Functions[0].Name != norm.Name || mods[1].Functions[0].Name != glu.Name {
		t.Fatalf("got %d modules, want modules for %s and %s in order", len(mods), norm.Name, glu.Name)
	}

	// A plan compiled from an egraph term can combine a projection and row work.
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 256)
	w := b.Input("w", BF16, 64, 256)
	nw := b.Input("norm_w", F32, 64)
	mm := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), mm))
	normed := b.Map(MustLambda("(mul (mul $0 (rsqrt (add (div $1 64) 1e-5))) $2)"), mm, ss, nw)
	expr, err := Optimize(b.G, normed)
	if err != nil {
		t.Fatal(err)
	}
	compiled, err := Compile(expr, "gemm_norm", F32)
	if err != nil {
		t.Fatal(err)
	}
	foundGEMM := false
	for _, k := range compiled.Kernels {
		if k.GEMM != nil {
			k.GEMM.FaultSkip = true
			foundGEMM = true
			break
		}
	}
	if !foundGEMM {
		t.Fatal("expected a skinny GEMM")
	}
	mods, err = LowerPlan(compiled)
	var ue *UnsupportedError
	if mods != nil || !errors.As(err, &ue) || ue.Field != "SkinnyGEMM.FaultSkip" {
		t.Fatalf("LowerPlan with unsupported projection = %d modules, %v", len(mods), err)
	}
}

func TestVerify(t *testing.T) {
	ctx := context.Background()
	for _, k := range []RowKernel{
		rmsNormKernel("rmsnorm_f32", 64, 1e-5),
		residualRMSNormKernel("residual_rmsnorm_f32", 64, 1e-5),
		swiGLUKernel("swiglu_f32", 64),
	} {
		t.Run(k.Name, func(t *testing.T) {
			rep, err := VerifyTileIR(ctx, rowKernel(k, 4))
			skipNoCompiler(t, err)
			if err != nil {
				t.Fatal(err)
			}
			if rep.Elements != 4*64 {
				t.Fatalf("compared %d elements, want %d", rep.Elements, 4*64)
			}
		})
	}
	tile := TileGEMM{Name: "g", N: 64, K: 64}
	if _, err := VerifyTileIR(ctx, PlanKernel{Tile: &tile, M: 4}); !errors.Is(err, ErrTileIRUnsupported) {
		t.Errorf("VerifyTileIR(GEMM) = %v, want ErrTileIRUnsupported", err)
	}
	if _, err := VerifyTileIR(ctx, rowKernel(rmsNormKernel("norm", 64, 1e-5), 0)); err == nil {
		t.Error("VerifyTileIR with 0 rows succeeded")
	}
}
