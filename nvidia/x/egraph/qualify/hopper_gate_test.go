package qualify

import (
	"context"
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func TestQualifyStep(t *testing.T) {
	ctx := context.Background()

	rmsnorm := rmsNormKernel("qualify_rmsnorm_f32", 64, 1e-5)
	skinny := cudalower.SkinnyGEMM{
		Name:     "qualify_skinny_gemm",
		N:        64,
		K:        256,
		MaxM:     4,
		Weight:   cudalower.WeightBF16,
		Out:      cudalower.F32,
		Epilogue: cudalower.Identity,
	}
	tileNVFP4 := cudalower.TileGEMM{
		Name:     "qualify_tile_gemm_wgmma_nvfp4",
		N:        128,
		K:        64,
		BM:       128,
		BN:       128,
		Stages:   2,
		WGMMA:    true,
		Repacked: true,
		Weight:   cudalower.WeightNVFP4,
		Out:      cudalower.F32,
		Epilogue: cudalower.Identity,
	}
	pagedAttn := cudalower.PagedAttention{
		Name:   "qualify_paged_attention",
		Hq:     8,
		Hkv:    2,
		QLen:   1,
		Window: 0,
		Page:   16,
		Q:      cudalower.E4M3,
		Out:    cudalower.F32,
		Chunk:  64,
		Depth:  1,
		Stages: 2,
	}

	tests := []struct {
		name       string
		step       Step
		M, N, K    int
		wantSASS   bool
		wantTileIR bool
	}{
		{
			name:       "RowKernel_RMSNorm",
			step:       Step{Row: &rmsnorm, Rows: 4},
			M:          4,
			N:          64,
			K:          64,
			wantSASS:   false,
			wantTileIR: true,
		},
		{
			name:       "SkinnyGEMM",
			step:       Step{GEMM: &skinny, M: 4},
			M:          4,
			N:          64,
			K:          256,
			wantSASS:   false,
			wantTileIR: false, // GEMMs have no Tile IR lowering
		},
		{
			name:       "TileGEMM_WGMMA_NVFP4",
			step:       Step{Tile: &tileNVFP4, M: 16},
			M:          16,
			N:          128,
			K:          64,
			wantSASS:   true,
			wantTileIR: false, // GEMMs have no Tile IR lowering
		},
		{
			name:       "PagedAttention",
			step:       Step{Attention: &pagedAttn, Batch: 1, MaxKeys: 64, MaxPages: 4},
			M:          1,
			N:          64,
			K:          64,
			wantSASS:   false,
			wantTileIR: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			receipt, err := QualifyStep(ctx, tc.step, tc.M, tc.N, tc.K)
			skipNoCompiler(t, err)
			if err != nil {
				t.Fatalf("QualifyStep(%s) failed: %v", tc.name, err)
			}
			if !receipt.Passed() {
				t.Fatalf("QualifyStep(%s): receipt.Passed() = false: %+v", tc.name, receipt)
			}
			if !receipt.CUDAValid {
				t.Errorf("QualifyStep(%s): CUDAValid = false", tc.name)
			}
			if !receipt.HazardsChecked {
				t.Errorf("QualifyStep(%s): HazardsChecked = false", tc.name)
			}
			if receipt.HazardCount != 0 || len(receipt.Hazards) != 0 {
				t.Errorf("QualifyStep(%s): HazardCount = %d, Hazards = %+v", tc.name, receipt.HazardCount, receipt.Hazards)
			}
			if receipt.SASSEquivVerified != tc.wantSASS {
				t.Errorf("QualifyStep(%s): SASSEquivVerified = %v, want %v", tc.name, receipt.SASSEquivVerified, tc.wantSASS)
			}
			if receipt.TileIRAgreement != tc.wantTileIR {
				t.Errorf("QualifyStep(%s): TileIRAgreement = %v, want %v", tc.name, receipt.TileIRAgreement, tc.wantTileIR)
			}
		})
	}
}

func TestQualifyPlan(t *testing.T) {
	ctx := context.Background()

	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.BF16, 4, 256)
	w := b.Input("w", cudalower.BF16, 64, 256)
	nw := b.Input("norm_w", cudalower.F32, 64)
	mm := b.MatMul(x, w)
	ss := b.ReduceSum(b.Map(cudalower.MustLambda("(mul $0 $0)"), mm))
	normed := b.Map(cudalower.MustLambda("(mul (mul $0 (rsqrt (add (div $1 64) 1e-5))) $2)"), mm, ss, nw)

	expr, err := cudalower.Optimize(b.G, normed)
	if err != nil {
		t.Fatalf("Optimize failed: %v", err)
	}
	plan, err := cudalower.Compile(expr, "qualify_plan", cudalower.F32)
	if err != nil {
		t.Fatalf("Compile failed: %v", err)
	}
	if len(plan.Steps()) < 2 {
		t.Fatalf("expected multi-step plan, got %d steps", len(plan.Steps()))
	}

	receipts, err := QualifyPlan(ctx, plan, 4, 64, 256)
	skipNoCompiler(t, err)
	if err != nil {
		t.Fatalf("QualifyPlan failed: %v", err)
	}
	if len(receipts) != len(plan.Steps()) {
		t.Fatalf("got %d receipts, want %d", len(receipts), len(plan.Steps()))
	}
	for i, r := range receipts {
		if !r.Passed() {
			t.Errorf("step %d (%s): Passed() = false: %+v", i, r.Name, r)
		}
		if r.HazardCount != 0 {
			t.Errorf("step %d (%s): HazardCount = %d, want 0", i, r.Name, r.HazardCount)
		}
		// Only row kernels have a Tile IR lowering to check.
		if want := plan.Steps()[i].Row != nil; r.TileIRAgreement != want {
			t.Errorf("step %d (%s): TileIRAgreement = %v, want %v", i, r.Name, r.TileIRAgreement, want)
		}
	}
}

// rmsNormKernel returns an RMSNorm row kernel of width d:
//
//	out[m, c] = x[m, c] * rsqrt(mean(x[m, :]^2) + eps) * weight[c]
func rmsNormKernel(name string, d int, eps float32) cudalower.RowKernel {
	return cudalower.RowKernel{
		Name: name,
		D:    d,
		Inputs: []cudalower.RowTensor{
			{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "weight", DType: cudalower.F32, Kind: cudalower.ColVector},
		},
		Values: []cudalower.RowValue{
			{Name: "ss", Reduce: "sum", Body: cudalower.MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: cudalower.MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps)), Args: []string{"x", "ss", "weight"}},
		},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
}
