package lower

import (
	"errors"
	"testing"
)

func buildTestCrossLayerMegakernel(t *testing.T, useSkinny bool) *Megakernel {
	t.Helper()
	const (
		M = 16
		D = 256
	)

	norm0 := rmsNormKernel("l0_rmsnorm", D, 1e-5)
	var proj0 PlanKernel
	if useSkinny {
		sg0 := SkinnyGEMM{
			Name:         "l0_proj",
			N:            D,
			K:            D,
			MaxM:         M,
			Weight:       WeightBF16,
			X:            BF16,
			Out:          F32,
			RowsPerBlock: 16,
			Epilogue:     MustLambda("(silu $0)"),
		}
		proj0 = PlanKernel{
			GEMM: &sg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	} else {
		tg0 := TileGEMM{
			Name:     "l0_proj",
			N:        D,
			K:        D,
			BM:       64,
			BN:       64,
			Stages:   2,
			Weight:   WeightBF16,
			Out:      F32,
			Epilogue: MustLambda("(silu $0)"),
		}
		proj0 = PlanKernel{
			Tile: &tg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	}
	norm0.Outputs[0] = RowTensor{
		Name:  "l0_norm_bf16",
		DType: BF16,
		Kind:  RowData,
		Value: "y",
	}

	layer0 := &Plan{
		Name: "layer0",
		Inputs: []Tensor{
			{Name: "x_in", DType: F32, Shape: []int{M, D}},
			{Name: "l0_norm_w", DType: F32, Shape: []int{D}},
			{Name: "l0_w", DType: BF16, Shape: []int{D, D}},
		},
		Temps: []Tensor{
			{Name: "l0_norm_bf16", DType: BF16, Shape: []int{M, D}},
		},
		Output: Tensor{Name: "l0_out", DType: F32, Shape: []int{M, D}},
		Kernels: []PlanKernel{
			{
				Row:  &norm0,
				Rows: M,
				Args: []string{"x_in", "l0_norm_w", "l0_norm_bf16"},
			},
			proj0,
		},
	}

	resNorm1 := residualRMSNormKernel("l1_res_rmsnorm", D, 1e-5)
	resNorm1.Outputs[0] = RowTensor{
		Name:  "l1_norm_bf16",
		DType: BF16,
		Kind:  RowData,
		Value: "y",
	}
	tg1 := TileGEMM{
		Name:     "l1_proj",
		N:        D,
		K:        D,
		BM:       64,
		BN:       64,
		Stages:   2,
		Weight:   WeightBF16,
		Out:      F32,
		Epilogue: MustLambda("(add $0 $1)"),
		Extras: []Operand{
			{Name: "bias", DType: F32, Broadcast: PerCol},
		},
	}

	layer1 := &Plan{
		Name: "layer1",
		Inputs: []Tensor{
			{Name: "l1_x", DType: F32, Shape: []int{M, D}},
			{Name: "l1_res", DType: F32, Shape: []int{M, D}},
			{Name: "l1_norm_w", DType: F32, Shape: []int{D}},
			{Name: "l1_w", DType: BF16, Shape: []int{D, D}},
			{Name: "l1_bias", DType: F32, Shape: []int{D}},
		},
		Temps: []Tensor{
			{Name: "l1_norm_bf16", DType: BF16, Shape: []int{M, D}},
		},
		Output: Tensor{Name: "l1_out", DType: F32, Shape: []int{M, D}},
		Kernels: []PlanKernel{
			{
				Row:  &resNorm1,
				Rows: M,
				Args: []string{"l1_x", "l1_res", "l1_norm_w", "l1_norm_bf16"},
			},
			{
				Tile: &tg1,
				M:    M,
				Args: []string{"l1_norm_bf16", "l1_w", "l1_bias", "l1_out"},
			},
		},
	}

	fused, err := FuseCrossLayerPlans(layer0, layer1, CrossLayerGlue{
		Name:               "cross_l0_l1",
		LayerLPrefix:       "s0_",
		LayerNextPrefix:    "s1_",
		BridgeInput:        "l1_x",
		RetainBridgeOutput: false,
	})
	if err != nil {
		t.Fatalf("FuseCrossLayerPlans failed: %v", err)
	}
	mega, err := fused.Megakernel("cross_l0_l1_mega")
	if err != nil {
		t.Fatalf("fused.Megakernel failed: %v", err)
	}
	return &mega
}

func TestLowerMegakernel(t *testing.T) {
	mega := buildTestCrossLayerMegakernel(t, false)
	if len(mega.Stages) < 2 {
		t.Fatalf("test megakernel has %d stages", len(mega.Stages))
	}
	if _, err := LowerMegakernel(mega); !errors.Is(err, ErrTileIRUnsupported) {
		t.Fatalf("LowerMegakernel = %v, want ErrTileIRUnsupported", err)
	}
	if _, err := LowerMegakernel(nil); err == nil {
		t.Error("nil megakernel: no error")
	}

	norm := rmsNormKernel("norm", 256, 1e-5)
	one := &Megakernel{Name: "one", Stages: []MegaStage{{Name: "norm", Kernel: PlanKernel{Row: &norm}}}}
	mod, err := LowerMegakernel(one)
	if err != nil {
		t.Fatal(err)
	}
	if len(mod.Comments) != 0 {
		t.Errorf("module has comments %q", mod.Comments)
	}
	if err := mod.CheckOpTable(); err != nil {
		t.Error(err)
	}
}
