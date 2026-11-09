package tilebridge

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/hopper"
)

func buildTestCrossLayerMegakernel(t *testing.T, useSkinny bool) *hopper.Megakernel {
	t.Helper()
	const (
		M = 16
		D = 256
	)

	norm0 := NewHopperRMSNormKernel("l0_rmsnorm", D, 1e-5)
	var proj0 hopper.PlanKernel
	if useSkinny {
		sg0 := hopper.SkinnyGEMM{
			Name:         "l0_proj",
			N:            D,
			K:            D,
			MaxM:         M,
			Weight:       hopper.WeightBF16,
			X:            hopper.BF16,
			Out:          hopper.F32,
			RowsPerBlock: 16,
			Epilogue:     hopper.MustLambda("(silu $0)"),
		}
		proj0 = hopper.PlanKernel{
			GEMM: &sg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	} else {
		tg0 := hopper.TileGEMM{
			Name:     "l0_proj",
			N:        D,
			K:        D,
			BM:       64,
			BN:       64,
			Stages:   2,
			Weight:   hopper.WeightBF16,
			Out:      hopper.F32,
			Epilogue: hopper.MustLambda("(silu $0)"),
		}
		proj0 = hopper.PlanKernel{
			Tile: &tg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	}
	norm0.Outputs[0] = hopper.RowTensor{
		Name:  "l0_norm_bf16",
		DType: hopper.BF16,
		Kind:  hopper.RowData,
		Value: "y",
	}

	layer0 := &hopper.Plan{
		Name: "layer0",
		Inputs: []hopper.Tensor{
			{Name: "x_in", DType: hopper.F32, Shape: []int{M, D}},
			{Name: "l0_norm_w", DType: hopper.F32, Shape: []int{D}},
			{Name: "l0_w", DType: hopper.BF16, Shape: []int{D, D}},
		},
		Temps: []hopper.Tensor{
			{Name: "l0_norm_bf16", DType: hopper.BF16, Shape: []int{M, D}},
		},
		Output: hopper.Tensor{Name: "l0_out", DType: hopper.F32, Shape: []int{M, D}},
		Kernels: []hopper.PlanKernel{
			{
				Row:  &norm0,
				Rows: M,
				Args: []string{"x_in", "l0_norm_w", "l0_norm_bf16"},
			},
			proj0,
		},
	}

	resNorm1 := NewHopperResidualRMSNormKernel("l1_res_rmsnorm", D, 1e-5)
	resNorm1.Outputs[0] = hopper.RowTensor{
		Name:  "l1_norm_bf16",
		DType: hopper.BF16,
		Kind:  hopper.RowData,
		Value: "y",
	}
	tg1 := hopper.TileGEMM{
		Name:     "l1_proj",
		N:        D,
		K:        D,
		BM:       64,
		BN:       64,
		Stages:   2,
		Weight:   hopper.WeightBF16,
		Out:      hopper.F32,
		Epilogue: hopper.MustLambda("(add $0 $1)"),
		Extras: []hopper.Operand{
			{Name: "bias", DType: hopper.F32, Broadcast: hopper.PerCol},
		},
	}

	layer1 := &hopper.Plan{
		Name: "layer1",
		Inputs: []hopper.Tensor{
			{Name: "l1_x", DType: hopper.F32, Shape: []int{M, D}},
			{Name: "l1_res", DType: hopper.F32, Shape: []int{M, D}},
			{Name: "l1_norm_w", DType: hopper.F32, Shape: []int{D}},
			{Name: "l1_w", DType: hopper.BF16, Shape: []int{D, D}},
			{Name: "l1_bias", DType: hopper.F32, Shape: []int{D}},
		},
		Temps: []hopper.Tensor{
			{Name: "l1_norm_bf16", DType: hopper.BF16, Shape: []int{M, D}},
		},
		Output: hopper.Tensor{Name: "l1_out", DType: hopper.F32, Shape: []int{M, D}},
		Kernels: []hopper.PlanKernel{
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

	fused, err := hopper.FuseCrossLayerPlans(layer0, layer1, hopper.CrossLayerGlue{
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

func TestLowerCrossLayerMegakernelRefusesStages(t *testing.T) {
	mega := buildTestCrossLayerMegakernel(t, false)
	if len(mega.Stages) < 2 {
		t.Fatalf("test megakernel has %d stages", len(mega.Stages))
	}
	if _, err := LowerCrossLayerMegakernelToTileIR(mega); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("LowerCrossLayerMegakernelToTileIR = %v, want ErrUnsupported", err)
	}
	if _, err := LowerCrossLayerMegakernelToTileIR(nil); err == nil {
		t.Error("nil megakernel: no error")
	}

	norm := NewHopperRMSNormKernel("norm", 256, 1e-5)
	one := &hopper.Megakernel{Name: "one", Stages: []hopper.MegaStage{{Name: "norm", Kernel: hopper.PlanKernel{Row: &norm}}}}
	mod, err := LowerCrossLayerMegakernelToTileIR(one)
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
