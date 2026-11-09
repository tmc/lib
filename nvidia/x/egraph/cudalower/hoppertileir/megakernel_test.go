package hoppertileir

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func buildTestCrossLayerMegakernel(t *testing.T, useSkinny bool) *cudalower.Megakernel {
	t.Helper()
	const (
		M = 16
		D = 256
	)

	norm0 := rmsNormKernel("l0_rmsnorm", D, 1e-5)
	var proj0 cudalower.PlanKernel
	if useSkinny {
		sg0 := cudalower.SkinnyGEMM{
			Name:         "l0_proj",
			N:            D,
			K:            D,
			MaxM:         M,
			Weight:       cudalower.WeightBF16,
			X:            cudalower.BF16,
			Out:          cudalower.F32,
			RowsPerBlock: 16,
			Epilogue:     cudalower.MustLambda("(silu $0)"),
		}
		proj0 = cudalower.PlanKernel{
			GEMM: &sg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	} else {
		tg0 := cudalower.TileGEMM{
			Name:     "l0_proj",
			N:        D,
			K:        D,
			BM:       64,
			BN:       64,
			Stages:   2,
			Weight:   cudalower.WeightBF16,
			Out:      cudalower.F32,
			Epilogue: cudalower.MustLambda("(silu $0)"),
		}
		proj0 = cudalower.PlanKernel{
			Tile: &tg0,
			M:    M,
			Args: []string{"l0_norm_bf16", "l0_w", "l0_out"},
		}
	}
	norm0.Outputs[0] = cudalower.RowTensor{
		Name:  "l0_norm_bf16",
		DType: cudalower.BF16,
		Kind:  cudalower.RowData,
		Value: "y",
	}

	layer0 := &cudalower.Plan{
		Name: "layer0",
		Inputs: []cudalower.Tensor{
			{Name: "x_in", DType: cudalower.F32, Shape: []int{M, D}},
			{Name: "l0_norm_w", DType: cudalower.F32, Shape: []int{D}},
			{Name: "l0_w", DType: cudalower.BF16, Shape: []int{D, D}},
		},
		Temps: []cudalower.Tensor{
			{Name: "l0_norm_bf16", DType: cudalower.BF16, Shape: []int{M, D}},
		},
		Output: cudalower.Tensor{Name: "l0_out", DType: cudalower.F32, Shape: []int{M, D}},
		Kernels: []cudalower.PlanKernel{
			{
				Row:  &norm0,
				Rows: M,
				Args: []string{"x_in", "l0_norm_w", "l0_norm_bf16"},
			},
			proj0,
		},
	}

	resNorm1 := residualRMSNormKernel("l1_res_rmsnorm", D, 1e-5)
	resNorm1.Outputs[0] = cudalower.RowTensor{
		Name:  "l1_norm_bf16",
		DType: cudalower.BF16,
		Kind:  cudalower.RowData,
		Value: "y",
	}
	tg1 := cudalower.TileGEMM{
		Name:     "l1_proj",
		N:        D,
		K:        D,
		BM:       64,
		BN:       64,
		Stages:   2,
		Weight:   cudalower.WeightBF16,
		Out:      cudalower.F32,
		Epilogue: cudalower.MustLambda("(add $0 $1)"),
		Extras: []cudalower.Operand{
			{Name: "bias", DType: cudalower.F32, Broadcast: cudalower.PerCol},
		},
	}

	layer1 := &cudalower.Plan{
		Name: "layer1",
		Inputs: []cudalower.Tensor{
			{Name: "l1_x", DType: cudalower.F32, Shape: []int{M, D}},
			{Name: "l1_res", DType: cudalower.F32, Shape: []int{M, D}},
			{Name: "l1_norm_w", DType: cudalower.F32, Shape: []int{D}},
			{Name: "l1_w", DType: cudalower.BF16, Shape: []int{D, D}},
			{Name: "l1_bias", DType: cudalower.F32, Shape: []int{D}},
		},
		Temps: []cudalower.Tensor{
			{Name: "l1_norm_bf16", DType: cudalower.BF16, Shape: []int{M, D}},
		},
		Output: cudalower.Tensor{Name: "l1_out", DType: cudalower.F32, Shape: []int{M, D}},
		Kernels: []cudalower.PlanKernel{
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

	fused, err := cudalower.FuseCrossLayerPlans(layer0, layer1, cudalower.CrossLayerGlue{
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
	if _, err := LowerMegakernel(mega); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("LowerMegakernel = %v, want ErrUnsupported", err)
	}
	if _, err := LowerMegakernel(nil); err == nil {
		t.Error("nil megakernel: no error")
	}

	norm := rmsNormKernel("norm", 256, 1e-5)
	one := &cudalower.Megakernel{Name: "one", Stages: []cudalower.MegaStage{{Name: "norm", Kernel: cudalower.PlanKernel{Row: &norm}}}}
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
