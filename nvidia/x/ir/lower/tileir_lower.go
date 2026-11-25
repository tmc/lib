package lower

import (
	"errors"
	"fmt"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"slices"
	"strings"
)

// LowerTileIR lowers the kernel set in k to a module with one entry function
// named after it. Only row kernels lower, and only those whose tensors are
// FP32 and whose reductions are sums or maxima. Any other kernel, or a row
// kernel using a feature the lowering does not express, is refused with an
// [*UnsupportedError] naming the cudalower field responsible.
func LowerTileIR(k PlanKernel) (*tileir.Module, error) {
	if k.Row == nil {
		return nil, refuseKind(k)
	}
	if err := checkRow(*k.Row); err != nil {
		return nil, err
	}
	return lowerRow(*k.Row)
}

// LowerPlan lowers every kernel of p with [LowerTileIR]. The result has
// len(p.Kernels) modules, modules[i] lowered from p.Kernels[i]. If any
// kernel is refused, LowerPlan returns nil and an error joining one error
// per refused kernel.
func LowerPlan(p *Plan) ([]*tileir.Module, error) {
	if p == nil {
		return nil, errors.New("tileirlower: nil plan")
	}
	mods := make([]*tileir.Module, len(p.Kernels))
	var errs []error
	for i, k := range p.Kernels {
		mod, err := LowerTileIR(k)
		if err != nil {
			errs = append(errs, fmt.Errorf("kernel %d: %w", i, err))
			continue
		}
		mods[i] = mod
	}
	if len(errs) > 0 {
		return nil, errors.Join(errs...)
	}
	return mods, nil
}

// LowerMegakernel lowers a one-stage megakernel with [LowerTileIR]. It refuses a
// megakernel of more than one stage with an [*UnsupportedError]: the
// ready-slot waits and signals between stages have no Tile IR operations
// here, and a module that kept them only in comments would claim a schedule
// nothing checks.
func LowerMegakernel(m *Megakernel) (*tileir.Module, error) {
	if m == nil {
		return nil, errors.New("tileirlower: nil megakernel")
	}
	if strings.TrimSpace(m.Name) == "" {
		return nil, errors.New("tileirlower: megakernel Name must not be empty")
	}
	switch len(m.Stages) {
	case 0:
		return nil, fmt.Errorf("tileirlower: megakernel %s has no stages", m.Name)
	case 1:
	default:
		return nil, unsupported(m.Name, "Megakernel.Stages", "%d stages; inter-stage barriers have no Tile IR operations", len(m.Stages))
	}
	st := m.Stages[0]
	mod, err := LowerTileIR(st.Kernel)
	if err != nil {
		return nil, fmt.Errorf("megakernel %s stage %s: %w", m.Name, st.Name, err)
	}
	mod.Name = m.Name + "_module"
	return mod, nil
}

// refuseKind returns the error for a k with no row kernel set.
func refuseKind(k PlanKernel) error {
	switch {
	case k.GEMM != nil:
		return unsupported(k.GEMM.Name, "PlanKernel.GEMM", "no Tile IR lowering expresses N, K and the output index in operations")
	case k.Tile != nil:
		return unsupported(k.Tile.Name, "PlanKernel.Tile", "no Tile IR lowering expresses N, K and the output index in operations")
	case k.MMA != nil:
		return unsupported(k.MMA.Name, "PlanKernel.MMA", "skinny MMA GEMM")
	case k.UMMA != nil:
		return unsupported(k.UMMA.Name, "PlanKernel.UMMA", "UMMA GEMM")
	case k.Quant != nil:
		return unsupported(k.Quant.Name, "PlanKernel.Quant", "NVFP4 quantization")
	case k.RoPE != nil:
		return unsupported(k.RoPE.Name, "PlanKernel.RoPE", "QK-norm RoPE KV append")
	case k.Attention != nil:
		return unsupported(k.Attention.Name, "PlanKernel.Attention", "paged attention")
	case k.TopK != nil:
		return unsupported(k.TopK.Name, "PlanKernel.TopK", "row top-k")
	case k.Align != nil:
		return unsupported(k.Align.Name, "PlanKernel.Align", "expert alignment")
	case k.ExpertSum != nil:
		return unsupported(k.ExpertSum.Name, "PlanKernel.ExpertSum", "expert sum")
	}
	return errors.New("tileirlower: plan kernel sets no kernel")
}

// checkRow refuses the row kernels lowerRow cannot express, rather than
// lowering them without the feature. It does not apply cudalower's width rule
// ([RowKernel.Validate]): the lowering masks lanes past D, so any
// D >= 1 lowers, though only widths cudalower accepts can be checked against
// cudalower's CUDA by [VerifyTileIR].
func checkRow(k RowKernel) error {
	switch {
	case k.Name == "":
		return errors.New("tileirlower: row kernel Name must not be empty")
	case k.D < 1:
		return fmt.Errorf("tileirlower: row kernel %s: unsupported width %d", k.Name, k.D)
	case len(k.Outputs) == 0:
		return fmt.Errorf("tileirlower: row kernel %s: no outputs", k.Name)
	case k.Cluster:
		return unsupported(k.Name, "RowKernel.Cluster", "cluster kernels")
	case k.Slots > 0:
		return unsupported(k.Name, "RowKernel.Slots", "slot accumulation")
	}
	buffers := make(map[string]DType)
	for _, t := range append(slices.Clone(k.Inputs), k.Outputs...) {
		dt := t.DType
		if dt == 0 {
			dt = F32
		}
		if prev, ok := buffers[t.BufferName()]; ok && prev != dt {
			return unsupported(k.Name, "RowTensor.DType", "buffer %s used with conflicting dtypes %v and %v", t.BufferName(), prev, dt)
		}
		buffers[t.BufferName()] = dt
		switch {
		case dt != F32 && dt != BF16 && dt != E4M3 && dt != E5M2:
			return unsupported(k.Name, "RowTensor.DType", "%s has dtype %v; only F32, BF16, E4M3 and E5M2 lower", t.Name, t.DType)
		case t.Group > 1:
			return unsupported(k.Name, "RowTensor.Group", "%s groups rows by %d", t.Name, t.Group)
		case t.RowStride != 0 && t.RowStride != k.D:
			return unsupported(k.Name, "RowTensor.RowStride", "%s has row stride %d, not D=%d", t.Name, t.RowStride, k.D)
		case t.Padded > 0:
			return unsupported(k.Name, "RowTensor.Padded", "%s", t.Name)
		case t.Index != "":
			return unsupported(k.Name, "RowTensor.Index", "%s is indexed by %s", t.Name, t.Index)
		}
	}
	for _, o := range k.Outputs {
		if o.Kind != 0 && o.Kind != RowData {
			return unsupported(k.Name, "RowTensor.Kind", "output %s has kind %d; only RowData lowers", o.Name, o.Kind)
		}
	}
	for _, v := range k.Values {
		if v.Reduce != "" && v.Reduce != "sum" && v.Reduce != "max" {
			return unsupported(k.Name, "RowValue.Reduce", "%q", v.Reduce)
		}
	}
	return nil
}
