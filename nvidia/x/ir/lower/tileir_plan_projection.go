package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

func lowerPlanProjection(k PlanKernel) (*tileir.Module, error) {
	spec, err := planProjectionMatmul(k)
	if err != nil {
		return nil, err
	}
	mod, err := LowerMatmul(spec)
	if err != nil {
		return nil, err
	}
	// The matmul entry uses C, A, B. Bind the same x, w, out
	// positions as PlanKernel.Args for these projections.
	params := mod.Functions[0].Params
	params[0], params[1], params[2] = params[1], params[2], params[0]
	return mod, nil
}

func planProjectionMatmul(k PlanKernel) (Matmul, error) {
	var (
		gemmName string
		n, depth int
		out      DType
	)
	switch {
	case k.GEMM != nil:
		g := k.GEMM
		gemmName, n, depth, out = g.Name, g.N, g.K, g.Out
		switch {
		case k.M <= 0 || k.M > g.MaxM:
			return Matmul{}, unsupported(g.Name, "PlanKernel.GEMM", "M=%d is outside 1..%d", k.M, g.MaxM)
		case g.Weight != WeightBF16:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.Weight", "requires BF16 weights")
		case g.X != 0 && g.X != BF16:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.X", "requires BF16 activations")
		case g.GLU || len(g.Extras) != 0 || !identityProjection(g.Epilogue):
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.Epilogue", "requires a plain accumulator store")
		case g.Tail != nil:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.Tail", "fused row tail")
		case g.SplitK < 0 || g.SplitK > 1:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.SplitK", "requires unsplit accumulation")
		case g.Store != StoreWrite:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.Store", "requires overwrite output")
		case g.FaultSkip:
			return Matmul{}, unsupported(g.Name, "SkinnyGEMM.FaultSkip", "fault-skip argument")
		}
		if _, err := g.norm(); err != nil {
			return Matmul{}, err
		}
	case k.Tile != nil:
		g := k.Tile
		gemmName, n, depth, out = g.Name, g.N, g.K, g.Out
		switch {
		case k.M <= 0:
			return Matmul{}, unsupported(g.Name, "PlanKernel.Tile", "M=%d must be positive", k.M)
		case g.Weight != WeightBF16:
			return Matmul{}, unsupported(g.Name, "TileGEMM.Weight", "requires BF16 weights")
		case g.GLU || len(g.Extras) != 0 || !identityProjection(g.Epilogue):
			return Matmul{}, unsupported(g.Name, "TileGEMM.Epilogue", "requires a plain accumulator store")
		case g.Grouped || g.Gather:
			return Matmul{}, unsupported(g.Name, "TileGEMM.Grouped/Gather", "requires dense rows")
		case g.SumSq:
			return Matmul{}, unsupported(g.Name, "TileGEMM.SumSq", "additional output")
		case g.StreamK != 0:
			return Matmul{}, unsupported(g.Name, "TileGEMM.StreamK", "requires a workspace-free projection")
		}
		if _, err := g.norm(); err != nil {
			return Matmul{}, err
		}
	case k.MMA != nil:
		g := k.MMA
		gemmName, n, depth, out = g.Name, g.N, g.K, g.Out
		switch {
		case k.M <= 0 || k.M > g.MaxM:
			return Matmul{}, unsupported(g.Name, "SkinnyMMA.MaxM", "M=%d is outside 1..%d", k.M, g.MaxM)
		case g.GLU || len(g.Extras) != 0 || !identityProjection(g.Epilogue):
			return Matmul{}, unsupported(g.Name, "SkinnyMMA.Epilogue", "requires a plain accumulator store")
		case g.SplitK < 0:
			return Matmul{}, unsupported(g.Name, "SkinnyMMA.SplitK", "requires unsplit accumulation")
		}
		norm, err := g.norm()
		if err != nil {
			return Matmul{}, err
		}
		if norm.SplitK != 1 {
			return Matmul{}, unsupported(g.Name, "SkinnyMMA.SplitK", "requires unsplit accumulation")
		}
	case k.UMMA != nil:
		g := k.UMMA
		gemmName, n, depth, out = g.Name, g.N, g.K, g.Out
		switch {
		case k.M <= 0 || g.MaxM > 0 && k.M > g.MaxM:
			return Matmul{}, unsupported(g.Name, "UMMAGEMM.MaxM", "M=%d is incompatible with MaxM=%d", k.M, g.MaxM)
		case g.Weight != WeightBF16:
			return Matmul{}, unsupported(g.Name, "UMMAGEMM.Weight", "requires BF16 weights")
		case len(g.Extras) != 0 || !identityProjection(g.Epilogue):
			return Matmul{}, unsupported(g.Name, "UMMAGEMM.Epilogue", "requires a plain accumulator store")
		}
		if _, err := g.norm(); err != nil {
			return Matmul{}, err
		}
	default:
		return Matmul{}, fmt.Errorf("tileirlower: plan kernel is not a BF16 projection")
	}
	if k.LoopCarried {
		return Matmul{}, unsupported(gemmName, "PlanKernel.LoopCarried", "requires an independent launch")
	}
	if out != F32 && out != BF16 {
		return Matmul{}, unsupported(gemmName, "Matmul.OutputDType", "requires BF16 or FP32 output")
	}
	scale := egraph.ScaleSpecBF16()
	return Matmul{Name: gemmName, M: k.M, N: n, K: depth, Scale: &scale, OutputDType: out, TransposeB: true}, nil
}

func identityProjection(l Lambda) bool { return l.IsZero() || l.IsIdentity() }
