package main

import (
	"testing"

	"github.com/tmc/lib/examples/internal/llamaegraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	tensorparallel "github.com/tmc/lib/nvidia/x/ir/lower"
	stepplan "github.com/tmc/lib/nvidia/x/ir/plan"
)

func TestStepPlanTPDecoderParity(t *testing.T) {
	dims := stepplan.ModelDims{
		Layers:       2,
		Hidden:       2048,
		Intermediate: 8192,
		Heads:        32,
		KVHeads:      8,
		HeadDim:      64,
		Vocab:        128256,
		MaxSeqLen:    4096,
		PageSize:     llamaegraph.PageSize,
		DType:        "bf16",
		Eps:          1e-5,
	}

	cases := []struct {
		cfgID  string
		fusion tensorparallel.Fusion
	}{
		{cfgID: "C12", fusion: tensorparallel.FuseNone},
		{cfgID: "C13", fusion: tensorparallel.FuseReduceAdd},
	}

	for _, tc := range cases {
		plan, err := stepplan.LowerPlan(stepplan.PlanConfig{
			Name:      tc.cfgID,
			ConfigID:  tc.cfgID,
			Model:     dims,
			Schedule:  stepplan.ScheduleSpec{Kind: stepplan.ScheduleMixed, CUDAGraph: false},
			Partition: stepplan.PartitionSpec{TotalSMs: 148, DecodeSMs: 148, PrefillSMs: 148},
			Placement: stepplan.PlacementSpec{Group: "tp2", TP: 2, EP: 1, DP: 1, Ranks: 2, Fusion: tc.fusion},
			Buckets:   []stepplan.BucketKey{{DecodeRows: 1, PromptRows: 0, PaddedRows: 1, OutputRows: 1, SingleRows: 1}},
		})
		if err != nil {
			t.Fatalf("LowerPlan(%s) failed: %v", tc.cfgID, err)
		}
		got := plan.Buckets[0].Kernels
		want, err := referenceTPDecoderOps(dims, 2, tc.fusion)
		if err != nil {
			t.Fatalf("referenceTPDecoderOps(%s) failed: %v", tc.cfgID, err)
		}
		if diffs := stepplan.DiffLaunchOps(got, want); len(diffs) != 0 {
			t.Fatalf("DiffLaunchOps(%s) mismatch: %+v", tc.cfgID, diffs)
		}

		// 1-kernel planted mutant control: mutating 1 kernel name must produce 1 diff.
		mutant := append([]stepplan.LaunchOp(nil), got...)
		mutant[2].Kernel = "MutantTPKernel"
		mDiffs := stepplan.DiffLaunchOps(mutant, want)
		if len(mDiffs) != 1 || mDiffs[0].Index != 2 || mDiffs[0].Field != "Kernel" {
			t.Fatalf("%s planted mutant diffs = %+v, want 1 diff at index 2", tc.cfgID, mDiffs)
		}
	}
}

func referenceTPDecoderOps(dims stepplan.ModelDims, tp int, fusion tensorparallel.Fusion) ([]stepplan.LaunchOp, error) {
	tpPlan, err := tensorparallel.Shard(tensorparallel.Layer{
		Hidden:       dims.Hidden,
		Heads:        dims.Heads,
		KVHeads:      dims.KVHeads,
		HeadDim:      dims.HeadDim,
		Intermediate: dims.Intermediate,
		Eps:          dims.Eps,
		QKVBias:      dims.QKVBias,
		Rows:         1,
		QKVOut:       cudalower.BF16,
		AttnDType:    cudalower.F32,
	}, tensorparallel.Options{TP: tp, Fusion: fusion})
	if err != nil {
		return nil, err
	}

	b := cudalower.NewBuilder()
	x := b.Input("x", cudalower.F32, 1, dims.Hidden)
	norm := b.Cast(cudalower.BF16, b.RMSNorm(x, b.Input("norm", cudalower.F32, dims.Hidden), dims.Hidden, dims.Eps))
	head, err := llamaegraph.Compile("tp_head", b, b.MatMul(norm, b.Input("lm_head", cudalower.BF16, dims.Vocab, dims.Hidden)), cudalower.F32, "")
	if err != nil {
		return nil, err
	}

	local := tpPlan.Local
	b = cudalower.NewBuilder()
	qcast, err := llamaegraph.Compile("tp_qcast", b, b.Cast(cudalower.F32, b.Input("q", cudalower.BF16, 1, local.Heads*dims.HeadDim)), cudalower.F32, "")
	if err != nil {
		return nil, err
	}

	rope := cudalower.QKNormRoPEKVAppend{
		Name:     "tp_rope_kv",
		NumHeads: local.Heads,
		KVHeads:  local.KVHeads,
		HeadDim:  dims.HeadDim,
		PageSize: 1,
		MaxPages: 1,
		DType:    cudalower.BF16,
	}
	rg, rb := rope.Grid(1)
	ropeGrid := [3]uint32{uint32(rg[0]), uint32(rg[1]), uint32(rg[2])}
	ropeBlock := [3]uint32{uint32(rb[0]), uint32(rb[1]), uint32(rb[2])}

	sdpa := cudalower.SM120PagedAttention{
		Name:       "tp_sdpa",
		NumQHeads:  local.Heads,
		NumKVHeads: local.KVHeads,
		HeadDim:    dims.HeadDim,
		PageSize:   llamaegraph.PageSize,
		MaxPages:   (dims.MaxSeqLen + llamaegraph.PageSize - 1) / llamaegraph.PageSize,
		SeqLen:     dims.MaxSeqLen,
		KVFormat:   cudalower.WeightBF16,
		Splits:     dims.AttnSplits,
	}
	sg := sdpa.Grid(1)
	sb := sdpa.Block()
	sdpaGrid := [3]uint32{uint32(sg[0]), uint32(sg[1]), uint32(sg[2])}
	sdpaBlock := [3]uint32{uint32(sb[0]), uint32(sb[1]), uint32(sb[2])}

	fused := fusion == tensorparallel.FuseReduceAdd
	var ops []stepplan.LaunchOp

	appendPlan := func(stage string, layer, rank int, p *cudalower.Plan) error {
		for _, k := range p.Kernels {
			name, err := kernelName(k)
			if err != nil {
				return err
			}
			var g, blk [3]int
			switch {
			case k.GEMM != nil:
				g, blk, err = k.GEMM.Grid()
			case k.Tile != nil:
				g, blk = k.Tile.Grid(k.M, 1)
			case k.MMA != nil:
				g, blk, err = k.MMA.Grid()
			case k.UMMA != nil:
				g, blk = k.UMMA.Grid(k.M)
			case k.Quant != nil:
				g, blk = k.Quant.Grid(k.M)
			default:
				g, blk = k.Row.Grid(k.Rows)
			}
			if err != nil {
				return err
			}
			ops = append(ops, stepplan.LaunchOp{
				Stage:  stage,
				Kernel: name,
				Layer:  layer,
				Rank:   rank,
				Stream: rank,
				Rows:   1,
				Grid:   [3]uint32{uint32(g[0]), uint32(g[1]), uint32(g[2])},
				Block:  [3]uint32{uint32(blk[0]), uint32(blk[1]), uint32(blk[2])},
				DType:  dims.DType,
			})
		}
		return nil
	}

	for r := 0; r < tp; r++ {
		if fused && r > 0 {
			break
		}
		ops = append(ops, stepplan.LaunchOp{
			Stage: "embed", Kernel: embedGatherName, Layer: -1, Rank: r, Stream: r, Rows: 1,
			Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
		})
	}

	for i := 0; i < dims.Layers; i++ {
		if fused {
			ops = append(ops,
				stepplan.LaunchOp{Stage: "memset", Kernel: "memset:h", Layer: i, Rank: 0, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
				stepplan.LaunchOp{Stage: "barrier", Kernel: "rankgroup:barrier", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
			)
		}
		for r := 0; r < tp; r++ {
			rp := tpPlan.Ranks[r]
			if err := appendPlan("attn-in", i, r, rp.AttnIn); err != nil {
				return nil, err
			}
			ops = append(ops, stepplan.LaunchOp{
				Stage: "rope", Kernel: rope.Name, Layer: i, Rank: r, Stream: r, Rows: 1,
				Grid: ropeGrid, Block: ropeBlock, DType: dims.DType,
			})
			if err := appendPlan("qcast", i, r, qcast); err != nil {
				return nil, err
			}
			ops = append(ops, stepplan.LaunchOp{
				Stage: "sdpa", Kernel: sdpa.Name, Layer: i, Rank: r, Stream: r, Rows: 1,
				Grid: sdpaGrid, Block: sdpaBlock, DType: dims.DType,
			})
			if err := appendPlan("oproj", i, r, rp.OProj); err != nil {
				return nil, err
			}
		}
		if fused {
			ops = append(ops, stepplan.LaunchOp{Stage: "barrier", Kernel: "rankgroup:barrier", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType})
		} else {
			ops = append(ops, stepplan.LaunchOp{Stage: "allreduce", Kernel: "allreduce:attn", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{uint32(tp), 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType})
		}
		if fused {
			ops = append(ops,
				stepplan.LaunchOp{Stage: "memset", Kernel: "memset:x", Layer: i, Rank: 0, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
				stepplan.LaunchOp{Stage: "barrier", Kernel: "rankgroup:barrier", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType},
			)
		}
		for r := 0; r < tp; r++ {
			rp := tpPlan.Ranks[r]
			if err := appendPlan("ffn", i, r, rp.FFN); err != nil {
				return nil, err
			}
		}
		if fused {
			ops = append(ops, stepplan.LaunchOp{Stage: "barrier", Kernel: "rankgroup:barrier", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{1, 1, 1}, DType: dims.DType})
		} else {
			ops = append(ops, stepplan.LaunchOp{Stage: "allreduce", Kernel: "allreduce:ffn", Layer: i, Rank: -1, Stream: 0, Rows: 1, Grid: [3]uint32{uint32(tp), 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType})
		}
	}

	if err := appendPlan("head", -1, 0, head); err != nil {
		return nil, err
	}
	ops = append(ops, stepplan.LaunchOp{
		Stage: "argmax", Kernel: "ArgmaxLogits", Layer: -1, Rank: 0, Stream: 0, Rows: 1,
		Grid: [3]uint32{1, 1, 1}, Block: [3]uint32{256, 1, 1}, DType: dims.DType,
	})
	return ops, nil
}
