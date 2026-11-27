package egcompilecmd

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// aotSourceReceipt identifies generated sources, rather than compiled or
// qualified kernels. kernelreceipt/v0 is reserved for runtime qualification.
type aotSourceReceipt struct {
	Format     string           `json:"format"`
	Target     string           `json:"target"`
	PlanSHA256 string           `json:"plan_sha256"`
	Variant    string           `json:"variant"`
	Sources    []artifactRecord `json:"sources"`
	Launch     sourceLaunch     `json:"launch"`
	CUDALaunch *sourceLaunch    `json:"cuda_launch,omitempty"`
}

type sourceLaunch struct {
	Entry string  `json:"entry"`
	Grid  *[3]int `json:"grid,omitempty"`
	// Block is left to the Tile IR assembler when not defined by the source.
	Block   *[3]int        `json:"block,omitempty"`
	Args    []sourceArg    `json:"args,omitempty"`
	Buckets []bucketLaunch `json:"buckets,omitempty"`
}

type bucketLaunch struct {
	Rows int    `json:"rows"`
	Grid [3]int `json:"grid"`
}

type sourceArg struct {
	Name string `json:"name"`
	Type string `json:"type"`
}

type packKernel struct {
	plan   variantPlan
	module *tileir.Module
}

func decodePack(facts *graph.Model, cfg *DeployConfig, dev *ResolvedDevice, ek emitKinds) ([]packKernel, error) {
	var pack []packKernel
	bf16 := egraph.ScaleSpecBF16()
	mx := egraph.ScaleSpecMXFP8(egraph.ScaleStorageFlat, egraph.ScaleVec1X)
	scaled := facts.WeightFormat != nil && facts.WeightFormat.Format == "mxfp8"
	add := func(name, kind string, layer, m, n, k int, weight string, grid [3]int, mod *tileir.Module, err error) error {
		if err != nil {
			return fmt.Errorf("lower %s: %w", name, err)
		}
		if len(mod.Functions) != 1 {
			return fmt.Errorf("lower %s: expected one entry", name)
		}
		fn := mod.Functions[0]
		launch := sourceLaunch{Entry: fn.Name, Grid: &grid}
		for _, p := range fn.Params {
			launch.Args = append(launch.Args, sourceArg{p.Name, p.Type})
		}
		pack = append(pack, packKernel{variantPlan{
			Name: name, Kind: kind, Role: "decode", Layer: &layer,
			Shape: &[3]int{m, n, k}, WeightDType: weight, Launch: launch,
		}, mod})
		return nil
	}
	matmul := func(name string, layer, m, n, k int) error {
		if !ek.tileir {
			pack = append(pack, packKernel{plan: variantPlan{
				Name: name, Kind: "matmul", Role: "decode", Layer: &layer,
				Shape: &[3]int{m, n, k}, WeightDType: "bf16",
			}})
			return nil
		}
		mm := lower.Matmul{Name: name, M: m, N: n, K: k, Scale: &bf16, TransposeB: true}
		mod, err := lower.LowerMatmul(mm)
		grid, gridErr := mm.Grid()
		if err == nil {
			err = gridErr
		}
		return add(name, "matmul", layer, m, n, k, "bf16", grid, mod, err)
	}
	type physicalLayer struct {
		index int
		layer graph.Layer
		mtp   bool
	}
	var layers []physicalLayer
	for i, l := range facts.Layers {
		layers = append(layers, physicalLayer{i, l, false})
	}
	h := facts.Hidden
	if facts.MTP != nil {
		for _, m := range cfg.SGLang.CUDAGraphBuckets {
			if err := matmul(fmt.Sprintf("mtp_m%d_input_projection", m), 0, m, h, 2*h); err != nil {
				return nil, err
			}
			v := &pack[len(pack)-1].plan
			v.Layer, v.Role = nil, "mtp"
		}
		for i, l := range facts.MTP.Layers {
			layers = append(layers, physicalLayer{i, l, true})
		}
	}
	type weightScale struct {
		name string
		spec *egraph.ScaleSpec
	}
	scales := []weightScale{{"bf16", &bf16}}
	if scaled {
		scales = append(scales, weightScale{"mxfp8", &mx})
	}
	for _, physical := range layers {
		i, l := physical.index, physical.layer
		q, kv := l.Heads*l.HeadDim, l.KVHeads*l.HeadDim
		for _, m := range cfg.SGLang.CUDAGraphBuckets {
			start := len(pack)
			prefix := fmt.Sprintf("layer_%02d_m%d_", i, m)
			if physical.mtp {
				prefix = "mtp_" + prefix
			}
			for _, p := range []struct {
				name string
				n, k int
			}{
				{"q", q, h}, {"k", kv, h}, {"v", kv, h}, {"qkv", q + 2*kv, h}, {"o", h, q}, {"gate", l.MLP.Intermediate, h}, {"up", l.MLP.Intermediate, h}, {"down", h, l.MLP.Intermediate},
			} {
				if p.k == 0 || p.n == 0 {
					continue
				}
				if err := matmul(prefix+p.name, i, m, p.n, p.k); err != nil {
					return nil, err
				}
			}
			if physical.mtp {
				for i := start; i < len(pack); i++ {
					pack[i].plan.Role = "mtp"
				}
				start = len(pack)
			}
			if !ek.tileir {
				continue
			}
			name := prefix + "add_rmsnorm_qkv"
			spec := lower.FusedAddRMSNormProj{
				Name: name, M: m, N: q + 2*kv, K: h, Eps: float32(l.AttnNorm.Eps), TransposeW: true,
			}
			if l.AttnNorm.DType == "f32" {
				spec.InputDType = lower.F32
				spec.OutputDType = lower.BF16
			}
			fused, err := lower.LowerFusedAddRMSNormProj(spec)
			grid, gridErr := spec.Grid()
			if err == nil {
				err = gridErr
			}
			weight := "bf16"
			if spec.InputDType == lower.F32 {
				weight = "f32"
			}
			if err := add(name, "add_rmsnorm_qkv", i, m, q+2*kv, h, weight, grid, fused, err); err != nil {
				return nil, err
			}
			pack[len(pack)-1].plan.NormWeightOffset = l.AttnNorm.Offset
			if l.MLP.Intermediate != 0 && l.MLP.Activation == graph.ActivationSiLU {
				for _, scale := range scales {
					n := l.MLP.Intermediate
					name := prefix + "gate_up_swiglu_" + scale.name
					spec := lower.FusedGateUpSwiGLU{Name: name, M: m, N: n, K: h, Scale: scale.spec, TransposeW: true}
					mod, err := lower.LowerFusedGateUpSwiGLU(spec)
					grid, gridErr := spec.Grid()
					if err == nil {
						err = gridErr
					}
					if err := add(name, "gate_up_swiglu", i, m, n, h, scale.name, grid, mod, err); err != nil {
						return nil, err
					}
				}
			}
			if experts := l.MLP.Experts; experts != nil {
				for _, scale := range scales {
					name := prefix + "grouped_matmul_" + scale.name
					spec := lower.GroupedMatmul{Name: name, ActiveExperts: experts.Count, N: experts.Intermediate, K: h, Scale: scale.spec, TransposeW: true}
					mod, err := lower.LowerGroupedMatmul(spec)
					grid, gridErr := spec.Grid()
					if err == nil {
						err = gridErr
					}
					if err := add(name, "grouped_matmul", i, m, experts.Intermediate, h, scale.name, grid, mod, err); err != nil {
						return nil, err
					}
				}
			}
			if physical.mtp {
				for i := start; i < len(pack); i++ {
					pack[i].plan.Role = "mtp"
				}
			}
		}
	}
	if ek.tileir && cfg.Parallelism.TP > 1 && dev.Target == "sm_103a" {
		tp := cfg.Parallelism.TP
		if h%tp != 0 {
			return nil, fmt.Errorf("hidden %d is not divisible by TP %d", h, tp)
		}
		group := egraph.RankGroup{Comm: "tp", Gen: 1, Axis: "tp", WorldSize: tp, Rank: 0}
		for _, m := range cfg.SGLang.CUDAGraphBuckets {
			comm := egraph.CommAttr{Group: group, Topology: ncclx.TopologyNVSwitchMulticast, EffectToken: 1, Reduction: "sum", DType: "f32", Count: uint64(m * h), Target: dev.Target, HasMultimem: true, HasGIN: true}
			put := egraph.GINSignalSpec{Group: group, SignalCount: tp, CounterCount: tp, Barrier: 1, SignalValue: 1, Bytes: uint64(m*h) * 4, DType: "f32", EffectToken: 1}
			for _, kind := range []string{"gemm_multimem_epilogue", "multimem_allreduce", "gin_put_signal"} {
				name := fmt.Sprintf("tp_m%d_%s", m, kind)
				mm := lower.Matmul{Name: name, M: m, N: h, K: h / tp, Scale: &bf16, TransposeB: true}
				var a *lower.TPCollectiveArtifact
				var err error
				switch kind {
				case "gemm_multimem_epilogue":
					a, err = lower.LowerGemmMultimemEpilogue(mm, comm)
				case "multimem_allreduce":
					a, err = lower.LowerMultimemAllReduce(name, m, h, 16, 64, lower.F32, comm, false, false)
				case "gin_put_signal":
					a, err = lower.LowerGINPutSignal(mm, put, put)
				}
				if err != nil {
					return nil, fmt.Errorf("lower %s: %w", name, err)
				}
				k, weight := h/tp, "bf16"
				if kind == "multimem_allreduce" {
					k, weight = 0, ""
				}
				if err := add(name, kind, 0, m, h, k, weight, a.Grid, a.Module, nil); err != nil {
					return nil, err
				}
				pack[len(pack)-1].plan.Layer = nil
				pack[len(pack)-1].plan.Collective = &a.Descriptor
			}
		}
	}
	return pack, nil
}

func addPackSources(files map[string][]byte, plan *aotPlan, pack []packKernel, ek emitKinds) error {
	for _, k := range pack {
		v := k.plan
		if ek.cuda && v.Kind == "matmul" {
			source, launch := matmulCUDA(v.Name, *v.Shape)
			v.CUDALaunch = &launch
			v.CUDAPath = "cuda/" + v.Name + ".cu"
			v.CUDASHA256 = sha256Hex([]byte(source))
			files[v.CUDAPath] = []byte(source)
			plan.Artifacts = append(plan.Artifacts, artifactRecord{v.CUDAPath, "cuda", v.Name, v.CUDASHA256, len(source)})
		}
		if ek.tileir {
			source := generatedHeader + k.module.String()
			if !strings.HasSuffix(source, "\n") {
				source += "\n"
			}
			if _, err := tileir.ParseString(source); err != nil {
				return fmt.Errorf("parse %s: %w", v.Name, err)
			}
			v.TileIRPath = "tileir/" + v.Name + ".tileir"
			v.TileIRSHA256 = sha256Hex([]byte(source))
			files[v.TileIRPath] = []byte(source)
			plan.Artifacts = append(plan.Artifacts, artifactRecord{v.TileIRPath, "tileir", v.Name, v.TileIRSHA256, len(source)})
		}
		if v.CUDAPath != "" || v.TileIRPath != "" {
			if !ek.tileir {
				v.Launch = *v.CUDALaunch
				v.CUDALaunch = nil
			}
			plan.Variants = append(plan.Variants, v)
		}
	}
	return nil
}

func stampAOTReceipts(files map[string][]byte, plan *aotPlan) error {
	slices.SortFunc(plan.Variants, func(a, b variantPlan) int { return strings.Compare(a.Name, b.Name) })
	slices.SortFunc(plan.Artifacts, func(a, b artifactRecord) int { return strings.Compare(a.Path, b.Path) })
	for i := range plan.Variants {
		v := &plan.Variants[i]
		v.ReceiptPath = "receipts/" + v.Name + ".kernelreceipt.json"
	}
	// Index only receipt paths in the plan. Putting their digests here would
	// create a hash cycle because each receipt binds these exact plan bytes.
	b, err := json.MarshalIndent(plan, "", "  ")
	if err != nil {
		return err
	}
	files["plan.json"] = append(b, '\n')
	sum := sha256Hex(files["plan.json"])
	byVariant := make(map[string][]artifactRecord)
	for _, a := range plan.Artifacts {
		byVariant[a.Variant] = append(byVariant[a.Variant], a)
	}
	for _, v := range plan.Variants {
		r := aotSourceReceipt{Format: "kernelreceipt/aot-source/v1", Target: plan.Device.Target, PlanSHA256: sum, Variant: v.Name, Launch: v.Launch, CUDALaunch: v.CUDALaunch}
		r.Sources = byVariant[v.Name]
		b, err := json.MarshalIndent(r, "", "  ")
		if err != nil {
			return err
		}
		files[v.ReceiptPath] = append(b, '\n')
	}
	return nil
}

// matmulCUDA emits a reference implementation with the same buffer layout
// as the Tile IR projection. Each thread accumulates one output in FP32.
func matmulCUDA(name string, shape [3]int) (string, sourceLaunch) {
	m, n, k := shape[0], shape[1], shape[2]
	src := fmt.Sprintf(generatedHeader+`#include <cuda_bf16.h>

extern "C" __global__ void %s(const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c) {
    constexpr int N = %d, K = %d;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= N) return;
    float sum = 0;
    for (int i = 0; i < K; ++i) {
        sum = __fmaf_rn(__bfloat162float(a[row * K + i]), __bfloat162float(b[col * K + i]), sum);
    }
    c[row * N + col] = sum;
}
`, name, n, k)
	return src, sourceLaunch{
		Entry: name, Grid: &[3]int{(n + 127) / 128, m, 1}, Block: &[3]int{128, 1, 1},
		Args: []sourceArg{{"a", "bf16*"}, {"b", "bf16*"}, {"c", "f32*"}},
	}
}
