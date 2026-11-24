package plan

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
)

// A TermProgram holds the e-graph and root term of a transformer decoder layer
// built by [BuildLayerProgram].
type TermProgram struct {
	Builder *cudalower.Builder `json:"-"`
	G       *egraph.EGraph     `json:"-"`
	Root    egraph.Id          `json:"root"`
	Config  ArchConfig         `json:"config"`
	BatchM  int                `json:"batch_m"`
	SeqLen  int                `json:"seq_len"`
	OutType cuda.DType         `json:"out_type"`
	Ops     []LayerOp          `json:"ops,omitempty"`
}

// Optimize saturates p.G and extracts the minimum-cost expression for p.Root.
func (p *TermProgram) Optimize() (*egraph.Expr, error) {
	if p == nil || p.G == nil {
		return nil, fmt.Errorf("optimize term program: nil program")
	}
	return cudalower.Optimize(p.G, p.Root)
}

// Eval saturates p.G and evaluates the extracted layer expression on env.
func (p *TermProgram) Eval(env map[string]cudalower.Value) (cudalower.Value, error) {
	expr, err := p.Optimize()
	if err != nil {
		return cudalower.Value{}, err
	}
	return cudalower.Eval(expr, env)
}

// BuildLayerProgram constructs the complete e-graph [TermProgram] for one
// transformer decoder layer under cfg at batch/token count batchM and sequence
// length seqLen.
func BuildLayerProgram(cfg ArchConfig, batchM, seqLen int) (*TermProgram, error) {
	var err error
	cfg, err = ValidateArchConfig(cfg)
	if err != nil {
		return nil, err
	}
	if batchM <= 0 {
		return nil, fmt.Errorf("build layer program: batchM %d must be positive", batchM)
	}
	if seqLen <= 0 {
		return nil, fmt.Errorf("build layer program: seqLen %d must be positive", seqLen)
	}

	H := cfg.HiddenSize
	hq := cfg.NumAttentionHeads
	hkv := cfg.NumKeyValueHeads
	qDim := hq * cudalower.HeadDim
	eps := cfg.RMSNormEps
	useNVFP4 := cfg.WeightDType == cuda.E2M1 && H >= 64 && H%16 == 0

	b := cudalower.NewBuilder()
	addWeight2D := func(name string, n, k int) egraph.Id {
		if useNVFP4 && k >= 64 && k%16 == 0 {
			return b.NVFP4(b.Input(name+"_q", cudalower.U8, n, k/2), b.Input(name+"_sf", cudalower.U8, n, k/16), b.Input(name+"_gs", cudalower.F32, 1))
		}
		return b.Input(name, cudalower.BF16, n, k)
	}
	addWeight3D := func(name string, local, n, k int) egraph.Id {
		if useNVFP4 && k >= 64 && k%16 == 0 {
			return b.NVFP4(b.Input(name+"_q", cudalower.U8, local, n, k/2), b.Input(name+"_sf", cudalower.U8, local, n, k/16), b.Input(name+"_gs", cudalower.F32, local))
		}
		return b.Input(name, cudalower.BF16, local, n, k)
	}

	x := b.Input("x", cudalower.BF16, batchM, H)
	attnNormW := b.Input("attn_norm_w", cudalower.BF16, H)
	norm1 := b.Cast(cudalower.BF16, b.RMSNorm(x, attnNormW, H, eps))

	wQ := addWeight2D("wq", qDim, H)
	qProj := b.MatMul(norm1, wQ)
	if cfg.QKNorm {
		qProj = b.RMSNorm(qProj, b.Input("qk_norm_w", cudalower.BF16, qDim), qDim, eps)
	}
	qDType := cudalower.BF16
	if cfg.KVDType == cuda.E4M3 && cfg.WeightDType == cuda.E4M3 {
		qDType = cudalower.E4M3
	}
	q := b.Cast(qDType, qProj)

	const pageSize = 16
	maxPages := max((seqLen+pageSize-1)/pageSize, 1)
	cacheRows := batchM * maxPages * pageSize
	kCache := b.Input("k_cache", cudalower.U8, cacheRows, hkv, cudalower.HeadDim)
	vCache := b.Input("v_cache", cudalower.U8, cacheRows, hkv, cudalower.HeadDim)
	pageTable := b.Input("page_table", cudalower.I32, batchM, maxPages)
	seqLens := b.Input("seqlens", cudalower.I32, batchM)
	kScale := b.Input("k_scale", cudalower.F32, 1)
	vScale := b.Input("v_scale", cudalower.F32, 1)

	attnCfg := cudalower.PagedAttention{Hq: hq, Hkv: hkv, QLen: 1, Page: pageSize, Q: qDType, Chunk: 64}
	var attn egraph.Id
	if cfg.AttentionGate {
		gate := b.Cast(cudalower.BF16, b.MatMul(norm1, addWeight2D("w_attn_gate", qDim, H)))
		attn = b.AttentionWithGate(attnCfg, q, kCache, vCache, pageTable, seqLens, kScale, vScale, gate, eps)
	} else {
		attn = b.PagedAttention(attnCfg, q, kCache, vCache, pageTable, seqLens, kScale, vScale)
	}
	attnBF16 := b.Cast(cudalower.BF16, attn)

	oProj := b.MatMul(attnBF16, addWeight2D("wo", H, qDim))
	h1 := b.Map(cudalower.MustLambda("(add $0 $1)"), oProj, x)
	norm2 := b.Cast(cudalower.BF16, b.RMSNorm(h1, b.Input("ffn_norm_w", cudalower.BF16, H), H, eps))

	var mlpOut egraph.Id
	if cfg.IsMoE() {
		experts := min(max(32, ((cfg.NumExperts+31)/32)*32), 1024)
		local := min(max(cfg.NumLocalExperts, 1), min(32, experts))
		kRoutes := min(max(cfg.NumExpertsPerTok, 1), min(16, experts))
		moeI := cfg.MoEIntermediateSize
		logits := b.Input("router_logits", cudalower.F32, batchM, experts)
		bias := b.Input("router_bias", cudalower.F32, experts)
		localStart := b.Input("local_start", cudalower.I32, 1)
		w13 := addWeight3D("w13", local, 2*moeI, H)
		w2 := addWeight3D("w2", local, H, moeI)
		postExpertW := b.Input("post_expert_w", cudalower.BF16, H)
		routeCfg := cudalower.RowTopK{
			D: experts, K: kRoutes, X: cudalower.F32, Bias: cudalower.F32,
			Score: cudalower.MustLambda("(sigmoid $0)"), Key: cudalower.MustLambda("(add $0 $1)"),
			Normalize: true, Eps: 1e-15, Scale: 1,
		}
		alignCfg := cudalower.ExpertAlign{K: kRoutes, Experts: experts, Local: local, Warps: 4}
		mlpOut = b.MoEChain(routeCfg, alignCfg, norm2, logits, bias, localStart, w13, w2, postExpertW, 1e-8)
	} else {
		I := cfg.IntermediateSize
		gateUp := b.MatMul(norm2, addWeight2D("w_gate_up", 2*I, H))
		mlpOut = b.MatMul(b.SwiGLU(gateUp), addWeight2D("w_down", H, I))
	}

	root := b.ResidualRMSNorm(mlpOut, h1, b.Input("post_norm_w", cudalower.BF16, H), H, eps)
	return &TermProgram{
		Builder: b,
		G:       b.G,
		Root:    root,
		Config:  cfg,
		BatchM:  batchM,
		SeqLen:  seqLen,
		OutType: cuda.BF16,
		Ops:     buildLayerOps(cfg, batchM, seqLen),
	}, nil
}

// A CompiledLayer holds the optimized [cudalower.Plan], per-step [CostEstimate]
// breakdown, execution mode, and emitted CUDA / Megakernel / TVM-FFI sources
// for one transformer decoder layer.
type CompiledLayer struct {
	Config           ArchConfig             `json:"config"`
	BatchM           int                    `json:"batch_m"`
	SeqLen           int                    `json:"seq_len"`
	Device           string                 `json:"device"`
	Mode             string                 `json:"mode"`
	ExecutionMode    string                 `json:"execution_mode"`
	Plan             *cudalower.Plan        `json:"plan"`
	Estimates        []CostEstimate         `json:"estimates"`
	TotalNs          float64                `json:"total_ns"`
	CUDASource       string                 `json:"cuda_source,omitempty"`
	MegakernelSource string                 `json:"megakernel_source,omitempty"`
	TVMFFISource     string                 `json:"tvmffi_source,omitempty"`
	Megakernels      []cudalower.Megakernel `json:"-"`
}

// CompileWithCost saturates p.G, lowers the optimal expression to a
// [cudalower.Plan] named "layer", selects hardware schedules for device, and
// returns the plan and its per-step [CostEstimate] slice.
func (p *TermProgram) CompileWithCost(device string) (*cudalower.Plan, []CostEstimate, error) {
	return p.compileNamedWithCost("layer", device)
}

func (p *TermProgram) compileNamedWithCost(name, device string) (*cudalower.Plan, []CostEstimate, error) {
	if p == nil || p.G == nil {
		return nil, nil, fmt.Errorf("compile term program: nil program")
	}
	costCfg, err := (cudalower.CostConfig{Device: device, MaxKeys: p.SeqLen}).Norm()
	if err != nil {
		return nil, nil, err
	}
	return p.compileCost(name, costCfg)
}

// compileCost lowers the optimal expression of p and selects and prices
// its schedules under costCfg, a normalized cost config.
func (p *TermProgram) compileCost(name string, costCfg cudalower.CostConfig) (*cudalower.Plan, []CostEstimate, error) {
	expr, err := p.Optimize()
	if err != nil {
		return nil, nil, err
	}
	outType := cudalower.DType(p.OutType)
	if outType == 0 {
		outType = cudalower.BF16
	}
	plan, err := compileArchExpr(expr, name, outType, p.BatchM, costCfg.SMs)
	if err != nil {
		return nil, nil, err
	}
	if err := selectArchSchedules(plan, p.Config, p.BatchM, costCfg); err != nil {
		return nil, nil, err
	}
	est, err := estimatePlanSteps(plan, costCfg)
	if err != nil {
		return nil, nil, err
	}
	return plan, est, nil
}

// compileArchExpr lowers expr. A gemm of at most 16 rows that Compile
// cannot lower as a skinny gemm is lowered at 32 rows and rescaled into
// one, which chooses its rows per block from sms, the device's
// multiprocessor count (0 if unknown).
func compileArchExpr(expr *egraph.Expr, name string, out cudalower.DType, batchM, sms int) (*cudalower.Plan, error) {
	plan, err := cudalower.Compile(expr, name, out)
	if err == nil {
		return plan, nil
	}
	if batchM > 16 || !strings.Contains(err.Error(), "skinny gemm") {
		return nil, err
	}
	const inflatedM = 32
	inflated := rescaleExprBatch(expr, batchM, inflatedM, make(map[*egraph.Expr]*egraph.Expr))
	plan, err = cudalower.Compile(inflated, name, out)
	if err != nil {
		return nil, err
	}
	rescalePlanBatch(plan, inflatedM, batchM, sms)
	return plan, nil
}

func isBatchInputTensor(name string) bool {
	switch name {
	case "x", "page_table", "seqlens", "router_logits", "k_cache", "v_cache":
		return true
	default:
		return false
	}
}

func rescaleExprBatch(e *egraph.Expr, fromM, toM int, memo map[*egraph.Expr]*egraph.Expr) *egraph.Expr {
	if e == nil {
		return nil
	}
	if c, ok := memo[e]; ok {
		return c
	}
	cp := *e
	if t, ok := cp.Data.(cudalower.Tensor); ok {
		t.Shape = slices.Clone(t.Shape)
		if isBatchInputTensor(t.Name) {
			if (t.Name == "k_cache" || t.Name == "v_cache") && len(t.Shape) >= 2 && t.Shape[0]%fromM == 0 {
				t.Shape[0] = (t.Shape[0] / fromM) * toM
			} else if len(t.Shape) >= 1 && t.Shape[0] == fromM {
				t.Shape[0] = toM
			}
		}
		cp.Data = t
	} else if d, ok := cp.Data.(cudalower.Dims); ok {
		d.Shape = slices.Clone(d.Shape)
		if len(d.Shape) >= 2 && d.Shape[0] == fromM {
			d.Shape[0] = toM
		}
		cp.Data = d
	}
	if len(e.Children) > 0 {
		cp.Children = make([]*egraph.Expr, len(e.Children))
		for i, ch := range e.Children {
			cp.Children[i] = rescaleExprBatch(ch, fromM, toM, memo)
		}
	}
	memo[e] = &cp
	return &cp
}

func rescalePlanBatch(p *cudalower.Plan, fromM, toM, sms int) {
	for i := range p.Inputs {
		t := &p.Inputs[i]
		if !isBatchInputTensor(t.Name) {
			continue
		}
		if (t.Name == "k_cache" || t.Name == "v_cache") && len(t.Shape) >= 2 && t.Shape[0]%fromM == 0 {
			t.Shape[0] = (t.Shape[0] / fromM) * toM
		} else if len(t.Shape) >= 1 && t.Shape[0] == fromM {
			t.Shape[0] = toM
		}
	}
	for i := range p.Temps {
		if len(p.Temps[i].Shape) >= 2 && p.Temps[i].Shape[0]%fromM == 0 {
			p.Temps[i].Shape[0] = (p.Temps[i].Shape[0] / fromM) * toM
		}
	}
	if len(p.Output.Shape) >= 2 && p.Output.Shape[0]%fromM == 0 {
		p.Output.Shape[0] = (p.Output.Shape[0] / fromM) * toM
	}
	for i := range p.Outputs {
		if len(p.Outputs[i].Shape) >= 2 && p.Outputs[i].Shape[0]%fromM == 0 {
			p.Outputs[i].Shape[0] = (p.Outputs[i].Shape[0] / fromM) * toM
		}
	}
	for i := range p.Kernels {
		k := &p.Kernels[i]
		switch {
		case k.Tile != nil:
			if k.M%fromM == 0 {
				k.M = (k.M / fromM) * toM
			}
			if k.MaxRows%fromM == 0 {
				k.MaxRows = (k.MaxRows / fromM) * toM
			}
			if !k.Tile.Grouped && !k.Tile.GLU && !k.Tile.SumSq && k.M <= 16 {
				sg := cudalower.SkinnyGEMM{
					Name: k.Tile.Name, N: k.Tile.N, K: k.Tile.K, MaxM: k.M,
					Weight: k.Tile.Weight, Out: k.Tile.Out, Epilogue: k.Tile.Epilogue, Extras: k.Tile.Extras,
					SMs: sms,
				}
				if normed, err := sg.Norm(); err == nil {
					k.GEMM = &normed
					k.Tile = nil
				}
			}
		case k.Row != nil, k.TopK != nil, k.Align != nil, k.ExpertSum != nil:
			if k.Rows%fromM == 0 {
				k.Rows = (k.Rows / fromM) * toM
			}
		case k.Attention != nil:
			if k.Batch%fromM == 0 {
				k.Batch = (k.Batch / fromM) * toM
			}
			wsBytes := max(k.Attention.WorkspaceBytes(max(k.Batch, 1), k.MaxKeys), 64)
			if len(k.Args) > 0 {
				wsName := k.Args[len(k.Args)-1]
				for j := range p.Temps {
					if p.Temps[j].Name == wsName {
						p.Temps[j].Shape = []int{wsBytes}
					}
				}
			}
		}
	}
}

func selectArchSchedules(p *cudalower.Plan, archCfg ArchConfig, batchM int, costCfg cudalower.CostConfig) error {
	if err := p.SelectSchedules(costCfg); err != nil {
		return err
	}
	hopperArch := costCfg.IsHopper()
	blackwellArch := costCfg.IsBlackwell()
	for i := range p.Kernels {
		k := &p.Kernels[i]
		if k.Tile == nil {
			continue
		}
		t := *k.Tile
		switch {
		case blackwellArch && t.Weight == cudalower.WeightNVFP4:
			cand := t
			cand.WGMMA, cand.Swizzle128B, cand.Repacked, cand.WarpSpecialized = false, false, false, false
			cand.DequantWords, cand.BlackwellFP4 = 0, true
			if k.M >= 64 || batchM >= 64 {
				cand.GroupM = 8
			}
			if normed, err := cand.Norm(); err == nil {
				*k.Tile = normed
			}
		case hopperArch && t.Weight == cudalower.WeightNVFP4:
			cand := t
			cand.BlackwellFP4, cand.BM, cand.BN = false, 128, 128
			cand.WGMMA, cand.Swizzle128B, cand.Repacked = true, true, true
			cand.DequantWords, cand.GroupM = 2, 8
			if normed, err := cand.Norm(); err == nil {
				*k.Tile = normed
			} else {
				cand.Repacked, cand.DequantWords = false, 0
				if cand.N%128 != 0 || (cand.GLU && (cand.N/2)%64 != 0) {
					cand.BN = 64
				}
				if normed2, err2 := cand.Norm(); err2 == nil {
					*k.Tile = normed2
				}
			}
		case hopperArch && (k.M >= 64 || batchM >= 64) && t.K >= 64 && t.K%64 == 0 && t.Weight != cudalower.WeightBF16HiLo:
			cand := t
			cand.BM = 128
			if cand.N%128 == 0 && (!cand.GLU || (cand.N/2)%64 == 0) {
				cand.BN = 128
			} else {
				cand.BN = 64
			}
			cand.WGMMA, cand.Swizzle128B, cand.GroupM = true, true, 8
			if batchM >= 64 && !cand.Grouped && cand.Weight == cudalower.WeightBF16 {
				wsCand := cand
				wsCand.WarpSpecialized = true
				if normedWS, err := wsCand.Norm(); err == nil {
					*k.Tile = normedWS
					continue
				}
			}
			if normed, err := cand.Norm(); err == nil {
				*k.Tile = normed
			}
		}
		_ = archCfg
	}
	return nil
}

func estimatePlanSteps(p *cudalower.Plan, costCfg cudalower.CostConfig) ([]CostEstimate, error) {
	normCfg, err := costCfg.Norm()
	if err != nil {
		return nil, fmt.Errorf("cost config: %w", err)
	}
	out := make([]CostEstimate, len(p.Kernels))
	for i, k := range p.Kernels {
		bytes, flops := k.Workload(normCfg)
		name, op, sched := describePlanKernel(k)
		ns, err := k.EstimateStepNs(normCfg)
		if err != nil {
			return nil, fmt.Errorf("estimate %s: %w", name, err)
		}
		out[i] = CostEstimate{Name: name, Op: op, Schedule: sched, Bytes: bytes, FLOPs: flops, EstimatedNs: ns}
	}
	return out, nil
}

func describePlanKernel(k cudalower.PlanKernel) (name, op, sched string) {
	var parts []string
	switch {
	case k.GEMM != nil:
		g := k.GEMM
		name, op = g.Name, "skinny_gemm"
		parts = append(parts, fmt.Sprintf("w=%s", g.Weight))
		if g.Prefetch > 0 {
			parts = append(parts, fmt.Sprintf("prefetch=%d", g.Prefetch))
		}
		if g.BlackwellFP4 {
			parts = append(parts, "blackwell_fp4")
		}
	case k.MMA != nil:
		g := k.MMA
		name, op = g.Name, "skinny_mma"
		parts = append(parts, fmt.Sprintf("tiles=%dx%d", g.Warps, g.Tiles), fmt.Sprintf("split=%d", g.SplitK))
		if g.GLU {
			parts = append(parts, "glu")
		}
	case k.Tile != nil:
		t := k.Tile
		name, op = t.Name, "tile_gemm"
		parts = append(parts, fmt.Sprintf("w=%s", t.Weight), fmt.Sprintf("tile=%dx%d", t.BM, t.BN))
		if t.WGMMA {
			parts = append(parts, "wgmma")
		}
		if t.Swizzle128B {
			parts = append(parts, "swizzle_128b")
		}
		if t.Repacked {
			parts = append(parts, "repacked")
		}
		if t.DequantWords > 0 {
			parts = append(parts, fmt.Sprintf("dequant_words=%d", t.DequantWords))
		}
		if t.WarpSpecialized {
			parts = append(parts, "warp_specialized")
		}
		if t.StreamK > 0 {
			parts = append(parts, fmt.Sprintf("stream_k=%d", t.StreamK))
		}
		if t.BlackwellFP4 {
			parts = append(parts, "blackwell_fp4")
		}
		if t.GroupM > 1 {
			parts = append(parts, fmt.Sprintf("group_m=%d", t.GroupM))
		}
	case k.Row != nil:
		name, op = k.Row.Name, "row_kernel"
		parts = append(parts, fmt.Sprintf("d=%d", k.Row.D))
		if k.Row.Cluster {
			parts = append(parts, "cluster")
		}
	case k.Attention != nil:
		a := k.Attention
		name, op = a.Name, "paged_attention"
		if a.Gate {
			parts = append(parts, "gated")
		}
		if a.WGMMA {
			parts = append(parts, "wgmma")
		}
		if a.Swizzle {
			parts = append(parts, "swizzle")
		}
		if a.TableAhead > 1 {
			parts = append(parts, fmt.Sprintf("table_ahead=%d", a.TableAhead))
		}
		if a.ClusterCombine {
			parts = append(parts, "cluster_combine")
		} else if a.DeviceSplits {
			parts = append(parts, "device_splits")
		}
	case k.TopK != nil:
		name, op = k.TopK.Name, "row_topk"
		parts = append(parts, fmt.Sprintf("d=%d,k=%d", k.TopK.D, k.TopK.K))
	case k.Align != nil:
		name, op = k.Align.Name, "expert_align"
		parts = append(parts, fmt.Sprintf("local=%d,experts=%d", k.Align.Local, k.Align.Experts))
	case k.ExpertSum != nil:
		name, op = k.ExpertSum.Name, "expert_sum"
		parts = append(parts, fmt.Sprintf("width=%d,k=%d", k.ExpertSum.Width, k.ExpertSum.K))
	}
	return name, op, strings.Join(parts, ",")
}

// CompileLayer builds and lowers a transformer decoder layer for cfg at
// (batchM, seqLen) targeting device, selecting hardware-specific schedules,
// execution mode, persistent megakernel sub-plans (when batchM <= 8), CUDA
// source, and TVM-FFI host wrapper headers. device is required; there is
// no default device.
func CompileLayer(cfg ArchConfig, batchM, seqLen int, device string) (*CompiledLayer, error) {
	return compileLayerNamed(cfg, batchM, seqLen, device, "layer")
}

func compileLayerNamed(cfg ArchConfig, batchM, seqLen int, device, planName string) (*CompiledLayer, error) {
	var err error
	cfg, err = ValidateArchConfig(cfg)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(device) == "" {
		return nil, fmt.Errorf("compile layer %s: no device", planName)
	}
	prog, err := BuildLayerProgram(cfg, batchM, seqLen)
	if err != nil {
		return nil, err
	}
	plan, estimates, err := prog.compileNamedWithCost(planName, device)
	if err != nil {
		return nil, err
	}
	return assembleLayer(cfg, batchM, seqLen, device, plan, estimates)
}

// compileLayerCost is compileLayerNamed for a device priced by costCfg,
// a normalized cost config, rather than by its name.
func compileLayerCost(cfg ArchConfig, batchM, seqLen int, planName string, costCfg cudalower.CostConfig) (*CompiledLayer, error) {
	cfg, err := ValidateArchConfig(cfg)
	if err != nil {
		return nil, err
	}
	prog, err := BuildLayerProgram(cfg, batchM, seqLen)
	if err != nil {
		return nil, err
	}
	plan, estimates, err := prog.compileCost(planName, costCfg)
	if err != nil {
		return nil, err
	}
	return assembleLayer(cfg, batchM, seqLen, costCfg.Device, plan, estimates)
}

// assembleLayer emits the sources of a compiled layer plan.
func assembleLayer(cfg ArchConfig, batchM, seqLen int, device string, plan *cudalower.Plan, estimates []CostEstimate) (*CompiledLayer, error) {
	var totalNs float64
	for _, est := range estimates {
		totalNs += est.EstimatedNs
	}
	mode := SelectLayerExecutionMode(batchM)
	var (
		megas   []cudalower.Megakernel
		megaSrc string
	)
	if mode == ModePersistentMegakernel {
		megas, megaSrc = buildLayerMegakernels(plan)
	}
	cudaSrc, err := planCUDASource(plan, megaSrc)
	if err != nil {
		return nil, err
	}
	ffiSrc, err := planTVMFFISource(plan)
	if err != nil {
		return nil, err
	}
	return &CompiledLayer{
		Config: cfg, BatchM: batchM, SeqLen: seqLen, Device: device,
		Mode: mode, ExecutionMode: mode, Plan: plan, Estimates: estimates,
		TotalNs: totalNs, CUDASource: cudaSrc, MegakernelSource: megaSrc,
		TVMFFISource: ffiSrc, Megakernels: megas,
	}, nil
}

func buildLayerMegakernels(p *cudalower.Plan) ([]cudalower.Megakernel, string) {
	if p == nil || len(p.Kernels) < 2 {
		return nil, ""
	}
	tensorByName := make(map[string]cudalower.Tensor)
	for _, t := range p.Inputs {
		tensorByName[t.Name] = t
	}
	for _, t := range p.Temps {
		tensorByName[t.Name] = t
	}
	for _, out := range p.AllOutputs() {
		tensorByName[out.Name] = out
	}
	var segments [][]cudalower.PlanKernel
	var cur []cudalower.PlanKernel
	flush := func() {
		if len(cur) >= 2 {
			segments = append(segments, cur)
		}
		cur = nil
	}
	for _, pk := range p.Kernels {
		if pk.Attention != nil {
			flush()
			continue
		}
		cp := pk
		if cp.Row != nil {
			rk := *cp.Row
			rk.Cluster = false
			cp.Row = &rk
		}
		if cp.Tile != nil {
			tk := *cp.Tile
			tk.WarpSpecialized = false
			cp.Tile = &tk
		}
		cur = append(cur, cp)
	}
	flush()
	var (
		megas []cudalower.Megakernel
		srcs  []string
	)
	for idx, seg := range segments {
		sub := buildSubPlan(fmt.Sprintf("%s_sub%d", p.Name, idx+1), seg, tensorByName)
		m, err := sub.Megakernel(fmt.Sprintf("%s_mega%d", p.Name, idx+1))
		if err != nil {
			continue
		}
		src, err := m.Source()
		if err != nil {
			continue
		}
		megas = append(megas, m)
		srcs = append(srcs, src)
	}
	return megas, strings.Join(srcs, "\n")
}

func buildSubPlan(name string, seg []cudalower.PlanKernel, tensorByName map[string]cudalower.Tensor) *cudalower.Plan {
	produced := make(map[string]bool)
	var inputs, temps []cudalower.Tensor
	seenIn := make(map[string]bool)
	seenTmp := make(map[string]bool)
	for i, pk := range seg {
		outs := kernelOutputNames(pk)
		outSet := make(map[string]bool, len(outs))
		for _, o := range outs {
			outSet[o] = true
		}
		for _, a := range pk.Args {
			if !outSet[a] && !produced[a] && !seenIn[a] {
				if t, ok := tensorByName[a]; ok {
					seenIn[a] = true
					inputs = append(inputs, t)
				}
			}
		}
		for _, o := range outs {
			produced[o] = true
			if i < len(seg)-1 && !seenTmp[o] {
				if t, ok := tensorByName[o]; ok {
					seenTmp[o] = true
					temps = append(temps, t)
				}
			}
		}
	}
	var outTensor cudalower.Tensor
	if lastOuts := kernelOutputNames(seg[len(seg)-1]); len(lastOuts) > 0 {
		outTensor = tensorByName[lastOuts[0]]
		for _, extraOut := range lastOuts[1:] {
			if t, ok := tensorByName[extraOut]; ok && !seenTmp[extraOut] {
				seenTmp[extraOut] = true
				temps = append(temps, t)
			}
		}
	}
	return &cudalower.Plan{Name: name, Inputs: inputs, Temps: temps, Output: outTensor, Kernels: seg}
}

func kernelOutputNames(pk cudalower.PlanKernel) []string {
	switch {
	case pk.GEMM != nil:
		outIdx := len(pk.Args) - 1
		if pk.GEMM.SplitK > 1 {
			outIdx--
		}
		if outIdx >= 0 && outIdx < len(pk.Args) {
			return []string{pk.Args[outIdx]}
		}
	case pk.Tile != nil:
		end := len(pk.Args)
		if pk.Tile.StreamK > 0 {
			end--
		}
		nOut := 1
		if pk.Tile.SumSq {
			nOut = 2
		}
		if end >= nOut {
			return pk.Args[end-nOut : end]
		}
	case pk.Row != nil:
		var outs []string
		for _, o := range pk.Row.Outputs {
			outs = append(outs, o.Name)
		}
		return outs
	case pk.TopK != nil && len(pk.Args) >= 2:
		return pk.Args[len(pk.Args)-2:]
	case pk.Align != nil && len(pk.Args) >= 3:
		return pk.Args[len(pk.Args)-3:]
	case pk.ExpertSum != nil && len(pk.Args) >= 1:
		return []string{pk.Args[len(pk.Args)-1]}
	}
	return nil
}

func planCUDASource(p *cudalower.Plan, megaSrc string) (string, error) {
	src, err := p.Source()
	if err != nil {
		return "", err
	}
	if megaSrc == "" {
		return src, nil
	}
	return src + "\n" + strings.TrimPrefix(megaSrc, cudalower.Prelude+"\n"), nil
}

func planTVMFFISource(p *cudalower.Plan) (string, error) {
	var rows []cudalower.RowKernel
	for _, pk := range p.Kernels {
		if pk.Row != nil {
			rows = append(rows, *pk.Row)
		}
	}
	if len(rows) == 0 {
		return "", fmt.Errorf("plan %s: no row kernels for TVM-FFI export", p.Name)
	}
	return cudalower.SourceTVMFFI(rows...)
}

// A MultiBucketBundle holds per-bucket [CompiledLayer] plans across a set of M
// batch/token buckets and a unified C++ shape dispatcher entry point
// dispatch_layer_m(int M, ...).
type MultiBucketBundle struct {
	Config       ArchConfig             `json:"config"`
	Device       string                 `json:"device"`
	SeqLen       int                    `json:"seq_len"`
	Buckets      []int                  `json:"buckets"`
	Layers       map[int]*CompiledLayer `json:"layers"`
	Ordered      []*CompiledLayer       `json:"ordered,omitempty"`
	DispatchFunc string                 `json:"dispatch_func"`
	CUDASource   string                 `json:"cuda_source,omitempty"`
	TVMFFISource string                 `json:"tvmffi_source,omitempty"`
}

// CompileMultiBucketLayer compiles cfg across multiple M buckets at seqLen on
// device and emits the per-bucket [CompiledLayer] plans alongside a C++
// dispatch_layer_m(int M, ...) shape dispatcher entry point.
func CompileMultiBucketLayer(cfg ArchConfig, buckets []int, seqLen int, device string) (*MultiBucketBundle, error) {
	var err error
	cfg, err = ValidateArchConfig(cfg)
	if err != nil {
		return nil, err
	}
	sorted, err := ValidateBuckets(buckets)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(device) == "" {
		return nil, fmt.Errorf("compile multi-bucket layer: no device")
	}
	layers := make(map[int]*CompiledLayer, len(sorted))
	ordered := make([]*CompiledLayer, 0, len(sorted))
	var allRows []cudalower.RowKernel
	var planSpecs []BucketPlanSpec

	for _, m := range sorted {
		cl, err := compileLayerNamed(cfg, m, seqLen, device, fmt.Sprintf("layer_m%d", m))
		if err != nil {
			return nil, fmt.Errorf("compile bucket M=%d: %w", m, err)
		}
		layers[m] = cl
		ordered = append(ordered, cl)
		for _, pk := range cl.Plan.Kernels {
			if pk.Row != nil {
				allRows = append(allRows, *pk.Row)
			}
		}
		pSrc, err := cl.Plan.Source()
		if err != nil {
			return nil, err
		}
		planSpecs = append(planSpecs, BucketPlanSpec{
			M:          m,
			PlanName:   cl.Plan.Name,
			Mode:       cl.Mode,
			TotalNs:    cl.TotalNs,
			PlanSource: pSrc,
		})
	}

	refPlan := layers[sorted[len(sorted)-1]].Plan
	var params, callArgs []string
	for _, t := range refPlan.Inputs {
		params = append(params, "const "+t.DType.CType()+"* "+t.Name)
		callArgs = append(callArgs, t.Name)
	}
	for _, t := range append(slices.Clone(refPlan.Temps), refPlan.AllOutputs()...) {
		params = append(params, t.DType.CType()+"* "+t.Name)
		callArgs = append(callArgs, t.Name)
	}
	cudaSrc := BuildMultiBucketDispatcherSource(cudalower.Prelude, planSpecs, params, callArgs)
	var ffiSrc string
	if len(allRows) > 0 {
		ffiSrc, err = cudalower.SourceTVMFFI(allRows...)
		if err != nil {
			return nil, err
		}
	}
	return &MultiBucketBundle{
		Config: cfg, Device: device, SeqLen: seqLen, Buckets: sorted,
		Layers: layers, Ordered: ordered, DispatchFunc: "dispatch_layer_m",
		CUDASource: cudaSrc, TVMFFISource: ffiSrc,
	}, nil
}
