package lower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// PDLHelpers returns the device and host-emulated C++ helpers for Hopper/Blackwell
// Programmatic Dependent Launch (griddepcontrol.launch_dependents and
// griddepcontrol.wait).
func PDLHelpers() string {
	return mega.PDLHelpers()
}

// PDLStageDesc describes one kernel stage in a [PDLPlanSource].
type PDLStageDesc struct {
	Name         string
	Kernel       PlanKernel
	Grid         [3]int
	Block        [3]int
	SharedBytes  int
	WaitStage    uint32   // stage ID waited on before dependent global loads (0 for stage 0)
	TriggerStage uint32   // stage ID triggered after global output stores complete (0 for final stage)
	Args         []string // buffer parameter names in kernel call order
	Outputs      []Tensor // intermediate tensors produced by this stage
}

// PDLPlanSource holds the emitted CUDA source and per-stage launch descriptors
// for a [Plan] lowered to Programmatic Dependent Launch (PDL).
type PDLPlanSource struct {
	Name     string
	Source   string
	Helpers  string
	Kernels  string
	Launcher string
	Inputs   []Tensor
	Temps    []Tensor
	Output   Tensor
	Outputs  []Tensor
	Stages   []PDLStageDesc
}

// CUDA returns the complete CUDA translation unit (Prelude, PDLHelpers, stage
// kernels, and the launch_<name>_pdl host launcher).
func (s *PDLPlanSource) CUDA() (string, error) {
	if s == nil {
		return "", fmt.Errorf("pdl: nil plan source")
	}
	return s.Source, nil
}

// String returns the complete CUDA source.
func (s *PDLPlanSource) String() string {
	if s == nil {
		return ""
	}
	return s.Source
}

// Steps returns the sequential kernel steps of p.
func (p *Plan) Steps() []PlanKernel {
	if p == nil {
		return nil
	}
	return p.Kernels
}

// EmitPDL lowers p into a Programmatic Dependent Launch (PDL) kernel stack and
// host launcher helper launch_<name>_pdl(...) using
// cudaLaunchAttributeProgrammaticStreamSerialization.
//
// Each step i > 0 calls eg_pdl_wait(uint32_t(i)) before its first dependent
// global load from step i-1's intermediate output, and each step
// i < len(p.Kernels)-1 calls eg_pdl_trigger(uint32_t(i+1)) after its global
// output stores complete.
func (p *Plan) EmitPDL(name string) (*PDLPlanSource, error) {
	if p == nil || len(p.Kernels) == 0 {
		return nil, fmt.Errorf("pdl: empty plan")
	}
	if name == "" {
		name = p.Name
	}
	if name == "" {
		name = "plan"
	}
	if !cIdent(name) {
		return nil, fmt.Errorf("pdl: bad name %q", name)
	}

	tensors := make(map[string]Tensor)
	for _, t := range p.Inputs {
		tensors[t.Name] = t
	}
	for _, t := range p.Temps {
		tensors[t.Name] = t
	}
	for _, out := range p.AllOutputs() {
		tensors[out.Name] = out
	}

	usedNames := map[string]bool{
		name:                      true,
		"launch_" + name + "_pdl": true,
	}
	uniqueStageName := func(base string, idx int) string {
		cand := base + "_pdl"
		if !cIdent(cand) || usedNames[cand] {
			cand = fmt.Sprintf("%s_pdl_stage%d", name, idx)
		}
		usedNames[cand] = true
		return cand
	}

	stages := make([]PDLStageDesc, len(p.Kernels))
	var kernBuf strings.Builder
	seenHelpers := make(map[string]bool)

	for i, pk := range p.Kernels {
		var (
			stName   string
			grid     [3]int
			block    [3]int
			smem     int
			outNames []string
			scratch  []string // written arguments that are not outputs
		)
		switch {
		case pk.Attention != nil:
			return nil, fmt.Errorf("pdl %s: stage %d: paged attention stage not supported", name, i)
		case pk.MMA != nil:
			return nil, fmt.Errorf("pdl %s: stage %d: skinny mma stage not supported", name, i)

		case pk.GEMM != nil:
			g := *pk.GEMM
			stName = uniqueStageName(g.Name, i)
			g.Name = stName
			if g.MaxM < pk.M && pk.M <= 16 {
				g.MaxM = pk.M
			}
			normed, err := g.norm()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if pk.M < 1 || pk.M > normed.MaxM {
				return nil, fmt.Errorf("pdl %s: stage %d: M %d outside 1..%d", name, i, pk.M, normed.MaxM)
			}
			grid, block, err = normed.Grid()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			pk.GEMM = &normed
			// The stage's outputs are the arguments it writes, the
			// non-const parameters: out, the split-K workspace, and a fused
			// tail's outputs. A fused tail's counter is written too, but it
			// is the stage's own scratch, zero between launches, and no
			// later stage reads it.
			params := normed.params()
			if len(params) != len(pk.Args) {
				return nil, fmt.Errorf("pdl %s: stage %d: %d skinny gemm args for %d parameters", name, i, len(pk.Args), len(params))
			}
			for j, decl := range params {
				switch {
				case strings.HasPrefix(decl, "const "):
				case paramName(decl) == "tail_count":
					scratch = append(scratch, pk.Args[j])
				default:
					outNames = append(outNames, pk.Args[j])
				}
			}

		case pk.Tile != nil:
			g := *pk.Tile
			stName = uniqueStageName(g.Name, i)
			g.Name = stName
			normed, err := g.norm()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if normed.Grouped {
				rows := pk.MaxRows
				if rows <= 0 {
					rows = pk.M
				}
				if rows <= 0 || pk.Experts <= 0 {
					return nil, fmt.Errorf("pdl %s: stage %d: grouped tile gemm needs positive MaxRows and Experts", name, i)
				}
				grid, block = normed.Grid(rows, pk.Experts)
			} else {
				if pk.M <= 0 {
					return nil, fmt.Errorf("pdl %s: stage %d: tile gemm M %d <= 0", name, i, pk.M)
				}
				grid, block = normed.Grid(pk.M, 1)
			}
			smem = normed.SharedBytes()
			pk.Tile = &normed
			end := len(pk.Args)
			nOut := 1
			if normed.SumSq {
				nOut = 2
			}
			if normed.StreamK > 0 {
				nOut++
			}
			if end < nOut {
				return nil, fmt.Errorf("pdl %s: stage %d: bad tile gemm args %v", name, i, pk.Args)
			}
			outNames = pk.Args[end-nOut : end]

		case pk.Row != nil:
			rk := *pk.Row
			if rk.Cluster {
				return nil, fmt.Errorf("pdl %s: stage %d: cluster row kernel not supported", name, i)
			}
			stName = uniqueStageName(rk.Name, i)
			rk.Name = stName
			if _, err := rk.check(); err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return nil, fmt.Errorf("pdl %s: stage %d: row kernel Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = rk.Grid(pk.Rows)
			if len(pk.Args) == 0 {
				for _, p := range rk.params()[1:] {
					f := strings.Fields(p)
					pk.Args = append(pk.Args, f[len(f)-1])
				}
			}
			pk.Row = &rk
			for _, o := range rk.Outputs {
				outNames = append(outNames, o.Name)
			}
			if rk.Slots > 0 && !seenHelpers["cluster_prelude"] {
				seenHelpers["cluster_prelude"] = true
				kernBuf.WriteString("\n")
				kernBuf.WriteString(ClusterPrelude)
			}

		case pk.ExpertSum != nil:
			es := *pk.ExpertSum
			stName = uniqueStageName(es.Name, i)
			es.Name = stName
			normed, err := es.norm()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return nil, fmt.Errorf("pdl %s: stage %d: expert sum Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = normed.Grid(pk.Rows)
			pk.ExpertSum = &normed
			if len(pk.Args) < 2 {
				return nil, fmt.Errorf("pdl %s: stage %d: bad expert sum args %v", name, i, pk.Args)
			}
			outNames = pk.Args[len(pk.Args)-1:]

		case pk.TopK != nil:
			tk := *pk.TopK
			stName = uniqueStageName(tk.Name, i)
			tk.Name = stName
			normed, err := tk.norm()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return nil, fmt.Errorf("pdl %s: stage %d: topk Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = normed.Grid(pk.Rows)
			pk.TopK = &normed
			if len(pk.Args) < 3 {
				return nil, fmt.Errorf("pdl %s: stage %d: bad topk args %v", name, i, pk.Args)
			}
			outNames = pk.Args[len(pk.Args)-2:]

		case pk.Align != nil:
			al := *pk.Align
			stName = uniqueStageName(al.Name, i)
			al.Name = stName
			normed, err := al.norm()
			if err != nil {
				return nil, fmt.Errorf("pdl %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return nil, fmt.Errorf("pdl %s: stage %d: align Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = [3]int{1, 1, 1}, [3]int{32 * normed.Warps, 1, 1}
			pk.Align = &normed
			if len(pk.Args) != 5 {
				return nil, fmt.Errorf("pdl %s: stage %d: bad align args %v", name, i, pk.Args)
			}
			outNames = pk.Args[2:]

		default:
			return nil, fmt.Errorf("pdl %s: stage %d: empty kernel", name, i)
		}

		var outs []Tensor
		outSet := make(map[string]bool, len(outNames)+len(scratch))
		for _, on := range outNames {
			outSet[on] = true
			if t, ok := tensors[on]; ok {
				outs = append(outs, t)
			}
		}
		for _, sn := range scratch {
			outSet[sn] = true
		}

		var waitStage, trigStage uint32
		if i > 0 {
			waitStage = uint32(i)
		}
		if i < len(p.Kernels)-1 {
			trigStage = uint32(i + 1)
		}

		stDesc := PDLStageDesc{
			Name:         stName,
			Kernel:       pk,
			Grid:         grid,
			Block:        block,
			SharedBytes:  smem,
			WaitStage:    waitStage,
			TriggerStage: trigStage,
			Args:         slices.Clone(pk.Args),
			Outputs:      outs,
		}
		stages[i] = stDesc

		dsrc, err := pdlStageDeviceCUDA(stDesc, seenHelpers)
		if err != nil {
			return nil, err
		}
		kernBuf.WriteString("\n")
		kernBuf.WriteString(dsrc)

		// Emit the PDL wrapper kernel for step i.
		var stageParams []string
		for _, argName := range pk.Args {
			t, ok := tensors[argName]
			ctype := "float"
			if ok {
				ctype = t.DType.cType()
			}
			if outSet[argName] {
				stageParams = append(stageParams, ctype+"* __restrict__ "+argName)
			} else {
				stageParams = append(stageParams, "const "+ctype+"* __restrict__ "+argName)
			}
		}

		kernBuf.WriteString(mega.EmitCUDALowerPDLStageWrapper(
			block[0], stName, stageParams, pk.Args,
			int(waitStage), int(trigStage),
			pk.GEMM != nil, pk.Tile != nil,
			pk.M, pk.Rows,
		))
	}

	// Emit the host launcher helper launch_<name>_pdl(...).
	var planParams []string
	var planArgNames []string
	for _, t := range p.Inputs {
		planParams = append(planParams, "const "+t.DType.cType()+"* "+t.Name)
		planArgNames = append(planArgNames, t.Name)
	}
	for _, t := range p.Temps {
		planParams = append(planParams, t.DType.cType()+"* "+t.Name)
		planArgNames = append(planArgNames, t.Name)
	}
	for _, out := range p.AllOutputs() {
		planParams = append(planParams, out.DType.cType()+"* "+out.Name)
		planArgNames = append(planArgNames, out.Name)
	}

	launcherName := "launch_" + name + "_pdl"
	var lbuf strings.Builder
	fmt.Fprintf(&lbuf, "inline void %s(\n    %s,\n    cudaStream_t stream = nullptr) {\n",
		launcherName, strings.Join(planParams, ",\n    "))

	// Under host emulation, automatically register all intermediate buffers for PDL hazard tracking.
	hasStageOutputs := false
	for _, st := range stages {
		if st.TriggerStage > 0 && len(st.Outputs) > 0 {
			hasStageOutputs = true
			break
		}
	}
	if hasStageOutputs {
		lbuf.WriteString("#if defined(EG_HOST_EMU) || defined(EG_EMU) || defined(CUDAHOSTEMU)\n")
		for _, st := range stages {
			if st.TriggerStage == 0 {
				continue
			}
			for _, out := range st.Outputs {
				nbytes := size(out.Shape) * out.DType.Bits() / 8
				if nbytes > 0 {
					fmt.Fprintf(&lbuf, "    eg_emu_pdl_register_buffer(%s, %d, %du);\n",
						out.Name, nbytes, st.TriggerStage)
				}
			}
		}
		lbuf.WriteString("#endif\n")
	}

	lbuf.WriteString("    cudaLaunchAttribute attr{};\n")
	lbuf.WriteString("    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n")
	lbuf.WriteString("    attr.val.programmaticStreamSerializationAllowed = 1;\n")
	for i, st := range stages {
		lbuf.WriteString("    {\n")
		if st.SharedBytes > 0 {
			fmt.Fprintf(&lbuf, "        static const cudaError_t attr_smem_%d = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, %d);\n        (void)attr_smem_%d;\n",
				i, st.Name, st.SharedBytes, i)
		}
		fmt.Fprintf(&lbuf, "        cudaLaunchConfig_t cfg{};\n")
		fmt.Fprintf(&lbuf, "        cfg.gridDim = dim3(%d, %d, %d);\n", st.Grid[0], st.Grid[1], st.Grid[2])
		fmt.Fprintf(&lbuf, "        cfg.blockDim = dim3(%d, %d, %d);\n", st.Block[0], st.Block[1], st.Block[2])
		fmt.Fprintf(&lbuf, "        cfg.dynamicSmemBytes = %d;\n", st.SharedBytes)
		lbuf.WriteString("        cfg.stream = stream;\n")
		lbuf.WriteString("        cfg.attrs = &attr;\n")
		lbuf.WriteString("        cfg.numAttrs = 1;\n")
		fmt.Fprintf(&lbuf, "        (void)cudaLaunchKernelEx(&cfg, %s, %s);\n",
			st.Name, strings.Join(st.Args, ", "))
		lbuf.WriteString("    }\n")
	}
	lbuf.WriteString("}\n")

	fmt.Fprintf(&lbuf, "\ninline void %s_run(%s, cudaStream_t stream = nullptr) {\n    %s(%s, stream);\n}\n",
		name, strings.Join(planParams, ", "), launcherName, strings.Join(planArgNames, ", "))

	helpers := PDLHelpers()
	kernels := kernBuf.String()
	launcher := lbuf.String()
	fullSource := Prelude + "\n" + helpers + "\n" + kernels + "\n" + launcher

	return &PDLPlanSource{
		Name:     name,
		Source:   fullSource,
		Helpers:  helpers,
		Kernels:  kernels,
		Launcher: launcher,
		Inputs:   slices.Clone(p.Inputs),
		Temps:    slices.Clone(p.Temps),
		Output:   p.Output,
		Outputs:  slices.Clone(p.Outputs),
		Stages:   stages,
	}, nil
}

func pdlStageDeviceCUDA(st PDLStageDesc, seenHelpers map[string]bool) (string, error) {
	var raw string
	var err error
	k := st.Kernel
	switch {
	case k.GEMM != nil:
		raw, err = k.GEMM.CUDA()
	case k.Tile != nil:
		raw, err = k.Tile.CUDA()
	case k.Row != nil:
		raw, err = k.Row.CUDA()
	case k.ExpertSum != nil:
		raw, err = k.ExpertSum.CUDA()
	case k.TopK != nil:
		raw, err = k.TopK.CUDA()
	case k.Align != nil:
		raw, err = k.Align.CUDA()
	default:
		return "", fmt.Errorf("pdl stage %s: empty kernel", st.Name)
	}
	if err != nil {
		return "", err
	}
	return mega.CUDALowerPDLStageDeviceCUDA(st.Name, st.Block[0], raw, seenHelpers)
}
