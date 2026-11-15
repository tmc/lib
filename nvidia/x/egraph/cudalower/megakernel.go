package cudalower

import (
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph"
)

// A Megakernel fuses the sequential stages of a [Plan] into a single
// persistent co-resident kernel launch synchronized with epoch-tagged ready
// counters ([ReadyPrelude]) instead of host stream launches.
//
// Each stage owns a contiguous range of CTAs in the megakernel's 1D grid.
// Producer CTAs compute their stage, synchronize with __syncthreads(), and
// signal their stage's ready counter slot for the current epoch from thread 0.
// Consumer CTAs wait on the upstream stage's ready counter slot for the current
// epoch from thread 0, synchronize with __syncthreads(), and read the
// intermediate tensor directly from L2/global memory.
//
// Because each counter word holds (uint64_t(epoch) << 32) | count and advances
// monotonically via atomicMax + atomicAdd, the ready buffer is allocated and
// zeroed once at initialization and never needs cudaMemsetAsync between
// launches or CUDA graph replays: each call simply increments epoch (1, 2, 3, ...).
type Megakernel struct {
	Name   string
	Inputs []Tensor
	Temps  []Tensor
	Output Tensor
	Stages []MegaStage
	Impl   MegaImpl // launch-wide implementation choices

	// MaxL2PreloadBytes, when positive, is the most bytes the stages may
	// preload to the L2 cache between them ([Preload] to [LoadL2] or
	// [LoadRingAndL2]), counting each tensor once. Zero means no bound
	// was supplied, and there is no default: the bound is the measured L2
	// capacity of the device the megakernel will run on, which only the
	// caller knows. Staging into L2 helps while what is staged fits
	// there and costs time when it does not.
	//
	// It is a field of the megakernel, though it describes a device,
	// because the legality rules read only the megakernel:
	// [Megakernel.ImplRefusals] and [Megakernel.ImplVariants] then refuse
	// an oversized preload wherever a megakernel is checked, without
	// each caller passing the bound again. It is not an implementation
	// choice and not part of what a plan signature signs. Code that
	// builds a megakernel anew, as [Plan.Megakernel] does, starts
	// without a bound and must set it.
	MaxL2PreloadBytes int64

	// Placement is the measured record of where the blocks of a launch
	// land on the device the megakernel will run on. It is supplied by
	// the caller and has no default. Like MaxL2PreloadBytes it is a
	// fact, the one a binding ([StageImpl.Groups]) is checked against,
	// and not a choice: a plan signature does not sign it.
	Placement BlockPlacement
}

// A MegaStage describes one stage inside a [Megakernel].
type MegaStage struct {
	Kernel      PlanKernel
	Name        string   // device helper base name
	Grid        [3]int   // stage logical grid (gx, gy, gz)
	Threads     int      // active threads per CTA (defaults to 256 when 0)
	BlockBase   int      // starting blockIdx.x in the megakernel grid
	Blocks      int      // number of CTAs assigned to this stage (gx * gy * gz)
	Shared      int      // dynamic shared memory bytes needed by this stage
	WaitSlots   []int    // ready counter slots this stage waits on before running
	SignalSlot  int      // ready counter slot this stage signals (-1 if none)
	Outputs     []Tensor // intermediate tensors published on SignalSlot
	LoopCarried bool     // whether this stage is loop-carried and uses iket_sentinel_token
	Reads       []string // names of the tensors this stage reads
	Impl        StageImpl
}

// A StageRegionEntry records the e-graph and lowering provenance of one
// [MegaStage] region in a [Megakernel]. A fused stage (such as a GEMM with a
// fused epilogue/cast/tail, or a multi-value [RowKernel] tree) is a single
// region whose absorbed e-nodes and e-classes are listed in FusedMembers and
// MemberClasses.
type StageRegionEntry struct {
	Region        string
	EventID       uint16
	StageIndex    int
	StageName     string
	EClass        egraph.Id
	ChosenENode   string
	FusedMembers  []string
	MemberClasses []egraph.Id
	Shape         []int
	LoopCarried   bool
}

// A StageLineSpan maps a megakernel stage to its synthetic #line file and
// 1-based line span in the emitted translation unit.
type StageLineSpan struct {
	StageIndex int
	StageName  string
	File       string // e.g. "<StageName>.cu"
	StartLine  int    // 1-based line in the emitted string where stage device function begins
	EndLine    int    // 1-based line in the emitted string where stage device function ends
}

// StageFileLabels returns a map from synthetic #line file names emitted by
// [Megakernel.LineInfoCUDA] and [Megakernel.LineInfoSource] to stage names
// (and "<m.Name>.cu" mapped to m.Name).
func (m Megakernel) StageFileLabels() map[string]string {
	labels := make(map[string]string, len(m.Stages)+1)
	if m.Name != "" {
		labels[m.Name+".cu"] = m.Name
	}
	for _, st := range m.Stages {
		if st.Name != "" {
			labels[st.Name+".cu"] = st.Name
		}
	}
	return labels
}

// Megakernel lowers p into a persistent multi-stage [Megakernel] named name
// (or p.Name+"_mega" when name is empty).
func (p *Plan) Megakernel(name string) (Megakernel, error) {
	if p == nil || len(p.Kernels) == 0 {
		return Megakernel{}, fmt.Errorf("megakernel: empty plan")
	}
	if name == "" && p.Name != "" {
		name = p.Name + "_mega"
	}
	if !cIdent(name) {
		return Megakernel{}, fmt.Errorf("megakernel: bad name %q", name)
	}
	tensors := make(map[string]Tensor)
	for _, t := range p.Inputs {
		tensors[t.Name] = t
	}
	for _, t := range p.Temps {
		tensors[t.Name] = t
	}
	if p.Output.Name != "" {
		tensors[p.Output.Name] = p.Output
	}

	usedNames := map[string]bool{name: true}
	uniqueStageName := func(base string, idx int) string {
		if !cIdent(base) || usedNames[base] {
			base = fmt.Sprintf("%s_stage%d", name, idx)
		}
		usedNames[base] = true
		return base
	}

	producerOf := make(map[string]int)
	stages := make([]MegaStage, len(p.Kernels))
	blockBase := 0

	for i, pk := range p.Kernels {
		var (
			stName  string
			grid    [3]int
			block   [3]int
			threads = 256
			smem    int
			inNames []string
			outName []string
		)
		switch {
		case pk.RoPE != nil:
			r := *pk.RoPE
			stName = uniqueStageName(r.Name, i)
			r.Name = stName
			normed, err := r.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			rows := pk.M
			if rows <= 0 {
				rows = pk.Rows
			}
			if rows <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: rope Rows %d <= 0", name, i, rows)
			}
			grid, block = normed.Grid(rows)
			threads = block[0]
			pk.RoPE = &normed
			pk.M = rows
			if len(pk.Args) != len(normed.params()) {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad rope args %v", name, i, pk.Args)
			}
			for j, p := range normed.params() {
				if strings.HasPrefix(p, "const ") {
					inNames = append(inNames, pk.Args[j])
				} else {
					outName = append(outName, pk.Args[j])
				}
			}

		case pk.Attention != nil:
			a := *pk.Attention
			stName = uniqueStageName(a.Name, i)
			a.Name = stName
			if a.QLen == 0 {
				a.QLen = 1
			}
			normed, _, err := a.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if normed.ClusterCombine {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: cluster-combine attention not supported", name, i)
			}
			if normed.DeviceSplits {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: device-splits attention not supported", name, i)
			}
			if pk.Batch <= 0 || pk.MaxKeys <= 0 || pk.MaxPages <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: attention needs positive Batch, MaxKeys and MaxPages", name, i)
			}
			grid, block = normed.Grid(pk.Batch, pk.MaxKeys)
			threads = block[0]
			smem = normed.SharedBytes()
			pk.Attention = &normed
			var ptrParams []string
			for _, p := range normed.params() {
				if !strings.HasPrefix(p, "int ") {
					ptrParams = append(ptrParams, p)
				}
			}
			if len(pk.Args) != len(ptrParams) && !(len(pk.Args) == len(ptrParams)-1 && normed.Splits(pk.MaxKeys) == 1) {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad attention args %v", name, i, pk.Args)
			}
			for j, a := range pk.Args {
				p := ptrParams[j]
				switch {
				case strings.HasPrefix(p, "const "):
					inNames = append(inNames, a)
				case paramName(p) != "ws":
					outName = append(outName, a)
				}
			}

		case pk.MMA != nil:
			g := *pk.MMA
			stName = uniqueStageName(g.Name, i)
			g.Name = stName
			if g.SplitK == 0 && len(pk.Args) == 3+len(g.Extras) {
				g.SplitK = 1
			}
			normed, err := g.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.M < 1 || pk.M > normed.MaxM {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: M %d outside 1..%d", name, i, pk.M, normed.MaxM)
			}
			grid, block, err = normed.Grid()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			threads = block[0]
			smem = normed.SharedBytes()
			pk.MMA = &normed
			ptrParams := normed.params()[1:]
			if len(pk.Args) != len(ptrParams) {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad skinny mma args %v", name, i, pk.Args)
			}
			for j, p := range ptrParams {
				switch a := pk.Args[j]; {
				case strings.HasPrefix(p, "const "):
					inNames = append(inNames, a)
				case paramName(p) != "ws":
					outName = append(outName, a)
				}
			}

		case pk.GEMM != nil:
			g := *pk.GEMM
			stName = uniqueStageName(g.Name, i)
			g.Name = stName
			normed, err := g.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.M < 1 || pk.M > normed.MaxM {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: M %d outside 1..%d", name, i, pk.M, normed.MaxM)
			}
			grid, block, err = normed.Grid()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if block[0] != 256 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: skinny gemm block size %d != 256", name, i, block[0])
			}
			pk.GEMM = &normed
			if len(pk.Args) != len(normed.params()) {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad skinny gemm args %v", name, i, pk.Args)
			}
			// out, then a tail's outputs and counter, are written; the
			// split-K workspace is the stage's own.
			for j, p := range normed.params() {
				switch a := pk.Args[j]; {
				case strings.HasPrefix(p, "const "):
					inNames = append(inNames, a)
				case paramName(p) != "ws":
					outName = append(outName, a)
				}
			}

		case pk.Tile != nil:
			g := *pk.Tile
			stName = uniqueStageName(g.Name, i)
			g.Name = stName
			normed, err := g.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if normed.WarpSpecialized {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: warp-specialized tile gemm not supported", name, i)
			}
			if normed.Grouped {
				rows := pk.MaxRows
				if rows <= 0 {
					rows = pk.M
				}
				if rows <= 0 || pk.Experts <= 0 {
					return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: grouped tile gemm needs positive MaxRows and Experts", name, i)
				}
				grid, block = normed.Grid(rows, pk.Experts)
			} else {
				if pk.M <= 0 {
					return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: tile gemm M %d <= 0", name, i, pk.M)
				}
				grid, block = normed.Grid(pk.M, 1)
			}
			if block[0] != 256 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: tile gemm block size %d != 256", name, i, block[0])
			}
			smem = normed.SharedBytes()
			pk.Tile = &normed
			end := len(pk.Args)
			if normed.StreamK > 0 {
				end--
			}
			nOut := 1
			if normed.SumSq {
				nOut = 2
			}
			if end < nOut {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad tile gemm args %v", name, i, pk.Args)
			}
			inNames = pk.Args[:end-nOut]
			outName = pk.Args[end-nOut : end]

		case pk.Row != nil:
			rk := pk.Row.inBlock(256)
			if rk.Cluster {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: cluster row kernel not supported", name, i)
			}
			stName = uniqueStageName(rk.Name, i)
			rk.Name = stName
			if _, err := rk.check(); err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: row kernel Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = rk.Grid(pk.Rows)
			if block[0] != 256 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: row kernel block size %d != 256", name, i, block[0])
			}
			pk.Row = &rk
			for _, in := range rk.Inputs {
				inNames = append(inNames, in.buffer())
			}
			for _, o := range rk.Outputs {
				outName = append(outName, o.Name)
				if o.Index != "" {
					inNames = append(inNames, o.Index)
				}
			}

		case pk.ExpertSum != nil:
			es := *pk.ExpertSum
			stName = uniqueStageName(es.Name, i)
			es.Name = stName
			normed, err := es.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: expert sum Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = normed.Grid(pk.Rows)
			pk.ExpertSum = &normed
			if len(pk.Args) < 2 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad expert sum args %v", name, i, pk.Args)
			}
			inNames = pk.Args[:len(pk.Args)-1]
			outName = []string{pk.Args[len(pk.Args)-1]}

		case pk.TopK != nil:
			tk := *pk.TopK
			stName = uniqueStageName(tk.Name, i)
			tk.Name = stName
			normed, err := tk.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: topk Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = normed.Grid(pk.Rows)
			pk.TopK = &normed
			if len(pk.Args) < 3 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad topk args %v", name, i, pk.Args)
			}
			inNames = pk.Args[:len(pk.Args)-2]
			outName = pk.Args[len(pk.Args)-2:]

		case pk.Align != nil:
			al := *pk.Align
			stName = uniqueStageName(al.Name, i)
			al.Name = stName
			al.Warps = 8 // 256 threads in the megakernel block
			normed, err := al.norm()
			if err != nil {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: %w", name, i, err)
			}
			if pk.Rows <= 0 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: align Rows %d <= 0", name, i, pk.Rows)
			}
			grid, block = [3]int{1, 1, 1}, [3]int{256, 1, 1}
			pk.Align = &normed
			if len(pk.Args) != 5 {
				return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: bad align args %v", name, i, pk.Args)
			}
			inNames = pk.Args[:2]
			outName = pk.Args[2:]

		default:
			return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: empty kernel", name, i)
		}

		blocks := grid[0] * grid[1] * grid[2]
		if blocks <= 0 {
			return Megakernel{}, fmt.Errorf("megakernel %s: stage %d: empty grid %v", name, i, grid)
		}

		var waitSlots []int
		for _, in := range inNames {
			if pIdx, ok := producerOf[in]; ok && !slices.Contains(waitSlots, pIdx) {
				waitSlots = append(waitSlots, pIdx)
			}
		}
		if i > 0 && len(waitSlots) == 0 {
			waitSlots = []int{i - 1}
		}
		slices.Sort(waitSlots)

		var outs []Tensor
		for _, on := range outName {
			producerOf[on] = i
			if t, ok := tensors[on]; ok {
				outs = append(outs, t)
			}
		}

		sigSlot := -1
		if i < len(p.Kernels)-1 {
			sigSlot = i
		}

		stages[i] = MegaStage{
			Kernel:      pk,
			Name:        stName,
			Grid:        grid,
			Threads:     threads,
			BlockBase:   blockBase,
			Blocks:      blocks,
			Shared:      smem,
			WaitSlots:   waitSlots,
			SignalSlot:  sigSlot,
			Outputs:     outs,
			LoopCarried: pk.LoopCarried,
			Reads:       slices.Clone(inNames),
		}
		blockBase += blocks
	}

	return Megakernel{
		Name:   name,
		Inputs: slices.Clone(p.Inputs),
		Temps:  slices.Clone(p.Temps),
		Output: p.Output,
		Stages: stages,
	}, nil
}

// Grid returns the persistent megakernel's 1D launch grid and 256-thread
// block. The grid is the stages' blocks; a bound megakernel
// ([Megakernel.Bind]) is launched on one block per position of its
// placement record, its idle blocks included.
func (m Megakernel) Grid() (grid, block [3]int) {
	if m.bound() {
		return [3]int{m.boundGrid(), 1, 1}, [3]int{256, 1, 1}
	}
	total := 0
	for _, st := range m.Stages {
		total += st.Blocks
	}
	return [3]int{total, 1, 1}, [3]int{256, 1, 1}
}

// SharedBytes returns the dynamic shared memory per block required by the
// megakernel (the maximum across all stages).
func (m Megakernel) SharedBytes() int {
	smem := 0
	for _, st := range m.Stages {
		smem = max(smem, st.Shared)
	}
	return smem
}

// EpochSlot returns the index in the ready counter array reserved for the
// device-resident launch epoch counter used when epoch == 0.
func (m Megakernel) EpochSlot() int {
	return max(len(m.Stages)-1, 1)
}

// AbortSlot returns the index in the ready counter array of the abort
// word, which the megakernel's waits read and raise causes into. Its low
// 32 bits hold zero or a [stepdesc] cause; the host may store one to stop
// the next launch, and must clear it after a stop.
func (m Megakernel) AbortSlot() int {
	return m.EpochSlot() + 1
}

// ReadyWords returns the number of uint64 words needed in the ready counter
// buffer (inter-stage ready slots, the device-resident epoch slot and the
// abort word).
func (m Megakernel) ReadyWords() int {
	return m.AbortSlot() + 1
}

// stageWaits returns the waits stage st makes before it runs.
func (m Megakernel) stageWaits(st MegaStage) []readyWait {
	var w []readyWait
	for _, ws := range st.WaitSlots {
		w = append(w, readyWait{Slot: ws, Need: m.Stages[ws].Blocks})
	}
	return w
}

// ReadyBytes returns the byte size of the ready counter buffer.
func (m Megakernel) ReadyBytes() int {
	return 8 * m.ReadyWords()
}

func (m Megakernel) params() []string {
	mutated := make(map[string]bool)
	for _, st := range m.Stages {
		for _, out := range st.Outputs {
			mutated[out.Name] = true
		}
		if st.Kernel.RoPE != nil && len(st.Kernel.Args) >= 3 {
			for _, a := range st.Kernel.Args[len(st.Kernel.Args)-3:] {
				mutated[a] = true
			}
		}
	}
	var params []string
	for _, t := range m.Inputs {
		qual := "const "
		if mutated[t.Name] {
			qual = ""
		}
		params = append(params, qual+t.DType.cType()+"* __restrict__ "+t.Name)
	}
	for _, t := range m.Temps {
		params = append(params, t.DType.cType()+"* __restrict__ "+t.Name)
	}
	if m.Output.Name != "" {
		params = append(params, m.Output.DType.cType()+"* __restrict__ "+m.Output.Name)
	}
	params = append(params,
		"unsigned long long* __restrict__ ready",
		"unsigned int epoch",
	)
	return params
}

// stageDeviceParts converts a stage kernel's __global__ CUDA source into its
// helper/comment prelude and its EG_DEV __device__ function taking
// (dim3 eg_bidx, dim3 eg_gdim, ...).
func stageDeviceParts(st MegaStage, seenHelpers map[string]bool) (prelude, fnBody string, err error) {
	var raw string
	k := st.Kernel
	switch {
	case k.GEMM != nil && k.GEMM.FaultSkip:
		return "", "", fmt.Errorf("stage %s: fault skip is not supported in a megakernel stage", st.Name)
	case k.GEMM != nil:
		raw, err = k.GEMM.CUDA()
	case k.Tile != nil:
		raw, err = k.Tile.CUDA()
	case k.MMA != nil:
		raw, err = k.MMA.CUDA()
	case k.Row != nil:
		raw, err = k.Row.CUDA()
	case k.RoPE != nil:
		raw, err = k.RoPE.CUDA()
	case k.Attention != nil:
		raw, err = k.Attention.CUDA()
	case k.ExpertSum != nil:
		raw, err = k.ExpertSum.CUDA()
	case k.TopK != nil:
		raw, err = k.TopK.CUDA()
	case k.Align != nil:
		raw, err = k.Align.CUDA()
	default:
		return "", "", fmt.Errorf("stage %s: empty kernel", st.Name)
	}
	if err != nil {
		return "", "", err
	}
	threads := st.Threads
	if threads <= 0 {
		threads = 256
	}
	marker := fmt.Sprintf("__global__ void __launch_bounds__(%d) %s(\n    ", threads, st.Name)
	idx := strings.Index(raw, marker)
	if idx < 0 {
		return "", "", fmt.Errorf("stage %s: unexpected kernel header in generated CUDA", st.Name)
	}
	prefix := raw[:idx]
	body := raw[idx+len(marker):]
	body = strings.ReplaceAll(body, "blockIdx.", "eg_bidx.")
	body = strings.ReplaceAll(body, "gridDim.", "eg_gdim.")
	if k.Attention != nil && !k.Attention.WGMMA {
		body = strings.ReplaceAll(body,
			"    alignas(16) __shared__ unsigned char ring[RING_BYTES];",
			"#if defined(EG_HOST_EMU)\n    alignas(16) __shared__ unsigned char ring[RING_BYTES];\n#else\n    extern __shared__ __align__(16) unsigned char ring[];\n#endif")
	}
	if threads < 256 {
		body = strings.ReplaceAll(body, "__syncthreads()", fmt.Sprintf("asm volatile(\"bar.sync 1, %d;\")", threads))
		openIdx := strings.Index(body, ") {")
		if openIdx < 0 {
			return "", "", fmt.Errorf("stage %s: missing parameter list close in generated CUDA", st.Name)
		}
		insertPos := openIdx + len(") {")
		body = body[:insertPos] + fmt.Sprintf("\n    if (threadIdx.x >= %d) return;", threads) + body[insertPos:]
	}

	// Separate any helper blocks in prefix from the trailing comment/template lines.
	var commentLines []string
	var helperLines []string
	for _, line := range strings.Split(strings.TrimSuffix(prefix, "\n"), "\n") {
		if strings.HasPrefix(line, "//") || strings.HasPrefix(line, "template ") {
			commentLines = append(commentLines, line)
		} else {
			helperLines = append(helperLines, line)
		}
	}
	var pre strings.Builder
	if helperBlock := strings.TrimSpace(strings.Join(helperLines, "\n")); helperBlock != "" && !seenHelpers[helperBlock] {
		seenHelpers[helperBlock] = true
		pre.WriteString(helperBlock)
		pre.WriteString("\n\n")
	}
	for _, line := range commentLines {
		pre.WriteString(line)
		pre.WriteString("\n")
	}
	fnBody = fmt.Sprintf("EG_DEV void %s_dev(\n    dim3 eg_bidx,\n    dim3 eg_gdim,\n    %s", st.Name, body)
	return pre.String(), fnBody, nil
}

func (m Megakernel) cudaSource(lineInfo bool) (string, []StageLineSpan, error) {
	if len(m.Stages) == 0 || !cIdent(m.Name) {
		return "", nil, fmt.Errorf("megakernel: invalid megakernel %q", m.Name)
	}
	if err := m.implErr(true); err != nil {
		return "", nil, err
	}
	preloads, err := m.l2Preloads()
	if err != nil {
		return "", nil, err
	}
	var b strings.Builder
	b.WriteString(ReadyPrelude)
	b.WriteString(m.hintPrelude())
	if len(preloads) > 0 {
		pre, err := preloadPrelude()
		if err != nil {
			return "", nil, err
		}
		b.WriteString(pre)
	}
	seenHelpers := make(map[string]bool)
	var spans []StageLineSpan
	if lineInfo {
		spans = make([]StageLineSpan, len(m.Stages))
	}
	for i, st := range m.Stages {
		if st.Kernel.Row != nil && st.Kernel.Row.Slots > 0 && !seenHelpers["cluster_prelude"] {
			seenHelpers["cluster_prelude"] = true
			b.WriteString("\n")
			b.WriteString(ClusterPrelude)
		}
		pre, fnBody, err := stageDeviceParts(st, seenHelpers)
		if err != nil {
			return "", nil, err
		}
		if fnBody, err = m.hintBody(i, fnBody); err != nil {
			return "", nil, err
		}
		b.WriteString("\n")
		b.WriteString(pre)
		if lineInfo {
			file := st.Name + ".cu"
			fmt.Fprintf(&b, "#line 1 %q\n", file)
			startLine := 1 + strings.Count(b.String(), "\n")
			b.WriteString(fnBody)
			endLine := startLine + strings.Count(strings.TrimSuffix(fnBody, "\n"), "\n")
			spans[i] = StageLineSpan{
				StageIndex: i,
				StageName:  st.Name,
				File:       file,
				StartLine:  startLine,
				EndLine:    endLine,
			}
		} else {
			b.WriteString(fnBody)
		}
	}

	grid, _ := m.Grid()
	fmt.Fprintf(&b, "\n// %s: persistent %d-stage megakernel (%d blocks, %d ready counter words).\n",
		m.Name, len(m.Stages), grid[0], m.ReadyWords())
	if lineInfo {
		fmt.Fprintf(&b, "#line 1 %q\n", m.Name+".cu")
	}
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		m.Name, strings.Join(m.kernelParams(preloads), ",\n    "))
	b.WriteString("    const int eg_bid = blockIdx.x;\n")
	fmt.Fprintf(&b, "    epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);\n", m.EpochSlot(), grid[0])
	fmt.Fprintf(&b, "    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", m.AbortSlot())

	for j, i := range m.dispatchOrder() {
		st := m.Stages[i]
		b.WriteString(m.idleCUDA(j))
		gx, gy, gz := st.Grid[0], st.Grid[1], st.Grid[2]
		fmt.Fprintf(&b, "    if (eg_bid < %d) {\n", st.BlockBase+st.Blocks)
		fmt.Fprintf(&b, "        const int eg_local = eg_bid - %d;\n", st.BlockBase)
		fmt.Fprintf(&b, "        const dim3 eg_bidx(eg_local %% %d, (eg_local / %d) %% %d, eg_local / %d);\n",
			gx, gx, gy, gx*gy)
		fmt.Fprintf(&b, "        const dim3 eg_gdim(%d, %d, %d);\n", gx, gy, gz)

		b.WriteString(preloadCUDA("        ", st, preloads))
		if len(st.WaitSlots) > 0 {
			b.WriteString(readyWaitCUDA("        ", m.stageWaits(st)))
		}

		k := st.Kernel
		switch {
		case k.GEMM != nil:
			fmt.Fprintf(&b, "        %s_dev<%d>(eg_bidx, eg_gdim, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.Tile != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.MMA != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.M, strings.Join(k.Args, ", "))
		case k.RoPE != nil:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %s);\n",
				st.Name, strings.Join(k.Args, ", "))
		case k.Attention != nil:
			args := slices.Clone(k.Args)
			if len(args) < len(k.Attention.params()) {
				if len(args) >= 4 {
					args = append(args[:4], append([]string{fmt.Sprint(k.MaxPages)}, args[4:]...)...)
				}
				if len(args) == len(k.Attention.params())-1 {
					args = append(args, "nullptr")
				}
			}
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %s);\n",
				st.Name, strings.Join(args, ", "))
		default:
			fmt.Fprintf(&b, "        %s_dev(eg_bidx, eg_gdim, %d, %s);\n",
				st.Name, k.Rows, strings.Join(k.Args, ", "))
		}

		if st.SignalSlot >= 0 {
			b.WriteString("        __syncthreads();\n        if (threadIdx.x == 0) {\n")
			for _, out := range st.Outputs {
				nbytes := size(out.Shape) * out.DType.Bits() / 8
				if nbytes > 0 {
					fmt.Fprintf(&b, "            EG_READY_STAGE(&ready[%d], epoch, %d, %s, %d);\n",
						st.SignalSlot, st.Blocks, out.Name, nbytes)
				}
			}
			fmt.Fprintf(&b, "            eg_ready_signal(&ready[%d], epoch, 1);\n", st.SignalSlot)
			b.WriteString("        }\n")
		}
		b.WriteString("        return;\n    }\n")
	}
	b.WriteString("}\n")
	return b.String(), spans, nil
}

// CUDA returns the megakernel device source (with [ReadyPrelude], without [Prelude]).
func (m Megakernel) CUDA() (string, error) {
	src, _, err := m.cudaSource(false)
	return src, err
}

// LineInfoCUDA returns the megakernel device source annotated with synthetic
// #line directives for each stage device function and the megakernel entry,
// along with the 1-based [StageLineSpan] for each stage in the returned string.
func (m Megakernel) LineInfoCUDA() (string, []StageLineSpan, error) {
	return m.cudaSource(true)
}

// Launcher returns the host functions
//
//	void Name_launch(<inputs...>, <temps...>, <output>, unsigned long long* ready, unsigned int epoch, cudaStream_t stream)
//	void Name_run(<inputs...>, <temps...>, <output>, unsigned long long* ready, unsigned int epoch, cudaStream_t stream)
//
// that launch the persistent megakernel for the given epoch.
//
// A megakernel with an L2 preload takes a tensor map for each tensor it
// preloads, which its launcher encodes on every call. Its two functions
// return cudaError_t: the error of a tensor map the launcher cannot encode,
// without a launch, and otherwise the launch status from
// cudaPeekAtLastError.
func (m Megakernel) Launcher() (string, error) {
	if len(m.Stages) == 0 || !cIdent(m.Name) {
		return "", fmt.Errorf("megakernel: invalid megakernel %q", m.Name)
	}
	if err := m.implErr(true); err != nil {
		return "", err
	}
	preloads, err := m.l2Preloads()
	if err != nil {
		return "", err
	}
	params := m.params()
	names := paramNames(params)
	grid, block := m.Grid()
	smem := m.SharedBytes()

	// A launcher that encodes tensor maps has an error of its own to
	// report; the others report as they always have.
	ret, launchRet, tail := "void", "", "}\n"
	if len(preloads) > 0 {
		ret, launchRet, tail = "cudaError_t", "return ", "    return cudaPeekAtLastError();\n}\n"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline %s %s_launch(%s, cudaStream_t stream) {\n",
		ret, m.Name, strings.Join(params, ", "))
	args := slices.Clone(names)
	for i, t := range preloads {
		inner, outer, boxInner, boxOuter, _ := preloadMap(t)
		fmt.Fprintf(&b, "    eg_pl_tmap %s;\n", preloadParam(t.Name))
		encode := fmt.Sprintf("eg_preload_map(&%s, %s, %d, %d, %d, %d);\n",
			preloadParam(t.Name), t.Name, inner, outer, boxInner, boxOuter)
		if i == 0 {
			b.WriteString("    cudaError_t eg_err = " + encode)
		} else {
			b.WriteString("    if (eg_err == cudaSuccess) eg_err = " + encode)
		}
		args = append(args, preloadParam(t.Name))
	}
	if len(preloads) > 0 {
		b.WriteString("    if (eg_err != cudaSuccess) return eg_err;\n")
	}
	if smem > 0 {
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", smem)
		fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", m.Name)
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n%s",
			m.Name, strings.Join(args, ", "), tail)
	} else {
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s);\n%s",
			m.Name, strings.Join(args, ", "), tail)
	}
	fmt.Fprintf(&b, "\ninline %s %s_run(%s, cudaStream_t stream) {\n    %s%s_launch(%s, stream);\n}\n",
		ret, m.Name, strings.Join(params, ", "), launchRet, m.Name, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns a complete translation unit with [Prelude], [ReadyPrelude],
// the stage device functions, the persistent megakernel, and its host
// launchers.
func (m Megakernel) Source() (string, error) {
	src, err := m.CUDA()
	if err != nil {
		return "", err
	}
	l, err := m.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// LineInfoSource returns a complete translation unit with [Prelude],
// [ReadyPrelude], the #line-annotated stage device functions and megakernel
// entry, and its host launchers, along with the 1-based [StageLineSpan] for
// each stage in the returned translation unit.
func (m Megakernel) LineInfoSource() (string, []StageLineSpan, error) {
	src, spans, err := m.LineInfoCUDA()
	if err != nil {
		return "", nil, err
	}
	l, err := m.Launcher()
	if err != nil {
		return "", nil, err
	}
	shift := strings.Count(Prelude, "\n") + 1
	for i := range spans {
		spans[i].StartLine += shift
		spans[i].EndLine += shift
	}
	return Prelude + "\n" + src + "\n" + l, spans, nil
}

// RegionName returns the IKET region name for the stage (at most
// [iket.MaxEventNameLen] ASCII bytes).
func (st MegaStage) RegionName() string {
	name := st.Name
	if len(name) <= iket.MaxEventNameLen {
		return name
	}
	return name[:15] + "_" + name[len(name)-16:]
}

func (st MegaStage) iketMacroName() string {
	var b strings.Builder
	rname := st.RegionName()
	b.WriteString("EG_IKET_ID_")
	for i := 0; i < len(rname); i++ {
		c := rname[i]
		switch {
		case c >= 'a' && c <= 'z':
			b.WriteByte(c - 'a' + 'A')
		case (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_':
			b.WriteByte(c)
		default:
			b.WriteByte('_')
		}
	}
	return b.String()
}

// IKETNames returns a single [iket.Names] registry for m with each stage's
// region name registered in stage order.
func (m Megakernel) IKETNames() (*iket.Names, error) {
	if len(m.Stages) == 0 || !cIdent(m.Name) {
		return nil, fmt.Errorf("megakernel: invalid megakernel %q", m.Name)
	}
	reg, err := iket.NewNames()
	if err != nil {
		return nil, err
	}
	for i, st := range m.Stages {
		rname := st.RegionName()
		if rname == "" {
			return nil, fmt.Errorf("megakernel %s: stage %d has empty region name", m.Name, i)
		}
		if _, err := reg.Register(rname); err != nil {
			return nil, fmt.Errorf("megakernel %s: stage %d (%s): %w", m.Name, i, rname, err)
		}
	}
	return reg, nil
}

// IKETBufferConfig returns the default [iket.Config] sized for m's launch grid
// and block.
func (m Megakernel) IKETBufferConfig() iket.Config {
	grid, block := m.Grid()
	return iket.Config{
		Grid:  grid,
		Block: block,
	}
}

// IKETLaunchInfo returns the [iket.LaunchInfo] populated with m's kernel name,
// launch dimensions, and stage region ID map.
func (m Megakernel) IKETLaunchInfo() (iket.LaunchInfo, error) {
	reg, err := m.IKETNames()
	if err != nil {
		return iket.LaunchInfo{}, err
	}
	grid, block := m.Grid()
	return iket.LaunchInfo{
		KernelName: m.Name,
		Grid:       grid,
		Block:      block,
		Names:      reg.Map(),
	}, nil
}

func instrumentStageFnBody(st MegaStage, fnBody string) (string, error) {
	openIdx := strings.Index(fnBody, ") {")
	if openIdx < 0 {
		return "", fmt.Errorf("stage %s: missing parameter list close in generated device function", st.Name)
	}
	sigPrefix := fnBody[:openIdx]
	afterOpen := fnBody[openIdx+len(") {"):]

	threads := st.Threads
	if threads <= 0 {
		threads = 256
	}
	guardLine := ""
	if threads < 256 {
		wantGuard := fmt.Sprintf("\n    if (threadIdx.x >= %d) return;", threads)
		if strings.HasPrefix(afterOpen, wantGuard) {
			guardLine = wantGuard
			afterOpen = afterOpen[len(wantGuard):]
		}
	}

	macro := st.iketMacroName()
	var b strings.Builder
	b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
	b.WriteString(sigPrefix)
	b.WriteString(",\n    void* eg_iket_prof,\n    unsigned int eg_iket_epoch) {")
	b.WriteString(guardLine)
	b.WriteString("\n    iket_warp_begin(eg_iket_prof);\n")
	if st.LoopCarried || st.Kernel.LoopCarried {
		fmt.Fprintf(&b, "    iket_range_token eg_iket_tok = iket_sentinel_token(%s);\n", macro)
		b.WriteString("    if (eg_iket_epoch > 0u) {\n")
		fmt.Fprintf(&b, "        eg_iket_tok = iket_range_start(eg_iket_prof, %s, eg_iket_epoch);\n", macro)
		b.WriteString("    }\n")
		b.WriteString("    struct eg_iket_scope_t {\n")
		b.WriteString("        void* p;\n")
		b.WriteString("        iket_range_token tok;\n")
		b.WriteString("        unsigned int ep;\n")
		b.WriteString("        IKET_DEV ~eg_iket_scope_t() {\n")
		b.WriteString("            iket_range_end(p, tok, ep);\n")
		b.WriteString("            iket_warp_end(p);\n")
		b.WriteString("        }\n")
		b.WriteString("    } eg_iket_scope{eg_iket_prof, eg_iket_tok, eg_iket_epoch};\n")
	} else {
		fmt.Fprintf(&b, "    iket_range_push(eg_iket_prof, %s, eg_iket_epoch);\n", macro)
		b.WriteString("    struct eg_iket_scope_t {\n")
		b.WriteString("        void* p;\n")
		b.WriteString("        IKET_DEV ~eg_iket_scope_t() {\n")
		b.WriteString("            iket_range_pop(p);\n")
		b.WriteString("            iket_warp_end(p);\n")
		b.WriteString("        }\n")
		b.WriteString("    } eg_iket_scope{eg_iket_prof};\n")
	}
	b.WriteString("#else\n")
	b.WriteString(sigPrefix)
	b.WriteString(") {")
	b.WriteString(guardLine)
	b.WriteString("\n#endif")
	b.WriteString(afterOpen)
	return b.String(), nil
}

func (m Megakernel) tracedCudaSource(lineInfo bool) (string, []StageLineSpan, error) {
	if err := m.implErr(false); err != nil {
		return "", nil, err
	}
	reg, err := m.IKETNames()
	if err != nil {
		return "", nil, err
	}
	var b strings.Builder
	b.WriteString(ReadyPrelude)
	b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
	b.WriteString("#if defined(EG_HOST_EMU) && !defined(CUDAHOSTEMU)\n#define CUDAHOSTEMU 1\n#endif\n")
	b.WriteString("#pragma push_macro(\"asm\")\n#pragma push_macro(\"volatile\")\n#undef asm\n#undef volatile\n")
	b.WriteString(iket.Header)
	if !strings.HasSuffix(iket.Header, "\n") {
		b.WriteString("\n")
	}
	b.WriteString("#pragma pop_macro(\"volatile\")\n#pragma pop_macro(\"asm\")\n")
	b.WriteString(reg.HeaderDefines("EG_IKET_ID_"))
	b.WriteString("#endif\n")

	seenHelpers := make(map[string]bool)
	var spans []StageLineSpan
	if lineInfo {
		spans = make([]StageLineSpan, len(m.Stages))
	}
	for i, st := range m.Stages {
		if st.Kernel.Row != nil && st.Kernel.Row.Slots > 0 && !seenHelpers["cluster_prelude"] {
			seenHelpers["cluster_prelude"] = true
			b.WriteString("\n")
			b.WriteString(ClusterPrelude)
		}
		pre, fnBody, err := stageDeviceParts(st, seenHelpers)
		if err != nil {
			return "", nil, err
		}
		tracedFnBody, err := instrumentStageFnBody(st, fnBody)
		if err != nil {
			return "", nil, err
		}
		b.WriteString("\n")
		b.WriteString(pre)
		if lineInfo {
			file := st.Name + ".cu"
			fmt.Fprintf(&b, "#line 1 %q\n", file)
			startLine := 1 + strings.Count(b.String(), "\n")
			b.WriteString(tracedFnBody)
			endLine := startLine + strings.Count(strings.TrimSuffix(tracedFnBody, "\n"), "\n")
			spans[i] = StageLineSpan{
				StageIndex: i,
				StageName:  st.Name,
				File:       file,
				StartLine:  startLine,
				EndLine:    endLine,
			}
		} else {
			b.WriteString(tracedFnBody)
		}
	}

	grid, _ := m.Grid()
	fmt.Fprintf(&b, "\n// %s: persistent %d-stage megakernel (%d blocks, %d ready counter words).\n",
		m.Name, len(m.Stages), grid[0], m.ReadyWords())
	if lineInfo {
		fmt.Fprintf(&b, "#line 1 %q\n", m.Name+".cu")
	}
	paramsJoined := strings.Join(m.params(), ",\n    ")
	b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s,\n    unsigned char* __restrict__ prof) {\n",
		m.Name, paramsJoined)
	b.WriteString("#else\n")
	fmt.Fprintf(&b, "__global__ void __launch_bounds__(256) %s(\n    %s) {\n",
		m.Name, paramsJoined)
	b.WriteString("#endif\n")
	b.WriteString("    const int eg_bid = blockIdx.x;\n")
	fmt.Fprintf(&b, "    epoch = eg_ready_resolve_epoch(&ready[%d], epoch, %d);\n", m.EpochSlot(), grid[0])
	fmt.Fprintf(&b, "    unsigned* const eg_abort = eg_ready_abort(ready, %d);\n", m.AbortSlot())

	for _, st := range m.Stages {
		gx, gy, gz := st.Grid[0], st.Grid[1], st.Grid[2]
		fmt.Fprintf(&b, "    if (eg_bid < %d) {\n", st.BlockBase+st.Blocks)
		fmt.Fprintf(&b, "        const int eg_local = eg_bid - %d;\n", st.BlockBase)
		fmt.Fprintf(&b, "        const dim3 eg_bidx(eg_local %% %d, (eg_local / %d) %% %d, eg_local / %d);\n",
			gx, gx, gy, gx*gy)
		fmt.Fprintf(&b, "        const dim3 eg_gdim(%d, %d, %d);\n", gx, gy, gz)

		if len(st.WaitSlots) > 0 {
			b.WriteString(readyWaitCUDA("        ", m.stageWaits(st)))
		}

		var callPrefix, callArgs string
		k := st.Kernel
		switch {
		case k.GEMM != nil:
			callPrefix = fmt.Sprintf("%s_dev<%d>", st.Name, k.M)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %s", strings.Join(k.Args, ", "))
		case k.Tile != nil:
			callPrefix = fmt.Sprintf("%s_dev", st.Name)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %d, %s", k.M, strings.Join(k.Args, ", "))
		case k.MMA != nil:
			callPrefix = fmt.Sprintf("%s_dev", st.Name)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %d, %s", k.M, strings.Join(k.Args, ", "))
		case k.RoPE != nil:
			callPrefix = fmt.Sprintf("%s_dev", st.Name)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %s", strings.Join(k.Args, ", "))
		case k.Attention != nil:
			args := slices.Clone(k.Args)
			if len(args) < len(k.Attention.params()) {
				if len(args) >= 4 {
					args = append(args[:4], append([]string{fmt.Sprint(k.MaxPages)}, args[4:]...)...)
				}
				if len(args) == len(k.Attention.params())-1 {
					args = append(args, "nullptr")
				}
			}
			callPrefix = fmt.Sprintf("%s_dev", st.Name)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %s", strings.Join(args, ", "))
		default:
			callPrefix = fmt.Sprintf("%s_dev", st.Name)
			callArgs = fmt.Sprintf("eg_bidx, eg_gdim, %d, %s", k.Rows, strings.Join(k.Args, ", "))
		}
		b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
		fmt.Fprintf(&b, "        %s(%s, prof, epoch);\n", callPrefix, callArgs)
		b.WriteString("#else\n")
		fmt.Fprintf(&b, "        %s(%s);\n", callPrefix, callArgs)
		b.WriteString("#endif\n")

		if st.SignalSlot >= 0 {
			b.WriteString("        __syncthreads();\n        if (threadIdx.x == 0) {\n")
			for _, out := range st.Outputs {
				nbytes := size(out.Shape) * out.DType.Bits() / 8
				if nbytes > 0 {
					fmt.Fprintf(&b, "            EG_READY_STAGE(&ready[%d], epoch, %d, %s, %d);\n",
						st.SignalSlot, st.Blocks, out.Name, nbytes)
				}
			}
			fmt.Fprintf(&b, "            eg_ready_signal(&ready[%d], epoch, 1);\n", st.SignalSlot)
			b.WriteString("        }\n")
		}
		b.WriteString("        return;\n    }\n")
	}
	b.WriteString("}\n")
	return b.String(), spans, nil
}

// TracedCUDA returns the megakernel device source instrumented with iket.cuh
// ([iket.Header]), wrapping each stage device function in iket_warp_begin /
// iket_range_push / iket_range_pop / iket_warp_end. When compiled with
// -DCUDAPROFILE_DISABLE, all instrumentation compiles out to match
// [Megakernel.CUDA].
func (m Megakernel) TracedCUDA() (string, error) {
	src, _, err := m.tracedCudaSource(false)
	return src, err
}

// TracedLineInfoCUDA returns the #line-annotated megakernel device source
// instrumented with iket.cuh ([iket.Header]), wrapping each stage at its
// emitted #line span, along with the 1-based [StageLineSpan] for each stage in
// the returned string.
func (m Megakernel) TracedLineInfoCUDA() (string, []StageLineSpan, error) {
	return m.tracedCudaSource(true)
}

// TracedLauncher returns the host launch helpers for [Megakernel.TracedCUDA].
func (m Megakernel) TracedLauncher() (string, error) {
	if len(m.Stages) == 0 || !cIdent(m.Name) {
		return "", fmt.Errorf("megakernel: invalid megakernel %q", m.Name)
	}
	if err := m.implErr(false); err != nil {
		return "", err
	}
	untraced, err := m.Launcher()
	if err != nil {
		return "", err
	}
	params := m.params()
	names := paramNames(params)
	grid, block := m.Grid()
	smem := m.SharedBytes()

	var b strings.Builder
	b.WriteString("#if !defined(CUDAPROFILE_DISABLE)\n")
	fmt.Fprintf(&b, "inline void %s_launch(%s, void* prof, cudaStream_t stream) {\n",
		m.Name, strings.Join(params, ", "))
	if smem > 0 {
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", smem)
		fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", m.Name)
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s, static_cast<unsigned char*>(prof));\n}\n",
			m.Name, strings.Join(names, ", "))
	} else {
		fmt.Fprintf(&b, "    const dim3 grid(%d), block(%d);\n", grid[0], block[0])
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, %s, static_cast<unsigned char*>(prof));\n}\n",
			m.Name, strings.Join(names, ", "))
	}
	fmt.Fprintf(&b, "\ninline void %s_run(%s, void* prof, cudaStream_t stream) {\n    %s_launch(%s, prof, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	fmt.Fprintf(&b, "\ninline void %s_launch(%s, cudaStream_t stream) {\n    %s_launch(%s, nullptr, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	fmt.Fprintf(&b, "\ninline void %s_run(%s, cudaStream_t stream) {\n    %s_launch(%s, nullptr, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	b.WriteString("#else\n")
	b.WriteString(untraced)
	fmt.Fprintf(&b, "\ninline void %s_launch(%s, void* prof, cudaStream_t stream) {\n    (void)prof;\n    %s_launch(%s, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	fmt.Fprintf(&b, "\ninline void %s_run(%s, void* prof, cudaStream_t stream) {\n    (void)prof;\n    %s_run(%s, stream);\n}\n",
		m.Name, strings.Join(params, ", "), m.Name, strings.Join(names, ", "))
	b.WriteString("#endif\n")
	return b.String(), nil
}

// TracedSource returns a complete translation unit with [Prelude],
// [Megakernel.TracedCUDA], and [Megakernel.TracedLauncher].
func (m Megakernel) TracedSource() (string, error) {
	src, err := m.TracedCUDA()
	if err != nil {
		return "", err
	}
	l, err := m.TracedLauncher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// InstrumentedSource returns a complete translation unit with [Prelude],
// [Megakernel.TracedLineInfoCUDA], and [Megakernel.TracedLauncher], along with
// the 1-based [StageLineSpan] for each stage in the returned translation unit.
func (m Megakernel) InstrumentedSource() (string, []StageLineSpan, error) {
	src, spans, err := m.TracedLineInfoCUDA()
	if err != nil {
		return "", nil, err
	}
	l, err := m.TracedLauncher()
	if err != nil {
		return "", nil, err
	}
	shift := strings.Count(Prelude, "\n") + 1
	for i := range spans {
		spans[i].StartLine += shift
		spans[i].EndLine += shift
	}
	return Prelude + "\n" + src + "\n" + l, spans, nil
}

func stageDefaultENode(st MegaStage) string {
	k := st.Kernel
	switch {
	case k.GEMM != nil:
		return OpGEMM
	case k.Tile != nil:
		return "tile_gemm"
	case k.MMA != nil:
		return "skinny_mma"
	case k.UMMA != nil:
		return "umma_gemm"
	case k.Quant != nil:
		return "nvfp4_quant"
	case k.Row != nil:
		return OpMap
	case k.RoPE != nil:
		return "qk_rope_kv"
	case k.Attention != nil:
		return OpPagedAttn
	case k.TopK != nil:
		return "topk"
	case k.Align != nil:
		return "expert_align"
	case k.ExpertSum != nil:
		return "expert_sum"
	default:
		return "stage"
	}
}

func stageDefaultMembers(st MegaStage, chosen string) []string {
	var members []string
	if chosen != "" {
		members = append(members, chosen)
	}
	k := st.Kernel
	if k.GEMM != nil {
		if ep := k.GEMM.Epilogue.String(); ep != "" && ep != "$0" {
			members = append(members, "fn:"+ep)
		}
		if k.GEMM.Tail != nil {
			for _, v := range k.GEMM.Tail.Values {
				if v.Reduce != "" {
					members = append(members, v.Reduce)
				} else if bs := v.Body.String(); bs != "" {
					members = append(members, OpMap+":fn:"+bs)
				}
			}
		}
	}
	if k.Row != nil {
		for _, v := range k.Row.Values {
			if v.Reduce != "" {
				members = append(members, v.Reduce)
			} else if bs := v.Body.String(); bs != "" {
				members = append(members, OpMap+":fn:"+bs)
			}
		}
	}
	return members
}

func stageDefaultShape(m Megakernel, st MegaStage, idx int) []int {
	if len(st.Kernel.Shape) > 0 {
		return slices.Clone(st.Kernel.Shape)
	}
	if len(st.Outputs) > 0 && len(st.Outputs[0].Shape) > 0 {
		return slices.Clone(st.Outputs[0].Shape)
	}
	if idx == len(m.Stages)-1 && len(m.Output.Shape) > 0 {
		return slices.Clone(m.Output.Shape)
	}
	k := st.Kernel
	switch {
	case k.GEMM != nil:
		n := k.GEMM.N
		if k.GEMM.GLU {
			n /= 2
		}
		return []int{max(k.M, 1), max(n, 1)}
	case k.Tile != nil:
		return []int{max(k.M, 1), max(k.Tile.N, 1)}
	case k.MMA != nil:
		return []int{max(k.M, 1), max(k.MMA.N, 1)}
	case k.Row != nil:
		return []int{max(k.Rows, 1), max(k.Row.D, 1)}
	case k.RoPE != nil:
		return []int{max(k.M, 1), max(k.RoPE.NumHeads*k.RoPE.HeadDim, 1)}
	case k.Attention != nil:
		return []int{max(k.Batch, 1), max(k.Attention.Hq*64, 1)}
	default:
		return []int{max(k.Rows, max(k.M, 1))}
	}
}

// RegionTable returns the stage-to-e-graph provenance table for m.
func (m Megakernel) RegionTable() ([]StageRegionEntry, error) {
	reg, err := m.IKETNames()
	if err != nil {
		return nil, err
	}
	table := make([]StageRegionEntry, len(m.Stages))
	for i, st := range m.Stages {
		rname := st.RegionName()
		id, _ := reg.ID(rname)
		eclass := st.Kernel.EClass
		if eclass == 0 {
			eclass = egraph.Id(i + 1)
		}
		chosen := st.Kernel.ChosenENode
		if chosen == "" {
			chosen = stageDefaultENode(st)
		}
		members := slices.Clone(st.Kernel.FusedMembers)
		if len(members) == 0 {
			members = stageDefaultMembers(st, chosen)
		}
		memberClasses := slices.Clone(st.Kernel.MemberClasses)
		if len(memberClasses) == 0 {
			memberClasses = []egraph.Id{eclass}
		}
		shape := stageDefaultShape(m, st, i)
		table[i] = StageRegionEntry{
			Region:        rname,
			EventID:       id,
			StageIndex:    i,
			StageName:     st.Name,
			EClass:        eclass,
			ChosenENode:   chosen,
			FusedMembers:  members,
			MemberClasses: memberClasses,
			Shape:         shape,
			LoopCarried:   st.LoopCarried || st.Kernel.LoopCarried,
		}
	}
	return table, nil
}

// IKETDAG returns the compile-time region dependency [*iket.DAG] for m whose
// regions correspond to m's stages and whose directed edges match the
// inter-stage data dependencies (WaitSlots / SignalSlot).
func (m Megakernel) IKETDAG() (*iket.DAG, error) {
	rtable, err := m.RegionTable()
	if err != nil {
		return nil, err
	}
	dagName := m.Name
	if len(dagName) > iket.MaxEventNameLen {
		dagName = dagName[:15] + "_" + dagName[len(dagName)-16:]
	}
	dag, err := iket.NewDAG(dagName)
	if err != nil {
		return nil, err
	}
	for _, entry := range rtable {
		if !slices.Contains(dag.Regions, entry.Region) {
			dag.Regions = append(dag.Regions, entry.Region)
		}
	}
	slices.Sort(dag.Regions)

	for i, st := range m.Stages {
		dstRegion := rtable[i].Region
		for _, ws := range st.WaitSlots {
			if ws < 0 || ws >= len(m.Stages) {
				return nil, fmt.Errorf("megakernel %s: stage %d wait slot %d out of range 0..%d",
					m.Name, i, ws, len(m.Stages)-1)
			}
			srcRegion := rtable[ws].Region
			label := fmt.Sprintf("slot_%d", ws)
			if len(m.Stages[ws].Outputs) > 0 && m.Stages[ws].Outputs[0].Name != "" {
				label = m.Stages[ws].Outputs[0].Name
				if len(label) > iket.MaxEventNameLen {
					label = label[:iket.MaxEventNameLen]
				}
			}
			if err := dag.AddEdge(srcRegion, dstRegion, label, "ready_slot"); err != nil {
				return nil, err
			}
		}
	}
	if err := dag.Validate(); err != nil {
		return nil, err
	}
	return dag, nil
}
