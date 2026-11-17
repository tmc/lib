package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"strings"
)

// TileGEMM computes out[m, n] = Epilogue(Σ_k x[m, k] · W[n, k], extras...)
// for many BF16 activation rows with mma.sync m16n8k16 tensor-core tiles
// and FP32 accumulation: prefill projections and batched MoE experts.
//
// Each block of 8 warps (2 × 4) owns a BM × BN output tile and streams
// BK = 64 slices of x and W through a Stages-deep cp.async ring in shared
// memory. BF16 weights feed ldmatrix directly; NVFP4 weights stay packed in
// shared memory and widen to BF16 fragments in registers (e2m1 · block
// scale is exact in BF16), with the global scale applied in the epilogue.
//
// With Grouped, W holds Experts matrices back to back and rows
// offsets[e] .. offsets[e+1] of x use matrix e (the expert-sorted layout of
// a MoE). With Gather, row m of the operand is x[rows[m]] while row m of
// out stays m, so tokens need not be copied into expert order.
type TileGEMM struct {
	Name     string
	N, K     int
	Weight   WeightFormat // WeightBF16 or WeightNVFP4
	Out      DType        // BF16 or F32
	Epilogue Lambda       // $0 is the accumulator; zero value means $0
	Extras   []Operand
	Grouped  bool
	// GLU pairs W's two halves: out has N/2 columns and the epilogue's $0
	// and $1 are the accumulators of columns c and c + N/2 (W13 rows
	// [:N/2] gate, [N/2:] up), so (mul (silu $0) $1) is SwiGLU
	// (moe8_moe_w4a16/reference.py:103-104). Extras follow as $2, ....
	GLU bool
	// WGMMA uses sm_90a warpgroup MMA (wgmma.mma_async m64nBNk16) from
	// shared-memory descriptors instead of mma.sync: two warpgroups each
	// own 64 rows of a 128 × BN tile.
	WGMMA  bool
	Gather bool
	// SumSq adds a parameter float ss[m_total, Nout/32] after out (Nout =
	// N, or N/2 with GLU): ss[m][j] is the sum of squares of the FP32
	// epilogue values of row m in columns 32j .. 32j+31, before rounding to
	// Out, summed in a fixed order. Σ_j ss[m][j] / Nout is the mean square
	// a following RMS norm needs (the MoE post-expert norm,
	// moe8_moe_w4a16/reference.py:88-90), so the norm need not reread out
	// to find it.
	SumSq bool
	// Repacked selects the RepackNVFP4WGMMA weight layout when WGMMA and
	// Weight == WeightNVFP4: w holds uint32 fragment words [N/128, K/64, 256, 4]
	// and w_sf holds E4M3 scale bytes [N/128, K/64, 256, 8], which the kernel
	// widens to core-matrix shared memory with 9-instruction dequant9 or
	// nibble-shift + bf16x2 scale multiply.
	Repacked bool
	// CompactScales stores one eight-byte scale set per four consumer lanes.
	// It requires warp-specialized, repacked NVFP4 weights.
	CompactScales bool
	// DequantWords selects the bitopt sub-byte unpack width when Repacked is
	// true: 0 or 1 uses 1-word per-subtile unpacking, and 2 uses the 2-word
	// NVFP4Program2Word (eg_dequant_2w, 16 instructions across 2 words
	// via RepackNVFP4Dequant2Word).
	DequantWords int
	// Swizzle128B stages WGMMA shared-memory tiles in 128-byte XOR-swizzled
	// lines (offset ^ (((offset >> 7) & 7) << 4)) and emits 128B-swizzled
	// WGMMA descriptors (layout mode 1, bits [63:62] = 1). Without WGMMA,
	// for BF16 weights, it stores the mma.sync tiles' 64-element rows
	// unpadded, with row r's 16-byte chunk c at chunk c ^ (r & 7), so that
	// ldmatrix stays free of bank conflicts in 8/9 of the shared memory:
	// a 3-stage 128x128 tile then fits in 99 KB.
	Swizzle128B bool
	// GroupM, when > 1, orders CTA (tile_m, tile_n) coordinates in GroupM-row
	// M-bands so concurrently scheduled blocks share A and B tiles in L2 cache.
	GroupM int
	// StreamK, when > 0, launches a persistent Stream-K grid of StreamK
	// blocks (one or two per SM) in place of one block per tile. The
	// tiles × K/BK k-steps, in tile-major order, are divided evenly: block
	// b takes iterations [b·T/StreamK, (b+1)·T/StreamK) of T, so a tile
	// may be split across blocks. Thread 0 computes each tile segment's
	// bounds and broadcasts them through shared memory, so that the
	// k-loop around the wgmma is warpgroup-uniform and ptxas does not
	// serialize it (C7519). A block that covers part of a tile stores its
	// FP32 partial in the workspace ws (see [TileGEMM.WorkspaceBytes]);
	// the last to arrive sums the tile's partials in block order and runs
	// the epilogue, so the result does not depend on which block finishes
	// last. Grouped is not supported.
	StreamK int
	// WarpSpecialized, with WGMMA and Swizzle128B, runs 384-thread blocks:
	// one producer warpgroup fills a Stages-deep shared-memory ring with
	// cp.async.bulk copies that complete on full[stage] mbarriers, and two
	// consumer warpgroups wait on full[stage], run wgmma and release the
	// stage on empty[stage]. With WeightNVFP4 (which needs Repacked) the
	// product is computed transposed: the weights are wgmma's A operand,
	// dequantized in registers from RepackNVFP4WGMMA fragments, each consumer
	// warpgroup owning 64 of the tile's BN = 128 weight rows, and BM (64 or
	// 128) tokens of x are the B operand. SumSq is not supported with
	// WeightNVFP4. StreamK and one-word DequantWords are not supported;
	// DequantWords 2 uses RepackNVFP4Dequant2Word.
	WarpSpecialized bool
	// VectorActivationLoads replaces the warp-specialized activation bulk
	// copies with aligned vector loads and shared stores. Every producer
	// publishes its stores through an async-proxy fence and a 128-thread
	// named barrier before thread 0 releases the full-stage mbarrier.
	// It requires warp-specialized, repacked, two-word NVFP4 weights.
	// The launcher returns cudaError_t; callers must check that status and
	// separately observe asynchronous execution errors at their usual gate.
	VectorActivationLoads bool
	// BlackwellFP4, when Weight == WeightNVFP4 and !WGMMA, emits Blackwell
	// (sm_100a / sm_120a / sm_121a GB10) hardware cvt.rn.f16x2.e2m1x2 nibble
	// widening alongside F16 m16n8k16 tensor-core accumulation.
	BlackwellFP4 bool

	BM, BN int // 64 or 128 (BN 256 with WGMMA); 0 means 128
	Stages int // 2 to 4; 0 means 3
}

const blackwellFP4Helpers = tcgen05.BlackwellFP4Helpers

func (g TileGEMM) norm() (TileGEMM, error) {
	if !cIdent(g.Name) {
		return g, fmt.Errorf("tile gemm: bad name %q", g.Name)
	}
	if g.BM == 0 {
		g.BM = 128
	}
	if g.BN == 0 {
		g.BN = 128
	}
	if g.Stages == 0 {
		g.Stages = 3
	}
	swapAB := g.WarpSpecialized && g.Weight == WeightNVFP4
	if g.WarpSpecialized && (!g.WGMMA || !g.Swizzle128B) {
		return g, fmt.Errorf("tile gemm %s: WarpSpecialized requires WGMMA and Swizzle128B", g.Name)
	}
	if g.WarpSpecialized && (g.StreamK > 0 || g.DequantWords == 1) {
		return g, fmt.Errorf("tile gemm %s: WarpSpecialized does not support StreamK or one-word DequantWords", g.Name)
	}
	if g.CompactScales && (!swapAB || !g.Repacked) {
		return g, fmt.Errorf("tile gemm %s: CompactScales requires warp-specialized repacked NVFP4", g.Name)
	}
	if g.VectorActivationLoads && (!swapAB || !g.Repacked || g.DequantWords != 2) {
		return g, fmt.Errorf("tile gemm %s: VectorActivationLoads requires warp-specialized repacked two-word NVFP4", g.Name)
	}
	if swapAB && (!g.Repacked || g.SumSq) {
		return g, fmt.Errorf("tile gemm %s: WarpSpecialized WeightNVFP4 requires Repacked and does not support SumSq", g.Name)
	}
	if g.WGMMA && g.BM != 128 && !(swapAB && g.BM == 64) {
		return g, fmt.Errorf("tile gemm %s: WGMMA needs BM 128", g.Name)
	}
	if g.Swizzle128B && !g.WGMMA && g.Weight != WeightBF16 {
		return g, fmt.Errorf("tile gemm %s: Swizzle128B without WGMMA requires BF16 weights", g.Name)
	}
	if g.GroupM < 0 {
		return g, fmt.Errorf("tile gemm %s: negative GroupM %d", g.Name, g.GroupM)
	}
	if g.StreamK < 0 {
		return g, fmt.Errorf("tile gemm %s: negative StreamK %d", g.Name, g.StreamK)
	}
	if g.StreamK > 0 && g.Grouped {
		return g, fmt.Errorf("tile gemm %s: StreamK does not support Grouped", g.Name)
	}
	if g.Repacked && (!g.WGMMA || g.Weight != WeightNVFP4 || g.BN != 128) {
		return g, fmt.Errorf("tile gemm %s: Repacked requires WGMMA, WeightNVFP4 and BN 128", g.Name)
	}
	if g.DequantWords < 0 || g.DequantWords > 2 || (g.DequantWords > 0 && !g.Repacked) {
		return g, fmt.Errorf("tile gemm %s: DequantWords %d requires Repacked and must be 0, 1 or 2", g.Name, g.DequantWords)
	}
	if g.BlackwellFP4 && (g.Weight != WeightNVFP4 || g.WGMMA) {
		return g, fmt.Errorf("tile gemm %s: BlackwellFP4 requires WeightNVFP4 without WGMMA", g.Name)
	}
	if g.BM != 64 && g.BM != 128 || g.BN != 64 && g.BN != 128 && !(g.WGMMA && g.BN == 256) || g.Stages < 2 || g.Stages > 4 {
		return g, fmt.Errorf("tile gemm %s: unsupported tile %dx%d, %d stages", g.Name, g.BM, g.BN, g.Stages)
	}
	if g.N < 1 || g.N%g.BN != 0 || g.K < 64 || g.K%64 != 0 || (g.Weight == WeightE4M3 && g.Swizzle128B && (g.K < 128 || g.K%128 != 0)) {
		return g, fmt.Errorf("tile gemm %s: N %d must be a multiple of %d and K %d of 64 (128 for Swizzle128B E4M3)", g.Name, g.N, g.BN, g.K)
	}
	if g.Weight == WeightE4M3 && !g.WGMMA {
		return g, fmt.Errorf("tile gemm %s: WeightE4M3 requires WGMMA", g.Name)
	}
	if g.Weight != WeightBF16 && g.Weight != WeightNVFP4 && g.Weight != WeightE4M3 {
		return g, fmt.Errorf("tile gemm %s: weight %v unsupported", g.Name, g.Weight)
	}
	if g.Out != BF16 && g.Out != F32 {
		return g, fmt.Errorf("tile gemm %s: out must be BF16 or F32", g.Name)
	}
	if g.Epilogue.root == nil {
		g.Epilogue = Identity
	}
	acc := 1
	if g.GLU {
		acc = 2
		if (g.N/2)%(g.BN/2) != 0 {
			return g, fmt.Errorf("tile gemm %s: GLU half width %d is not a multiple of %d", g.Name, g.N/2, g.BN/2)
		}
	}
	if g.Epilogue.Arity() > acc+len(g.Extras) {
		return g, fmt.Errorf("tile gemm %s: epilogue uses $%d, have %d accumulators and %d extras", g.Name, g.Epilogue.Arity()-1, acc, len(g.Extras))
	}
	seen := map[string]bool{"x": true, "rows": true, "w": true, "w_sf": true, "w_gs": true, "offsets": true, "out": true, "ss": true, "ws": true, "m_total": true}
	for _, e := range g.Extras {
		if !cIdent(e.Name) || seen[e.Name] || e.DType != F32 && e.DType != BF16 || e.Broadcast < PerCol || e.Broadcast > Full {
			return g, fmt.Errorf("tile gemm %s: bad extra %+v", g.Name, e)
		}
		seen[e.Name] = true
	}
	return g, nil
}

// WorkspaceBytes reports the bytes of workspace ws that the kernel needs
// when StreamK > 0, or 0 without Stream-K: two BM × BN FP32 partial tiles
// per block, then StreamK int32 arrival counters. The counters, the last
// 4·StreamK bytes, must be zero before the first launch; the kernel leaves
// them zero, so a CUDA graph can replay it.
func (g TileGEMM) WorkspaceBytes() int {
	g, err := g.norm()
	if err != nil || g.StreamK == 0 {
		return 0
	}
	return 4 * (2*g.StreamK*g.BM*g.BN + g.StreamK)
}

// SharedBytes returns the dynamic shared memory one block uses.
func (g TileGEMM) SharedBytes() int {
	g, err := g.norm()
	if err != nil {
		return 0
	}
	if g.WarpSpecialized {
		stage := (g.BM + g.BN) * 128
		if g.Weight == WeightNVFP4 {
			scaleBytes := 256 * 8
			if g.CompactScales {
				scaleBytes = 64 * 8
			}
			stage = (g.BM*128 + 256*16 + scaleBytes + 1023) / 1024 * 1024
		}
		// The stages, their full and empty mbarriers, and slack to align the
		// ring to 1024 bytes.
		return g.Stages*stage + 2*g.Stages*8 + 1024
	}
	if g.WGMMA {
		if g.Weight == WeightNVFP4 {
			if g.Repacked {
				return g.Stages * (g.BM*64*2 + g.BN*64*2 + 256*(16+8))
			}
			stage := g.BM*64*2 + g.BN*64*2 + g.BN*(32+4)
			if g.Swizzle128B {
				stage = (stage + 1023) / 1024 * 1024
			}
			return g.Stages * stage
		}
		if g.Weight == WeightE4M3 && !g.Swizzle128B {
			return g.Stages * (g.BM + g.BN) * 64
		}
		return g.Stages * (g.BM + g.BN) * 64 * 2
	}
	if g.Swizzle128B {
		return g.Stages * (g.BM + g.BN) * 64 * 2
	}
	b := g.BN * 72 * 2
	if g.Weight == WeightNVFP4 {
		b = g.BN * (48 + 4)
	}
	return g.Stages * (g.BM*72*2 + b)
}

func (g TileGEMM) params() []string {
	xType := "const uint16_t* __restrict__ x"
	if g.Weight == WeightE4M3 {
		xType = "const uint8_t* __restrict__ x"
	}
	p := []string{"int m_total", xType}
	if g.Gather {
		p = append(p, "const int32_t* __restrict__ rows")
	}
	switch g.Weight {
	case WeightNVFP4:
		if g.WGMMA && g.Repacked {
			p = append(p, "const uint32_t* __restrict__ w", "const uint8_t* __restrict__ w_sf", "const float* __restrict__ w_gs")
		} else {
			p = append(p, "const uint8_t* __restrict__ w", "const uint8_t* __restrict__ w_sf", "const float* __restrict__ w_gs")
		}
	case WeightE4M3:
		p = append(p, "const uint8_t* __restrict__ w")
	default:
		p = append(p, "const uint16_t* __restrict__ w")
	}
	if g.Grouped {
		p = append(p, "const int32_t* __restrict__ offsets")
	}
	for _, e := range g.Extras {
		p = append(p, "const "+e.DType.cType()+"* __restrict__ "+e.Name)
	}
	p = append(p, g.Out.cType()+"* __restrict__ out")
	if g.SumSq {
		p = append(p, "float* __restrict__ ss")
	}
	if g.StreamK > 0 {
		p = append(p, "float* __restrict__ ws")
	}
	return p
}

// Grid returns the grid and block for m rows (the most rows of any expert
// when Grouped) and experts experts (1 unless Grouped).
func (g TileGEMM) Grid(m, experts int) (grid, block [3]int) {
	g, err := g.norm()
	if err != nil {
		return
	}
	if g.StreamK > 0 {
		return [3]int{g.StreamK, 1, 1}, [3]int{256, 1, 1}
	}
	threads := 256
	if g.WarpSpecialized {
		threads = 384
	}
	return [3]int{g.N / g.BN, (m + g.BM - 1) / g.BM, experts}, [3]int{threads, 1, 1}
}

// CUDA returns the kernel source.
func (g TileGEMM) CUDA() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	extras := make([]tcgen05.CUDALowerOperand, len(g.Extras))
	for i, e := range g.Extras {
		extras[i] = tcgen05.CUDALowerOperand{
			Name:      e.Name,
			DType:     tcgen05.CUDALowerDType(e.DType),
			Broadcast: tcgen05.CUDALowerBroadcast(e.Broadcast),
		}
	}
	return tcgen05.CUDALowerTileGEMMOpts{
		Name: g.Name, N: g.N, K: g.K,
		Weight:       tcgen05.CUDALowerWeight(g.Weight),
		Out:          tcgen05.CUDALowerDType(g.Out),
		Epilogue:     g.Epilogue.String(),
		EpilogueCUDA: g.Epilogue.CUDA, Extras: extras,
		Grouped: g.Grouped, GLU: g.GLU, WGMMA: g.WGMMA,
		Gather: g.Gather, SumSq: g.SumSq, Repacked: g.Repacked,
		CompactScales: g.CompactScales, DequantWords: g.DequantWords,
		Swizzle128B: g.Swizzle128B, GroupM: g.GroupM, StreamK: g.StreamK,
		WarpSpecialized:       g.WarpSpecialized,
		VectorActivationLoads: g.VectorActivationLoads,
		BlackwellFP4:          g.BlackwellFP4,
		BM:                    g.BM, BN: g.BN, Stages: g.Stages,
		Params:    g.params(),
		Dequant1W: nvfp4Prog1.CUDA("eg_dequant_1w"),
		Dequant2W: nvfp4Prog2.CUDA("eg_dequant_2w"),
	}.CUDA()
}

// Launcher returns a host function
//
//	void Name_launch(int m, [int max_rows, int experts,] <params...>, cudaStream_t stream)
//
// where m is x's row count and, when Grouped, max_rows bounds any expert's
// rows (the grid is fixed by it, so the launch can be graph-captured).
// With VectorActivationLoads, the return type is cudaError_t: attribute and
// immediate launch errors are returned without a device synchronization.
func (g TileGEMM) Launcher() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	params := g.params()[1:]
	names := []string{"m"}
	for _, p := range params {
		f := strings.Fields(p)
		names = append(names, f[len(f)-1])
	}
	var b strings.Builder
	head := "int m"
	rows, experts := "m", "1"
	if g.Grouped {
		head, rows, experts = "int m, int max_rows, int experts", "max_rows", "experts"
	}
	if g.VectorActivationLoads {
		fmt.Fprintf(&b, "inline cudaError_t %s_launch(%s, %s, cudaStream_t stream) {\n", g.Name, head, strings.Join(params, ", "))
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", g.SharedBytes())
		if g.Grouped {
			b.WriteString("    if (m < 0 || max_rows < 0 || experts < 0) return cudaErrorInvalidValue;\n")
		} else {
			b.WriteString("    if (m < 0) return cudaErrorInvalidValue;\n")
		}
		fmt.Fprintf(&b, "    const dim3 grid(%d, %s / %d + (%s %% %d != 0), %s), block(384);\n", g.N/g.BN, rows, g.BM, rows, g.BM, experts)
		b.WriteString("    if (grid.y == 0 || grid.z == 0) return cudaSuccess;\n")
		fmt.Fprintf(&b, "    const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n", g.Name)
		b.WriteString("    if (attr != cudaSuccess) return attr;\n")
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n", g.Name, strings.Join(names, ", "))
		b.WriteString("    return cudaPeekAtLastError();\n}\n")
		return b.String(), nil
	}
	fmt.Fprintf(&b, "inline void %s_launch(%s, %s, cudaStream_t stream) {\n", g.Name, head, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    constexpr int smem = %d;\n", g.SharedBytes())
	fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", g.Name)
	if g.StreamK > 0 {
		fmt.Fprintf(&b, "    const dim3 grid(%d, 1, 1), block(256);\n", g.StreamK)
		fmt.Fprintf(&b, "    if (m > 0) EG_LAUNCH(%s, grid, block, smem, stream, %s);\n}\n", g.Name, strings.Join(names, ", "))
	} else {
		_, block := g.Grid(0, 1)
		fmt.Fprintf(&b, "    const dim3 grid(%d, (%s + %d) / %d, %s), block(%d);\n", g.N/g.BN, rows, g.BM-1, g.BM, experts, block[0])
		fmt.Fprintf(&b, "    if (grid.y > 0 && grid.z > 0) EG_LAUNCH(%s, grid, block, smem, stream, %s);\n}\n", g.Name, strings.Join(names, ", "))
	}
	return b.String(), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (g TileGEMM) Source() (string, error) {
	src, err := g.CUDA()
	if err != nil {
		return "", err
	}
	l, err := g.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// Reference computes the [m, N] output ([m, N/2] with GLU) in float64
// with the epilogue in FP32. w holds one weight set, or one per expert when Grouped; rows and
// offsets are as the kernel takes them (nil when unused).
func (g TileGEMM) Reference(m int, x []uint16, rows, offsets []int32, w []GEMMWeights, extras [][]float32) ([]float32, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	if len(extras) != len(g.Extras) || g.Gather != (rows != nil) || g.Grouped != (offsets != nil) {
		return nil, fmt.Errorf("tile gemm %s reference: bad inputs", g.Name)
	}
	if !g.Grouped {
		offsets = []int32{0, int32(m)}
	}
	if len(w) != len(offsets)-1 || offsets[0] != 0 || int(offsets[len(offsets)-1]) != m {
		return nil, fmt.Errorf("tile gemm %s reference: %d weight sets for %d groups", g.Name, len(w), len(offsets)-1)
	}
	xRow := func(i int) []uint16 {
		if rows != nil {
			i = int(rows[i])
		}
		return x[i*g.K : (i+1)*g.K]
	}
	epi, ops, d := g.Epilogue, g.Extras, g.Out
	if g.GLU {
		epi, ops, d = Identity, nil, F32
	}
	out := make([]float32, m*g.N)
	for e := range w {
		var idx []int
		for i := offsets[e]; i < offsets[e+1]; i++ {
			idx = append(idx, int(i))
		}
		if err := gemmRows(g.N, g.K, g.Weight, w[e], xRow, idx, epi, ops, extras, d, out); err != nil {
			return nil, fmt.Errorf("tile gemm %s reference: %w", g.Name, err)
		}
	}
	if !g.GLU {
		return out, nil
	}
	half := g.N / 2
	glu := make([]float32, m*half)
	for i := range m {
		for c := range half {
			args := []float32{out[i*g.N+c], out[i*g.N+half+c]}
			for j, o := range g.Extras {
				switch o.Broadcast {
				case PerCol:
					args = append(args, extras[j][c])
				case PerRow:
					args = append(args, extras[j][i])
				default:
					args = append(args, extras[j][i*half+c])
				}
			}
			glu[i*half+c] = g.Out.Round(g.Epilogue.Eval(args...))
		}
	}
	return glu, nil
}
