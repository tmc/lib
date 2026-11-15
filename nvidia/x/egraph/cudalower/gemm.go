package cudalower

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudakernel"
)

// A WeightFormat is how a GEMM's weight matrix W [N, K] is stored.
type WeightFormat uint8

const (
	// WeightBF16 is w: BF16 [N, K].
	WeightBF16 WeightFormat = iota + 1
	// WeightBF16HiLo is w_hi, w_lo: BF16 [N, K] each, with W = hi + lo as
	// split by [SplitBF16]. It carries FP32 router weights at BF16 speed
	// (moe8_bf16_proj/reference.py:28-29).
	WeightBF16HiLo
	// WeightNVFP4 is w: E2M1 [N, K/2] (element 2i in the low nibble), w_sf:
	// E4M3 [N, K/16] block scales, and w_gs: one FP32 global scale, with
	// W = e2m1 · sf · gs (moe8_moe_w4a16/nvfp4.py:90-97).
	WeightNVFP4
	// WeightE4M3 is w: E4M3 [N, K] with E4M3 activations x [M, K] (for
	// [TileGEMM] with WGMMA). Per-tensor or per-column scales can be
	// applied via [TileGEMM.Epilogue] and [TileGEMM.Extras].
	WeightE4M3
)

func (f WeightFormat) String() string {
	switch f {
	case WeightBF16:
		return "bf16"
	case WeightBF16HiLo:
		return "bf16hilo"
	case WeightNVFP4:
		return "nvfp4"
	case WeightE4M3:
		return "e4m3"
	}
	return fmt.Sprintf("WeightFormat(%d)", uint8(f))
}

// chunk is the number of K values one lane loads in one 16-byte weight load.
func (f WeightFormat) chunk() int {
	if f == WeightNVFP4 {
		return 32
	}
	return 8
}

// A Broadcast says how an epilogue operand indexes the [M, N] output.
type Broadcast uint8

const (
	PerCol Broadcast = iota + 1 // operand [N], indexed by n
	PerRow                      // operand [M], indexed by m
	Full                        // operand [M, N]
)

// An Operand is an extra epilogue input, available to the epilogue lambda as
// $1, $2, ... in order.
type Operand struct {
	Name      string
	DType     DType // F32 or BF16
	Broadcast Broadcast
}

func (o Operand) index(m, n, cols string) string {
	switch o.Broadcast {
	case PerCol:
		return n
	case PerRow:
		return m
	}
	return m + " * " + cols + " + " + n
}

func (o Operand) load(m, n, cols string) string {
	e := o.Name + "[" + o.index(m, n, cols) + "]"
	if o.DType == BF16 {
		return "eg_bf16_to_f32(" + e + ")"
	}
	return e
}

// SkinnyGEMM computes out[m, n] = Epilogue(Σ_k x[m, k] · W[n, k], extras...)
// for M ≤ MaxM BF16 activation rows with FP32 accumulation: the decode-time
// projections, where streaming W from HBM is the whole cost.
//
// Each block owns RowsPerBlock rows of W; its warps split K, each lane
// streams 16 bytes of every owned row per step with an L1-bypassing load, and
// the warps reduce through shared memory. With SplitK > 1, blocks along
// gridDim.y split K further: each writes FP32 partials to a workspace, and
// the last block to finish a column group (counted with an atomic that it
// then resets, so the kernel stays graph-replayable) sums them in a fixed
// order and applies the epilogue.
//
// K is a multiple of 32 times the weight format's values per 16 bytes (256
// for BF16) times SplitK, or, for WeightBF16 without split K, any positive
// size: the values past the last multiple of 256 are then read one per
// thread, and all of K is if K is not a multiple of 8.
type SkinnyGEMM struct {
	Name     string
	N, K     int
	MaxM     int // kernels are instantiated for M = 1..MaxM
	Weight   WeightFormat
	Out      DType  // BF16 or F32
	Epilogue Lambda // $0 is the accumulator; zero value means $0
	Extras   []Operand

	// X is x's dtype: BF16 (the zero value) or F32. The kernel rounds an
	// F32 x to BF16 as it loads it, so casting an FP32 activation to BF16
	// needs no kernel of its own.
	X DType

	// GLU pairs the two halves of W's rows: out has N/2 columns and
	// out[m, n] = Epilogue(acc[m, n], acc[m, N/2+n], extras...), so a gated
	// activation such as SwiGLU's (mul (silu $0) $1) needs no kernel of
	// its own. Each block owns RowsPerBlock/2 rows of each half; extras
	// index the [M, N/2] output.
	GLU bool

	// Tail, when set, is a row kernel over out's M rows that the block
	// finishing last runs once every block has written out, in place of a
	// launch of its own: a normalization of a one-row out need not run on
	// one CTA after the gemm. TailIn names the Tail parameter that reads
	// out. The kernel takes Tail's other parameters after its own, then
	// tail_count, an int that is zero before the first launch and that
	// the kernel leaves zero. Tail must use 32·Warps threads per block.
	Tail   *RowKernel
	TailIn string

	// RowsPerBlock is the rows of W each block owns. 0 chooses the most of
	// 4 and 2 that leave at least two blocks per multiprocessor of SMs, or,
	// with SMs 0, 1 row: without the device's count, only one row per block
	// cannot leave a multiprocessor idle that more rows per block would fill.
	RowsPerBlock int
	// SMs is the device's multiprocessor count, used only to choose
	// RowsPerBlock.
	SMs int

	Warps  int // per block; 0 means 8
	SplitK int // 0 or 1 means no split
	Unroll int // weight loads in flight per lane per row; 0 means 4

	// Prefetch, when at least 1, unrolls the K loop in batches of Prefetch
	// steps per warp (or the whole split when it has at most Prefetch steps per
	// warp) and issues every weight load of the batch into registers before the
	// activation loads and FMA accumulation.
	Prefetch int

	// BlackwellFP4, when Weight == WeightNVFP4, emits Blackwell
	// (sm_100a / sm_120a / sm_121a GB10) hardware cvt.rn.f16x2.e2m1x2 widening
	// via eg_e2m1x8_to_bf16.
	BlackwellFP4 bool

	// Store says how the kernel writes out. The zero value overwrites it.
	Store GEMMStore

	// FaultSkip adds a const int* fault word as the kernel's last
	// parameter, as described at [cudakernel.Fault]: if the word is
	// nonzero on entry, the kernel returns at once and writes neither out
	// nor its workspace or counters. A null word never skips. It is not
	// supported in a [Megakernel] stage. It is omitted from the JSON
	// encoding when false, so a kernel without it encodes as it did before
	// the option existed.
	FaultSkip bool `json:",omitempty"`
}

// A GEMMStore is how a [SkinnyGEMM] writes its result. The reducing stores
// fuse a tensor-parallel all-reduce into the epilogue: every rank's kernel
// adds its partial product into the same output, which the caller
// initializes (to zero, or to the residual) before any rank adds and reads
// only after every rank has added. They need Out F32, and the order of the
// additions is not fixed.
type GEMMStore uint8

const (
	// StoreWrite writes out[m, n] = v.
	StoreWrite GEMMStore = iota
	// StoreReduceAdd adds v to out[m, n] with red.global.add.f32: ranks on
	// one device, or on peers of one address space, share out.
	StoreReduceAdd
	// StoreMultimemReduceAdd adds v to every copy of out[m, n] with
	// multimem.red.relaxed.sys.global.add.f32, where out is a multicast
	// (NVLS) address bound to each rank's copy. It needs sm_90 or later;
	// the emitted source fails to compile for an earlier target. Under
	// cudahostemu it adds into out, the one copy the host emulates.
	StoreMultimemReduceAdd
)

func (s GEMMStore) String() string {
	switch s {
	case StoreWrite:
		return "write"
	case StoreReduceAdd:
		return "red.add"
	case StoreMultimemReduceAdd:
		return "multimem.red.add"
	}
	return fmt.Sprintf("GEMMStore(%d)", uint8(s))
}

// norm validates g and fills defaults.
func (g SkinnyGEMM) norm() (SkinnyGEMM, error) {
	if !cIdent(g.Name) {
		return g, fmt.Errorf("skinny gemm: bad kernel name %q", g.Name)
	}
	if g.Weight < WeightBF16 || g.Weight > WeightNVFP4 {
		return g, fmt.Errorf("skinny gemm %s: bad weight format", g.Name)
	}
	if g.Out != BF16 && g.Out != F32 {
		return g, fmt.Errorf("skinny gemm %s: output must be bf16 or f32, not %v", g.Name, g.Out)
	}
	if g.MaxM < 1 || g.MaxM > 16 {
		return g, fmt.Errorf("skinny gemm %s: MaxM %d outside 1..16", g.Name, g.MaxM)
	}
	if g.Warps == 0 {
		g.Warps = 8
	}
	if g.SplitK == 0 {
		g.SplitK = 1
	}
	if g.Unroll == 0 {
		g.Unroll = 4
	}
	if g.Epilogue.root == nil {
		g.Epilogue = Identity
	}
	accs := 1
	if g.GLU {
		accs = 2
	}
	if g.Epilogue.Arity() > accs+len(g.Extras) {
		return g, fmt.Errorf("skinny gemm %s: epilogue %s uses %d operands, have %d", g.Name, g.Epilogue, g.Epilogue.Arity(), accs+len(g.Extras))
	}
	if g.X == 0 {
		g.X = BF16
	}
	if g.X != BF16 && g.X != F32 {
		return g, fmt.Errorf("skinny gemm %s: x must be bf16 or f32, not %v", g.Name, g.X)
	}
	for _, e := range g.Extras {
		if !cIdent(e.Name) || e.DType != F32 && e.DType != BF16 || e.Broadcast < PerCol || e.Broadcast > Full {
			return g, fmt.Errorf("skinny gemm %s: bad operand %+v", g.Name, e)
		}
	}
	if g.SMs < 0 {
		return g, fmt.Errorf("skinny gemm %s: %d SMs", g.Name, g.SMs)
	}
	if g.RowsPerBlock == 0 {
		g.RowsPerBlock = 1
		for _, r := range []int{4, 2} {
			if g.SMs > 0 && g.N%r == 0 && g.N/r >= 2*g.SMs && (r <= 2 || g.Weight != WeightNVFP4) {
				g.RowsPerBlock = r
				break
			}
		}
	}
	if g.GLU && g.RowsPerBlock == 1 {
		g.RowsPerBlock = 2
	}
	if g.N <= 0 || g.N%g.RowsPerBlock != 0 {
		return g, fmt.Errorf("skinny gemm %s: N %d not a multiple of %d rows per block", g.Name, g.N, g.RowsPerBlock)
	}
	if g.GLU && g.RowsPerBlock%2 != 0 {
		return g, fmt.Errorf("skinny gemm %s: glu needs an even number of rows per block, have %d", g.Name, g.RowsPerBlock)
	}
	if per := 32 * g.Weight.chunk() * g.SplitK; g.K <= 0 || g.K%per != 0 && (g.Weight != WeightBF16 || g.SplitK != 1) {
		return g, fmt.Errorf("skinny gemm %s: K %d not a multiple of %d", g.Name, g.K, per)
	}
	if g.Warps < 1 || g.Warps > 32 || g.SplitK < 1 || g.Unroll < 1 || g.Prefetch < 0 || 32*g.Warps < g.RowsPerBlock*g.MaxM {
		return g, fmt.Errorf("skinny gemm %s: bad schedule", g.Name)
	}
	if g.BlackwellFP4 && g.Weight != WeightNVFP4 {
		return g, fmt.Errorf("skinny gemm %s: BlackwellFP4 requires WeightNVFP4", g.Name)
	}
	if g.Tail != nil {
		if err := g.checkTail(); err != nil {
			return g, err
		}
	}
	switch g.Store {
	case StoreWrite:
	case StoreReduceAdd, StoreMultimemReduceAdd:
		if g.Out != F32 {
			return g, fmt.Errorf("skinny gemm %s: %v store needs f32 output, not %v", g.Name, g.Store, g.Out)
		}
	default:
		return g, fmt.Errorf("skinny gemm %s: bad store %v", g.Name, g.Store)
	}
	return g, nil
}

// Grid returns the launch grid and block size.
func (g SkinnyGEMM) Grid() (grid, block [3]int, err error) {
	g, err = g.norm()
	if err != nil {
		return grid, block, err
	}
	return [3]int{g.N / g.RowsPerBlock, g.SplitK, 1}, [3]int{32 * g.Warps, 1, 1}, nil
}

// WorkspaceBytes reports the bytes of zero-initialized workspace the kernel
// needs (FP32 partials then int32 counters), or 0 without split-K. The
// counters must be zero before the first launch; the kernel leaves them zero.
func (g SkinnyGEMM) WorkspaceBytes() int {
	g, err := g.norm()
	if err != nil || g.SplitK == 1 {
		return 0
	}
	return 4*g.SplitK*g.MaxM*g.N + 4*(g.N/g.RowsPerBlock)
}

// params lists the kernel's parameters as C declarations.
func (g SkinnyGEMM) params() []string {
	p := []string{"const " + g.X.cType() + "* __restrict__ x"}
	switch g.Weight {
	case WeightBF16:
		p = append(p, "const uint16_t* __restrict__ w")
	case WeightBF16HiLo:
		p = append(p, "const uint16_t* __restrict__ w_hi", "const uint16_t* __restrict__ w_lo")
	case WeightNVFP4:
		p = append(p, "const uint8_t* __restrict__ w", "const uint8_t* __restrict__ w_sf", "const float* __restrict__ w_gs")
	}
	for _, e := range g.Extras {
		p = append(p, "const "+e.DType.cType()+"* __restrict__ "+e.Name)
	}
	p = append(p, g.Out.cType()+"* __restrict__ out")
	if g.SplitK > 1 {
		p = append(p, "float* __restrict__ ws")
	}
	if g.Tail != nil {
		for _, tp := range g.Tail.params()[1:] {
			if paramName(tp) != g.TailIn {
				p = append(p, tp)
			}
		}
		p = append(p, "int* __restrict__ tail_count")
	}
	if g.FaultSkip {
		p = append(p, "const int* __restrict__ fault")
	}
	return p
}

// kMain returns the length of the prefix of K that g's 16-byte steps
// cover. The rest, the K remainder, is read one value per thread: for
// WeightBF16 without split K, K need not be a multiple of 256, and if it is
// not a multiple of 8 the rows of W and x are not 16-byte aligned, so the
// steps cover nothing and the whole of K is the remainder.
func (g SkinnyGEMM) kMain() int {
	if per := 32 * g.Weight.chunk() * g.SplitK; g.K%per == 0 {
		return g.K
	}
	if g.K%g.Weight.chunk() != 0 {
		return 0
	}
	return g.K - g.K%(32*g.Weight.chunk())
}

// paramName returns the name a C parameter declaration declares.
func paramName(decl string) string {
	f := strings.Fields(decl)
	return f[len(f)-1]
}

// checkTail checks that g.Tail can run in g's blocks over g's out.
func (g SkinnyGEMM) checkTail() error {
	t := g.Tail.inBlock(32 * g.Warps)
	if t.Cluster || t.Slots > 0 {
		return fmt.Errorf("skinny gemm %s: tail %s: cluster and slot row kernels cannot be tails", g.Name, t.Name)
	}
	if _, err := t.check(); err != nil {
		return fmt.Errorf("skinny gemm %s: tail: %w", g.Name, err)
	}
	if _, block := t.Grid(1); block[0] != 32*g.Warps {
		return fmt.Errorf("skinny gemm %s: tail %s needs %d threads, have %d", g.Name, t.Name, block[0], 32*g.Warps)
	}
	own := make(map[string]bool)
	tail := g
	tail.Tail = nil
	for _, p := range tail.params() {
		own[paramName(p)] = true
	}
	reads := false
	for _, p := range t.params()[1:] {
		name := paramName(p)
		reads = reads || name == g.TailIn
		if own[name] || name == "tail_count" {
			return fmt.Errorf("skinny gemm %s: tail %s parameter %s collides with the gemm's", g.Name, t.Name, name)
		}
	}
	if !reads {
		return fmt.Errorf("skinny gemm %s: tail %s has no parameter %s", g.Name, t.Name, g.TailIn)
	}
	for _, in := range t.Inputs {
		if in.buffer() == g.TailIn && in.DType != g.Out {
			return fmt.Errorf("skinny gemm %s: tail %s reads %s as %v, out is %v", g.Name, t.Name, g.TailIn, in.DType, g.Out)
		}
	}
	return nil
}

// tailCUDA returns g.Tail as a device function of the block index, which
// runs one block's rows of the row kernel.
func (g SkinnyGEMM) tailCUDA() (string, error) {
	t := g.Tail.inBlock(32 * g.Warps)
	body, err := t.body()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "// %s: row kernel over rows of %d values, run as a skinny gemm's tail.\n", t.Name, t.D)
	fmt.Fprintf(&b, "EG_DEV void %s(\n    unsigned eg_tail_block,\n    %s) {\n", t.Name, strings.Join(t.params(), ",\n    "))
	b.WriteString(strings.ReplaceAll(body, "blockIdx.x", "eg_tail_block"))
	b.WriteString("}\n")
	return b.String(), nil
}

// CUDA returns the kernel source (without [Prelude]). The kernel is
// template <int M> __global__ void Name(params...).
func (g SkinnyGEMM) CUDA() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	R, W, E := g.RowsPerBlock, g.Warps, g.Weight.chunk()
	kMain := g.kMain()
	steps := kMain / (32 * E)
	u := g.Unroll
	fullPrefetch := false
	if g.Prefetch > 0 {
		u = g.Prefetch
		if maxSteps := (steps/g.SplitK + W - 1) / W; maxSteps <= g.Prefetch {
			u = max(maxSteps, 1)
			fullPrefetch = true
		}
	}
	var b strings.Builder
	if g.FaultSkip {
		b.WriteString(cudakernel.FaultSource)
	}
	if g.BlackwellFP4 {
		b.WriteString(blackwellFP4Helpers)
	}
	if g.Tail != nil {
		tail, err := g.tailCUDA()
		if err != nil {
			return "", err
		}
		b.WriteString(tail)
	}
	if g.Store == StoreMultimemReduceAdd {
		b.WriteString("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900 && !defined(EG_EMU) && !defined(EG_HOST_EMU)\n#error \"multimem.red needs sm_90 or later\"\n#endif\n")
	}
	// ldx loads the 8 x values at p as packed BF16 pairs.
	ldx := "eg_ldg16"
	if g.X == F32 {
		b.WriteString(ldgF32BF16x8)
		ldx = "eg_ldg_f32_bf16x8"
	}
	// wrow is weight row r of the block.
	wrow := "(n0 + r)"
	if g.GLU {
		wrow = "(r < R / 2 ? h0 + r : N / 2 + h0 + r - R / 2)"
	}
	fmt.Fprintf(&b, "// %s: out[m,n] = %s over x[M,%d] bf16 · W[%d,%d] %s, M <= %d.\n", g.Name, g.Epilogue, g.K, g.N, g.K, g.Weight, g.MaxM)
	fmt.Fprintf(&b, "template <int M>\n__global__ void __launch_bounds__(%d) %s(\n    %s) {\n", 32*W, g.Name, strings.Join(g.params(), ",\n    "))
	fmt.Fprintf(&b, "    constexpr int N = %d, K = %d, R = %d, WARPS = %d, U = %d, SPLIT = %d, MAXM = %d;\n", g.N, g.K, R, W, u, g.SplitK, g.MaxM)
	b.WriteString("    static_assert(M >= 1 && M <= MAXM, \"M out of range\");\n")
	if g.FaultSkip {
		b.WriteString("    if (cudakernel_faulted(fault)) return;\n")
	}
	fmt.Fprintf(&b, "    constexpr int STEPS = %d;  // 32-lane steps of %d values along K\n", steps, E)
	b.WriteString(`    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = blockIdx.x * R;
    const int first = blockIdx.y * (STEPS / SPLIT), last = first + STEPS / SPLIT;
`)
	if g.GLU {
		b.WriteString("    const int h0 = blockIdx.x * (R / 2); // first column of each half\n")
	}
	if g.Weight == WeightNVFP4 {
		b.WriteString("    const float gs = w_gs[0]; // read before the reduction's barriers\n")
	}
	b.WriteString(`    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.0f;
`)
	if fullPrefetch {
		b.WriteString("    {\n        const int base = first + warp;\n")
	} else {
		b.WriteString("    for (int base = first + warp; base < last; base += WARPS * U) {\n")
	}
	switch g.Weight {
	case WeightBF16, WeightBF16HiLo:
		planes := []string{"w"}
		if g.Weight == WeightBF16HiLo {
			planes = []string{"w_hi", "w_lo"}
		}
		fmt.Fprintf(&b, "        eg_u32x4 wv[U][R][%d];\n", len(planes))
		b.WriteString(`#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
#pragma unroll
            for (int r = 0; r < R; ++r) {
`)
		for i, p := range planes {
			fmt.Fprintf(&b, "                wv[u][r][%d] = s < last ? eg_ldg_stream(%s + (size_t)%s * K + s * 256 + lane * 8) : eg_u32x4{0, 0, 0, 0};\n", i, p, wrow)
		}
		b.WriteString(`            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
            if (s >= last) break;
#pragma unroll
            for (int m = 0; m < M; ++m) {
`)
		fmt.Fprintf(&b, "                const eg_u32x4 xv = %s(x + (size_t)m * K + s * 256 + lane * 8);\n", ldx)
		b.WriteString(`                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float a = acc[r][m];
`)
		for i := range planes {
			fmt.Fprintf(&b, "                    {\n                        const uint32_t ww[4] = {wv[u][r][%d].x, wv[u][r][%d].y, wv[u][r][%d].z, wv[u][r][%d].w};\n", i, i, i, i)
			b.WriteString(`#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            a += eg_bf16_to_f32(xw[j]) * eg_bf16_to_f32(ww[j]);
                            a += eg_bf16_hi_to_f32(xw[j]) * eg_bf16_hi_to_f32(ww[j]);
                        }
                    }
`)
		}
		b.WriteString(`                    acc[r][m] = a;
                }
            }
        }
    }
`)
	case WeightNVFP4:
		b.WriteString(`        eg_u32x4 wv[U][R];
        uint32_t sv[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                // 16 bytes hold 32 codes, k = s*1024 + lane*32 + [0, 32); two block scales.
`)
		fmt.Fprintf(&b, "                wv[u][r] = s < last ? eg_ldg_stream(w + (size_t)%s * (K / 2) + s * 512 + lane * 16) : eg_u32x4{0, 0, 0, 0};\n", wrow)
		fmt.Fprintf(&b, "                sv[u][r] = s < last ? *reinterpret_cast<const uint16_t*>(w_sf + (size_t)%s * (K / 16) + s * 64 + lane * 2) : 0u;\n", wrow)
		b.WriteString(`            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int s = base + u * WARPS;
            if (s >= last) break;
            float wf[R][32];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t q[4] = {wv[u][r].x, wv[u][r].y, wv[u][r].z, wv[u][r].w};
`)
		if g.BlackwellFP4 {
			b.WriteString(`#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t h[4];
                    eg_e2m1x8_to_bf16(q[w], h);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        wf[r][8 * w + 2 * i] = eg_bf16_to_f32(h[i]);
                        wf[r][8 * w + 2 * i + 1] = eg_bf16_hi_to_f32(h[i]);
                    }
                }
            }
`)
		} else {
			b.WriteString(`#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t h[2];
                    eg_e2m1x4_to_bf16x4(q[j / 2] >> (16 * (j % 2)), h);
                    wf[r][4 * j] = eg_bf16_to_f32(h[0]);
                    wf[r][4 * j + 1] = eg_bf16_hi_to_f32(h[0]);
                    wf[r][4 * j + 2] = eg_bf16_to_f32(h[1]);
                    wf[r][4 * j + 3] = eg_bf16_hi_to_f32(h[1]);
                }
            }
`)
		}
		b.WriteString(`#pragma unroll
            for (int m = 0; m < M; ++m) {
                float xf[32];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
`)
		fmt.Fprintf(&b, "                    const eg_u32x4 xv = %s(x + (size_t)m * K + s * 1024 + lane * 32 + c * 8);\n", ldx)
		b.WriteString(`                    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        xf[8 * c + 2 * j] = eg_bf16_to_f32(xw[j]);
                        xf[8 * c + 2 * j + 1] = eg_bf16_hi_to_f32(xw[j]);
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float lo = 0.0f, hi = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        lo += xf[i] * wf[r][i];
                        hi += xf[16 + i] * wf[r][16 + i];
                    }
                    acc[r][m] += lo * eg_e4m3_to_f32(sv[u][r] & 0xffu) + hi * eg_e4m3_to_f32(sv[u][r] >> 8);
                }
            }
        }
    }
`)
	}
	if kMain < g.K {
		xv := "eg_bf16_to_f32(x[(size_t)m * K + k])"
		if g.X == F32 {
			xv = "eg_bf16_to_f32(eg_f32_to_bf16(x[(size_t)m * K + k]))"
		}
		fmt.Fprintf(&b, `    // K remainder: values [%d, K), which the 16-byte steps do not cover.
    for (int k = %d + (int)threadIdx.x; k < K; k += WARPS * 32) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float xv = %s;
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][m] += xv * eg_bf16_to_f32(w[(size_t)%s * K + k]);
        }
    }
`, kMain, kMain, xv, wrow)
	}
	// Cross-lane, then cross-warp reduction.
	b.WriteString(`#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = eg_warp_sum(acc[r][m]);
    __shared__ float red[WARPS][R][M];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) red[warp][r][m] = acc[r][m];
    }
    __syncthreads();
    const int t = threadIdx.x;
    float v = 0.0f;
    if (t < R * M) {
        for (int i = 0; i < WARPS; ++i) v += red[i][t / M][t % M];
    }
`)
	if g.SplitK > 1 {
		b.WriteString(`    // Split-K: publish this block's partial; the last block of the column group reduces.
    int* counters = reinterpret_cast<int*>(ws + (size_t)SPLIT * MAXM * N);
    __shared__ int is_last;
    if (t < R * M) ws[((size_t)blockIdx.y * M + t % M) * N + n0 + t / M] = v;
    __threadfence();
    __syncthreads();
    if (t == 0) is_last = atomicAdd(&counters[blockIdx.x], 1) == SPLIT - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    if (t < R * M) {
        v = 0.0f;
        for (int s = 0; s < SPLIT; ++s) v += eg_ld_cg(&ws[((size_t)s * M + t % M) * N + n0 + t / M]);
    }
    if (t == 0) counters[blockIdx.x] = 0;
`)
	}
	// cols is out's row length.
	cols := "N"
	args := []string{"v"}
	if g.GLU {
		// Pair each first-half accumulator with its second-half one.
		cols = "(N / 2)"
		args = append(args, "up")
		b.WriteString("    __shared__ float glu[R][M];\n    if (t < R * M) {\n")
		if g.Weight == WeightNVFP4 {
			b.WriteString("        v *= gs;\n")
		}
		b.WriteString(`        glu[t / M][t % M] = v;
    }
    __syncthreads();
    if (t < R / 2 * M) {
        const int n = h0 + t / M, m = t % M;
        v = glu[t / M][m];
        const float up = glu[R / 2 + t / M][m];
`)
	} else {
		b.WriteString("    if (t < R * M) {\n        const int n = n0 + t / M, m = t % M;\n")
		if g.Weight == WeightNVFP4 {
			b.WriteString("        v *= gs;\n")
		}
	}
	for _, e := range g.Extras {
		args = append(args, e.load("m", "n", cols))
	}
	expr, err := g.Epilogue.CUDA(args...)
	if err != nil {
		return "", err
	}
	switch {
	case g.Store == StoreReduceAdd:
		fmt.Fprintf(&b, "        atomicAdd(&out[(size_t)m * %s + n], %s);\n", cols, expr)
	case g.Store == StoreMultimemReduceAdd:
		fmt.Fprintf(&b, `        const float red = %[1]s;
#if defined(EG_EMU) || defined(EG_HOST_EMU)
        atomicAdd(&out[(size_t)m * %[2]s + n], red);
#else
        asm volatile("multimem.red.relaxed.sys.global.add.f32 [%%0], %%1;" :: "l"(out + (size_t)m * %[2]s + n), "f"(red) : "memory");
#endif
`, expr, cols)
	case g.Out == BF16:
		fmt.Fprintf(&b, "        out[(size_t)m * %s + n] = eg_f32_to_bf16(%s);\n", cols, expr)
	default:
		fmt.Fprintf(&b, "        out[(size_t)m * %s + n] = %s;\n", cols, expr)
	}
	b.WriteString("    }\n")
	if g.Tail != nil {
		// One block per column group reaches the epilogue, split-K or not.
		// No block reads out before the tail, so no SM holds a stale copy.
		var args []string
		for _, p := range g.Tail.params()[1:] {
			if name := paramName(p); name == g.TailIn {
				args = append(args, "out")
			} else {
				args = append(args, name)
			}
		}
		blocks := "M"
		if threads, _, _ := g.Tail.geometry(); threads == 32 {
			blocks = "(M + 7) / 8"
		}
		fmt.Fprintf(&b, `    // Tail: the last block to write out runs %[1]s over its rows.
    __shared__ int tail_last;
    __threadfence();
    __syncthreads();
    if (t == 0) tail_last = atomicAdd(tail_count, 1) == (int)gridDim.x - 1;
    __syncthreads();
    if (!tail_last) return;
    __threadfence();
    for (unsigned b = 0; b < %[2]s; ++b) %[1]s(b, M, %[3]s);
    if (t == 0) *tail_count = 0;
`, g.Tail.Name, blocks, strings.Join(args, ", "))
	}
	b.WriteString("}\n")
	return b.String(), nil
}

// ldgF32BF16x8 loads 8 FP32 values and rounds them to packed BF16 pairs,
// as eg_store does when a row kernel writes BF16.
const ldgF32BF16x8 = `#ifndef EG_LDG_F32_BF16X8
#define EG_LDG_F32_BF16X8
EG_DEV eg_u32x4 eg_ldg_f32_bf16x8(const float* p) {
    const eg_u32x4 a = eg_ldg16(p), b = eg_ldg16(p + 4);
    return eg_u32x4{eg_pack_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y)), eg_pack_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w)),
                    eg_pack_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y)), eg_pack_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w))};
}
#endif
`

// Launcher returns a host function
//
//	cudaError_t Name_launch(int m, <params...>, cudaStream_t stream)
//
// that launches the M = m instantiation, for a torch load_inline wrapper.
// It returns cudaSuccess without a launch for m == 0 and
// cudaErrorInvalidValue without a launch for m < 0 or m > MaxM; otherwise
// it returns the launch status from cudaPeekAtLastError.
func (g SkinnyGEMM) Launcher() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	grid, block, _ := g.Grid()
	params := g.params()
	names := make([]string, len(params))
	for i, p := range params {
		f := strings.Fields(p)
		names[i] = f[len(f)-1]
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline cudaError_t %s_launch(int m, %s, cudaStream_t stream) {\n", g.Name, strings.Join(params, ", "))
	fmt.Fprintf(&b, "    const dim3 grid(%d, %d), block(%d);\n    switch (m) {\n    case 0: return cudaSuccess;\n", grid[0], grid[1], block[0])
	for m := 1; m <= g.MaxM; m++ {
		fmt.Fprintf(&b, "    case %d: EG_LAUNCH(%s<%d>, grid, block, 0, stream, %s); break;\n", m, g.Name, m, strings.Join(names, ", "))
	}
	b.WriteString("    default: return cudaErrorInvalidValue;\n    }\n    return cudaPeekAtLastError();\n}\n")
	return b.String(), nil
}

// GEMMWeights holds W in one of the formats of [WeightFormat].
type GEMMWeights struct {
	BF16       []uint16 // WeightBF16 [N*K]; WeightBF16HiLo hi
	Lo         []uint16 // WeightBF16HiLo lo
	Packed     []uint8  // WeightNVFP4 [N*K/2]
	Scales     []uint8  // WeightNVFP4 [N*K/16]
	GlobalScal float32  // WeightNVFP4
	E4M3       []uint8  // WeightE4M3 [N*K]
}

// Reference computes g's output for m rows of x (BF16 bits, [m, K]; an F32
// x rounded to BF16) in float64, as moe8_bf16_proj/reference.py:72-76 does,
// then applies the epilogue in FP32 and rounds to g.Out. extras holds each
// operand's values as FP32.
func (g SkinnyGEMM) Reference(m int, x []uint16, w GEMMWeights, extras [][]float32) ([]float32, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	if m < 1 || m > g.MaxM || len(x) != m*g.K || len(extras) != len(g.Extras) {
		return nil, fmt.Errorf("skinny gemm %s reference: bad inputs", g.Name)
	}
	rows := make([]int, m)
	for i := range rows {
		rows[i] = i
	}
	xRow := func(i int) []uint16 { return x[i*g.K : (i+1)*g.K] }
	if !g.GLU {
		out := make([]float32, m*g.N)
		if err := gemmRows(g.N, g.K, g.Weight, w, xRow, rows, g.Epilogue, g.Extras, extras, g.Out, out); err != nil {
			return nil, fmt.Errorf("skinny gemm %s reference: %w", g.Name, err)
		}
		return out, nil
	}
	acc := make([]float32, m*g.N)
	if err := gemmRows(g.N, g.K, g.Weight, w, xRow, rows, Identity, nil, nil, F32, acc); err != nil {
		return nil, fmt.Errorf("skinny gemm %s reference: %w", g.Name, err)
	}
	h := g.N / 2
	out := make([]float32, m*h)
	for i := range m {
		for n := range h {
			args := []float32{acc[i*g.N+n], acc[i*g.N+h+n]}
			for e, o := range g.Extras {
				switch o.Broadcast {
				case PerCol:
					args = append(args, extras[e][n])
				case PerRow:
					args = append(args, extras[e][i])
				default:
					args = append(args, extras[e][i*h+n])
				}
			}
			out[i*h+n] = g.Out.Round(g.Epilogue.Eval(args...))
		}
	}
	return out, nil
}

// gemmRows computes out[i, n] = epi(Σ_k xRow(i)[k] · W[n, k], extras at
// (i, n)) for each output row i of rows in float64, applies the epilogue in
// FP32 and rounds to d. out and Full extras are [*, n] row-major.
func gemmRows(n, k int, f WeightFormat, w GEMMWeights, xRow func(int) []uint16, rows []int, epi Lambda, ops []Operand, extras [][]float32, d DType, out []float32) error {
	row := make([]float64, k)
	vals := make([]float32, k)
	for c := 0; c < n; c++ {
		switch f {
		case WeightBF16:
			for j := range row {
				row[j] = float64(cudadtype.BF16frombits(w.BF16[c*k+j]))
			}
		case WeightBF16HiLo:
			for j := range row {
				row[j] = float64(cudadtype.BF16frombits(w.BF16[c*k+j])) + float64(cudadtype.BF16frombits(w.Lo[c*k+j]))
			}
		case WeightNVFP4:
			if err := DequantNVFP4(vals, w.Packed[c*k/2:(c+1)*k/2], w.Scales[c*k/16:(c+1)*k/16], w.GlobalScal); err != nil {
				return err
			}
			for j := range row {
				row[j] = float64(vals[j])
			}
		case WeightE4M3:
			if len(w.E4M3) != n*k {
				return fmt.Errorf("gemm e4m3: %dx%d needs %d weight bytes, have %d", n, k, n*k, len(w.E4M3))
			}
			for j := range row {
				row[j] = float64(cudadtype.E4M3frombits(w.E4M3[c*k+j]))
			}
		}
		for _, i := range rows {
			var s float64
			for j, xv := range xRow(i) {
				if f == WeightE4M3 {
					s += float64(cudadtype.E4M3frombits(uint8(xv))) * row[j]
				} else {
					s += float64(cudadtype.BF16frombits(xv)) * row[j]
				}
			}
			args := []float32{float32(s)}
			for e, o := range ops {
				switch o.Broadcast {
				case PerCol:
					args = append(args, extras[e][c])
				case PerRow:
					args = append(args, extras[e][i])
				default:
					args = append(args, extras[e][i*n+c])
				}
			}
			out[i*n+c] = d.Round(epi.Eval(args...))
		}
	}
	return nil
}

// cIdent reports whether s is a C identifier that cannot collide with the
// prelude's eg_ names.
func cIdent(s string) bool {
	if s == "" || len(s) > 64 || strings.HasPrefix(s, "eg_") || strings.HasPrefix(s, "__") {
		return false
	}
	for i, r := range s {
		if !(r == '_' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || i > 0 && r >= '0' && r <= '9') {
			return false
		}
	}
	return true
}

// Source returns a complete CUDA translation unit: [Prelude], the kernel and
// its launcher, ready for torch.utils.cpp_extension.load_inline's
// cuda_sources (build with -std=c++20 -arch=sm_90a).
func (g SkinnyGEMM) Source() (string, error) {
	k, err := g.CUDA()
	if err != nil {
		return "", err
	}
	l, err := g.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + k + "\n" + l, nil
}
