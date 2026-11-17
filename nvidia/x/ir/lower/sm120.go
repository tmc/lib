package lower

import (
	"encoding/binary"
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"math"
	"regexp"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// sm120Prelude provides workstation/edge Blackwell (sm_120a / sm_121a / sm_120f)
// warp-synchronous m16n8k64 NVFP4 block-scaled MMA, E2M1x2 dequantization, and
// clusterlaunchcontrol (try_cancel / query_cancel) helpers with host/device
// emulation fallbacks.
const sm120Prelude = tcgen05.SM120Prelude

// portableTarget matches the PTX targets from sm_80 on.
var portableTarget = regexp.MustCompile(`^sm_([89]\d|[1-9]\d\d)[af]?$`)

func validSM120Target(t string) bool {
	switch t {
	case "sm_120a", "sm_121a", "sm_120f":
		return true
	}
	return false
}

// TileEpilogue selects the elementwise epilogue applied to tile GEMM accumulators.
type TileEpilogue uint8

const (
	TileLinear TileEpilogue = iota // identity: y = acc
	TileSiLU                       // SiLU: y = acc / (1 + exp(-acc))
	TileGLU                        // SwiGLU over paired (gate, up) columns: y = silu(gate) * up
)

func (e TileEpilogue) String() string {
	switch e {
	case TileLinear:
		return "linear"
	case TileSiLU:
		return "silu"
	case TileGLU:
		return "glu"
	default:
		return fmt.Sprintf("TileEpilogue(%d)", uint8(e))
	}
}

// SM120BlockScaledGEMM configures a workstation/edge Blackwell (sm_120a / sm_121a / sm_120f)
// NVFP4 block-scaled GEMM schedule that accumulates warp-synchronous
// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// tiles directly in warp registers (without TMEM or tcgen05) and optionally steals
// output tiles dynamically across persistent CTAs via clusterlaunchcontrol.try_cancel.
type SM120BlockScaledGEMM struct {
	Name       string
	M, N, K    int
	BM, BN, BK int
	Target     string       // "sm_120a", "sm_121a", or "sm_120f" (defaults to "sm_121a")
	UseCLC     bool         // dynamic work-stealing via clusterlaunchcontrol.try_cancel / query_cancel
	Epilogue   TileEpilogue // TileLinear, TileSiLU, or TileGLU
	Out        DType        // F32 or BF16
}

func (g SM120BlockScaledGEMM) norm() (SM120BlockScaledGEMM, error) {
	if g.Name == "" {
		g.Name = "sm120_block_scaled_gemm"
	}
	if !cIdent(g.Name) {
		return g, fmt.Errorf("sm120 block scaled gemm: bad name %q", g.Name)
	}
	if g.M == 0 {
		g.M = 64
	}
	if g.N == 0 {
		g.N = 64
	}
	if g.K == 0 {
		g.K = 64
	}
	if g.BM == 0 {
		g.BM = 64
		if g.M > 0 && g.M < g.BM {
			g.BM = g.M
		}
	}
	if g.BN == 0 {
		g.BN = 64
		if g.N > 0 && g.N < g.BN {
			g.BN = g.N
		}
	}
	if g.BK == 0 {
		g.BK = 64
	}
	if g.Target == "" {
		g.Target = "sm_121a"
	}
	if !validSM120Target(g.Target) {
		return g, fmt.Errorf("sm120 block scaled gemm %s: unsupported target %q (want sm_120a, sm_121a, or sm_120f)", g.Name, g.Target)
	}
	if g.Out == 0 {
		g.Out = F32
	}
	if g.Out != F32 && g.Out != BF16 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: out must be F32 or BF16, got %v", g.Name, g.Out)
	}
	if g.Epilogue != TileLinear && g.Epilogue != TileSiLU && g.Epilogue != TileGLU {
		return g, fmt.Errorf("sm120 block scaled gemm %s: unsupported epilogue %v", g.Name, g.Epilogue)
	}
	if g.M < 16 || g.M%16 != 0 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: M=%d must be a positive multiple of 16", g.Name, g.M)
	}
	if g.N < 16 || g.N%16 != 0 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: N=%d must be a positive multiple of 16", g.Name, g.N)
	}
	if g.K < 64 || g.K%64 != 0 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: K=%d must be a positive multiple of 64", g.Name, g.K)
	}
	if g.BM < 16 || g.BM%16 != 0 || g.BN < 16 || g.BN%16 != 0 || g.BK < 64 || g.BK%64 != 0 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: tile (%d, %d, %d) must be multiples of (16, 16, 64)", g.Name, g.BM, g.BN, g.BK)
	}
	if g.K%g.BK != 0 {
		return g, fmt.Errorf("sm120 block scaled gemm %s: K=%d must be divisible by BK=%d", g.Name, g.K, g.BK)
	}
	return g, nil
}

// TotalTiles returns the total number of (BM x BN) output tiles for M rows.
func (g SM120BlockScaledGEMM) TotalTiles(M int) int {
	g, err := g.norm()
	if err != nil {
		return 0
	}
	if M <= 0 {
		M = g.M
	}
	numM := (M + g.BM - 1) / g.BM
	numN := (g.N + g.BN - 1) / g.BN
	return numM * numN
}

// SharedBytes returns the shared memory size in bytes per CTA.
func (g SM120BlockScaledGEMM) SharedBytes() int {
	g, err := g.norm()
	if err != nil {
		return 0
	}
	stageBytes := (g.BM+g.BN)*(g.BK/2) + (g.BM+g.BN)*(g.BK/16)
	accBytes := g.BM * g.BN * 4
	return stageBytes + accBytes + 64
}

// Grid returns the launch grid dimensions for M activation rows.
func (g SM120BlockScaledGEMM) Grid(M int) [3]int {
	g, err := g.norm()
	if err != nil {
		return [3]int{}
	}
	if M <= 0 {
		M = g.M
	}
	numM := (M + g.BM - 1) / g.BM
	numN := (g.N + g.BN - 1) / g.BN
	if g.UseCLC {
		return [3]int{numM * numN, 1, 1}
	}
	return [3]int{numN, numM, 1}
}

// Block returns the CTA thread block dimensions (4 warps = 128 threads).
func (g SM120BlockScaledGEMM) Block() [3]int {
	return [3]int{128, 1, 1}
}

func (g SM120BlockScaledGEMM) params() []string {
	return []string{
		"const uint8_t* __restrict__ a_packed",
		"const uint8_t* __restrict__ a_scales",
		"const uint8_t* __restrict__ b_packed",
		"const uint8_t* __restrict__ b_scales",
		g.Out.cType() + "* __restrict__ out",
		fmt.Sprintf("int m_total = %d", g.M),
	}
}

// CUDA returns the self-contained CUDA C++ kernel source for g.
func (g SM120BlockScaledGEMM) CUDA() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	return tcgen05.CUDALowerSM120GEMMOpts{
		Name: g.Name, M: g.M, N: g.N, K: g.K, BM: g.BM, BN: g.BN, BK: g.BK,
		Target: g.Target, UseCLC: g.UseCLC,
		Epilogue: tcgen05.CUDALowerTileEpilogue(g.Epilogue),
		Out:      tcgen05.CUDALowerDType(g.Out), Params: g.params(),
	}.CUDA()
}

// Launcher returns a C++ host launch wrapper for g.
func (g SM120BlockScaledGEMM) Launcher() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	block := g.Block()
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(\n    const uint8_t* a_packed,\n    const uint8_t* a_scales,\n    const uint8_t* b_packed,\n    const uint8_t* b_scales,\n    %s* out,\n    int m_total,\n    cudaStream_t stream = nullptr) {\n",
		g.Name, g.Out.cType())
	if g.UseCLC {
		fmt.Fprintf(&b, "    const int num_m = (m_total + %d) / %d;\n", g.BM-1, g.BM)
		fmt.Fprintf(&b, "    const int num_n = (%d + %d) / %d;\n", g.N, g.BN-1, g.BN)
		fmt.Fprintf(&b, "    const dim3 grid(num_m * num_n, 1, 1), block(%d, %d, %d);\n", block[0], block[1], block[2])
	} else {
		fmt.Fprintf(&b, "    const int num_m = (m_total + %d) / %d;\n", g.BM-1, g.BM)
		fmt.Fprintf(&b, "    const int num_n = (%d + %d) / %d;\n", g.N, g.BN-1, g.BN)
		fmt.Fprintf(&b, "    const dim3 grid(num_n, num_m, 1), block(%d, %d, %d);\n", block[0], block[1], block[2])
	}
	fmt.Fprintf(&b, "    if (m_total > 0) EG_LAUNCH(%s, grid, block, 0, stream, a_packed, a_scales, b_packed, b_scales, out, m_total);\n}\n", g.Name)
	return b.String(), nil
}

// Source returns the self-contained CUDA C++ translation unit (Prelude, kernel,
// and host launcher) for g.
func (g SM120BlockScaledGEMM) Source() (string, error) {
	cuda, err := g.CUDA()
	if err != nil {
		return "", err
	}
	launcher, err := g.Launcher()
	if err != nil {
		return "", err
	}
	return cuda + "\n" + launcher, nil
}

// Reference computes the host reference output for g over block-scaled NVFP4
// inputs aPacked [M, K/2], aScales [M, K/16], bPacked [N, K/2], and
// bScales [N, K/16].
func (g SM120BlockScaledGEMM) Reference(aPacked, aScales, bPacked, bScales []uint8, M int) ([]float32, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	if M <= 0 {
		M = g.M
	}
	kFP4, kSF := g.K/2, g.K/16
	if len(aPacked) != M*kFP4 || len(aScales) != M*kSF || len(bPacked) != g.N*kFP4 || len(bScales) != g.N*kSF {
		return nil, fmt.Errorf("sm120 block scaled gemm %s reference: invalid input lengths (got aPacked=%d aScales=%d bPacked=%d bScales=%d for M=%d N=%d K=%d)",
			g.Name, len(aPacked), len(aScales), len(bPacked), len(bScales), M, g.N, g.K)
	}
	nout := g.N
	if g.Epilogue == TileGLU {
		nout = g.N / 2
	}
	dots := make([]float32, M*g.N)
	for r := range M {
		for n := range g.N {
			var acc float32
			for k := range g.K {
				ab := aPacked[r*kFP4+k/2]
				bb := bPacked[n*kFP4+k/2]
				ac := (ab >> (4 * (k & 1))) & 0xf
				bc := (bb >> (4 * (k & 1))) & 0xf
				asf := cuda.E4M3frombits(aScales[r*kSF+k/16])
				bsf := cuda.E4M3frombits(bScales[n*kSF+k/16])
				av := FromE2M1(ac) * asf
				bv := FromE2M1(bc) * bsf
				acc += av * bv
			}
			dots[r*g.N+n] = acc
		}
	}
	out := make([]float32, M*nout)
	for r := range M {
		for c := range nout {
			var y float32
			switch g.Epilogue {
			case TileGLU:
				gate := dots[r*g.N+c]
				up := dots[r*g.N+nout+c]
				silu := gate / (1 + float32(math.Exp(float64(-gate))))
				y = silu * up
			case TileSiLU:
				v := dots[r*g.N+c]
				y = v / (1 + float32(math.Exp(float64(-v))))
			default:
				y = dots[r*g.N+c]
			}
			out[r*nout+c] = g.Out.Round(y)
		}
	}
	return out, nil
}

// SM120PagedAttention configures a workstation/edge Blackwell (sm_120a / sm_121a)
// grouped-query paged attention schedule using register-accumulated online
// softmax (exp2f rescaling in registers, no TMEM required) over a paged KV
// cache table with either BF16 or block-scaled NVFP4 (with per-16-element UE4M3
// scales) KV storage.
type SM120PagedAttention struct {
	Name                  string
	NumQHeads, NumKVHeads int
	HeadDim               int
	PageSize, MaxPages    int
	SeqLen                int
	Scale                 float32
	// Target is "sm_120a", "sm_121a" or "sm_120f" (default "sm_121a").
	// With WeightBF16 KV the kernel uses no sm_120 instructions, and
	// Target may name any target from sm_80 on, such as "sm_103a".
	Target   string
	KVFormat WeightFormat // WeightBF16 or WeightNVFP4

	// Splits, when > 0, divides each sequence's keys among Splits CTAs per
	// KV head (split-KV, as in flash-decoding), so the grid is (batch,
	// NumKVHeads, Splits). With seq_len keys, each split takes
	// max(MinSplitKeys, ⌈seq_len/Splits⌉ rounded up to 16) keys, so a short
	// sequence uses fewer splits and the rest write empty partials. The
	// kernel writes each split's unnormalized output, running maximum and
	// sum to ws ([SM120PagedAttention.WorkspaceFloats]) in place of out, and
	// the Name_combine kernel ([SM120PagedAttention.CombineGrid]) rescales
	// the partials to their common maximum and writes out. Splits reads the
	// cache in 16-byte vectors and resolves each key's page once per tile;
	// it needs WeightBF16.
	Splits       int
	MinSplitKeys int // at least this many keys per split: a multiple of 16; 0 means 64

	// Q is q's dtype: F32 (the zero value) or BF16, which the kernel
	// widens as it loads, so a BF16 q needs no cast kernel.
	Q DType
}

func (a SM120PagedAttention) norm() (SM120PagedAttention, error) {
	if a.Name == "" {
		a.Name = "sm120_paged_attention"
	}
	if !cIdent(a.Name) {
		return a, fmt.Errorf("sm120 paged attention: bad name %q", a.Name)
	}
	if a.NumQHeads == 0 {
		a.NumQHeads = 8
	}
	if a.NumKVHeads == 0 {
		a.NumKVHeads = 2
	}
	if a.HeadDim == 0 {
		a.HeadDim = 64
	}
	if a.PageSize == 0 {
		a.PageSize = 16
	}
	if a.SeqLen == 0 {
		a.SeqLen = 64
	}
	if a.MaxPages == 0 {
		a.MaxPages = max((a.SeqLen+a.PageSize-1)/a.PageSize, 1)
	}
	if a.Scale == 0 {
		a.Scale = 1 / float32(math.Sqrt(float64(a.HeadDim)))
	}
	if a.Target == "" {
		a.Target = "sm_121a"
	}
	if a.KVFormat == 0 {
		a.KVFormat = WeightBF16
	}
	if a.Q == 0 {
		a.Q = F32
	}
	if a.Q != F32 && a.Q != BF16 {
		return a, fmt.Errorf("sm120 paged attention %s: q must be f32 or bf16, not %v", a.Name, a.Q)
	}
	if !validSM120Target(a.Target) && (a.KVFormat != WeightBF16 || !portableTarget.MatchString(a.Target)) {
		return a, fmt.Errorf("sm120 paged attention %s: unsupported target %q (want sm_120a, sm_121a, or sm_120f, or with WeightBF16 KV any sm_80 or later target)", a.Name, a.Target)
	}
	if a.KVFormat != WeightBF16 && a.KVFormat != WeightNVFP4 {
		return a, fmt.Errorf("sm120 paged attention %s: unsupported KVFormat %v (want WeightBF16 or WeightNVFP4)", a.Name, a.KVFormat)
	}
	if a.NumQHeads < 1 || a.NumKVHeads < 1 || a.NumQHeads%a.NumKVHeads != 0 {
		return a, fmt.Errorf("sm120 paged attention %s: bad heads %d/%d", a.Name, a.NumQHeads, a.NumKVHeads)
	}
	if a.HeadDim < 16 || a.HeadDim > 256 || a.HeadDim%16 != 0 {
		return a, fmt.Errorf("sm120 paged attention %s: HeadDim=%d must be a multiple of 16 in 16..256", a.Name, a.HeadDim)
	}
	if a.PageSize < 1 || a.MaxPages < 1 || a.SeqLen < 1 {
		return a, fmt.Errorf("sm120 paged attention %s: PageSize=%d MaxPages=%d SeqLen=%d must be positive", a.Name, a.PageSize, a.MaxPages, a.SeqLen)
	}
	if a.Splits < 0 {
		return a, fmt.Errorf("sm120 paged attention %s: negative Splits %d", a.Name, a.Splits)
	}
	if a.Splits > 0 {
		if a.KVFormat != WeightBF16 {
			return a, fmt.Errorf("sm120 paged attention %s: Splits needs WeightBF16 KV, have %v", a.Name, a.KVFormat)
		}
		if a.MinSplitKeys == 0 {
			a.MinSplitKeys = 64
		}
		if a.MinSplitKeys < 16 || a.MinSplitKeys%16 != 0 {
			return a, fmt.Errorf("sm120 paged attention %s: MinSplitKeys=%d must be a positive multiple of 16", a.Name, a.MinSplitKeys)
		}
	}
	return a, nil
}

// WorkspaceFloats returns the floats of workspace ws a launch over batch
// sequences needs with Splits > 0, or 0 without splits: D + 2 per
// (sequence, query head, split).
func (a SM120PagedAttention) WorkspaceFloats(batch int) int {
	a, err := a.norm()
	if err != nil || a.Splits == 0 {
		return 0
	}
	return batch * a.NumQHeads * a.Splits * (a.HeadDim + 2)
}

// CombineGrid returns the grid and block of the Name_combine kernel for
// batch sequences: one CTA per (sequence, query head).
func (a SM120PagedAttention) CombineGrid(batch int) (grid, block [3]int) {
	return [3]int{batch * a.NumQHeads, 1, 1}, [3]int{128, 1, 1}
}

// SharedBytes returns the shared memory size in bytes per CTA.
func (a SM120PagedAttention) SharedBytes() int {
	a, err := a.norm()
	if err != nil {
		return 0
	}
	const tileK = 16
	return 2 * tileK * a.HeadDim * 4
}

// Grid returns the launch grid dimensions for batch sequences.
func (a SM120PagedAttention) Grid(batch int) [3]int {
	a, err := a.norm()
	if err != nil {
		return [3]int{}
	}
	if batch <= 0 {
		batch = 1
	}
	return [3]int{batch, a.NumKVHeads, max(a.Splits, 1)}
}

// Block returns the CTA thread block dimensions (4 warps = 128 threads).
func (a SM120PagedAttention) Block() [3]int {
	return [3]int{128, 1, 1}
}

func (a SM120PagedAttention) params() []string {
	out := "float* __restrict__ out"
	if a.Splits > 0 {
		out = "float* __restrict__ ws"
	}
	return []string{
		"const " + a.Q.cType() + "* __restrict__ q",
		"const uint8_t* __restrict__ k_pages",
		"const uint8_t* __restrict__ v_pages",
		"const uint8_t* __restrict__ k_scales",
		"const uint8_t* __restrict__ v_scales",
		"const int32_t* __restrict__ page_table",
		out,
		fmt.Sprintf("int seq_len = %d", a.SeqLen),
	}
}

// CUDA returns the self-contained CUDA C++ kernel source for a.
func (a SM120PagedAttention) CUDA() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	return tcgen05.CUDALowerSM120AttnOpts{
		Name: a.Name, NumQHeads: a.NumQHeads, NumKVHeads: a.NumKVHeads,
		HeadDim: a.HeadDim, PageSize: a.PageSize, MaxPages: a.MaxPages,
		SeqLen: a.SeqLen, Scale: a.Scale, Target: a.Target,
		KVFormat: tcgen05.CUDALowerWeight(a.KVFormat),
		Splits:   a.Splits, MinSplitKeys: a.MinSplitKeys,
		Q: tcgen05.CUDALowerDType(a.Q), Params: a.params(),
	}.CUDA()
}

// Launcher returns a C++ host launch wrapper for a. With Splits it takes
// the workspace ws after page_table and launches the combine kernel too.
func (a SM120PagedAttention) Launcher() (string, error) {
	a, err := a.norm()
	if err != nil {
		return "", err
	}
	block := a.Block()
	var b strings.Builder
	if a.Splits > 0 {
		fmt.Fprintf(&b, "inline void %s_launch(\n    int batch,\n    const %s* q,\n    const uint8_t* k_pages,\n    const uint8_t* v_pages,\n    const uint8_t* k_scales,\n    const uint8_t* v_scales,\n    const int32_t* page_table,\n    float* ws,\n    float* out,\n    int seq_len,\n    cudaStream_t stream = nullptr) {\n",
			a.Name, a.Q.cType())
		fmt.Fprintf(&b, "    const dim3 grid(batch, %d, %d), block(%d, %d, %d);\n", a.NumKVHeads, a.Splits, block[0], block[1], block[2])
		fmt.Fprintf(&b, "    if (batch <= 0 || seq_len <= 0) return;\n")
		fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, 0, stream, q, k_pages, v_pages, k_scales, v_scales, page_table, ws, seq_len);\n", a.Name)
		fmt.Fprintf(&b, "    EG_LAUNCH(%s_combine, dim3(batch * %d, 1, 1), dim3(128, 1, 1), 0, stream, ws, out);\n}\n", a.Name, a.NumQHeads)
		return b.String(), nil
	}
	fmt.Fprintf(&b, "inline void %s_launch(\n    int batch,\n    const %s* q,\n    const uint8_t* k_pages,\n    const uint8_t* v_pages,\n    const uint8_t* k_scales,\n    const uint8_t* v_scales,\n    const int32_t* page_table,\n    float* out,\n    int seq_len,\n    cudaStream_t stream = nullptr) {\n",
		a.Name, a.Q.cType())
	fmt.Fprintf(&b, "    const dim3 grid(batch, %d, 1), block(%d, %d, %d);\n", a.NumKVHeads, block[0], block[1], block[2])
	fmt.Fprintf(&b, "    if (batch > 0 && seq_len > 0) EG_LAUNCH(%s, grid, block, 0, stream, q, k_pages, v_pages, k_scales, v_scales, page_table, out, seq_len);\n}\n", a.Name)
	return b.String(), nil
}

// Source returns the self-contained CUDA C++ translation unit (Prelude, kernel,
// and host launcher) for a.
func (a SM120PagedAttention) Source() (string, error) {
	cuda, err := a.CUDA()
	if err != nil {
		return "", err
	}
	launcher, err := a.Launcher()
	if err != nil {
		return "", err
	}
	return cuda + "\n" + launcher, nil
}

// Reference computes the host reference output for [SM120PagedAttention] over
// paged KV cache tables with either WeightBF16 or WeightNVFP4 (with UE4M3
// per-16-element scales).
func (a SM120PagedAttention) Reference(q []float32, kPages, vPages []uint8, kScales, vScales []uint8, pageTable []int32, seqLen int) ([]float32, error) {
	a, err := a.norm()
	if err != nil {
		return nil, err
	}
	if seqLen <= 0 {
		seqLen = a.SeqLen
	}
	qPerBatch := a.NumQHeads * a.HeadDim
	if len(q) == 0 || len(q)%qPerBatch != 0 {
		return nil, fmt.Errorf("sm120 paged attention %s reference: len(q)=%d must be a positive multiple of %d", a.Name, len(q), qPerBatch)
	}
	batch := len(q) / qPerBatch
	needPages := (seqLen + a.PageSize - 1) / a.PageSize
	if needPages > a.MaxPages {
		return nil, fmt.Errorf("sm120 paged attention %s reference: seqLen=%d needs %d pages, exceeds MaxPages=%d", a.Name, seqLen, needPages, a.MaxPages)
	}
	ptStride := a.MaxPages
	if batch == 1 && len(pageTable) >= needPages && len(pageTable) < a.MaxPages {
		ptStride = len(pageTable)
	} else if len(pageTable) < batch*a.MaxPages {
		return nil, fmt.Errorf("sm120 paged attention %s reference: len(pageTable)=%d, want at least %d", a.Name, len(pageTable), batch*a.MaxPages)
	}

	g := a.NumQHeads / a.NumKVHeads
	out := make([]float32, len(q))
	dFP4 := a.HeadDim / 2
	dSF := a.HeadDim / 16

	readKV := func(pages, scales []uint8, slot, kvh, d int) (float64, error) {
		row := slot*a.NumKVHeads + kvh
		switch a.KVFormat {
		case WeightBF16:
			off := (row*a.HeadDim + d) * 2
			if off+2 > len(pages) {
				return 0, fmt.Errorf("sm120 paged attention %s reference: bf16 page offset %d out of bounds (len=%d)", a.Name, off, len(pages))
			}
			u16 := binary.LittleEndian.Uint16(pages[off : off+2])
			return float64(cuda.BF16frombits(u16)), nil
		case WeightNVFP4:
			bOff := row*dFP4 + d/2
			sOff := row*dSF + d/16
			if bOff >= len(pages) || sOff >= len(scales) {
				return 0, fmt.Errorf("sm120 paged attention %s reference: nvfp4 offset (%d, %d) out of bounds", a.Name, bOff, sOff)
			}
			nibble := (pages[bOff] >> (4 * (d & 1))) & 0xf
			sf := cuda.E4M3frombits(scales[sOff])
			return float64(FromE2M1(nibble) * sf), nil
		default:
			return 0, fmt.Errorf("sm120 paged attention %s reference: unsupported KVFormat %v", a.Name, a.KVFormat)
		}
	}

	for b := range batch {
		for qh := range a.NumQHeads {
			kvh := qh / g
			qBase := (b*a.NumQHeads + qh) * a.HeadDim
			qVec := q[qBase : qBase+a.HeadDim]

			logits := make([]float64, seqLen)
			maxLogit := math.Inf(-1)
			for kPos := range seqLen {
				page := int(pageTable[b*ptStride+kPos/a.PageSize])
				slot := page*a.PageSize + (kPos % a.PageSize)
				var dot float64
				for d := range a.HeadDim {
					kv, err := readKV(kPages, kScales, slot, kvh, d)
					if err != nil {
						return nil, err
					}
					dot += float64(qVec[d]) * kv
				}
				s := dot * float64(a.Scale)
				logits[kPos] = s
				if s > maxLogit {
					maxLogit = s
				}
			}

			var sumExp float64
			for kPos := range seqLen {
				logits[kPos] = math.Exp(logits[kPos] - maxLogit)
				sumExp += logits[kPos]
			}

			for d := range a.HeadDim {
				var acc float64
				for kPos := range seqLen {
					page := int(pageTable[b*ptStride+kPos/a.PageSize])
					slot := page*a.PageSize + (kPos % a.PageSize)
					vv, err := readKV(vPages, vScales, slot, kvh, d)
					if err != nil {
						return nil, err
					}
					acc += (logits[kPos] / sumExp) * vv
				}
				out[qBase+d] = float32(acc)
			}
		}
	}
	return out, nil
}
