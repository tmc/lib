package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/nn/attn"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// HeadDim is the attention head width PagedAttention supports.
const HeadDim = 64

// PagedAttention is grouped-query attention of a block of QLen new tokens
// per request over a paged FP8 E4M3 KV cache, causal inside the block and
// optionally windowed, as in moe8_attention_decode/reference.py:216-236.
//
// Request b's cache holds seqlens[b] tokens, the block's own included; query
// j sits at position p = seqlens[b] - QLen + j and attends keys
// max(0, p - Window + 1) .. p (0 .. p when Window is 0). Token t of request
// b is at cache row page_table[b][t / Page]·Page + t % Page, and a row holds
// Hkv heads of 64 E4M3 values each. Keys and values are e4m3·k_scale and
// e4m3·v_scale. Query values are q·QScale; logits are scaled by SMScale.
//
// The kernel splits each request's keys into Chunk-key blocks (split-KV).
// One block of 4 warps owns one (request, KV head, chunk) and all its
// query rows (the KV head's Hq/Hkv query heads times QLen tokens), computes
// Q·Kᵀ and P·V with mma.sync m16n8k16 F16 tensor-core tiles and an online
// softmax in FP32. K and V widen from E4M3 to F16 exactly
// (cvt.rn.f16x2.e4m3x2), as do E4M3 queries; BF16 queries and P in [0, 1]
// round to F16. K and V bytes stream through a cp.async ring in shared
// memory, Stages steps deep, with one barrier per step; V widens in
// registers. When a request needs more than one chunk, each block
// stores its (max, sum, output) partial in a workspace. The chunks form
// groups of 16; the last block to finish in a group merges the group's
// partials, and with more than one group the last group to finish merges the
// group results. Every merge runs in chunk order, so results do not depend on
// scheduling, and at most ceil(chunks/16) blocks per (request, KV head) read
// 16 partials each, plus one that reads the group results.
type PagedAttention struct {
	Name    string
	Hq, Hkv int
	QLen    int     // 1 to 8; Hq/Hkv·QLen ≤ 64
	Window  int     // 0 for full attention
	Page    int     // tokens per page
	Q       DType   // E4M3 or BF16 [tokens, Hq, 64], tokens = batch·QLen
	Out     DType   // F32 or BF16 [tokens, Hq, 64]
	QScale  float32 // 0 means 1
	SMScale float32 // 0 means 1/8
	Chunk   int     // keys per block, a multiple of 64; 0 means 256 (128 with DeviceSplits)

	// KVHeadsPerBlock is 1 (the default for 0) or 2. With 2, one block
	// serves two adjacent KV heads: their query rows (at most 8 per head)
	// fill one 16-row tile, each key is one 128-byte row of K and of V, Q·Kᵀ
	// runs over both heads' 128 dimensions with the other head's query
	// dimensions zero, and P·V keeps only each row's own head. It halves
	// the blocks, page-table reads and partials.
	KVHeadsPerBlock int

	// DeviceSplits sizes the splits at launch: the launcher gives each
	// (request, KV head) enough splits to fill the device's resident
	// blocks once ([PagedAttention.PlanSplits]), with at least Chunk keys
	// per split. The kernel then takes keys per split as a parameter.
	DeviceSplits bool

	// Depth is the number of 16-key tiles each warp computes per step: 1
	// (the default for 0) or 2.
	Depth int

	// Stages is the depth of the ring that stages K and V bytes in shared
	// memory, in steps: 2 to 8. The block copies a step's keys with
	// cp.async Stages-1 steps before it uses them. 0 means the most, up to
	// 4, that fit 40 KiB.
	Stages int

	// TableAhead is the depth of the register ring that prefetches
	// page-table entries ahead of the cp.async copies that consume them:
	// 1 to Stages. 0 or 1 prefetches one step ahead; TableAhead >= 2 keeps
	// TableAhead steps of page-table entries in registers so the cp.async
	// of step s + (Stages - 1) never waits on a dependent page-table load.
	TableAhead int

	// QKFP8 computes Q·Kᵀ with mma.sync m16n8k32 E4M3 tiles on the stored
	// bytes (Q must be E4M3), skipping the widening of K to F16. Products
	// are exact; the tensor core's FP32 accumulation order differs.
	QKFP8 bool

	// WGMMA computes Q·Kᵀ over 64 keys per step with sm_90a warpgroup MMA
	// (wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3) across the
	// 128-thread warpgroup (Q must be E4M3 and KVHeadsPerBlock 1), mapping
	// the block's query rows (up to 64) across the 4 warps (16 rows per
	// warp) and computing online softmax and P·V over all 64 keys.
	WGMMA bool

	// Swizzle stages K and V rows in unpadded 64·KVHeadsPerBlock-byte shared
	// memory rows with 16-byte chunks XOR-swizzled by row & (KP - 1).
	Swizzle bool

	// ClusterCombine launches splits in 8-CTA clusters (__cluster_dims__(8, 1, 1))
	// and folds each cluster's 8 split partials in distributed shared memory
	// before writing one partial per cluster to the global workspace.
	ClusterCombine bool

	// With Gate, out = head_rms(attention, GateEps) · sigmoid(gate), the
	// rms_norm_gate epilogue (moe8_attention_decode/reference.py:336), with
	// gate BF16 read at gate[t·GateStride + GateOffset + head·64 + d] (in
	// place from the fused qkv rows: stride (2Hq+2Hkv)·64, offset
	// (Hq+2Hkv)·64).
	Gate       bool
	GateStride int
	GateOffset int
	GateEps    float32 // 0 means 1e-5
}

// attnGeom is a kernel's layout: G query heads per KV head, rows query
// rows per block (partials and outputs), a 16·mt-row tile (mrows) per
// warp group, kw warps splitting each step's keys, hpb KV heads per block
// and rb shared memory bytes per staged K or V row.
type attnGeom struct {
	G, rows, mrows, mt, kw, hpb, rb int
}

// geom returns a's layout; a's fields must be valid.
func (a PagedAttention) geom() attnGeom {
	g := attnGeom{G: a.Hq / a.Hkv, hpb: max(a.KVHeadsPerBlock, 1)}
	g.rows = g.hpb * g.G * a.QLen
	g.mt = 4
	switch {
	case a.WGMMA:
		g.mrows, g.kw, g.rb = 64, 4, 64
		return g
	case g.hpb == 2 || g.rows <= 16:
		g.mt = 1
	case g.rows <= 32:
		g.mt = 2
	}
	g.mrows, g.kw = 16*g.mt, 4/g.mt
	// 64·hpb bytes padded so ldmatrix rows fall in distinct banks, or
	// unpadded when 16-byte chunks are XOR-swizzled.
	g.rb = 64*g.hpb + 16
	if a.Swizzle {
		g.rb = 64 * g.hpb
	}
	return g
}

// stageBytes returns the bytes of one ring stage: a step's K and V rows.
func (g attnGeom) stageBytes(depth int) int { return 2 * 16 * g.kw * depth * g.rb }

// qStride returns the shared memory stride of a query row in uint16s.
func (g attnGeom) qStride(qkfp8 bool) int {
	if qkfp8 {
		return 32*g.hpb + 8 // E4M3 bytes
	}
	return 64*g.hpb + 8 // F16
}

// attnGroup is the number of chunk partials one block merges.
const attnGroup = 16

func (a PagedAttention) norm() (PagedAttention, attnGeom, error) {
	var g attnGeom
	if !cIdent(a.Name) {
		return a, g, fmt.Errorf("paged attention: bad name %q", a.Name)
	}
	if a.Hq < 1 || a.Hkv < 1 || a.Hq%a.Hkv != 0 {
		return a, g, fmt.Errorf("paged attention %s: bad heads %d/%d", a.Name, a.Hq, a.Hkv)
	}
	if rows := a.Hq / a.Hkv * a.QLen; a.QLen < 1 || a.QLen > 8 || rows > 64 {
		return a, g, fmt.Errorf("paged attention %s: %d query rows per KV head (QLen %d), want at most 64", a.Name, rows, a.QLen)
	}
	switch a.KVHeadsPerBlock {
	case 0, 1:
	case 2:
		if a.Hkv%2 != 0 || a.Hq/a.Hkv*a.QLen > 8 {
			return a, g, fmt.Errorf("paged attention %s: 2 KV heads per block need an even Hkv and at most 8 query rows per KV head", a.Name)
		}
	default:
		return a, g, fmt.Errorf("paged attention %s: %d KV heads per block, want 1 or 2", a.Name, a.KVHeadsPerBlock)
	}
	if a.Window < 0 || a.Page < 1 {
		return a, g, fmt.Errorf("paged attention %s: bad window %d or page %d", a.Name, a.Window, a.Page)
	}
	if a.WGMMA && (a.Q != E4M3 || a.KVHeadsPerBlock > 1) {
		return a, g, fmt.Errorf("paged attention %s: WGMMA needs E4M3 queries and 1 KV head per block", a.Name)
	}
	if a.QKFP8 && a.Q != E4M3 {
		return a, g, fmt.Errorf("paged attention %s: QKFP8 needs E4M3 queries", a.Name)
	}
	if a.Q != E4M3 && a.Q != BF16 || a.Out != F32 && a.Out != BF16 {
		return a, g, fmt.Errorf("paged attention %s: q must be E4M3 or BF16, out F32 or BF16", a.Name)
	}
	if a.QScale == 0 {
		a.QScale = 1
	}
	if a.SMScale == 0 {
		a.SMScale = 1 / float32(math.Sqrt(HeadDim))
	}
	if a.Chunk == 0 {
		a.Chunk = 256
		if a.DeviceSplits {
			a.Chunk = 128
		}
	}
	if a.GateEps == 0 {
		a.GateEps = 1e-5
	}
	if a.Gate && (a.GateStride < a.Hq*HeadDim || a.GateOffset < 0 || a.GateOffset%8 != 0 || a.GateStride%8 != 0) {
		return a, g, fmt.Errorf("paged attention %s: bad gate stride %d or offset %d", a.Name, a.GateStride, a.GateOffset)
	}
	if a.Chunk%64 != 0 {
		return a, g, fmt.Errorf("paged attention %s: chunk %d is not a multiple of 64", a.Name, a.Chunk)
	}
	if a.Depth == 0 {
		a.Depth = 1
	}
	if a.Depth != 1 && a.Depth != 2 {
		return a, g, fmt.Errorf("paged attention %s: depth %d, want 1 or 2", a.Name, a.Depth)
	}
	g = a.geom()
	if a.Stages == 0 {
		a.Stages = max(2, min(4, 40<<10/g.stageBytes(a.Depth)))
	}
	if a.Stages < 2 || a.Stages > 8 {
		return a, g, fmt.Errorf("paged attention %s: %d stages, want 2 to 8", a.Name, a.Stages)
	}
	if a.TableAhead == 0 {
		a.TableAhead = 1
	}
	if a.TableAhead < 1 || a.TableAhead > a.Stages {
		return a, g, fmt.Errorf("paged attention %s: table ahead %d, want 1 to %d", a.Name, a.TableAhead, a.Stages)
	}
	if n := a.SharedBytes(); n > 48<<10 {
		return a, g, fmt.Errorf("paged attention %s: %d bytes of static shared memory, want at most 48 KiB", a.Name, n)
	}
	return a, g, nil
}

// SharedBytes returns the kernel's static shared memory in bytes, or 0 if a
// is invalid.
func (a PagedAttention) SharedBytes() int {
	if a.Hkv < 1 || a.Hq%a.Hkv != 0 || a.QLen < 1 {
		return 0
	}
	g := a.geom()
	stages := a.Stages
	if stages == 0 {
		stages = max(2, min(4, 40<<10/g.stageBytes(max(a.Depth, 1))))
	}
	kw := g.kw
	if a.WGMMA {
		kw = 1
	}
	ring := max(stages*g.stageBytes(max(a.Depth, 1)), 4*kw*g.mrows*HeadDim) // red_o reuses the ring
	if a.WGMMA {
		sqBytes := 64 * 64
		if a.Swizzle {
			sqBytes = 64 * 128
		}
		return sqBytes + 8*g.mrows + 4 + ring
	}
	return 2*g.mrows*g.qStride(a.QKFP8) + 8*g.kw*g.mrows + 4 + ring
}

// Splits returns the number of key chunks for a request attending maxKeys
// keys: the grid's x dimension, or with DeviceSplits its largest value.
// maxKeys is at most Window+QLen-1 for a windowed layer, else the longest
// cache length.
func (a PagedAttention) Splits(maxKeys int) int {
	a, _, err := a.norm()
	if err != nil || maxKeys < 1 {
		return 0
	}
	s := (maxKeys + a.Chunk - 1) / a.Chunk
	if a.ClusterCombine {
		s = (s + ClusterSize - 1) / ClusterSize * ClusterSize
	}
	return s
}

// PlanSplits returns the keys per split and the splits (grid x) that a
// DeviceSplits launcher picks for batch requests of at most maxKeys keys on
// a device with slots resident blocks (SMs times blocks per SM): the
// fewest keys per split, a multiple of 64 and at least Chunk, that keep
// batch·Hkv·splits within slots.
func (a PagedAttention) PlanSplits(batch, maxKeys, slots int) (chunk, splits int) {
	a, _, err := a.norm()
	if err != nil || batch < 1 || maxKeys < 1 {
		return 0, 0
	}
	per := max(1, slots/(batch*a.Hkv/a.geom().hpb))
	chunk = max(a.Chunk, ((maxKeys+per-1)/per+63)/64*64)
	splits = (maxKeys + chunk - 1) / chunk
	if a.ClusterCombine {
		splits = (splits + ClusterSize - 1) / ClusterSize * ClusterSize
	}
	return chunk, splits
}

// WorkspaceBytes returns the workspace size for batch requests of at most
// maxKeys keys: for each (request, block of KV heads) 1 + ceil(splits/16) int32
// counters, then the chunk and group partials. The counters must be zero
// before a launch; the kernel leaves them zero. Their offsets depend on
// the grid, so clear them again when batch or maxKeys changes.
func (a PagedAttention) WorkspaceBytes(batch, maxKeys int) int {
	_, g, err := a.norm()
	if err != nil {
		return 0
	}
	s := a.Splits(maxKeys)
	if a.ClusterCombine {
		s /= ClusterSize
	}
	ng := (s + attnGroup - 1) / attnGroup
	units := batch * a.Hkv / g.hpb
	return 4*units*(1+ng) + 4*units*(s+ng)*g.rows*(2+HeadDim)
}

func (a PagedAttention) params() []string {
	p := []string{
		"const " + a.Q.cType() + "* __restrict__ q",
		"const uint8_t* __restrict__ k_cache",
		"const uint8_t* __restrict__ v_cache",
		"const int32_t* __restrict__ page_table",
		"int max_pages",
		"const int32_t* __restrict__ seqlens",
		"const float* __restrict__ k_scale",
		"const float* __restrict__ v_scale",
	}
	if a.DeviceSplits {
		p = append(p[:5], append([]string{"int chunk"}, p[5:]...)...)
	}
	if a.Gate {
		p = append(p, "const uint16_t* __restrict__ gate")
	}
	return append(p, a.Out.cType()+"* __restrict__ out", "unsigned char* __restrict__ ws")
}

// launchParams returns the launcher's parameters after batch and max_keys:
// the kernel's, less the keys per split the launcher computes.
func (a PagedAttention) launchParams() []string {
	var p []string
	for _, s := range a.params() {
		if s != "int chunk" {
			p = append(p, s)
		}
	}
	return p
}

// Grid returns the grid and block for batch requests of at most maxKeys
// keys; with DeviceSplits, the largest grid the launcher picks.
func (a PagedAttention) Grid(batch, maxKeys int) (grid, block [3]int) {
	return [3]int{a.Splits(maxKeys), a.Hkv / a.geom().hpb, batch}, [3]int{128, 1, 1}
}

// CUDA returns the kernel source.
func (a PagedAttention) CUDA() (string, error) {
	a, g, err := a.norm()
	if err != nil {
		return "", err
	}
	return attn.CUDALowerPagedAttnOpts{
		Name:            a.Name,
		Hq:              a.Hq,
		Hkv:             a.Hkv,
		QLen:            a.QLen,
		Window:          a.Window,
		Page:            a.Page,
		Q:               attn.CUDALowerDType(a.Q),
		Out:             attn.CUDALowerDType(a.Out),
		QScale:          a.QScale,
		SMScale:         a.SMScale,
		Chunk:           a.Chunk,
		KVHeadsPerBlock: a.KVHeadsPerBlock,
		DeviceSplits:    a.DeviceSplits,
		Depth:           a.Depth,
		Stages:          a.Stages,
		TableAhead:      a.TableAhead,
		QKFP8:           a.QKFP8,
		WGMMA:           a.WGMMA,
		Swizzle:         a.Swizzle,
		ClusterCombine:  a.ClusterCombine,
		Gate:            a.Gate,
		GateStride:      a.GateStride,
		GateOffset:      a.GateOffset,
		GateEps:         a.GateEps,
		Geom:            attn.NewCUDALowerAttnGeom(g.G, g.rows, g.mrows, g.mt, g.kw, g.hpb, g.rb),
		Params:          a.params(),
	}.CUDA()
}

// Launcher returns
//
//	void Name_launch(int batch, int max_keys, <kernel params...>, cudaStream_t stream)
//
// whose grid is fixed by batch and max_keys, so it can be captured in a CUDA
// graph and replayed for any lengths up to max_keys keys per request.
func (a PagedAttention) Launcher() (string, error) {
	a, g, err := a.norm()
	if err != nil {
		return "", err
	}
	params, names := a.launchParams(), paramNames(a.params())
	var b strings.Builder
	fmt.Fprintf(&b, "inline void %s_launch(int batch, int max_keys, %s, cudaStream_t stream) {\n", a.Name, strings.Join(params, ", "))
	if a.DeviceSplits {
		// PlanSplits, with the device's resident blocks.
		fmt.Fprintf(&b, `    static const int slots = [] {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, %s, 128, 0);
        return sms * per;
    }();
    const int per = batch > 0 ? (slots / (batch * %d) > 1 ? slots / (batch * %d) : 1) : 1;
    const int want = ((max_keys + per - 1) / per + 63) / 64 * 64, chunk = want > %d ? want : %d;
`, a.Name, a.Hkv/g.hpb, a.Hkv/g.hpb, a.Chunk, a.Chunk)
	} else {
		fmt.Fprintf(&b, "    constexpr int chunk = %d;\n", a.Chunk)
	}
	gridX := "(max_keys + chunk - 1) / chunk"
	if a.ClusterCombine {
		gridX = "((max_keys + chunk - 1) / chunk + 7) / 8 * 8"
	}
	smem := "0"
	if a.WGMMA {
		smem = "smem"
		sqBytes := 64 * 64
		if a.Swizzle {
			sqBytes = 64 * 128
		}
		dsmem := sqBytes + max(a.Stages*g.stageBytes(a.Depth), 4*64*HeadDim)
		fmt.Fprintf(&b, "    constexpr int smem = %d;\n", dsmem)
		fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", a.Name)
	}
	fmt.Fprintf(&b, "    const dim3 grid(%s, %d, batch), block(128);\n", gridX, a.Hkv/g.hpb)
	fmt.Fprintf(&b, "    if (max_keys > 0 && batch > 0) EG_LAUNCH(%s, grid, block, %s, stream, %s);\n}\n", a.Name, smem, strings.Join(names, ", "))
	return b.String(), nil
}

// Source returns [Prelude], the kernel and its launcher.
func (a PagedAttention) Source() (string, error) {
	src, err := a.CUDA()
	if err != nil {
		return "", err
	}
	l, err := a.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + "\n" + src + "\n" + l, nil
}

// PagedCache is the input of [PagedAttention.Reference].
type PagedCache struct {
	K, V      []uint8 // E4M3 [rows, Hkv, 64]
	PageTable []int32 // [batch, MaxPages]
	MaxPages  int
	SeqLens   []int32 // [batch]
	KScale    float32
	VScale    float32
	Gate      []float32 // with PagedAttention.Gate: [tokens, GateStride] values
}

// Reference computes the attention output [batch·QLen, Hq, 64] in float64
// from query values q (as stored, before QScale), following
// moe8_attention_decode/reference.py:216-236, then the gate epilogue (:236)
// when a.Gate is set.
func (a PagedAttention) Reference(q []float32, c PagedCache) ([]float64, error) {
	a, g, err := a.norm()
	if err != nil {
		return nil, err
	}
	batch := len(c.SeqLens)
	if len(q) != batch*a.QLen*a.Hq*HeadDim || len(c.PageTable) != batch*c.MaxPages ||
		a.Gate && len(c.Gate) != batch*a.QLen*a.GateStride {
		return nil, fmt.Errorf("paged attention %s reference: bad input sizes", a.Name)
	}
	out := make([]float64, len(q))
	row := func(b, t int) (int, error) {
		if t/a.Page >= c.MaxPages {
			return 0, fmt.Errorf("token %d past the page table", t)
		}
		r := int(c.PageTable[b*c.MaxPages+t/a.Page])*a.Page + t%a.Page
		if r < 0 || (r+1)*a.Hkv*HeadDim > len(c.K) {
			return 0, fmt.Errorf("cache row %d out of range", r)
		}
		return r, nil
	}
	for b := range batch {
		seq := int(c.SeqLens[b])
		for j := range a.QLen {
			p := seq - a.QLen + j
			start := 0
			if a.Window > 0 {
				start = max(0, p-a.Window+1)
			}
			for h := range a.Hq {
				kvh := h / g.G
				qv := q[((b*a.QLen+j)*a.Hq+h)*HeadDim:][:HeadDim]
				logits := make([]float64, p+1-start)
				mx := math.Inf(-1)
				for t := start; t <= p; t++ {
					r, err := row(b, t)
					if err != nil {
						return nil, fmt.Errorf("paged attention %s reference: %w", a.Name, err)
					}
					var dot float64
					for d, kq := range c.K[(r*a.Hkv+kvh)*HeadDim:][:HeadDim] {
						dot += float64(qv[d]) * float64(a.QScale) * float64(cuda.E4M3frombits(kq)) * float64(c.KScale)
					}
					logits[t-start] = dot * float64(a.SMScale)
					mx = math.Max(mx, logits[t-start])
				}
				var sum float64
				for i := range logits {
					logits[i] = math.Exp(logits[i] - mx)
					sum += logits[i]
				}
				o := out[((b*a.QLen+j)*a.Hq+h)*HeadDim:][:HeadDim]
				for t := start; t <= p; t++ {
					r, _ := row(b, t)
					w := logits[t-start] / sum
					for d, vq := range c.V[(r*a.Hkv+kvh)*HeadDim:][:HeadDim] {
						o[d] += w * float64(cuda.E4M3frombits(vq)) * float64(c.VScale)
					}
				}
				if a.Gate {
					var ss float64
					for _, v := range o {
						ss += v * v
					}
					inv := 1 / math.Sqrt(ss/HeadDim+float64(a.GateEps))
					g := c.Gate[(b*a.QLen+j)*a.GateStride+a.GateOffset+h*HeadDim:][:HeadDim]
					for d := range o {
						o[d] *= inv / (1 + math.Exp(-float64(g[d])))
					}
				}
			}
		}
	}
	return out, nil
}
