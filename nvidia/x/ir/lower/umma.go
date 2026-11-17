package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// UMMAGEMM computes out[m, n] = Epilogue(Σ_k x[m, k] · W[n, k], extras...)
// on the datacenter Blackwell tensor cores of sm_100a and sm_103a with
// tcgen05.mma.cta_group::1, accumulating in tensor memory (TMEM).
//
// One CTA of four warps computes a 128-row by NQ-column accumulator tile.
// Warp 0's first lane loads K steps of both operands with 2D TMA, 128 bytes
// of K per row with the 128-byte swizzle, into a ring of Stages stages, each
// guarded by a full and an empty mbarrier. Warp 1's first lane issues four
// MMAs per stage and commits each stage back to its empty barrier, and the
// last to an accumulator barrier, on which all four warps wait before each
// reads its 32-lane quadrant of TMEM with tcgen05.ld and applies the
// epilogue.
//
// With MaxM in 1..128 the GEMM has the decode form: A is a 128-row tile of
// W and B is all of x, padded to NQ = MaxM rounded up to 16 rows (TMA fills
// the rows past m with zeros), so a CTA covers 128 columns of out and every
// row of it, and the epilogue's stores are coalesced across lanes. With
// MaxM 0 it has the prefill form: A is 128 rows of x and B is BN rows of W,
// with a grid over both.
//
// With WeightNVFP4 the operands are E2M1 with UE4M3 scales per 16 elements:
// both W (w, w_sf, w_gs as for [SkinnyGEMM]) and x, which a [NVFP4Quant]
// kernel produces (xq, xsf) from BF16 rows. The MMA is
// kind::mxf4nvf4.block_scale.scale_vec::4X, 64 elements per K step and 256
// per stage; each stage's scales are loaded by TMA too, rearranged by warp 1
// into CUTLASS's 128-row chunk layout and copied into TMEM with
// tcgen05.cp.32x128b.warpx4, double-buffered. The accumulator is scaled by
// w_gs before the epilogue. This is W4A4: it quantizes activations, which
// the W4A16 [SkinnyGEMM] and [TileGEMM] forms do not.
//
// N must be a multiple of 128 (decode form) or BN (prefill form), and K a
// multiple of 64 (BF16) or 256 (NVFP4). The launcher encodes its tensor maps
// on every call with cuTensorMapEncodeTiled, through the runtime's driver
// entry point, and returns an error instead of launching if it cannot; a
// caller that launches the kernel itself can encode them
// once per buffer from [UMMAGEMM.TensorMaps].
type UMMAGEMM struct {
	Name     string
	N, K     int
	Weight   WeightFormat // WeightBF16 or WeightNVFP4
	Out      DType        // BF16 or F32
	Epilogue Lambda       // $0 is the accumulator; zero value means $0
	Extras   []Operand

	MaxM   int // 1..128: decode form for m ≤ MaxM; 0: prefill form
	BN     int // prefill form: 64, 128 or 256 (128 at most for NVFP4); 0 means 128
	Stages int // 2..8; 0 means as many as fit in 200 KiB
}

// ummaSharedBudget is the dynamic shared memory UMMAGEMM fills with stages,
// below sm_100's 227 KiB per block.
const ummaSharedBudget = 200 * 1024

func (g UMMAGEMM) norm() (UMMAGEMM, error) {
	if !cIdent(g.Name) {
		return g, fmt.Errorf("umma gemm: bad kernel name %q", g.Name)
	}
	if g.Weight != WeightBF16 && g.Weight != WeightNVFP4 {
		return g, fmt.Errorf("umma gemm %s: weight must be bf16 or nvfp4, not %v", g.Name, g.Weight)
	}
	if g.Out != BF16 && g.Out != F32 {
		return g, fmt.Errorf("umma gemm %s: output must be bf16 or f32, not %v", g.Name, g.Out)
	}
	if g.Epilogue.root == nil {
		g.Epilogue = Identity
	}
	if g.Epilogue.Arity() > 1+len(g.Extras) {
		return g, fmt.Errorf("umma gemm %s: epilogue %s needs %d operands, have %d", g.Name, g.Epilogue, g.Epilogue.Arity(), 1+len(g.Extras))
	}
	for _, e := range g.Extras {
		if !cIdent(e.Name) || (e.DType != F32 && e.DType != BF16) || e.Broadcast < PerCol || e.Broadcast > Full {
			return g, fmt.Errorf("umma gemm %s: bad extra operand %+v", g.Name, e)
		}
	}
	if g.MaxM < 0 || g.MaxM > 128 {
		return g, fmt.Errorf("umma gemm %s: MaxM %d outside 0..128", g.Name, g.MaxM)
	}
	if g.MaxM > 0 {
		g.BN = 0
		if g.N%128 != 0 {
			return g, fmt.Errorf("umma gemm %s: decode form needs N %d a multiple of 128", g.Name, g.N)
		}
	} else {
		if g.BN == 0 {
			g.BN = 128
		}
		max := 256
		if g.Weight == WeightNVFP4 {
			max = 128
		}
		if g.BN != 64 && g.BN != 128 && g.BN != 256 || g.BN > max {
			return g, fmt.Errorf("umma gemm %s: BN %d not 64, 128 or 256 (at most %d for %v)", g.Name, g.BN, max, g.Weight)
		}
		if g.N%g.BN != 0 {
			return g, fmt.Errorf("umma gemm %s: N %d not a multiple of BN %d", g.Name, g.N, g.BN)
		}
	}
	if g.N <= 0 || g.K <= 0 || g.K%g.kStep() != 0 {
		return g, fmt.Errorf("umma gemm %s: N %d, K %d: K must be a positive multiple of %d", g.Name, g.N, g.K, g.kStep())
	}
	if g.Stages == 0 {
		g.Stages = min(8, (ummaSharedBudget-g.fixedShared())/g.stageBytes())
	}
	if g.Stages < 2 || g.Stages > 8 {
		return g, fmt.Errorf("umma gemm %s: stages %d outside 2..8", g.Name, g.Stages)
	}
	if g.SharedBytes() > 227*1024 {
		return g, fmt.Errorf("umma gemm %s: %d bytes of shared memory, more than 227 KiB", g.Name, g.SharedBytes())
	}
	return g, nil
}

// kStep is the K extent of one stage: 128 bytes of each row.
func (g UMMAGEMM) kStep() int {
	if g.Weight == WeightNVFP4 {
		return 256
	}
	return 64
}

// nq is the accumulator's column count, the MMA's N.
func (g UMMAGEMM) nq() int {
	if g.MaxM > 0 {
		return max(16, (g.MaxM+15)/16*16)
	}
	return g.BN
}

// stageBytes is the shared memory of one stage, rounded up to the 1024-byte
// alignment of the swizzled tiles.
func (g UMMAGEMM) stageBytes() int {
	b := (128 + g.nq()) * 128
	if g.Weight == WeightNVFP4 {
		b += (128 + g.nq()) * 16 // raw scale boxes
	}
	return (b + 1023) &^ 1023
}

// fixedShared is the shared memory outside the stages: barriers and
// alignment slack, and the double-buffered scale chunks of NVFP4.
func (g UMMAGEMM) fixedShared() int {
	b := 2048
	if g.Weight == WeightNVFP4 {
		b += 2 * 4096
	}
	return b
}

// tmemCols is the tensor memory a CTA allocates: the accumulator and, for
// NVFP4, two buffers of 32 scale columns.
func (g UMMAGEMM) tmemCols() int {
	c := g.nq()
	if g.Weight == WeightNVFP4 {
		c += 64
	}
	n := 32
	for n < c {
		n *= 2
	}
	return n
}

// SharedBytes returns the dynamic shared memory one CTA uses, with Stages 0
// meaning the default.
func (g UMMAGEMM) SharedBytes() int {
	if g.Stages == 0 {
		if n, err := g.norm(); err == nil {
			g = n
		}
	}
	return g.fixedShared() + g.Stages*g.stageBytes()
}

// idesc returns the instruction descriptor of g's MMA.
func (g UMMAGEMM) idesc() uint32 {
	d := uint32(1)<<7 | uint32(1)<<10 | uint32(g.nq()>>3)<<17 | uint32(128>>4)<<24
	if g.Weight == WeightBF16 {
		d |= 1 << 4 // F32 accumulator
	}
	return d
}

// Grid returns the launch dimensions for m rows.
func (g UMMAGEMM) Grid(m int) (grid, block [3]int) {
	if g.MaxM > 0 {
		return [3]int{g.N / 128, 1, 1}, [3]int{128, 1, 1}
	}
	bn := g.BN
	if bn == 0 {
		bn = 128
	}
	return [3]int{g.N / bn, (m + 127) / 128, 1}, [3]int{128, 1, 1}
}

func (g UMMAGEMM) params() []string {
	p := []string{"int m_total", "EG_TMAP tm_a", "EG_TMAP tm_b"}
	if g.Weight == WeightNVFP4 {
		p = append(p, "EG_TMAP tm_sfa", "EG_TMAP tm_sfb", "const float* __restrict__ w_gs")
	}
	for _, e := range g.Extras {
		p = append(p, "const "+e.DType.cType()+"* __restrict__ "+e.Name)
	}
	return append(p, g.Out.cType()+"* __restrict__ out")
}

// CUDA returns the kernel source.
func (g UMMAGEMM) CUDA() (string, error) {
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
	return tcgen05.CUDALowerUMMAGEMMOpts{
		Name: g.Name, N: g.N, K: g.K,
		Weight:       tcgen05.CUDALowerWeight(g.Weight),
		Out:          tcgen05.CUDALowerDType(g.Out),
		EpilogueCUDA: g.Epilogue.CUDA,
		Extras:       extras,
		MaxM:         g.MaxM, BN: g.BN, Stages: g.Stages,
		Params: g.params(),
	}.CUDA()
}

// LaunchParams returns the launcher's parameters after m: the operands it
// reads, the extras and the output, in [Plan] argument order.
func (g UMMAGEMM) launchParams() []string {
	var p []string
	if g.Weight == WeightNVFP4 {
		p = []string{"const uint8_t* xq", "const uint8_t* xsf", "const uint8_t* w", "const uint8_t* w_sf", "const float* w_gs"}
	} else {
		p = []string{"const uint16_t* x", "const uint16_t* w"}
	}
	for _, e := range g.Extras {
		p = append(p, "const "+e.DType.cType()+"* "+e.Name)
	}
	return append(p, g.Out.cType()+"* out")
}

// Launcher returns a host function
//
//	cudaError_t Name_launch(int m, <operands...>, <extras...>, out, cudaStream_t stream)
//
// whose operands are x and w for WeightBF16, and xq, xsf, w, w_sf and w_gs
// for WeightNVFP4. It launches nothing and returns cudaSuccess for m == 0.
// It launches nothing and returns an error for m below 0 or, in the decode
// form, above MaxM, and for a tensor map it cannot encode. Otherwise it
// returns the launch status from cudaPeekAtLastError.
func (g UMMAGEMM) Launcher() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "inline cudaError_t %s_launch(int m, %s, cudaStream_t stream) {\n", g.Name, strings.Join(g.launchParams(), ", "))
	b.WriteString("    if (m == 0) return cudaSuccess;\n")
	if g.MaxM > 0 {
		fmt.Fprintf(&b, "    if (m < 0 || m > %d) return cudaErrorInvalidValue;\n", g.MaxM)
	} else {
		b.WriteString("    if (m < 0) return cudaErrorInvalidValue;\n")
	}
	fmt.Fprintf(&b, "    constexpr int smem = %d, N = %d, K = %d;\n", g.SharedBytes(), g.N, g.K)
	fmt.Fprintf(&b, "    static const cudaError_t attr = cudaFuncSetAttribute(%s, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);\n    (void)attr;\n", g.Name)
	aRows, bRows := "m", "N"
	aBox, bBox := 128, g.nq()
	if g.MaxM > 0 {
		aRows, bRows = "N", "m"
	}
	var args []string
	if g.Weight == WeightNVFP4 {
		a, bb, sa, sb := "xq", "w", "xsf", "w_sf"
		if g.MaxM > 0 {
			a, bb, sa, sb = "w", "xq", "w_sf", "xsf"
		}
		b.WriteString("    eg_tmap ta, tb, tsa, tsb;\n")
		fmt.Fprintf(&b, "    cudaError_t err = eg_umma_tmap_2d(&ta, %s, 1, K / 2, %s, K / 2, 128, %d, true);\n", a, aRows, aBox)
		fmt.Fprintf(&b, "    if (err == cudaSuccess) err = eg_umma_tmap_2d(&tb, %s, 1, K / 2, %s, K / 2, 128, %d, true);\n", bb, bRows, bBox)
		fmt.Fprintf(&b, "    if (err == cudaSuccess) err = eg_umma_tmap_2d(&tsa, %s, 1, K / 16, %s, K / 16, 16, %d, false);\n", sa, aRows, aBox)
		fmt.Fprintf(&b, "    if (err == cudaSuccess) err = eg_umma_tmap_2d(&tsb, %s, 1, K / 16, %s, K / 16, 16, %d, false);\n", sb, bRows, bBox)
		args = []string{"m", "ta", "tb", "tsa", "tsb", "w_gs"}
	} else {
		a, bb := "x", "w"
		if g.MaxM > 0 {
			a, bb = "w", "x"
		}
		b.WriteString("    eg_tmap ta, tb;\n")
		fmt.Fprintf(&b, "    cudaError_t err = eg_umma_tmap_2d(&ta, %s, 2, K, %s, K * 2, 64, %d, true);\n", a, aRows, aBox)
		fmt.Fprintf(&b, "    if (err == cudaSuccess) err = eg_umma_tmap_2d(&tb, %s, 2, K, %s, K * 2, 64, %d, true);\n", bb, bRows, bBox)
		args = []string{"m", "ta", "tb"}
	}
	b.WriteString("    if (err != cudaSuccess) return err;\n")
	for _, e := range g.Extras {
		args = append(args, e.Name)
	}
	args = append(args, "out")
	if g.MaxM > 0 {
		b.WriteString("    const dim3 grid(N / 128, 1), block(128);\n")
	} else {
		fmt.Fprintf(&b, "    const dim3 grid(N / %d, (m + 127) / 128), block(128);\n", g.BN)
	}
	fmt.Fprintf(&b, "    EG_LAUNCH(%s, grid, block, smem, stream, %s);\n", g.Name, strings.Join(args, ", "))
	b.WriteString("    return cudaPeekAtLastError();\n}\n")
	return b.String(), nil
}

// A TensorMap2D is one 2D tiled tensor map an [UMMAGEMM] kernel takes, as
// its launcher encodes it with cuTensorMapEncodeTiled: a row-major [Outer,
// Inner] tensor of ElemBytes-byte elements (2 for BF16, 1 for bytes) whose
// rows are Stride bytes apart, read in boxes of BoxInner by BoxOuter
// elements, rows past Outer reading as zeros. Operand is the index of the
// tensor in the launcher's operands (x, w for BF16; xq, xsf, w, w_sf, w_gs
// for NVFP4), which are a [PlanKernel]'s first Args.
type TensorMap2D struct {
	Operand            int
	ElemBytes          int
	Inner, Outer       uint64
	Stride             uint64
	BoxInner, BoxOuter uint32
	Swizzle128         bool
}

// TensorMaps returns the tensor maps g's kernel takes for m rows, in
// parameter order. The kernel's parameters are m, these maps, then the
// launcher's operands after the last one a map covers (w_gs for NVFP4),
// the extras and out.
func (g UMMAGEMM) TensorMaps(m int) ([]TensorMap2D, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	if m <= 0 || g.MaxM > 0 && m > g.MaxM {
		return nil, fmt.Errorf("umma gemm %s: %d rows outside 1..%d", g.Name, m, max(g.MaxM, m))
	}
	k, n := uint64(g.K), uint64(g.N)
	aRows, bRows := uint64(m), n
	aBox, bBox := uint32(128), uint32(g.nq())
	if g.Weight == WeightNVFP4 {
		a, b, sa, sb := 0, 2, 1, 3 // xq, w, xsf, w_sf
		if g.MaxM > 0 {
			a, b, sa, sb = 2, 0, 3, 1
			aRows, bRows = n, uint64(m)
		}
		return []TensorMap2D{
			{a, 1, k / 2, aRows, k / 2, 128, aBox, true},
			{b, 1, k / 2, bRows, k / 2, 128, bBox, true},
			{sa, 1, k / 16, aRows, k / 16, 16, aBox, false},
			{sb, 1, k / 16, bRows, k / 16, 16, bBox, false},
		}, nil
	}
	a, b := 0, 1 // x, w
	if g.MaxM > 0 {
		a, b = 1, 0
		aRows, bRows = n, uint64(m)
	}
	return []TensorMap2D{
		{a, 2, k, aRows, 2 * k, 64, aBox, true},
		{b, 2, k, bRows, 2 * k, 64, bBox, true},
	}, nil
}

// Source returns [Prelude], the kernel and its launcher.
func (g UMMAGEMM) Source() (string, error) {
	src, err := g.CUDA()
	if err != nil {
		return "", err
	}
	l, err := g.Launcher()
	if err != nil {
		return "", err
	}
	return Prelude + src + "\n" + l, nil
}

// NVFP4Quant quantizes BF16 rows x [M, K] to NVFP4 for [UMMAGEMM]: xq
// [M, K/2] E2M1 codes, element 2i in the low nibble, and xsf [M, K/16]
// UE4M3 scales, with no global scale. Each 16-element block's scale is
// amax/6 rounded to E4M3 (saturating at 448), and each element is x/scale
// rounded to the nearest E2M1 value, ties to even, saturating at 6.
type NVFP4Quant struct {
	Name string
	K    int // a positive multiple of 16
}

func (q NVFP4Quant) norm() error {
	if !cIdent(q.Name) {
		return fmt.Errorf("nvfp4 quant: bad kernel name %q", q.Name)
	}
	if q.K <= 0 || q.K%16 != 0 {
		return fmt.Errorf("nvfp4 quant %s: K %d not a positive multiple of 16", q.Name, q.K)
	}
	return nil
}

// CUDA returns the kernel source.
func (q NVFP4Quant) CUDA() (string, error) {
	if err := q.norm(); err != nil {
		return "", err
	}
	return tcgen05.CUDALowerNVFP4QuantOpts{Name: q.Name, K: q.K}.CUDA()
}

// Grid returns the launch dimensions for m rows: a thread per 16-element
// block.
func (q NVFP4Quant) Grid(m int) (grid, block [3]int) {
	return [3]int{(m*q.K/16 + 255) / 256, 1, 1}, [3]int{256, 1, 1}
}

// Launcher returns a host function
//
//	void Name_launch(int m, const uint16_t* x, uint8_t* xq, uint8_t* xsf, cudaStream_t stream)
func (q NVFP4Quant) Launcher() (string, error) {
	if err := q.norm(); err != nil {
		return "", err
	}
	return fmt.Sprintf(`inline void %s_launch(int m, const uint16_t* x, uint8_t* xq, uint8_t* xsf, cudaStream_t stream) {
    const int blocks = (m * %d + 255) / 256;
    if (blocks > 0) EG_LAUNCH(%s, dim3(blocks), dim3(256), 0, stream, m, x, xq, xsf);
}
`, q.Name, q.K/16, q.Name), nil
}

// Reference returns what the kernel computes from m rows of x.
func (q NVFP4Quant) Reference(m int, x []uint16) (xq, xsf []uint8, err error) {
	if err := q.norm(); err != nil {
		return nil, nil, err
	}
	if len(x) != m*q.K {
		return nil, nil, fmt.Errorf("nvfp4 quant %s: have %d values, want %d", q.Name, len(x), m*q.K)
	}
	xq = make([]uint8, m*q.K/2)
	xsf = make([]uint8, m*q.K/16)
	for i := range xsf {
		var v [16]float32
		var amax float32
		for j := range v {
			v[j] = cuda.BF16frombits(x[i*16+j])
			amax = max(amax, float32(math.Abs(float64(v[j]))))
		}
		xsf[i] = cuda.E4M3bits(amax / 6)
		s := cuda.E4M3frombits(xsf[i])
		for j := 0; j < 16; j += 2 {
			var lo, hi uint8
			if s > 0 {
				lo, hi = e2m1Even(v[j]/s), e2m1Even(v[j+1]/s)
			}
			xq[i*8+j/2] = lo | hi<<4
		}
	}
	return xq, xsf, nil
}

// e2m1Even is eg_umma_e2m1: f rounded to the nearest E2M1 code, ties to
// even, saturating at 6.
func e2m1Even(f float32) uint8 {
	a := float32(math.Abs(float64(f)))
	var c uint8
	switch {
	case a <= 0.25:
		c = 0
	case a < 0.75:
		c = 1
	case a <= 1.25:
		c = 2
	case a < 1.75:
		c = 3
	case a <= 2.5:
		c = 4
	case a < 3.5:
		c = 5
	case a <= 5:
		c = 6
	default:
		c = 7
	}
	if f < 0 && c != 0 {
		c |= 8
	}
	return c
}
