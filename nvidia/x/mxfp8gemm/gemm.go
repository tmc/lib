package mxfp8gemm

import (
	_ "embed"
	"fmt"
	"strings"
)

//go:embed mxfp8gemm.cu
var deviceSource string

// Out is the element type of a kernel's output.
type Out int

const (
	F32  Out = iota // float32
	BF16            // bfloat16, the float32 accumulator rounded to nearest even
)

func (o Out) String() string {
	switch o {
	case F32:
		return "f32"
	case BF16:
		return "bf16"
	}
	return fmt.Sprintf("Out(%d)", int(o))
}

func (o Out) ctype() string {
	if o == BF16 {
		return "uint16_t"
	}
	return "float"
}

// A GroupedGEMM configures one kernel: the grouped product of [Reference]
// for weights of N rows per group and K columns, on the tcgen05 tensor
// cores of sm_100a and sm_103a.
//
// Its entry point takes
//
//	(tm_w, tm_x, w_sf, x_sf, offsets, groups, out)
//
// tm_w and tm_x are tensor maps over the E4M3 bytes of w [groups·N, K] and
// x [rows, K] ([GroupedGEMM.TensorMaps]); w_sf [groups·N, K/32] and x_sf
// [rows, K/32] are their E8M0 scales, 4-byte aligned; offsets [groups+1]
// int32 are the group boundaries; out is [rows, N]. Rows of out outside
// every group are not written.
type GroupedGEMM struct {
	Name   string // the entry point, a C identifier
	N, K   int    // positive multiples of 128
	Out    Out
	Tile   int // token rows per CTA, the MMA's N: 16, 32, 64, 128 or 256; 0 means 128
	Stages int // 2..8; 0 means as many as fit in 200 KiB
}

// sharedBudget is the dynamic shared memory Stages 0 fills, below the
// 227 KiB a block of sm_100 may use.
const sharedBudget = 200 * 1024

func (g GroupedGEMM) norm() (GroupedGEMM, error) {
	if !isIdent(g.Name) {
		return g, fmt.Errorf("mxfp8gemm: bad kernel name %q", g.Name)
	}
	if g.N <= 0 || g.N%128 != 0 || g.K <= 0 || g.K%128 != 0 {
		return g, fmt.Errorf("mxfp8gemm %s: N %d and K %d must be positive multiples of 128", g.Name, g.N, g.K)
	}
	if g.Out != F32 && g.Out != BF16 {
		return g, fmt.Errorf("mxfp8gemm %s: bad output type %v", g.Name, g.Out)
	}
	if g.Tile == 0 {
		g.Tile = 128
	}
	switch g.Tile {
	case 16, 32, 64, 128, 256:
	default:
		return g, fmt.Errorf("mxfp8gemm %s: tile %d not 16, 32, 64, 128 or 256", g.Name, g.Tile)
	}
	if g.Stages == 0 {
		g.Stages = min(8, (sharedBudget-2048)/g.stageBytes())
	}
	if g.Stages < 2 || g.Stages > 8 {
		return g, fmt.Errorf("mxfp8gemm %s: stages %d outside 2..8", g.Name, g.Stages)
	}
	if b := 2048 + g.Stages*g.stageBytes(); b > 227*1024 {
		return g, fmt.Errorf("mxfp8gemm %s: %d bytes of shared memory, more than 227 KiB", g.Name, b)
	}
	return g, nil
}

func isIdent(s string) bool {
	for i, c := range s {
		if c != '_' && (c < 'a' || c > 'z') && (c < 'A' || c > 'Z') && (i == 0 || c < '0' || c > '9') {
			return false
		}
	}
	return s != ""
}

// bChunks is the number of 128-row scale chunks of a token tile.
func (g GroupedGEMM) bChunks() int {
	if g.Tile > 128 {
		return 2
	}
	return 1
}

// stageBytes is the shared memory of one stage: both operand boxes and
// their scale chunks, rounded up to the swizzle's 1024-byte alignment.
func (g GroupedGEMM) stageBytes() int {
	return (128*128 + g.Tile*128 + 512*(1+g.bChunks()) + 1023) / 1024 * 1024
}

// SharedBytes returns the dynamic shared memory a CTA uses: 1024 bytes of
// barriers, up to 1024 to align the stages, and the stages. A launch must
// raise the kernel's limit to it (cudaFuncAttributeMaxDynamicSharedMemorySize).
func (g GroupedGEMM) SharedBytes() (int, error) {
	g, err := g.norm()
	if err != nil {
		return 0, err
	}
	return 2048 + g.Stages*g.stageBytes(), nil
}

// TMEMColumns returns the tensor memory a CTA allocates: the accumulator's
// Tile columns and 4 columns of A's scales and 4 or 8 of B's per stage,
// rounded up to a power of two.
func (g GroupedGEMM) TMEMColumns() (int, error) {
	g, err := g.norm()
	if err != nil {
		return 0, err
	}
	n := 32
	for n < g.Tile+g.Stages*4*(1+g.bChunks()) {
		n *= 2
	}
	return n, nil
}

// InstrDesc returns the tcgen05.mma instruction descriptor, with both
// scale-factor ids zero: kind::mxf8f6f4, E4M3 A and B, both K-major, UE8M0
// scales (bit 23), N = Tile (N/8 at bit 17), M = 128 (M/16 at bit 24). The
// k-th MMA of a stage sets the ids, bits 29-30 for A and 4-5 for B, to k.
func (g GroupedGEMM) InstrDesc() (uint32, error) {
	g, err := g.norm()
	if err != nil {
		return 0, err
	}
	return 1<<23 | uint32(g.Tile>>3)<<17 | (128>>4)<<24, nil
}

// Grid returns the launch dimensions for an x of xRows rows split into
// groups groups: a CTA for each 128 weight rows and each token tile, with
// enough token tiles for any split, at most xRows/Tile + groups. CTAs past
// the split's last tile exit at once. grid[1] must be at most 65535.
func (g GroupedGEMM) Grid(xRows, groups int) (grid, block [3]int, err error) {
	g, err = g.norm()
	if err != nil {
		return grid, block, err
	}
	if xRows < 0 || groups < 1 {
		return grid, block, fmt.Errorf("mxfp8gemm %s: %d rows in %d groups", g.Name, xRows, groups)
	}
	return [3]int{g.N / 128, (xRows + groups*(g.Tile-1)) / g.Tile, 1}, [3]int{128, 1, 1}, nil
}

// A TensorMap is one of the two tensor maps an entry point takes, as
// cuTensorMapEncodeTiled encodes it: a row-major [Outer, Inner] tensor of
// bytes (CU_TENSOR_MAP_DATA_TYPE_UINT8), rows Stride bytes apart, read in
// boxes of BoxInner by BoxOuter with CU_TENSOR_MAP_SWIZZLE_128B, no
// interleave, and rows past Outer reading as zero.
type TensorMap struct {
	Inner, Outer       uint64
	Stride             uint64
	BoxInner, BoxOuter uint32
}

// TensorMaps returns the maps over w, of groups·N rows, and x, of xRows
// rows, that the entry point takes as tm_w and tm_x.
func (g GroupedGEMM) TensorMaps(xRows, groups int) (w, x TensorMap, err error) {
	g, err = g.norm()
	if err != nil {
		return w, x, err
	}
	if xRows < 1 || groups < 1 {
		return w, x, fmt.Errorf("mxfp8gemm %s: %d rows in %d groups", g.Name, xRows, groups)
	}
	k := uint64(g.K)
	return TensorMap{k, uint64(groups * g.N), k, 128, 128}, TensorMap{k, uint64(xRows), k, 128, uint32(g.Tile)}, nil
}

// Source returns the device code and g's entry point, extern "C" and
// named g.Name. It needs no headers under NVRTC; under nvcc it includes
// cuda.h, and under cudahostemu it includes umma.h.
func (g GroupedGEMM) Source() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	idesc, _ := g.InstrDesc()
	cols, _ := g.TMEMColumns()
	var b strings.Builder
	b.WriteString(deviceSource)
	fmt.Fprintf(&b, `
// %s: grouped MXFP8 GEMM, N=%d K=%d, %d-row token tiles, %d stages, %v out.
extern "C" __global__ void __launch_bounds__(128, 1) %s(
    MXG_TMAP tm_w, MXG_TMAP tm_x, const uint8_t* __restrict__ w_sf, const uint8_t* __restrict__ x_sf,
    const int* __restrict__ offsets, int groups, %s* __restrict__ out) {
    mxg_grouped_gemm<%d, %d, %d, %d, %d, %#xu, %s>(&tm_w, &tm_x, w_sf, x_sf, offsets, groups, out);
}
`, g.Name, g.N, g.K, g.Tile, g.Stages, g.Out, g.Name, g.Out.ctype(), g.N, g.K, g.Tile, g.Stages, cols, idesc, g.Out.ctype())
	return b.String(), nil
}

// Launcher returns a host function, for nvcc and cudahostemu but not NVRTC,
//
//	cudaError_t Name_launch(int x_rows, int groups, const uint8_t* w, const uint8_t* w_sf,
//	                        const uint8_t* x, const uint8_t* x_sf, const int* offsets, T* out,
//	                        cudaStream_t stream)
//
// that raises the kernel's shared memory limit, encodes both tensor maps
// through the runtime's driver entry point, and launches [GroupedGEMM.Grid].
// It returns the first error, before launching if a map cannot be encoded.
// T is float or uint16_t (BF16).
func (g GroupedGEMM) Launcher() (string, error) {
	g, err := g.norm()
	if err != nil {
		return "", err
	}
	smem, _ := g.SharedBytes()
	return fmt.Sprintf(`
inline cudaError_t %[1]s_launch(int x_rows, int groups, const uint8_t* w, const uint8_t* w_sf, const uint8_t* x,
                                const uint8_t* x_sf, const int* offsets, %[2]s* out, cudaStream_t stream) {
    constexpr int N = %[3]d, K = %[4]d, BT = %[5]d, SMEM = %[6]d;
    if (x_rows <= 0 || groups <= 0) return cudaSuccess;
    const cudaError_t attr = cudaFuncSetAttribute(%[1]s, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (attr != cudaSuccess) return attr;
    mxg_tmap tw, tx;
    cudaError_t err = mxg_tmap_2d(&tw, w, K, (uint64_t)groups * N, 128);
    if (err != cudaSuccess) return err;
    err = mxg_tmap_2d(&tx, x, K, (uint64_t)x_rows, BT);
    if (err != cudaSuccess) return err;
    const dim3 grid(N / 128, (x_rows + groups * (BT - 1)) / BT), block(128);
#if defined(EG_HOST_EMU)
    eg_emu_launch(grid, block, SMEM, %[1]s, tw, tx, w_sf, x_sf, offsets, groups, out);
    return cudaGetLastError();
#else
    %[1]s<<<grid, block, SMEM, stream>>>(tw, tx, w_sf, x_sf, offsets, groups, out);
    return cudaGetLastError();
#endif
}
`, g.Name, g.Out.ctype(), g.N, g.K, g.Tile, smem), nil
}
