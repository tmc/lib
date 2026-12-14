package qwen3

import (
	"context"
	"errors"
	"fmt"
	"math"
	"unsafe"

	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// LinearPrecision selects the Tensor Core GEMM precision used by [FP8LinearEngine]
// for linear projections and LM-head layers on Blackwell (sm_120+ / sm_121a).
type LinearPrecision string

const (
	PrecisionBF16  LinearPrecision = "bf16"
	PrecisionFP8   LinearPrecision = "fp8"   // E4M3 per-tensor scalar scale
	PrecisionMXFP8 LinearPrecision = "mxfp8" // E4M3 + UE8M0 block-32 hardware scale
	PrecisionNVFP4 LinearPrecision = "nvfp4" // E2M1 + UE4M3 block-16 hardware scale + global FP32 scale
)

// ParseLinearPrecision validates and normalizes a precision flag value.
func ParseLinearPrecision(s string) (LinearPrecision, error) {
	switch LinearPrecision(s) {
	case "", PrecisionBF16:
		return PrecisionBF16, nil
	case PrecisionFP8:
		return PrecisionFP8, nil
	case PrecisionMXFP8:
		return PrecisionMXFP8, nil
	case PrecisionNVFP4:
		return PrecisionNVFP4, nil
	default:
		return "", fmt.Errorf("qwen3: unsupported linear precision %q (want bf16, fp8, mxfp8, or nvfp4)", s)
	}
}

// BlockScaleOffset returns the byte offset inside a cuBLASLt 128x4-swizzled
// block-scale tensor for logical (row, sfCol) given sfCols total scale columns
// per row. Used by both MXFP8 (K/32 scale cols, UE8M0) and NVFP4 (K/16 scale
// cols, UE4M3).
func BlockScaleOffset(row, sfCol, sfCols int) int {
	colTiles := (sfCols + 3) / 4
	rTile := row >> 7
	rIn := row & 127
	g := rIn >> 5
	r32 := rIn & 31
	cTile := sfCol >> 2
	c4 := sfCol & 3
	return (rTile*colTiles+cTile)*512 + r32*16 + g*4 + c4
}

// BlockScaleBytes returns the exact allocation size in bytes for a cuBLASLt
// 128x4-swizzled block-scale tensor of logical shape [rows, sfCols].
func BlockScaleBytes(rows, sfCols int) int {
	rowTiles := (rows + 127) / 128
	colTiles := (sfCols + 3) / 4
	return rowTiles * colTiles * 512
}

// EncodeUE8M0 returns the smallest power-of-two UE8M0 byte >= x (clamped to
// [2^-127, 2^127]). Zero or negative inputs map to exponent 127 (scale 1.0).
func EncodeUE8M0(x float32) uint8 {
	if x <= 0 || math.IsNaN(float64(x)) {
		return 127
	}
	bits := math.Float32bits(x)
	exp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if mant != 0 {
		exp++
	}
	if exp < 1 {
		return 1
	}
	if exp > 254 {
		return 254
	}
	return uint8(exp)
}

// fp8NVFP4KernelSource contains zero-header NVRTC CUDA kernels for dynamic
// BF16 -> FP8 (E4M3 per-tensor), BF16 -> MXFP8 (E4M3 + swizzled UE8M0 block-32),
// and BF16 -> NVFP4 (packed E2M1 + swizzled UE4M3 block-16) quantization on sm_121a.
const fp8NVFP4KernelSource = `
extern "C" {

__device__ __forceinline__ float fp8_bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ unsigned char fp8_f32_to_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short pk;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pk) : "f"(x), "f"(0.0f));
    return (unsigned char)(pk & 0xffu);
#else
    return 0;
#endif
}

__device__ __forceinline__ unsigned short fp8_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short pk;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(pk) : "f"(lo), "f"(hi));
    return pk;
#else
    return 0;
#endif
}

// Convert 2 FP32 values to packed E2M1 (4-bit FP4 x 2 in low byte).
__device__ __forceinline__ unsigned char fp4_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    unsigned short out;
    asm("{\n"
        ".reg .b8 tmp;\n"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n"
        "mov.b16 %0, {tmp, tmp};\n"
        "}\n" : "=h"(out) : "f"(lo), "f"(hi));
    return (unsigned char)(out & 0xffu);
#else
    // Software E2M1 fallback (magnitude table: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
    auto cvt1 = [](float v) -> unsigned char {
        unsigned char s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        unsigned char code;
        if (a < 0.25f) code = 0;
        else if (a < 0.75f) code = 1;
        else if (a < 1.25f) code = 2;
        else if (a < 1.75f) code = 3;
        else if (a < 2.5f)  code = 4;
        else if (a < 3.5f)  code = 5;
        else if (a < 5.0f)  code = 6;
        else                code = 7;
        return s | code;
    };
    return (unsigned char)(cvt1(lo) | (cvt1(hi) << 4));
#endif
}

__device__ __forceinline__ int sf_swizzle_offset(int row, int sf_col, int col_tiles) {
    int r_tile = row >> 7;
    int r_in = row & 127;
    int g = r_in >> 5;
    int r32 = r_in & 31;
    int c_tile = sf_col >> 2;
    int c4 = sf_col & 3;
    return (r_tile * col_tiles + c_tile) * 512 + r32 * 16 + g * 4 + c4;
}

__device__ __forceinline__ unsigned char encode_ue8m0_ceil(float x) {
    if (x <= 0.0f) return 127;
    unsigned int bits = __float_as_uint(x);
    int exp = (int)((bits >> 23) & 0xffu);
    if (bits & 0x7fffffu) exp += 1;
    if (exp < 1) return 1;
    if (exp > 254) return 254;
    return (unsigned char)exp;
}

// Compute per-tensor absmax of BF16 buffer into *absmax_u32 (ordered uint atomicMax).
__global__ void qwen3_bf16_absmax_u32(
    unsigned int* __restrict__ absmax_u32,
    const unsigned short* __restrict__ src,
    int n)
{
    __shared__ float smem[256];
    float mx = 0.0f;
    int n8 = n >> 3;
    const uint4* src8 = (const uint4*)src;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
        uint4 v = src8[i];
        unsigned short* sp = (unsigned short*)&v;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float f = fabsf(fp8_bf16_to_f32(sp[k]));
            mx = fmaxf(mx, f);
        }
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + st]);
        __syncthreads();
    }
    if (threadIdx.x == 0 && smem[0] > 0.0f) {
        atomicMax(absmax_u32, __float_as_uint(smem[0]));
    }
}

// Finalize per-tensor scale = max(absmax / max_val, 1e-12) and inv_scale = 1/scale.
__global__ void qwen3_finalize_tensor_scale(
    float* __restrict__ scale_out,
    float* __restrict__ inv_scale_out,
    const unsigned int* __restrict__ absmax_u32,
    float max_val)
{
    float am = __uint_as_float(*absmax_u32);
    float sc = (am > 0.0f) ? (am / max_val) : 1.0f;
    if (sc < 1e-12f) sc = 1e-12f;
    *scale_out = sc;
    *inv_scale_out = 1.0f / sc;
}

// Quantize BF16[n] -> FP8 E4M3[n] using device scalar *inv_scale (vectorized 8 elems/thread).
__global__ void qwen3_bf16_to_fp8_tensor(
    unsigned char* __restrict__ dst,
    const unsigned short* __restrict__ src,
    const float* __restrict__ inv_scale_ptr,
    int n)
{
    float inv_s = *inv_scale_ptr;
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n >> 3;
    if (idx8 < n8) {
        uint4 v = ((const uint4*)src)[idx8];
        unsigned short* sp = (unsigned short*)&v;
        uint2 out;
        unsigned short* op = (unsigned short*)&out;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            op[k] = fp8_f32x2_to_e4m3x2(
                fp8_bf16_to_f32(sp[2*k]) * inv_s,
                fp8_bf16_to_f32(sp[2*k + 1]) * inv_s);
        }
        ((uint2*)dst)[idx8] = out;
    }
}

// Quantize BF16[rows, K] -> MXFP8 E4M3[rows, K] + cuBLASLt 128x4-swizzled UE8M0 scales (block=32).
// Vectorized: 4 threads per 32-element block (each thread loads uint4 = 8 BF16, stores uint2 = 8 E4M3).
// Grid: ((rows * (K/32) + 63) / 64), Block: 256 (64 blocks/CTA).
__global__ void qwen3_bf16_to_mxfp8(
    unsigned char* __restrict__ dst,
    unsigned char* __restrict__ sf_out,
    const unsigned short* __restrict__ src,
    int rows, int K)
{
    int sf_cols = K >> 5;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk_id = tid_g >> 2;
    int sub = tid_g & 3; // 0..3 (8 elements each -> 32 elements total)
    int total_blks = rows * sf_cols;
    if (blk_id >= total_blks) return;

    int row = blk_id / sf_cols;
    int sf_col = blk_id - row * sf_cols;
    int elem_base = row * K + (sf_col << 5) + (sub << 3);

    uint4 v = *(const uint4*)(src + elem_base);
    unsigned short* sp = (unsigned short*)&v;
    float fv[8];
    float am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        fv[k] = fp8_bf16_to_f32(sp[k]);
        am = fmaxf(am, fabsf(fv[k]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));

    unsigned char e = encode_ue8m0_ceil(am * (1.0f / 448.0f));
    float inv_scale = __uint_as_float((unsigned int)(254 - (int)e) << 23);
    if (e == 254) inv_scale = 0.0f;

    uint2 out;
    unsigned short* op = (unsigned short*)&out;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        op[k] = fp8_f32x2_to_e4m3x2(fv[2*k] * inv_scale, fv[2*k + 1] * inv_scale);
    }
    *(uint2*)(dst + elem_base) = out;

    if (sub == 0) {
        int col_tiles = (sf_cols + 3) >> 2;
        sf_out[sf_swizzle_offset(row, sf_col, col_tiles)] = e;
    }
}

// Quantize BF16[rows, K] -> NVFP4 packed E2M1[rows, K/2] + cuBLASLt 128x4-swizzled UE4M3 scales (block=16).
// Vectorized: 2 threads per 16-element block (each thread loads uint4 = 8 BF16, stores uint32 = 8 E2M1).
// Grid: ((rows * (K/16) + 127) / 128), Block: 256 (128 blocks/CTA).
__global__ void qwen3_bf16_to_nvfp4(
    unsigned char* __restrict__ dst_packed,
    unsigned char* __restrict__ sf_out,
    const unsigned short* __restrict__ src,
    const float* __restrict__ global_inv_scale_ptr,
    int rows, int K)
{
    int sf_cols = K >> 4;
    int tid_g = blockIdx.x * blockDim.x + threadIdx.x;
    int blk_id = tid_g >> 1;
    int sub = tid_g & 1; // 0..1 (8 elements each -> 16 elements total)
    int total_blks = rows * sf_cols;
    if (blk_id >= total_blks) return;

    int row = blk_id / sf_cols;
    int sf_col = blk_id - row * sf_cols;
    int elem_base = row * K + (sf_col << 4) + (sub << 3);

    float g_inv = *global_inv_scale_ptr;
    uint4 v = *(const uint4*)(src + elem_base);
    unsigned short* sp = (unsigned short*)&v;
    float fv[8];
    float am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        fv[k] = fp8_bf16_to_f32(sp[k]) * g_inv;
        am = fmaxf(am, fabsf(fv[k]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));

    float blk_s_raw = am * (1.0f / 6.0f);
    unsigned char sf_e4m3 = fp8_f32_to_e4m3(blk_s_raw);
    int exp4 = (sf_e4m3 >> 3) & 0xf;
    int man3 = sf_e4m3 & 0x7;
    float blk_s;
    if (exp4 == 0) {
        blk_s = ldexpf((float)man3, -9);
    } else {
        blk_s = ldexpf(1.0f + (float)man3 * 0.125f, exp4 - 7);
    }
    float inv_blk_s = (blk_s > 0.0f) ? (1.0f / blk_s) : 0.0f;

    unsigned int out4 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int pk = (unsigned int)fp4_f32x2_to_e2m1x2(fv[2*k] * inv_blk_s, fv[2*k + 1] * inv_blk_s);
        out4 |= pk << (k * 8);
    }
    *(unsigned int*)(dst_packed + (elem_base >> 1)) = out4;

    if (sub == 0) {
        int col_tiles = (sf_cols + 3) >> 2;
        sf_out[sf_swizzle_offset(row, sf_col, col_tiles)] = sf_e4m3;
    }
}

} // extern "C"
`

var fp8NVFP4KernelNames = []string{
	"qwen3_bf16_absmax_u32",
	"qwen3_finalize_tensor_scale",
	"qwen3_bf16_to_fp8_tensor",
	"qwen3_bf16_to_mxfp8",
	"qwen3_bf16_to_nvfp4",
}

type ltPlanKey struct {
	abType     cublaslt.DataType
	scaleMode  cublaslt.MatmulMatrixScale
	useScaling bool
	M, N, K    int
}

type ltPlan struct {
	desc    cublaslt.MatmulDesc
	aLayout cublaslt.MatrixLayout
	bLayout cublaslt.MatrixLayout
	cLayout cublaslt.MatrixLayout
	algo    cublaslt.MatmulAlgo
}

func (p *ltPlan) close() {
	if p == nil {
		return
	}
	_ = p.cLayout.Close()
	_ = p.bLayout.Close()
	_ = p.aLayout.Close()
	_ = p.desc.Close()
}

// FP8LinearEngine executes BF16, FP8 (E4M3 per-tensor), MXFP8 (E4M3 + UE8M0
// block-32), and NVFP4 (E2M1 + UE4M3 block-16) row-major linear projections
// Y[M, N] = X[M, K] @ W[N, K]^T via cuBLASLt on Blackwell (sm_120+ / sm_121a).
type FP8LinearEngine struct {
	dev       *cuda.Device
	stream    *cuda.Stream
	lt        cublaslt.Handle
	mod       *cuda.Module
	fn        map[string]*cuda.Kernel
	plans     map[ltPlanKey]*ltPlan
	workspace cuda.Slice[uint8]

	// Reusable scratch buffers for quantization and scales.
	absmaxA   cuda.Slice[uint32]
	absmaxB   cuda.Slice[uint32]
	scaleA    cuda.Slice[float32]
	invScaleA cuda.Slice[float32]
	scaleB    cuda.Slice[float32]
	invScaleB cuda.Slice[float32]
	alphaBuf  cuda.Slice[float32]
	qA        cuda.Slice[uint8]
	qB        cuda.Slice[uint8]
	sfA       cuda.Slice[uint8]
	sfB       cuda.Slice[uint8]
	closed    bool
}

// NewFP8LinearEngine compiles the FP8/MXFP8/NVFP4 quantization kernels for dev
// and initializes a cuBLASLt handle with a 32 MiB matmul workspace.
func NewFP8LinearEngine(dev *cuda.Device, stream *cuda.Stream) (*FP8LinearEngine, error) {
	if dev == nil || stream == nil {
		return nil, errors.New("qwen3: nil device or stream")
	}
	var lt cublaslt.Handle
	if err := dev.WithContext(func() error {
		var err error
		lt, err = cublaslt.Create()
		return err
	}); err != nil {
		return nil, fmt.Errorf("qwen3: cublaslt create: %w", err)
	}
	maj, min, err := dev.ComputeCapability()
	if err != nil {
		_ = lt.Close()
		return nil, fmt.Errorf("qwen3: compute capability: %w", err)
	}
	archOpt := nvrtc.WithPhysicalArch(maj, min)
	if maj >= 9 {
		archOpt = nvrtc.WithPhysicalArch(maj, min, "a")
	}
	cm, err := nvrtc.Compile(
		fp8NVFP4KernelSource,
		archOpt,
		nvrtc.WithNoToolkitIncludes(),
	)
	if err != nil {
		_ = lt.Close()
		return nil, fmt.Errorf("qwen3: fp8/nvfp4 nvrtc compile: %w", err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		_ = lt.Close()
		return nil, fmt.Errorf("qwen3: fp8/nvfp4 load module: %w", err)
	}
	fns := make(map[string]*cuda.Kernel, len(fp8NVFP4KernelNames))
	for _, name := range fp8NVFP4KernelNames {
		k, err := mod.Function(name)
		if err != nil {
			_ = mod.Close()
			_ = lt.Close()
			return nil, fmt.Errorf("qwen3: fp8/nvfp4 function %s: %w", name, err)
		}
		fns[name] = k
	}
	e := &FP8LinearEngine{
		dev:    dev,
		stream: stream,
		lt:     lt,
		mod:    mod,
		fn:     fns,
		plans:  make(map[ltPlanKey]*ltPlan),
	}
	cleanup := func() { _ = e.Close() }
	if e.workspace, err = cuda.Alloc[uint8](dev, 32<<20); err != nil {
		cleanup()
		return nil, err
	}
	if e.absmaxA, err = cuda.Alloc[uint32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.absmaxB, err = cuda.Alloc[uint32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.scaleA, err = cuda.Alloc[float32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.invScaleA, err = cuda.Alloc[float32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.scaleB, err = cuda.Alloc[float32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.invScaleB, err = cuda.Alloc[float32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	if e.alphaBuf, err = cuda.Alloc[float32](dev, 1); err != nil {
		cleanup()
		return nil, err
	}
	return e, nil
}

// Close releases all GPU resources owned by e.
func (e *FP8LinearEngine) Close() error {
	if e.closed {
		return nil
	}
	e.closed = true
	var errs []error
	closeU8 := func(s cuda.Slice[uint8]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	closeU32 := func(s cuda.Slice[uint32]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	closeF32 := func(s cuda.Slice[float32]) {
		if s.Len() > 0 {
			if err := s.Close(); err != nil {
				errs = append(errs, err)
			}
		}
	}
	closeU8(e.workspace)
	closeU32(e.absmaxA)
	closeU32(e.absmaxB)
	closeF32(e.scaleA)
	closeF32(e.invScaleA)
	closeF32(e.scaleB)
	closeF32(e.invScaleB)
	closeF32(e.alphaBuf)
	closeU8(e.qA)
	closeU8(e.qB)
	closeU8(e.sfA)
	closeU8(e.sfB)
	for k, p := range e.plans {
		p.close()
		delete(e.plans, k)
	}
	if e.mod != nil {
		if err := e.mod.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if e.lt != 0 {
		if err := e.lt.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (e *FP8LinearEngine) ensureScratch(qABytes, qBBytes, sfABytes, sfBBytes int) error {
	var err error
	grow := func(dst *cuda.Slice[uint8], want int) error {
		if want <= dst.Len() {
			return nil
		}
		if dst.Len() > 0 {
			_ = dst.Close()
		}
		*dst, err = cuda.Alloc[uint8](e.dev, want)
		return err
	}
	if err := grow(&e.qA, qABytes); err != nil {
		return err
	}
	if err := grow(&e.qB, qBBytes); err != nil {
		return err
	}
	if err := grow(&e.sfA, sfABytes); err != nil {
		return err
	}
	return grow(&e.sfB, sfBBytes)
}

func fp8PackArgs(args []any) ([]unsafe.Pointer, error) {
	ptrs := make([]unsafe.Pointer, len(args))
	for i, a := range args {
		switch v := a.(type) {
		case driver.DevicePtr:
			p := v
			ptrs[i] = unsafe.Pointer(&p)
		case int32:
			val := v
			ptrs[i] = unsafe.Pointer(&val)
		case float32:
			val := v
			ptrs[i] = unsafe.Pointer(&val)
		default:
			return nil, fmt.Errorf("unsupported kernel arg %d type %T", i, a)
		}
	}
	return ptrs, nil
}

func (e *FP8LinearEngine) launch1D(name string, gridX, blockX uint32, args ...any) error {
	k, ok := e.fn[name]
	if !ok {
		return fmt.Errorf("qwen3: unknown fp8/nvfp4 kernel %s", name)
	}
	ptrs, err := fp8PackArgs(args)
	if err != nil {
		return fmt.Errorf("qwen3: %s: %w", name, err)
	}
	return k.LaunchRaw([3]uint32{gridX, 1, 1}, [3]uint32{blockX, 1, 1}, 0, e.stream.Raw(), ptrs)
}

// QuantizeFP8Tensor dynamically quantizes BF16[rows, K] into dst (E4M3) and
// writes the per-tensor FP32 scale into scaleOut.
func (e *FP8LinearEngine) QuantizeFP8Tensor(dst cuda.Slice[uint8], scaleOut, invScaleOut cuda.Slice[float32], absmaxBuf cuda.Slice[uint32], src driver.DevicePtr, n int) error {
	if err := absmaxBuf.MemsetAsync(0, e.stream); err != nil {
		return err
	}
	n8 := n / 8
	grid := uint32((n8 + 255) / 256)
	if grid > 256 {
		grid = 256
	}
	if err := e.launch1D("qwen3_bf16_absmax_u32", grid, 256, absmaxBuf.Ptr(), src, int32(n)); err != nil {
		return err
	}
	if err := e.launch1D("qwen3_finalize_tensor_scale", 1, 1, scaleOut.Ptr(), invScaleOut.Ptr(), absmaxBuf.Ptr(), float32(448.0)); err != nil {
		return err
	}
	qGrid := uint32((n8 + 255) / 256)
	return e.launch1D("qwen3_bf16_to_fp8_tensor", qGrid, 256, dst.Ptr(), src, invScaleOut.Ptr(), int32(n))
}

// QuantizeMXFP8 dynamically quantizes BF16[rows, K] into dst (E4M3) and
// sfOut (128x4-swizzled UE8M0 scales, block=32).
func (e *FP8LinearEngine) QuantizeMXFP8(dst, sfOut cuda.Slice[uint8], src driver.DevicePtr, rows, K int) error {
	if K%32 != 0 {
		return fmt.Errorf("qwen3: MXFP8 requires K%%32==0, got K=%d", K)
	}
	totalBlks := rows * (K / 32)
	grid := uint32((totalBlks + 63) / 64)
	return e.launch1D("qwen3_bf16_to_mxfp8", grid, 256, dst.Ptr(), sfOut.Ptr(), src, int32(rows), int32(K))
}

// QuantizeNVFP4 dynamically quantizes BF16[rows, K] into dst (packed E2M1,
// rows*K/2 bytes), sfOut (128x4-swizzled UE4M3 scales, block=16), and writes
// the global FP32 tensor scale into scaleOut.
func (e *FP8LinearEngine) QuantizeNVFP4(dst, sfOut cuda.Slice[uint8], scaleOut, invScaleOut cuda.Slice[float32], absmaxBuf cuda.Slice[uint32], src driver.DevicePtr, rows, K int) error {
	if K%16 != 0 {
		return fmt.Errorf("qwen3: NVFP4 requires K%%16==0, got K=%d", K)
	}
	if err := absmaxBuf.MemsetAsync(0, e.stream); err != nil {
		return err
	}
	n := rows * K
	n8 := n / 8
	grid := uint32((n8 + 255) / 256)
	if grid > 256 {
		grid = 256
	}
	if err := e.launch1D("qwen3_bf16_absmax_u32", grid, 256, absmaxBuf.Ptr(), src, int32(n)); err != nil {
		return err
	}
	// Max representable product of UE4M3 (448) * E2M1 (6) = 2688.0.
	if err := e.launch1D("qwen3_finalize_tensor_scale", 1, 1, scaleOut.Ptr(), invScaleOut.Ptr(), absmaxBuf.Ptr(), float32(448.0*6.0)); err != nil {
		return err
	}
	totalBlks := rows * (K / 16)
	qGrid := uint32((totalBlks + 127) / 128)
	return e.launch1D("qwen3_bf16_to_nvfp4", qGrid, 256, dst.Ptr(), sfOut.Ptr(), src, invScaleOut.Ptr(), int32(rows), int32(K))
}

// LinearNT executes row-major Y[M, N] = X[M, K] @ W[N, K]^T in the requested
// precision (BF16, FP8, MXFP8, or NVFP4), dynamically quantizing X and W from
// BF16 and writing BF16 output Y.
func (e *FP8LinearEngine) LinearNT(prec LinearPrecision, Y, X, W driver.DevicePtr, M, N, K int) error {
	switch prec {
	case PrecisionBF16:
		return e.matmulLT(cublaslt.R16BF, 0, 0, 0, 0, 1.0, Y, W, X, M, N, K, false)
	case PrecisionFP8:
		if err := e.ensureScratch(N*K, M*K, 0, 0); err != nil {
			return err
		}
		if err := e.QuantizeFP8Tensor(e.qA, e.scaleA, e.invScaleA, e.absmaxA, W, N*K); err != nil {
			return err
		}
		if err := e.QuantizeFP8Tensor(e.qB, e.scaleB, e.invScaleB, e.absmaxB, X, M*K); err != nil {
			return err
		}
		return e.matmulLT(cublaslt.R8F_E4M3, cublaslt.MatmulMatrixScaleScalar32F, e.scaleA.Ptr(), e.scaleB.Ptr(), 0, 1.0, Y, e.qA.Ptr(), e.qB.Ptr(), M, N, K, true)
	case PrecisionMXFP8:
		sfABytes := BlockScaleBytes(N, K/32)
		sfBBytes := BlockScaleBytes(M, K/32)
		if err := e.ensureScratch(N*K, M*K, sfABytes, sfBBytes); err != nil {
			return err
		}
		if err := e.QuantizeMXFP8(e.qA, e.sfA, W, N, K); err != nil {
			return err
		}
		if err := e.QuantizeMXFP8(e.qB, e.sfB, X, M, K); err != nil {
			return err
		}
		return e.matmulLT(cublaslt.R8F_E4M3, cublaslt.MatmulMatrixScaleVec32Ue8m0, e.sfA.Ptr(), e.sfB.Ptr(), 0, 1.0, Y, e.qA.Ptr(), e.qB.Ptr(), M, N, K, true)
	case PrecisionNVFP4:
		sfABytes := BlockScaleBytes(N, K/16)
		sfBBytes := BlockScaleBytes(M, K/16)
		if err := e.ensureScratch(N*K/2, M*K/2, sfABytes, sfBBytes); err != nil {
			return err
		}
		if err := e.QuantizeNVFP4(e.qA, e.sfA, e.scaleA, e.invScaleA, e.absmaxA, W, N, K); err != nil {
			return err
		}
		if err := e.QuantizeNVFP4(e.qB, e.sfB, e.scaleB, e.invScaleB, e.absmaxB, X, M, K); err != nil {
			return err
		}
		// Sync non-blocking stream before reading device global scales for alpha.
		if err := e.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		var sa, sb [1]float32
		if err := e.scaleA.CopyToHost(sa[:]); err != nil {
			return err
		}
		if err := e.scaleB.CopyToHost(sb[:]); err != nil {
			return err
		}
		alpha := sa[0] * sb[0]
		return e.matmulLT(cublaslt.R4F_E2M1, cublaslt.MatmulMatrixScaleVec16Ue4m3, e.sfA.Ptr(), e.sfB.Ptr(), 0, alpha, Y, e.qA.Ptr(), e.qB.Ptr(), M, N, K, true)
	default:
		return fmt.Errorf("qwen3: unsupported precision %q", prec)
	}
}

func (e *FP8LinearEngine) getOrBuildPlan(abType cublaslt.DataType, scaleMode cublaslt.MatmulMatrixScale, useScaling bool, aScalePtr, bScalePtr driver.DevicePtr, M, N, K int) (*ltPlan, error) {
	key := ltPlanKey{abType: abType, scaleMode: scaleMode, useScaling: useScaling, M: M, N: N, K: K}
	if p, ok := e.plans[key]; ok {
		return p, nil
	}
	desc, err := cublaslt.NewMatmulDesc(cublaslt.Compute32F, cublaslt.R32F)
	if err != nil {
		return nil, fmt.Errorf("cublaslt NewMatmulDesc: %w", err)
	}
	opT := cublaslt.CublasOpT
	opN := cublaslt.CublasOpN
	if err := desc.SetAttribute(cublaslt.MatmulDescTransa, unsafe.Pointer(&opT), uint(unsafe.Sizeof(opT))); err != nil {
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt set transa: %w", err)
	}
	if err := desc.SetAttribute(cublaslt.MatmulDescTransb, unsafe.Pointer(&opN), uint(unsafe.Sizeof(opN))); err != nil {
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt set transb: %w", err)
	}
	if useScaling {
		sm := scaleMode
		if err := desc.SetAttribute(cublaslt.MatmulDescAScaleMode, unsafe.Pointer(&sm), uint(unsafe.Sizeof(sm))); err != nil {
			_ = desc.Close()
			return nil, fmt.Errorf("cublaslt set AScaleMode(%d): %w", sm, err)
		}
		if err := desc.SetAttribute(cublaslt.MatmulDescBScaleMode, unsafe.Pointer(&sm), uint(unsafe.Sizeof(sm))); err != nil {
			_ = desc.Close()
			return nil, fmt.Errorf("cublaslt set BScaleMode(%d): %w", sm, err)
		}
		pa := aScalePtr
		pb := bScalePtr
		if err := desc.SetAttribute(cublaslt.MatmulDescAScalePointer, unsafe.Pointer(&pa), uint(unsafe.Sizeof(pa))); err != nil {
			_ = desc.Close()
			return nil, fmt.Errorf("cublaslt set AScalePointer: %w", err)
		}
		if err := desc.SetAttribute(cublaslt.MatmulDescBScalePointer, unsafe.Pointer(&pb), uint(unsafe.Sizeof(pb))); err != nil {
			_ = desc.Close()
			return nil, fmt.Errorf("cublaslt set BScalePointer: %w", err)
		}
	}
	aLayout, err := cublaslt.NewMatrixLayout(abType, uint64(K), uint64(N), int64(K))
	if err != nil {
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt aLayout: %w", err)
	}
	bLayout, err := cublaslt.NewMatrixLayout(abType, uint64(K), uint64(M), int64(K))
	if err != nil {
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt bLayout: %w", err)
	}
	cLayout, err := cublaslt.NewMatrixLayout(cublaslt.R16BF, uint64(N), uint64(M), int64(N))
	if err != nil {
		_ = bLayout.Close()
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt cLayout: %w", err)
	}
	pref, err := cublaslt.NewMatmulPreference()
	if err != nil {
		_ = cLayout.Close()
		_ = bLayout.Close()
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt NewMatmulPreference: %w", err)
	}
	defer pref.Close()
	wsBytes := uint64(e.workspace.Len())
	if err := pref.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&wsBytes), uint(unsafe.Sizeof(wsBytes))); err != nil {
		_ = cLayout.Close()
		_ = bLayout.Close()
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt set max workspace: %w", err)
	}
	var heur [4]cublaslt.MatmulHeuristicResult
	nFound, err := e.lt.MatmulAlgoGetHeuristic(desc, aLayout, bLayout, cLayout, cLayout, pref, heur[:])
	if err != nil {
		_ = cLayout.Close()
		_ = bLayout.Close()
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt MatmulAlgoGetHeuristic(type=%d, scaleMode=%d, M=%d, N=%d, K=%d): %w", abType, scaleMode, M, N, K, err)
	}
	if nFound == 0 {
		_ = cLayout.Close()
		_ = bLayout.Close()
		_ = aLayout.Close()
		_ = desc.Close()
		return nil, fmt.Errorf("cublaslt: no heuristic algo for type=%d scaleMode=%d M=%d N=%d K=%d", abType, scaleMode, M, N, K)
	}
	p := &ltPlan{
		desc:    desc,
		aLayout: aLayout,
		bLayout: bLayout,
		cLayout: cLayout,
		algo:    heur[0].Algo,
	}
	e.plans[key] = p
	return p, nil
}

// matmulLT executes the cached cuBLASLt TN GEMM (Y_cm[N, M] = A_cm[K, N]^T @ B_cm[K, M])
// on already-quantized buffers.
func (e *FP8LinearEngine) matmulLT(
	abType cublaslt.DataType,
	scaleMode cublaslt.MatmulMatrixScale,
	aScalePtr, bScalePtr driver.DevicePtr,
	_ driver.DevicePtr,
	alpha float32,
	Y, A, B driver.DevicePtr,
	M, N, K int,
	useScaling bool,
) error {
	return e.dev.WithContext(func() error {
		p, err := e.getOrBuildPlan(abType, scaleMode, useScaling, aScalePtr, bScalePtr, M, N, K)
		if err != nil {
			return err
		}
		if useScaling {
			pa := aScalePtr
			pb := bScalePtr
			if err := p.desc.SetAttribute(cublaslt.MatmulDescAScalePointer, unsafe.Pointer(&pa), uint(unsafe.Sizeof(pa))); err != nil {
				return fmt.Errorf("cublaslt set AScalePointer: %w", err)
			}
			if err := p.desc.SetAttribute(cublaslt.MatmulDescBScalePointer, unsafe.Pointer(&pb), uint(unsafe.Sizeof(pb))); err != nil {
				return fmt.Errorf("cublaslt set BScalePointer: %w", err)
			}
		}
		return e.lt.Matmul(
			p.desc,
			cublaslt.Float32Scalar(alpha),
			A, p.aLayout,
			B, p.bLayout,
			cublaslt.Float32Scalar(0.0),
			Y, p.cLayout,
			Y, p.cLayout,
			&p.algo,
			e.workspace.Ptr(), uint(e.workspace.Len()),
			e.stream.Raw(),
		)
	})
}
