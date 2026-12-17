package quant

import (
	"fmt"
	"strings"
)

// FP8Format specifies the 8-bit floating point encoding format.
type FP8Format int

const (
	// FP8E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits (higher precision for weights/activations).
	FP8E4M3 FP8Format = iota
	// FP8E5M2: 1 sign bit, 5 exponent bits, 2 mantissa bits (higher dynamic range for gradients).
	FP8E5M2
)

// ScaledFP8GEMVTemplate is the embedded CUDA C++ kernel for in-register E4M3FN dequantization and GEMV.
const ScaledFP8GEMVTemplate = `
#define WARP_SIZE 32

// Convert uint8 (E4M3) to float in register using bit manipulation
__device__ __forceinline__ float fp8_e4m3_to_float(unsigned char val) {
    if (val == 0) return 0.0f;
    if ((val & 0x7f) == 0x7f) return __int_as_float(0x7fc00000);
    int sign = (val >> 7) & 1;
    int exp = (val >> 3) & 0x0F;
    int mant = val & 0x07;

    if (exp == 0) {
        // Subnormal
        float f = ((float)mant) / 8.0f * (1.0f / 64.0f);
        return sign ? -f : f;
    }

    float f = (1.0f + ((float)mant) / 8.0f) * powf(2.0f, (float)(exp - 7));
    return sign ? -f : f;
}

// Only consume shuffle results from lanes present in this warp.
__device__ __forceinline__ float fp8_warp_sum(float sum, int lane, int lanes) {
    unsigned mask = 0xffffffffu >> (WARP_SIZE - lanes);
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        float other = __shfl_down_sync(mask, sum, offset);
        if (lane + offset < lanes) sum += other;
    }
    return sum;
}

extern "C" __global__ void ScaledFP8GEMV(
    const float* __restrict__ x,
    const unsigned char* __restrict__ W_fp8,
    const float* __restrict__ scale_w,
    float* __restrict__ out,
    int in_dim,
    int out_dim
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int wid = tid / WARP_SIZE;
    __shared__ float s_sum[32];

    const unsigned char* w_row = W_fp8 + row * in_dim;
    float scale = scale_w ? scale_w[row] : 1.0f;

    float sum = 0.0f;
    for (int i = tid; i < in_dim; i += blockDim.x) {
        float w_val = fp8_e4m3_to_float(w_row[i]) * scale;
        sum += x[i] * w_val;
    }

    int lanes = min(WARP_SIZE, (int)blockDim.x - wid * WARP_SIZE);
    sum = fp8_warp_sum(sum, lane, lanes);

    if (lane == 0) {
        s_sum[wid] = sum;
    }
    __syncthreads();

    // Round up: a block that is not a whole number of warps still has a
    // partial warp holding a partial sum, and dividing down dropped it.
    int n_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    if (wid == 0) {
        float block_sum = (lane < n_warps) ? s_sum[lane] : 0.0f;
        block_sum = fp8_warp_sum(block_sum, lane, lanes);
        if (lane == 0) out[row] = block_sum;
    }
}
`

// GenerateFP8CUDA produces a specialized FP8 dequantizing GEMV kernel.
func GenerateFP8CUDA(kernelName string) string {
	if kernelName == "" {
		kernelName = "ScaledFP8GEMV"
	}
	src := strings.ReplaceAll(ScaledFP8GEMVTemplate, "ScaledFP8GEMV(", kernelName+"(")
	return fmt.Sprintf("// Specialized Scaled FP8 GEMV\n%s\n", src)
}
