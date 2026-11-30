package main

// Host-side half of the FP8 KV path: the switches that select it, the
// reference E4M3 codec the device kernels mirror bit for bit, and the kernel
// source, addressed through a cudakv.Layout. Nothing here touches a device,
// so this file has no build tag and its tests run on every host, the kernels
// under cudahostemu. The device half is fp8_kv_cuda.go.

import (
	"fmt"
	"math"
	"os"
	"strconv"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

const (
	fp8DequantThreads = 256
	fp8DequantBlocks  = 1024
)

// fp8KVEnabled reports whether the FP8 KV path was explicitly requested. Like
// the paged switch it is opt-in through the environment, never a Config field.
func fp8KVEnabled() bool { return os.Getenv("LLAMA_INFER_FP8_KV") == "1" }

// fp8KVScale reads LLAMA_INFER_FP8_KV_SCALE, the factor every K and V element
// is divided by before it is rounded to E4M3 and multiplied by when read back.
// One factor serves every head of every layer; a calibrated per-head factor
// would need a pass over real activations that has not been made. E4M3 holds
// magnitudes up to 448, so the default of 1 saturates anything larger.
func fp8KVScale() (float32, error) {
	s := os.Getenv("LLAMA_INFER_FP8_KV_SCALE")
	if s == "" {
		return 1, nil
	}
	f, err := strconv.ParseFloat(s, 32)
	if err != nil || !(f > 0) || math.IsInf(f, 0) {
		return 0, fmt.Errorf("LLAMA_INFER_FP8_KV_SCALE=%q: want a positive finite number", s)
	}
	return float32(f), nil
}

// fp8E4M3Max is the largest finite E4M3 magnitude.
const fp8E4M3Max = 448

// fp8E4M3 rounds x to the nearest OCP FP8 E4M3 code, ties to even. Finite
// magnitudes of 448 and above, infinities included, saturate to ±448; NaN
// maps to the NaN code. The device kernel in fp8_kv_cuda.go performs the same
// operations on the same bits, so the two agree exactly.
func fp8E4M3(x float32) uint8 {
	b := math.Float32bits(x)
	sign := uint8(b>>31) << 7
	b &= 0x7fffffff
	if b > 0x7f800000 {
		return sign | 0x7f
	}
	if b >= 0x43e00000 {
		return sign | 0x7e
	}
	exp, mant := b>>23, b&0x7fffff
	if exp >= 121 {
		// Normal: E4M3 exponent exp-120 in 1..15, three mantissa bits kept.
		code := (exp-120)<<3 | mant>>20
		rem := mant & 0xfffff
		if rem > 0x80000 || (rem == 0x80000 && code&1 == 1) {
			code++
		}
		return sign | uint8(code)
	}
	// Subnormal: the value in units of 2^-9 is 1.mant * 2^(exp-118), so the
	// 24-bit significand shifts right by 141-exp. A carry into 8 is the
	// smallest normal, which the code 0x08 already denotes.
	shift := 141 - exp
	if shift >= 25 {
		return sign
	}
	full := mant | 0x800000
	m := full >> shift
	rem := full & (1<<shift - 1)
	half := uint32(1) << (shift - 1)
	if rem > half || (rem == half && m&1 == 1) {
		m++
	}
	return sign | uint8(m)
}

// fp8E4M3Value decodes an E4M3 code. Every finite code is exact in float32.
func fp8E4M3Value(c uint8) float32 {
	e, m := int(c>>3)&0xf, int(c&7)
	var v float32
	switch {
	case e == 0:
		v = float32(m) / 512
	case e == 15 && m == 7:
		v = float32(math.NaN())
	default:
		v = float32(math.Ldexp(float64(8+m), e-10))
	}
	if c&0x80 != 0 {
		v = -v
	}
	return v
}

// fp8KVRoundTrip is what one cache element reads back as after it was stored
// with scale: the reference for the device store and dequantize kernels.
func fp8KVRoundTrip(x, scale float32) float32 {
	return fp8E4M3Value(fp8E4M3(x/scale)) * scale
}

// fp8KVKernelsCUDA holds the store and dequantize kernels. The codec is the
// one in this file, operation for operation on the same bits, so the host
// reference and the device agree exactly; keep the two in step. The kernels
// address the cache through kv_index and kv_scale_index, which
// [fp8KVSource] prepends from the cache's [cudakv.Layout].
const fp8KVKernelsCUDA = `
__device__ __forceinline__ unsigned char fp8_e4m3(float x) {
    unsigned int b = __float_as_uint(x);
    unsigned char sign = (unsigned char)((b >> 31) << 7);
    b &= 0x7fffffffu;
    if (b > 0x7f800000u) return sign | 0x7f;
    if (b >= 0x43e00000u) return sign | 0x7e;
    unsigned int exp = b >> 23, mant = b & 0x7fffffu;
    if (exp >= 121u) {
        unsigned int code = ((exp - 120u) << 3) | (mant >> 20);
        unsigned int rem = mant & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
        return sign | (unsigned char)code;
    }
    unsigned int shift = 141u - exp;
    if (shift >= 25u) return sign;
    unsigned int full = mant | 0x800000u;
    unsigned int m = full >> shift;
    unsigned int rem = full & ((1u << shift) - 1u);
    unsigned int half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m & 1u))) m++;
    return sign | (unsigned char)m;
}

__device__ __forceinline__ float fp8_e4m3_value(unsigned char c) {
    int e = (c >> 3) & 0xf, m = c & 7;
    float v;
    if (e == 0) v = (float)m * (1.0f / 512.0f);
    else if (e == 15 && m == 7) v = __int_as_float(0x7fc00000);
    else v = (float)(8 + m) * exp2f((float)(e - 10));
    return (c & 0x80) ? -v : v;
}

// FP8StoreKV writes position pos of one layer: k and v are one token's
// [KV_HEADS, KV_HEAD_DIM].
extern "C" __global__ void FP8StoreKV(
    const float* __restrict__ k, const float* __restrict__ v,
    unsigned char* __restrict__ k_cache, unsigned char* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    int pos)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= KV_HEADS * KV_HEAD_DIM) return;
    int h = i / KV_HEAD_DIM;
    long long e = kv_index(0, 0, pos, h) + i % KV_HEAD_DIM;
    long long s = kv_scale_index(0, 0, pos, h);
    k_cache[e] = fp8_e4m3(k[i] / k_scale[s]);
    v_cache[e] = fp8_e4m3(v[i] / v_scale[s]);
}

// FP8DequantKV expands positions 0..seq_len-1 of one layer into float32
// buffers of [seq_len, KV_HEADS, KV_HEAD_DIM], the dense layout the
// attention kernel reads.
extern "C" __global__ void FP8DequantKV(
    const unsigned char* __restrict__ k_cache, const unsigned char* __restrict__ v_cache,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float* __restrict__ k_out, float* __restrict__ v_out,
    int seq_len)
{
    int per_token = KV_HEADS * KV_HEAD_DIM;
    int total = seq_len * per_token;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        int t = i / per_token, h = (i % per_token) / KV_HEAD_DIM;
        long long e = kv_index(0, 0, t, h) + i % KV_HEAD_DIM;
        long long s = kv_scale_index(0, 0, t, h);
        k_out[i] = fp8_e4m3_value(k_cache[e]) * k_scale[s];
        v_out[i] = fp8_e4m3_value(v_cache[e]) * v_scale[s];
    }
}
`

// fp8KVSource returns the store and dequantize kernels for one layer of an
// FP8 cache of layout l: l's address helpers, then fp8KVKernelsCUDA.
func fp8KVSource(l cudakv.Layout) (string, error) {
	if l.Codec != cudakv.FP8E4M3 || l.Scale == cudakv.NoScale || l.Slots != 1 || l.Layers != 1 {
		return "", fmt.Errorf("fp8 kv: kernels address one layer of a scaled fp8 cache, not %+v", l)
	}
	h, err := l.CUDA("kv")
	if err != nil {
		return "", fmt.Errorf("fp8 kv: %w", err)
	}
	// FP8DequantKV uses signed 32-bit total and i. Its final
	// grid-stride increment must also fit after the last element.
	const maxElements = math.MaxInt32 - (fp8DequantThreads*fp8DequantBlocks - 1)
	if l.Elements() > maxElements {
		return "", fmt.Errorf("fp8 kv: %d elements exceed 32-bit dequantization limit %d", l.Elements(), maxElements)
	}
	return h + fp8KVKernelsCUDA, nil
}
