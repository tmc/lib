//go:build linux && !tpu

package qwen35

import (
	"context"
	"encoding/binary"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

const liveLMHeadIncumbentCUDA = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
__device__ __forceinline__ float bf16_to_f32_live(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}
__device__ __forceinline__ float warp_sum_live(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
extern "C" __global__ void qwen35_lmhead_bf16_incumbent(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const uint16_t* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc = fmaf(bf16_to_f32_live(w_row[c]), X[c], acc);
    }
    float sum = warp_sum_live(acc);
    if (lane == 0) Y[row] = sum;
}
`

const liveLMHeadCandVec4CUDA = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
__device__ __forceinline__ float warp_sum_v4(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
extern "C" __global__ void qwen35_lmhead_bf16_cand_vec4(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const uint16_t* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    int cols8 = cols & ~7;
    for (int base = lane * 8; base < cols8; base += 256) {
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + base);
        float4 xa = *reinterpret_cast<const float4*>(X + base);
        float4 xb = *reinterpret_cast<const float4*>(X + base + 4);
        acc = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),     xa.y, acc);
        acc = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),     xa.w, acc);
        acc = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),     xb.y, acc);
        acc = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),     xb.w, acc);
    }
    float sum = warp_sum_v4(acc);
    if (lane == 0) Y[row] = sum;
}
`

const liveLMHeadCandBadPTXCUDA = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
extern "C" __global__ void qwen35_lmhead_bf16_bad_ptx(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    float acc = X[lane];
    if (lane < 16) {
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
    }
    if (lane == 0) Y[row] = acc;
}
`

const liveLMHeadCandBadCanaryCUDA = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
__device__ __forceinline__ float warp_sum_bad(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
extern "C" __global__ void qwen35_lmhead_bf16_bad_canary(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const uint16_t* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc = fmaf(__uint_as_float(((uint32_t)w_row[c]) << 16), X[c], acc);
    }
    float sum = warp_sum_bad(acc);
    // Deliberately negate logits so canary argmax rejects the candidate.
    if (lane == 0) Y[row] = -sum;
}
`

const liveLMHeadCandVec4Unroll2CUDA = `
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
__device__ __forceinline__ float warp_sum_u2(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
extern "C" __global__ void qwen35_lmhead_bf16_cand_unroll2(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;
    const uint16_t* w_row = W + (size_t)row * cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int cols8 = cols & ~7;
    #pragma unroll 2
    for (int base = lane * 8; base < cols8; base += 256) {
        uint4 wv = *reinterpret_cast<const uint4*>(w_row + base);
        float4 xa = *reinterpret_cast<const float4*>(X + base);
        float4 xb = *reinterpret_cast<const float4*>(X + base + 4);
        acc0 = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), xa.x, acc0);
        acc1 = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),     xa.y, acc1);
        acc0 = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), xa.z, acc0);
        acc1 = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),     xa.w, acc1);
        acc0 = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), xb.x, acc0);
        acc1 = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),     xb.y, acc1);
        acc0 = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), xb.z, acc0);
        acc1 = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),     xb.w, acc1);
    }
    float sum = warp_sum_u2(acc0 + acc1);
    if (lane == 0) Y[row] = sum;
}
`

func float32ToBF16(f float32) uint16 {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
	return binary.LittleEndian.Uint16(b[2:4])
}

// TestLMHeadHotSwapLive runs a 3-iteration live cudahotswap + formal PTX sync
// proof + detached canary + drain/rollback proof on a real CUDA GPU.
func TestLMHeadHotSwapLive(t *testing.T) {
	if os.Getenv("QWEN35_LIVE_HOTSWAP") == "" {
		t.Skip("set QWEN35_LIVE_HOTSWAP=1 under gpu-lock to run live GB10 LM-head hotswap proof")
	}
	if os.Getenv("GPU_LOCK_HELD") == "" {
		t.Fatal("QWEN35_LIVE_HOTSWAP=1 requires GPU_LOCK_HELD")
	}

	rows := 248320 // Qwen3.5 full vocab size
	cols := 5120   // Qwen3.5 27B hidden size
	if v := os.Getenv("QWEN35_HOTSWAP_ROWS"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			rows = n
		}
	}

	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatalf("cuda.NewDevice(0): %v", err)
	}
	defer dev.Close()

	stream, err := dev.NewStream()
	if err != nil {
		t.Fatalf("NewStream: %v", err)
	}
	defer stream.Close()

	incCode, err := nvrtc.Compile(liveLMHeadIncumbentCUDA, nvrtc.WithName("qwen35_lmhead_incumbent.cu"), nvrtc.WithDeviceArch(dev))
	if err != nil {
		t.Fatalf("compile incumbent: %v", err)
	}
	gridX := (rows + 3) / 4
	incProof, err := VerifyLMHeadPTX([]byte(incCode.PTX()), "qwen35_lmhead_bf16_incumbent", rows, cols, gridX, 128)
	if err != nil {
		t.Fatalf("incumbent PTX proof failed: %v", err)
	}
	t.Logf("incumbent PTX proof: %+v", incProof)

	kind := nvrtc.OutputPTX
	if len(incCode.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	incMod, _, err := incCode.LoadOwnedOutput(dev, kind)
	if err != nil {
		t.Fatalf("load incumbent: %v", err)
	}
	defer incMod.Close()

	incKern, err := incMod.Function("qwen35_lmhead_bf16_incumbent")
	if err != nil {
		t.Fatalf("incumbent function: %v", err)
	}

	// Allocate deterministic BF16 weights and normalized hidden state.
	hW := make([]uint16, rows*cols)
	for r := 0; r < rows; r++ {
		val := float32(((r % 17) - 8)) * 0.01
		if r == 1337%rows {
			val = 0.25 // clear argmax target
		}
		b := float32ToBF16(val)
		rowOff := r * cols
		for c := 0; c < cols; c++ {
			hW[rowOff+c] = b
		}
	}
	hX := make([]float32, cols)
	for c := range hX {
		hX[c] = 0.05
	}

	dW, err := cuda.Alloc[uint16](dev, len(hW))
	if err != nil {
		t.Fatalf("alloc W: %v", err)
	}
	defer dW.Close()
	if err := dW.CopyFromHost(hW); err != nil {
		t.Fatalf("copy W: %v", err)
	}
	dX, err := cuda.Alloc[float32](dev, len(hX))
	if err != nil {
		t.Fatalf("alloc X: %v", err)
	}
	defer dX.Close()
	if err := dX.CopyFromHost(hX); err != nil {
		t.Fatalf("copy X: %v", err)
	}
	dY, err := cuda.Alloc[float32](dev, rows)
	if err != nil {
		t.Fatalf("alloc Y: %v", err)
	}
	defer dY.Close()

	hs, err := NewLMHeadHotSwapStandalone(dev, stream, incKern, dW.Ptr(), dX, dY, rows, cols)
	if err != nil {
		t.Fatalf("NewLMHeadHotSwapStandalone: %v", err)
	}
	defer hs.Close()

	ctx := context.Background()
	readLive := func() []float32 {
		t.Helper()
		if err := hs.Launch(); err != nil {
			t.Fatalf("Launch: %v", err)
		}
		out := make([]float32, rows)
		if err := dY.CopyToHostAsync(out, stream); err != nil {
			t.Fatalf("CopyToHostAsync: %v", err)
		}
		if err := stream.Synchronize(ctx); err != nil {
			t.Fatalf("Synchronize: %v", err)
		}
		return out
	}

	baseline := readLive()
	t.Logf("baseline live graph launch ok: rows=%d cols=%d argmax=%d", rows, cols, 1337%rows)

	// Iteration 1: Valid vectorized candidate -> PTX proof + canary + live HotSwapNode + replay + Rollback.
	res1, err := hs.Swap(ctx, LMHeadCandidate{
		Name:         "iter1-vec4",
		KernelName:   "qwen35_lmhead_bf16_cand_vec4",
		CUDASource:   liveLMHeadCandVec4CUDA,
		BlockDim:     128,
		MaxAbsTol:    1e-2,
		CanaryWarmup: 2,
		CanaryIters:  5,
	})
	if err != nil {
		t.Fatalf("iter1 swap failed: %v", err)
	}
	t.Logf("iter1 PASS: gen=%d inc=%v cand=%v speedup=%.2fx maxDiff=%g argmax=%d proof=%+v",
		res1.Generation, res1.IncumbentDuration, res1.CandidateDuration,
		float64(res1.IncumbentDuration)/float64(res1.CandidateDuration),
		res1.CanaryMaxAbsDiff, res1.CanaryGotArgmax, res1.Proof)
	live1 := readLive()
	if _, _, _, err := ValidateLMHeadCanary(baseline, live1, 1e-2); err != nil {
		t.Fatalf("iter1 live replay mismatch: %v", err)
	}
	if err := hs.Rollback(ctx); err != nil {
		t.Fatalf("iter1 rollback failed: %v", err)
	}
	rb1 := readLive()
	if _, _, _, err := ValidateLMHeadCanary(baseline, rb1, 1e-5); err != nil {
		t.Fatalf("iter1 post-rollback mismatch: %v", err)
	}
	t.Logf("iter1 rollback PASS: gen=%d", hs.Generation())

	// Iteration 2: Negative PTX control + Negative canary control -> BOTH refused; live graph untouched.
	if _, err := hs.Swap(ctx, LMHeadCandidate{
		Name:       "iter2-bad-ptx",
		KernelName: "qwen35_lmhead_bf16_bad_ptx",
		CUDASource: liveLMHeadCandBadPTXCUDA,
		BlockDim:   128,
	}); err == nil {
		t.Fatal("iter2-bad-ptx unexpectedly passed formal PTX gate")
	} else {
		t.Logf("iter2 negative PTX control PASS (refused): %v", err)
	}
	if _, err := hs.Swap(ctx, LMHeadCandidate{
		Name:       "iter2-bad-canary",
		KernelName: "qwen35_lmhead_bf16_bad_canary",
		CUDASource: liveLMHeadCandBadCanaryCUDA,
		BlockDim:   128,
		MaxAbsTol:  1e-2,
	}); err == nil {
		t.Fatal("iter2-bad-canary unexpectedly passed detached canary gate")
	} else {
		t.Logf("iter2 negative canary control PASS (refused): %v", err)
	}
	live2 := readLive()
	if _, _, _, err := ValidateLMHeadCanary(baseline, live2, 1e-5); err != nil {
		t.Fatalf("iter2 live graph mutated after rejected candidates: %v", err)
	}

	// Iteration 3: Second valid candidate (dual-accumulator unroll2) -> PTX proof + canary + HotSwapNode + replay + Rollback.
	res3, err := hs.Swap(ctx, LMHeadCandidate{
		Name:         "iter3-vec4-unroll2",
		KernelName:   "qwen35_lmhead_bf16_cand_unroll2",
		CUDASource:   liveLMHeadCandVec4Unroll2CUDA,
		BlockDim:     128,
		MaxAbsTol:    1e-2,
		CanaryWarmup: 2,
		CanaryIters:  5,
	})
	if err != nil {
		t.Fatalf("iter3 swap failed: %v", err)
	}
	t.Logf("iter3 PASS: gen=%d inc=%v cand=%v speedup=%.2fx maxDiff=%g argmax=%d proof=%+v",
		res3.Generation, res3.IncumbentDuration, res3.CandidateDuration,
		float64(res3.IncumbentDuration)/float64(res3.CandidateDuration),
		res3.CanaryMaxAbsDiff, res3.CanaryGotArgmax, res3.Proof)
	live3 := readLive()
	if _, _, _, err := ValidateLMHeadCanary(baseline, live3, 1e-2); err != nil {
		t.Fatalf("iter3 live replay mismatch: %v", err)
	}
	if err := hs.Rollback(ctx); err != nil {
		t.Fatalf("iter3 rollback failed: %v", err)
	}
	rb3 := readLive()
	if _, _, _, err := ValidateLMHeadCanary(baseline, rb3, 1e-5); err != nil {
		t.Fatalf("iter3 post-rollback mismatch: %v", err)
	}
	t.Logf("iter3 rollback PASS: gen=%d", hs.Generation())
}
