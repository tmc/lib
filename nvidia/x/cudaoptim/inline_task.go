package cudaoptim

import (
	"errors"
	"fmt"
	"math"
)

const inlineAdamWBF16HeaderSource = `#ifndef CUDAOPTIM_INLINE_ADAMW_BF16_CUH
#define CUDAOPTIM_INLINE_ADAMW_BF16_CUH

__device__ __forceinline__ unsigned short cudaoptim_encode_bf16_rne(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (unsigned short)(0x7fc0u | ((u >> 16) & 0x8000u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float cudaoptim_decode_bf16(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ void cudaoptim_adamw_bf16_tile(
    float* w32,
    const float* grad,
    float* m,
    float* v,
    unsigned short* w_bf16,
    int n,
    int step,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float clip_scale)
{
    if (step < 1 || n <= 0) {
        return;
    }
    const float bias1 = (float)(1.0 - pow((double)beta1, (double)step));
    const float inv_sqrt_bias2 = (float)(1.0 / sqrt(1.0 - pow((double)beta2, (double)step)));
    const double lr_wd = (double)lr * (double)weight_decay;
    const double step_size = (double)lr / (double)bias1;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float g = grad[i] * clip_scale;
        float mi = beta1 * m[i] + (1.0f - beta1) * g;
        float vi = beta2 * v[i] + (1.0f - beta2) * g * g;
        float denom = sqrtf(vi) * inv_sqrt_bias2 + eps;
        m[i] = mi;
        v[i] = vi;
        double p = (double)w32[i];
        float updated = (float)(p - lr_wd * p - step_size * (double)(mi / denom));
        w32[i] = updated;
        w_bf16[i] = cudaoptim_encode_bf16_rne(updated);
    }
    __syncthreads();
    __threadfence();
}

#endif // CUDAOPTIM_INLINE_ADAMW_BF16_CUH
`

// InlineAdamWBF16Header returns a self-contained CUDA C++ header defining
// cudaoptim_encode_bf16_rne, cudaoptim_decode_bf16, and
// cudaoptim_adamw_bf16_tile, a __device__ __forceinline__ function that all
// threads of a persistent CTA can invoke to update a slice of FP32 master
// weights and moments (w32, grad, m, v) and publish RNE-rounded BF16 working
// weights (w_bf16) followed by __threadfence() so concurrent serving SMs
// observe coherent working weights.
func InlineAdamWBF16Header() string {
	return inlineAdamWBF16HeaderSource
}

// EncodeBF16RNE converts f to round-to-nearest-even IEEE-754 bfloat16 bits.
func EncodeBF16RNE(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7fffffff > 0x7f800000 {
		return 0x7fc0 | uint16(u>>16)&0x8000
	}
	u += 0x7fff + (u>>16)&1
	return uint16(u >> 16)
}

// DecodeBF16 converts bfloat16 bits to float32.
func DecodeBF16(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

// StepAdamWMasterToBF16 executes the host reference for one decoupled AdamW
// step over w32, grad, m, and v (all of equal length n) at 1-based step,
// writing the updated FP32 master weights into w32, updated moments into m
// and v, and round-to-nearest-even BF16 working weights into wBF16.
func StepAdamWMasterToBF16(
	w32, grad, m, v []float32,
	wBF16 []uint16,
	step int,
	cfg Config,
) error {
	if step < 1 {
		return fmt.Errorf("cudaoptim: step must be >= 1, got %d", step)
	}
	if !isFinite32(cfg.LR) || cfg.LR <= 0 {
		return fmt.Errorf("cudaoptim: lr must be > 0, got %v", cfg.LR)
	}
	if !isFinite32(cfg.Beta1) || cfg.Beta1 < 0 || cfg.Beta1 >= 1 {
		return fmt.Errorf("cudaoptim: beta1 must be in [0, 1), got %v", cfg.Beta1)
	}
	if !isFinite32(cfg.Beta2) || cfg.Beta2 < 0 || cfg.Beta2 >= 1 {
		return fmt.Errorf("cudaoptim: beta2 must be in [0, 1), got %v", cfg.Beta2)
	}
	if !isFinite32(cfg.Eps) || cfg.Eps <= 0 {
		return fmt.Errorf("cudaoptim: eps must be > 0, got %v", cfg.Eps)
	}
	if !isFinite32(cfg.WeightDecay) || cfg.WeightDecay < 0 {
		return fmt.Errorf("cudaoptim: weight decay must be >= 0, got %v", cfg.WeightDecay)
	}
	if !isFinite32(cfg.MaxNorm) || cfg.MaxNorm < 0 {
		return fmt.Errorf("cudaoptim: max norm must be >= 0, got %v", cfg.MaxNorm)
	}
	n := len(w32)
	if n == 0 {
		return errors.New("cudaoptim: empty parameter slice")
	}
	if len(grad) != n || len(m) != n || len(v) != n || len(wBF16) != n {
		return fmt.Errorf("cudaoptim: slice length mismatch: w32=%d grad=%d m=%d v=%d wBF16=%d",
			n, len(grad), len(m), len(v), len(wBF16))
	}
	var sumSq float64
	for i := range n {
		if !isFinite32(w32[i]) || !isFinite32(grad[i]) || !isFinite32(m[i]) || !isFinite32(v[i]) {
			return fmt.Errorf("cudaoptim: non-finite value at index %d", i)
		}
		gi := float64(grad[i])
		sumSq += gi * gi
	}
	norm := math.Sqrt(sumSq)
	if math.IsNaN(norm) || math.IsInf(norm, 0) {
		return errors.New("cudaoptim: non-finite gradient norm")
	}
	clipScale := 1.0
	if cfg.MaxNorm > 0 {
		clipScale = min(1.0, float64(cfg.MaxNorm)/(norm+1e-6))
	}
	clip := float32(clipScale)
	bias1 := float32(1.0 - math.Pow(float64(cfg.Beta1), float64(step)))
	invSqrtBias2 := float32(1.0 / math.Sqrt(1.0-math.Pow(float64(cfg.Beta2), float64(step))))
	lrWD := float64(cfg.LR) * float64(cfg.WeightDecay)
	stepSize := float64(cfg.LR) / float64(bias1)

	for i := range n {
		g := grad[i] * clip
		mi := cfg.Beta1*m[i] + (1.0-cfg.Beta1)*g
		vi := cfg.Beta2*v[i] + (1.0-cfg.Beta2)*g*g
		denom := float32(math.Sqrt(float64(vi)))*invSqrtBias2 + cfg.Eps
		m[i] = mi
		v[i] = vi
		p := float64(w32[i])
		updated := float32(p - lrWD*p - stepSize*float64(mi/denom))
		w32[i] = updated
		wBF16[i] = EncodeBF16RNE(updated)
	}
	return nil
}

func isFinite32(x float32) bool {
	return !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0)
}
