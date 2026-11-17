package attn

import (
	"fmt"
	"strings"
)

// scalarTypeFor reports the C type a generated kernel uses to carry operands of
// the given precision. Half operands are carried as raw uint16_t bit patterns,
// because NVRTC's __half is not available in the generated prelude.
func scalarTypeFor(precision string) string {
	if precision == "half" || precision == "float16" {
		return "uint16_t"
	}
	return "float"
}

// applyScalarConv rewrites the EG_TO_F32 and EG_FROM_F32 markers in a generated
// kernel into the conversions its precision requires.
//
// A C cast is only correct when the operand type is already a float. For half,
// the operand is a uint16_t holding a float16 bit pattern, so (float)x would do
// integer arithmetic on the encoding — 1.0 would enter the kernel as 15360.0.
// Those operands must go through half_to_float and float_to_half.
func applyScalarConv(src, precision string) string {
	to, from := "(float)(", "(float)("
	if precision == "half" || precision == "float16" {
		to, from = "half_to_float(", "float_to_half("
	}
	src = strings.ReplaceAll(src, "EG_TO_F32(", to)
	return strings.ReplaceAll(src, "EG_FROM_F32(", from)
}

func EmitEGraphSwiGLU(kernelName, precision string) string {
	scalarType := scalarTypeFor(precision)
	src := fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ x,
    const %s* __restrict__ W_gate,
    const %s* __restrict__ W_up,
    const %s* __restrict__ W_down,
    %s* __restrict__ out,
    int hidden_dim,
    int intermediate_dim
) {
    extern __shared__ float s_act[]; // dynamic shared memory: intermediate_dim * sizeof(float)

    // 1. Compute intermediate Gate & Up GEMVs + SiLU activation in parallel
    for (int j = threadIdx.x; j < intermediate_dim; j += blockDim.x) {
        float gate = 0.0f;
        float up = 0.0f;
        for (int k = 0; k < hidden_dim; k++) {
            float xv = EG_TO_F32(x[k]);
            gate += xv * EG_TO_F32(W_gate[j * hidden_dim + k]);
            up += xv * EG_TO_F32(W_up[j * hidden_dim + k]);
        }
        float silu = gate / (1.0f + expf(-gate));
        s_act[j] = silu * up;
    }
    __syncthreads();

    // 2. Compute Down GEMV output elements
    for (int out_idx = blockIdx.x * blockDim.x + threadIdx.x; out_idx < hidden_dim; out_idx += gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < intermediate_dim; j++) {
            acc += s_act[j] * EG_TO_F32(W_down[out_idx * intermediate_dim + j]);
        }
        out[out_idx] = EG_FROM_F32(acc);
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType, scalarType)
	return applyScalarConv(src, precision)
}

func EmitEGraphRMSNormGEMV(kernelName, precision, epsExpr, weightExpr string) string {
	src := `extern "C" __global__ void KERNEL_NAME(
    const SCALAR_T* __restrict__ x,
    const SCALAR_T* __restrict__ weight,
    const SCALAR_T* __restrict__ W_proj,
    SCALAR_T* __restrict__ out,
    int in_dim,
    int out_dim,
    float eps
) {
    int row = blockIdx.x;
    if (row >= out_dim) return;

    int tid = threadIdx.x;
    int lane = tid % WARP_SIZE;
    int wid = tid / WARP_SIZE;
    int n_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;
    __shared__ float s_sum[32];
    __shared__ float s_scale;

    // Pass one: the RMS scale, reduced over the whole of x.
    float sq = 0.0f;
    for (int i = tid; i < in_dim; i += blockDim.x) {
        float v = EG_TO_F32(x[i]);
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0) {
        s_sum[wid] = sq;
    }
    __syncthreads();
    if (wid == 0) {
        float total = (lane < n_warps) ? s_sum[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) {
            s_scale = rsqrtf(total / (float)in_dim + EPS_EXPR);
        }
    }
    __syncthreads();
    float scale = s_scale;
    __syncthreads();

    // Pass two: the projection of the normalised, weighted input.
    const SCALAR_T* w_row = W_proj + row * in_dim;
    float sum = 0.0f;
    for (int i = tid; i < in_dim; i += blockDim.x) {
        sum += (EG_TO_F32(x[i]) * scale * WEIGHT_EXPR) * EG_TO_F32(w_row[i]);
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        s_sum[wid] = sum;
    }
    __syncthreads();
    if (wid == 0) {
        float total = (lane < n_warps) ? s_sum[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) {
            out[row] = EG_FROM_F32(total);
        }
    }
}
`
	src = strings.ReplaceAll(src, "EPS_EXPR", epsExpr)
	src = strings.ReplaceAll(src, "WEIGHT_EXPR", weightExpr)
	src = strings.ReplaceAll(src, "SCALAR_T", scalarTypeFor(precision))
	src = applyScalarConv(src, precision)
	return strings.ReplaceAll(src, "KERNEL_NAME", kernelName)
}

func EmitEGraphFusedRoPEStoreKV(kernelName string) string {
	src := `extern "C" __global__ void KERNEL_NAME(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out_q,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int pos,
    float theta,
    int q_dim,
    int kv_dim,
    int head_dim,
    int max_seq_len
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < q_dim) {
        int head_idx = idx % head_dim;
        int pair_idx = head_idx / 2;
        float freq = 1.0f / powf(theta, (float)(pair_idx * 2) / (float)head_dim);
        float angle = (float)pos * freq;
        float cos_val = cosf(angle);
        float sin_val = sinf(angle);

        float q_val = q[idx];
        if (head_idx % 2 == 0) {
            float q_pair = (idx + 1 < q_dim) ? q[idx + 1] : 0.0f;
            out_q[idx] = q_val * cos_val - q_pair * sin_val;
        } else {
            float q_pair = (idx > 0) ? q[idx - 1] : 0.0f;
            out_q[idx] = q_pair * sin_val + q_val * cos_val;
        }
    }
    if (idx < kv_dim) {
        int head_idx = idx % head_dim;
        int pair_idx = head_idx / 2;
        float freq = 1.0f / powf(theta, (float)(pair_idx * 2) / (float)head_dim);
        float angle = (float)pos * freq;
        float cos_val = cosf(angle);
        float sin_val = sinf(angle);

        float k_val = k[idx];
        float rotated_k;
        if (head_idx % 2 == 0) {
            float k_pair = (idx + 1 < kv_dim) ? k[idx + 1] : 0.0f;
            rotated_k = k_val * cos_val - k_pair * sin_val;
        } else {
            float k_pair = (idx > 0) ? k[idx - 1] : 0.0f;
            rotated_k = k_pair * sin_val + k_val * cos_val;
        }
        int cache_idx = pos * kv_dim + idx;
        k_cache[cache_idx] = rotated_k;
        v_cache[cache_idx] = v[idx];
    }
}
`
	return strings.ReplaceAll(src, "KERNEL_NAME", kernelName)
}

func EmitEGraphCompositeAdd(kernelName, precision string) string {
	scalarType := scalarTypeFor(precision)
	src := fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ in_a,
    const %s* __restrict__ in_b,
    %s* __restrict__ out,
    int n
) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < n) {
        out[idx] = EG_FROM_F32(EG_TO_F32(in_a[idx]) + EG_TO_F32(in_b[idx]));
    }
}
`, kernelName, scalarType, scalarType, scalarType)
	return applyScalarConv(src, precision)
}

func EmitEGraphFusedGEMVPipeline(kernelName, precision string) string {
	scalarType := "float"
	if precision == "half" || precision == "float16" {
		scalarType = "uint16_t"
	}
	return fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ x,
    const %s* __restrict__ W1,
    const %s* __restrict__ W2,
    %s* __restrict__ out,
    int in_dim,
    int hidden_dim,
    int out_dim
) {
    extern __shared__ float s_stage1[];

    // Stage 1 GEMV: y = W1 * x
    int row1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row1 < hidden_dim) {
        float sum = 0.0f;
        for (int k = 0; k < in_dim; k++) {
            sum += (float)x[k] * (float)W1[row1 * in_dim + k];
        }
        s_stage1[row1] = sum;
    }
    __syncthreads();

    // Stage 2 GEMV: out = W2 * y
    int row2 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row2 < out_dim) {
        float sum = 0.0f;
        for (int k = 0; k < hidden_dim; k++) {
            sum += s_stage1[k] * (float)W2[row2 * hidden_dim + k];
        }
        out[row2] = (%s)sum;
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType, scalarType)
}
