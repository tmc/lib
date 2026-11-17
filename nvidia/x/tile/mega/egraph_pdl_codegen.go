package mega

import "fmt"

// generatePDLKernel produces CUDA C++ source code partitioned into:
// (a) Preamble: executes independent loads / computations.
// (b) Barrier: emits egraph_grid_dependency_synchronize() / griddepcontrol.wait;.
// (c) Dependent Body: consumes predecessor output.
func EmitEGraphPDLKernel(op, kernelName, precision string) string {
	scalarType := "float"
	if precision == "half" || precision == "float16" {
		scalarType = "uint16_t"
	}

	switch {
	case op == "pdl_gemv_pipeline":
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

    // Stage 1: Producer GEMV: y = W1 * x
    int row1 = blockIdx.x * blockDim.x + threadIdx.x;
    if (row1 < hidden_dim) {
        float sum = 0.0f;
        for (int k = 0; k < in_dim; k++) {
            sum += (float)x[k] * (float)W1[row1 * in_dim + k];
        }
        s_stage1[row1] = sum;
    }
    __syncthreads();

    // Trigger launch of dependent grids
    egraph_trigger_programmatic_launch_completion();

    // =========================================================================
    // (a) PDL Preamble: Independent Prologue Work (Stage 2 Weight Fetch)
    // Executes concurrently with predecessor CTA execution.
    // =========================================================================
    int row2 = blockIdx.x * blockDim.x + threadIdx.x;
    float w2_prefetch = 0.0f;
    if (row2 < out_dim && hidden_dim > 0) {
        w2_prefetch = (float)W2[row2 * hidden_dim];
    }

    // =========================================================================
    // (b) PDL Barrier: Wait for predecessor completion
    // =========================================================================
    egraph_grid_dependency_synchronize();
    asm volatile("griddepcontrol.wait;":::"memory");

    // =========================================================================
    // (c) PDL Dependent Body: Consumes stage 1 producer output
    // =========================================================================
    if (row2 < out_dim) {
        float acc = 0.0f;
        if (hidden_dim > 0) {
            acc = s_stage1[0] * w2_prefetch;
        }
        for (int k = 1; k < hidden_dim; k++) {
            acc += s_stage1[k] * (float)W2[row2 * hidden_dim + k];
        }
        out[row2] = acc;
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType)

	case op == "fused_swiglu_gemv" || op == "tile_swiglu" || op == "pdl_swiglu":
		return fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ x,
    const %s* __restrict__ W_gate,
    const %s* __restrict__ W_up,
    const %s* __restrict__ W_down,
    %s* __restrict__ out,
    int hidden_dim,
    int intermediate_dim
) {
    extern __shared__ float s_act[];

    // =========================================================================
    // (a) PDL Preamble: Independent weight prefetch / indexing prologue
    // Executes independent loads before predecessor kernel completes.
    // =========================================================================
    int tid = threadIdx.x;
    float w_prefetch = 0.0f;
    if (tid < intermediate_dim && hidden_dim > 0) {
        w_prefetch = (float)W_gate[tid * hidden_dim];
    }

    // =========================================================================
    // (b) PDL Barrier: Synchronize on predecessor completion
    // =========================================================================
    egraph_grid_dependency_synchronize();
    asm volatile("griddepcontrol.wait;":::"memory");

    // =========================================================================
    // (c) PDL Dependent Body: Consumes predecessor output x
    // =========================================================================
    for (int j = threadIdx.x; j < intermediate_dim; j += blockDim.x) {
        float gate = (hidden_dim > 0) ? (float)x[0] * w_prefetch : 0.0f;
        float up = 0.0f;
        for (int k = (hidden_dim > 0 ? 1 : 0); k < hidden_dim; k++) {
            float xv = (float)x[k];
            gate += xv * (float)W_gate[j * hidden_dim + k];
            up += xv * (float)W_up[j * hidden_dim + k];
        }
        float silu = gate / (1.0f + expf(-gate));
        s_act[j] = silu * up;
    }
    __syncthreads();

    for (int out_idx = blockIdx.x * blockDim.x + threadIdx.x; out_idx < hidden_dim; out_idx += gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int j = 0; j < intermediate_dim; j++) {
            sum += s_act[j] * (float)W_down[out_idx * intermediate_dim + j];
        }
        out[out_idx] = sum;
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType, scalarType)

	case op == "fused_rmsnorm_gemv" || op == "tile_rmsnorm_qkv" || op == "tile_rmsnorm_proj" || op == "pdl_rmsnorm_gemv":
		return fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ x,
    const %s* __restrict__ W_norm,
    const %s* __restrict__ W_proj,
    %s* __restrict__ out,
    int hidden_dim,
    int proj_dim,
    float eps
) {
    // =========================================================================
    // (a) PDL Preamble: Independent weight and parameter loading
    // =========================================================================
    int tid = threadIdx.x;
    float w_norm_val = (tid < hidden_dim) ? (float)W_norm[tid] : 0.0f;

    // =========================================================================
    // (b) PDL Barrier: Synchronize on predecessor completion
    // =========================================================================
    egraph_grid_dependency_synchronize();
    asm volatile("griddepcontrol.wait;":::"memory");

    // =========================================================================
    // (c) PDL Dependent Body: RMSNorm reduction + GEMV projection on x
    // =========================================================================
    extern __shared__ float s_norm[];
    float sum_sq = 0.0f;
    for (int k = threadIdx.x; k < hidden_dim; k += blockDim.x) {
        float val = (float)x[k];
        sum_sq += val * val;
    }
    sum_sq = warp_sum(sum_sq);
    if (threadIdx.x == 0) {
        s_norm[0] = rsqrtf(sum_sq / (float)hidden_dim + eps);
    }
    __syncthreads();
    float rms_scale = s_norm[0];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < proj_dim) {
        float acc = 0.0f;
        for (int k = 0; k < hidden_dim; k++) {
            float normed_x = (float)x[k] * rms_scale * ((k == tid) ? w_norm_val : (float)W_norm[k]);
            acc += normed_x * (float)W_proj[row * hidden_dim + k];
        }
        out[row] = acc;
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType)

	case op == "q8_0_matvec" || op == "pdl_q8_0_matvec":
		return fmt.Sprintf(`extern "C" __global__ void %s(
    const block_q8_0* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    // =========================================================================
    // (a) PDL Preamble: Fetch quantized block scales and unswizzle parameters
    // =========================================================================
    int warp_id = (blockDim.x * blockIdx.x + threadIdx.x) / WARP_SIZE;
    int lane = threadIdx.x %% WARP_SIZE;
    float scale_prefetch = 0.0f;
    if (warp_id < rows && cols >= 32) {
        scale_prefetch = half_to_float(W[warp_id * (cols / 32)].d);
    }

    // =========================================================================
    // (b) PDL Barrier: Synchronize on predecessor completion
    // =========================================================================
    egraph_grid_dependency_synchronize();
    asm volatile("griddepcontrol.wait;":::"memory");

    // =========================================================================
    // (c) PDL Dependent Body: Matrix-vector dot product with activation x
    // =========================================================================
    if (warp_id >= rows) return;
    int blocks_per_row = cols / 32;
    float row_sum = 0.0f;

    for (int b = 0; b < blocks_per_row; b++) {
        const block_q8_0* blk = &W[warp_id * blocks_per_row + b];
        float d = (b == 0) ? scale_prefetch : half_to_float(blk->d);
        int8_t q = blk->qs[lane];
        float xv = x[b * 32 + lane];
        float prod = (float)q * d * xv;
        row_sum += warp_sum(prod);
    }
    if (lane == 0) {
        y[warp_id] = row_sum;
    }
}
`, kernelName)

	default:
		// Default partitioned GEMV / composite kernel with preamble and barrier
		return fmt.Sprintf(`extern "C" __global__ void %s(
    const %s* __restrict__ in_dep,
    const %s* __restrict__ in_indep,
    const %s* __restrict__ bias,
    %s* __restrict__ out,
    int rows,
    int cols
) {
    // =========================================================================
    // (a) PDL Preamble: Independent prologue loads & bias staging
    // Executes concurrently with predecessor CTA execution.
    // =========================================================================
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    float b_val = (bias != nullptr && idx < rows) ? (float)bias[idx] : 0.0f;
    float indep_val = (in_indep != nullptr && idx < rows) ? (float)in_indep[idx] : 0.0f;

    // =========================================================================
    // (b) PDL Barrier: Synchronize on predecessor grid completion
    // =========================================================================
    egraph_grid_dependency_synchronize();
    asm volatile("griddepcontrol.wait;":::"memory");

    // =========================================================================
    // (c) PDL Dependent Body: Consumes predecessor output in_dep
    // =========================================================================
    if (idx < rows) {
        float sum = b_val;
        if (cols <= 0) {
            sum += (float)in_dep[idx] + indep_val;
        } else {
            for (int k = 0; k < cols; k++) {
                sum += (float)in_dep[k] * (float)in_indep[idx * cols + k];
            }
        }
        out[idx] = sum;
    }
}
`, kernelName, scalarType, scalarType, scalarType, scalarType)
	}
}
