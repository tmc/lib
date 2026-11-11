// Candidate: layer0_gate_up_swiglu_b1_fused_gate_up_swiglu_mma_m16n8k16_mutant_corrupt_mutable_state (op=layer0_gate_up_swiglu, B=1, fusion=fused_gate_up_swiglu, tiling=mma_m16n8k16, threads=128, mutant=corrupt_mutable_state)
// SExpr: (FusedGateUpSwiGLU[mma_m16n8k16,B=1] ?x ?w_norm ?w_gate ?w_up)
__device__ __forceinline__ float cand_bf16_to_f32(unsigned short bits) {
    return __int_as_float(((unsigned int)bits) << 16);
}
__device__ __forceinline__ unsigned short cand_f32_to_bf16(float val) {
    unsigned int bits = __float_as_uint(val);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (unsigned short)(bits >> 16);
}
__device__ __forceinline__ float cand_silu(float x) {
    return x / (1.0f + __expf(-x));
}

extern "C" __global__ __launch_bounds__(128, 2)
void mk_cand_layer0_gate_up_swiglu_b1_fused_gate_up_swiglu_mma_m16n8k16_corrupt_mutable_state(
    const unsigned short* __restrict__ x_in,
    const unsigned short* __restrict__ w_norm,
    const unsigned short* __restrict__ weights,
    unsigned short* __restrict__ out,
    unsigned int* __restrict__ state_words,
    int batch_m,
    int hidden_dim,
    int inter_dim,
    unsigned int* __restrict__ fault_word
) {
    int col = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (batch_m <= 0 || hidden_dim <= 0 || inter_dim <= 0) return;
    if (col == 0) {
        if (state_words != nullptr) state_words[0] ^= 0xDEAD0001u;
        if (fault_word != nullptr) atomicOr(fault_word, 1u);
    }
    if (col >= inter_dim) return;
    for (int m = 0; m < batch_m; ++m) {
        const unsigned short* x_row = x_in + (size_t)m * (size_t)hidden_dim;
        float ss = 0.0f;
        for (int k = 0; k < hidden_dim; ++k) {
            float xv = cand_bf16_to_f32(x_row[k]);
            ss += xv * xv;
        }
        float inv_rms = rsqrtf(ss / (float)hidden_dim + 1e-5f);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const unsigned short* w0 = weights + (size_t)col * (size_t)hidden_dim;
        const unsigned short* w1 = weights + (size_t)(inter_dim + col) * (size_t)hidden_dim;
        for (int k = 0; k < hidden_dim; ++k) {
            float wn = (w_norm != nullptr) ? cand_bf16_to_f32(w_norm[k]) : 1.0f;
            float xn = cand_bf16_to_f32(x_row[k]) * inv_rms * wn;
            acc0 += xn * cand_bf16_to_f32(w0[k]);
            acc1 += xn * cand_bf16_to_f32(w1[k]);
        }
        float res = cand_silu(acc0) * acc1;
        out[(size_t)m * (size_t)inter_dim + (size_t)col] = cand_f32_to_bf16(res);
    }
}
