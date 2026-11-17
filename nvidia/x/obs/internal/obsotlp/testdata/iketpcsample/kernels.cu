// Fixture for ParseIKETSourceStageLineRanges: two kernels shaped like
// examples/llama-infer/serve.cu. Line numbers are asserted by
// iket_pcsample_test.go; edit both together.
#define K_IKET_BEGIN(id) k_iket_begin(id);
#define K_IKET_END() k_iket_end();
#define K_IKET_SUB_BEGIN(id) k_iket_begin(id);
#define K_IKET_SUB_END() k_iket_end();
#define K_IKET_NORM 2u
#define K_IKET_NORM_LOAD 11u
#define K_IKET_NORM_REDUCE 12u
#define K_IKET_ATTN 4u
#define K_IKET_ATTN_LOOP 17u
#define K_IKET_ATTN_MERGE 18u

__device__ __forceinline__ float block_sum(float v) {
    return v + 1.0f;
}

extern "C" __global__ void Norm(const float* x, float* y, int n) { K_IKET_BEGIN(K_IKET_NORM)
    float ss = 0.0f; K_IKET_SUB_BEGIN(K_IKET_NORM_LOAD) ss = x[0] * 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        ss += x[i] * x[i];
    } K_IKET_SUB_END() K_IKET_SUB_BEGIN(K_IKET_NORM_REDUCE)
    float s = block_sum(ss); K_IKET_SUB_END()
    y[threadIdx.x] = s; /* "}" K_IKET_END() in a comment */ const char* t = "{ K_IKET_END()";
    K_IKET_END()
}

#line 40
template <int G>
__device__ void attention(const float* q, float* out, int n) {
    if (n < 0) return; K_IKET_BEGIN(K_IKET_ATTN) K_IKET_SUB_BEGIN(K_IKET_ATTN_LOOP)
    float acc = 0.0f;
    for (int p = 0; p < n; p++) {
        acc += q[p];
    } K_IKET_SUB_END() K_IKET_SUB_BEGIN(K_IKET_ATTN_MERGE)
    if (G == 1) {
        out[0] = acc; K_IKET_SUB_END() K_IKET_END()
        return;
    }
    out[1] = acc;
    K_IKET_SUB_END() K_IKET_END()
}

extern "C" __global__ void __launch_bounds__(128) Attention4(const float* q, float* out, int n) {
    attention<4>(q, out, n);
}
