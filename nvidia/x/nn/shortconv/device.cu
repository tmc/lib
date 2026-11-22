static __device__ __forceinline__ float decode_bf16(unsigned short x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16);
}

extern "C" __global__ __launch_bounds__(128)
void shortconv_bf16(const unsigned short* input,
                    const unsigned short* weights,
                    const unsigned short* history,
                    unsigned short* output,
                    unsigned short* updated,
                    unsigned channels, unsigned taps, unsigned residual, float scale) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;

    const unsigned long long base = static_cast<unsigned long long>(c) * taps;
    const unsigned long long stride = channels;
    const float current = decode_bf16(input[c]);
    float acc = 0;
    for (unsigned i = 0; i < taps - 1; ++i)
        acc = __fmaf_rn(decode_bf16(history[i * stride + c]),
                         decode_bf16(weights[base + i]), acc);
    acc = __fmaf_rn(current, decode_bf16(weights[base + taps - 1]), acc);
    if (residual)
        acc = __fadd_rn(acc, current);
    const float value = __fmul_rn(acc, scale);
    unsigned short rounded;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(rounded) : "f"(value));
    output[c] = rounded;

    if (taps > 1) {
        for (unsigned i = 1; i < taps - 1; ++i)
            updated[(i - 1) * stride + c] = history[i * stride + c];
        updated[(taps - 2) * stride + c] = input[c];
    }
}
