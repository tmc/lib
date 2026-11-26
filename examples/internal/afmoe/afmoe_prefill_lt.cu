__device__ __forceinline__ unsigned short afmoe_prefill_bf16(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return (unsigned short)(u >> 16);
    }
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void AFMoEPrefillPackBF16(const float* x, unsigned short* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = afmoe_prefill_bf16(x[i]);
}

extern "C" __global__ void AFMoEPrefillRoundBF16(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __uint_as_float((unsigned)afmoe_prefill_bf16(x[i]) << 16);
}
