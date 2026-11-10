#ifndef FMA_REPS
#define FMA_REPS 0
#endif

extern "C" __global__ __launch_bounds__(256, 6) void k01(
    const float4* __restrict__ a,
    const float4* __restrict__ b,
    float4* __restrict__ c,
    float alpha,
    int n4,
    int passes) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int p = 0; p < passes; ++p) {
        for (int i = tid; i < n4; i += step) {
            float4 va = a[i];
            float4 vb = b[i];
            float rx = va.x + alpha * vb.x;
            float ry = va.y + alpha * vb.y;
            float rz = va.z + alpha * vb.z;
            float rw = va.w + alpha * vb.w;
#if FMA_REPS > 0
            float tx = vb.x, ty = vb.y, tz = vb.z, tw = vb.w;
            #pragma unroll 8
            for (int k = 0; k < FMA_REPS; ++k) {
                rx = fmaf(rx, alpha, tx);
                ry = fmaf(ry, alpha, ty);
                rz = fmaf(rz, alpha, tz);
                rw = fmaf(rw, alpha, tw);
                tx = fmaf(tx, 0.9999f, rx * 1e-5f);
                ty = fmaf(ty, 0.9999f, ry * 1e-5f);
                tz = fmaf(tz, 0.9999f, rz * 1e-5f);
                tw = fmaf(tw, 0.9999f, rw * 1e-5f);
            }
            rx += tx * 1e-6f;
            ry += ty * 1e-6f;
            rz += tz * 1e-6f;
            rw += tw * 1e-6f;
#endif
            c[i] = make_float4(rx, ry, rz, rw);
        }
    }
}
