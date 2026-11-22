// A reduction tree whose loop barrier is skipped after its last step,
// an off-by-one: every thread then reads the sum thread 0 has just
// written, with no barrier between.
#include "corpus.h"

extern "C" __global__ void reduce(float* out, int fixed) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    ST(s, t, (float)t);
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (t < stride) ST(s, t, LD(s, t) + LD(s, t + stride));
        if (stride > 1) __syncthreads();
    }
    if (fixed) FIX_SYNC();
    out[t] = LD(s, 0);
}
