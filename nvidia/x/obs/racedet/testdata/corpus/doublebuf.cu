// A double-buffered pipeline: each iteration writes the next stage while
// every thread reads its neighbour's word of the current one. The
// barrier at the end of an iteration is the stage swap; without it, an
// iteration's reads race with the next iteration's writes.
#include "corpus.h"

extern "C" __global__ void doublebuf(float* out, int fixed) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    ST(s, t, (float)t);
    __syncthreads();
    float acc = 0;
    for (int k = 0; k < 4; k++) {
        float* cur = s + (k & 1) * 64;
        float* nxt = s + ((k + 1) & 1) * 64;
        if (k + 1 < 4) ST(nxt, t, (float)(t + k + 1));
        acc += LD(cur, (t + 1) & 63);
        if (fixed) FIX_SYNC();
    }
    out[t] = acc;
}
