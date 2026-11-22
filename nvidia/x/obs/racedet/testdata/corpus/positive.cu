// The positive control: thread 0 writes a word thread 32 reads.
#include "corpus.h"

extern "C" __global__ void positive(float* out, int fixed) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    if (t == 0) ST(s, 3, 7.0f);
    if (fixed) FIX_SYNC();
    float x = 0;
    if (t == 32) x = LD(s, 3);
    out[t] = x;
}
