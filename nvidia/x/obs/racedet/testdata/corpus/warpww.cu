// Two lanes of one warp write the same word: a race the host engines see
// only because they run each lane as its own host thread or fiber.
#include "corpus.h"

extern "C" __global__ void warpww(float* out, int fixed) {
    float* s = (float*)eg_emu_dynamic_smem();
    const int t = threadIdx.x;
    if (t == 1) ST(s, 5, 1.0f);
    if (fixed) FIX_SYNC();
    if (t == 2) ST(s, 5, 2.0f);
    out[t] = (float)t;
}
