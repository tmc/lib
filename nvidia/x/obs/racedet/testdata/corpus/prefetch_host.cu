// The prefetch-copy pair (DECISIONS.md:147), for CheckHazards only: a
// two-stage mainloop whose thread 0 prefetches the next stage with a bulk
// copy, guarded by k + 1 < n, then an epilogue that reads the stage the
// last prefetch would fill. Guarded, the last iteration issues no copy
// and nothing races; unguarded, the last copy is still in flight when the
// epilogue reads its bytes. CORPUS_MUTATE=1 drops the guard. The device
// form needs mbarrier and bulk copies, which racedet does not trace yet.
#include "corpus.h"

#if CORPUS_MUTATE == 1
#define PREFETCH_GUARD(k, n) true
#else
#define PREFETCH_GUARD(k, n) ((k) + 1 < (n))
#endif

__global__ void prefetch(const uint32_t* in, uint32_t* out, int n, int fixed) {
    uint32_t* s = (uint32_t*)eg_emu_dynamic_smem();
    __shared__ uint64_t full[2];
    const int t = threadIdx.x;
    if (t == 0) {
        eg_emu_mbar_init(&full[0], 1);
        eg_emu_mbar_init(&full[1], 1);
    }
    __syncthreads();
    if (t == 0) {
        eg_emu_mbar_arrive_expect_tx(&full[0], 128);
        eg_emu_cp_async_bulk(s, in, 128, &full[0]);
    }
    uint32_t acc = 0;
    for (int k = 0; k < n; k++) {
        const int st = k & 1;
        eg_emu_mbar_wait(&full[st], (k >> 1) & 1);
        if (t == 0 && (fixed ? PREFETCH_GUARD(k, n) : true)) {
            eg_emu_mbar_arrive_expect_tx(&full[st ^ 1], 128);
            eg_emu_cp_async_bulk(s + 32 * (st ^ 1), in + 32 * (k + 1), 128, &full[st ^ 1]);
        }
        acc += s[32 * st + (t & 31)];
        __syncthreads();
    }
    acc += s[32 * (n & 1) + (t & 31)];
    out[t] = acc;
}
