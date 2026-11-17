// kernel.cu: the prefetch probe's kernels. See doc.go.
//
// pf_op is one or two "operations" run back to back by every block. An
// operation reads its block's slice of a weight region into shared memory
// one PF_TILE at a time with a bulk copy and has warps 0-6 sum the tile.
// The ring is three tiles of dynamic shared memory: two slots for the
// operations and one for the spare warp.
// Warp 7 is the spare warp: while the first operation runs it may issue
// prefetches for another region. Thread 0 stamps %globaltimer around each
// operation.
//
// The probe compiles this file with PF_HAVE_* set for the instructions
// that assembled and ran on the device, and with PF_FEATURE=n to build
// pf_feat, the kernel that tries instruction n alone.

typedef unsigned long long u64;
typedef unsigned int u32;

#define PF_TILE 32768u
#define PF_CONSUMERS 224u
#define PF_WAIT_BOUND (1 << 22)

#ifndef PF_FEATURE
#define PF_FEATURE 0
#endif

static __device__ __forceinline__ u64 pf_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ u32 pf_smid() {
    u32 s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

static __device__ __forceinline__ u32 pf_shared(const void* p) {
    return (u32)__cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void pf_bar_init(u64* bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(pf_shared(bar)), "r"(count) : "memory");
}

static __device__ __forceinline__ void pf_bar_expect(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(pf_shared(bar)), "r"(bytes) : "memory");
}

static __device__ __forceinline__ void pf_bar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(pf_shared(bar)) : "memory");
}

// pf_bar_wait waits for the phase of bar with the given parity to complete.
// It gives up after PF_WAIT_BOUND tries, or as soon as another thread has
// given up, and reports false.
static __device__ bool pf_bar_wait(u64* bar, u32 parity, volatile u32* gaveup) {
    for (int i = 0; i < PF_WAIT_BOUND; i++) {
        u32 ok;
        asm volatile("{\n.reg .pred p;\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     "selp.u32 %0, 1, 0, p;\n}"
                     : "=r"(ok) : "r"(pf_shared(bar)), "r"(parity) : "memory");
        if (ok) return true;
        if (*gaveup) return false;
    }
    *gaveup = 1;
    return false;
}

// Hints: 1 is L2::evict_first, 2 is L2::evict_last, 3 is L2::evict_normal.
static __device__ __forceinline__ u64 pf_policy(int hint) {
    u64 p = 0;
#if PF_HAVE_POLICY
    const float all = 1.0f;
    if (hint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;" : "=l"(p) : "f"(all));
    if (hint == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;" : "=l"(p) : "f"(all));
    if (hint == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;" : "=l"(p) : "f"(all));
#endif
    return p;
}

static __device__ __forceinline__ void pf_load(void* dst, const void* src, u64* bar, int hint, u64 policy) {
#if PF_HAVE_POLICY
    if (hint) {
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                     :: "r"(pf_shared(dst)), "l"(src), "r"(PF_TILE), "r"(pf_shared(bar)), "l"(policy) : "memory");
        return;
    }
#endif
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(pf_shared(dst)), "l"(src), "r"(PF_TILE), "r"(pf_shared(bar)) : "memory");
}

// pf_bars is the barriers of one operation: load[s] completes when slot s
// of the ring holds its tile, done[s] when every consumer has finished
// with it, end when every consumer has finished the operation.
struct pf_bars {
    u64 load[2];
    u64 done[2];
    u64 end;
};

// pf_consume runs one operation for the calling consumer thread and
// returns the thread's sum. Tile i lives in slot i&1. With ahead set,
// thread 0 issues tile i+1 before the block works on tile i; without it,
// thread 0 issues tile i when the block is ready for it.
static __device__ u32 pf_consume(const unsigned char* src, u64 bytes, int hint, int ahead, int work,
                                 unsigned char* ring, pf_bars* bars, volatile u32* gaveup) {
    const u32 n = (u32)(bytes / PF_TILE);
    const u32 tid = threadIdx.x;
    const u64 policy = pf_policy(hint);
    u32 acc = 0;
    if (ahead && tid == 0 && n > 0) {
        pf_bar_expect(&bars->load[0], PF_TILE);
        pf_load(ring, src, &bars->load[0], hint, policy);
    }
    for (u32 i = 0; i < n; i++) {
        const u32 s = i & 1;
        const u32 j = ahead ? i + 1 : i;
        if (tid == 0 && j < n) {
            const u32 js = j & 1, use = j >> 1;
            if (use > 0 && !pf_bar_wait(&bars->done[js], (use - 1) & 1, gaveup)) return acc;
            pf_bar_expect(&bars->load[js], PF_TILE);
            pf_load(ring + js * PF_TILE, src + (u64)j * PF_TILE, &bars->load[js], hint, policy);
        }
        if (!pf_bar_wait(&bars->load[s], (i >> 1) & 1, gaveup)) return acc;
        const u32* w = (const u32*)(ring + s * PF_TILE);
        u32 v = 0;
        for (int p = 1; p <= work; p++)
            for (u32 k = tid; k < PF_TILE / 4; k += 256) v += w[k] * (u32)p;
        acc += v;
        pf_bar_arrive(&bars->done[s]);
    }
    pf_bar_arrive(&bars->end);
    pf_bar_wait(&bars->end, 0, gaveup);
    return acc;
}

// Prefetch modes for the spare warp: 1 bulk prefetch to L2 a tile at a
// time, 2 prefetch.global.L2 a line at a time, 3 read one word per line,
// 4 prefetch.global.L2::evict_last a line at a time, 5 the same with
// L2::evict_normal, 6 bulk copy a tile at a time into scratch, a ring
// slot nobody reads.
static __device__ u32 pf_prefetch(const unsigned char* p, u64 bytes, int mode, u32 line,
                                  unsigned char* scratch, u64* bar, volatile u32* gaveup) {
    const u32 lane = threadIdx.x & 31;
    u32 v = 0;
    switch (mode) {
#if PF_HAVE_BULK_PREFETCH
    case 1:
        if (lane == 0)
            for (u64 off = 0; off < bytes; off += PF_TILE)
                asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p + off), "r"(PF_TILE) : "memory");
        break;
#endif
#if PF_HAVE_LINE_PREFETCH
    case 2:
        for (u64 off = (u64)lane * line; off < bytes; off += 32ull * line)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p + off) : "memory");
        break;
#endif
    case 3:
        for (u64 off = (u64)lane * line; off < bytes; off += 32ull * line)
            v += *(const volatile u32*)(p + off);
        break;
#if PF_HAVE_LINE_EVICT_LAST
    case 4:
        for (u64 off = (u64)lane * line; off < bytes; off += 32ull * line)
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + off) : "memory");
        break;
    case 5:
        for (u64 off = (u64)lane * line; off < bytes; off += 32ull * line)
            asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p + off) : "memory");
        break;
#endif
    case 6:
        if (lane == 0)
            for (u64 off = 0; off < bytes; off += PF_TILE) {
                pf_bar_expect(bar, PF_TILE);
                pf_load(scratch, p + off, bar, 0, 0);
                if (!pf_bar_wait(bar, (u32)(off / PF_TILE) & 1, gaveup)) break;
            }
        break;
    }
    return v;
}

// pf_op: every block runs operation A on its a_bytes of a, then operation
// B on its b_bytes of b; either may be empty. The spare warp prefetches
// the block's p_bytes of p while A runs. Block k's slice of a region
// starts k slices in. stamps has 8 words per block: globaltimer before A,
// between A and B, and after B, then smid+1, then nonzero if a wait gave
// up. sums has 4 words per block: A's sum, B's sum, the spare warp's sum.
extern "C" __global__ void pf_op(
    const unsigned char* a, u64 a_bytes, int a_hint, int a_work,
    const unsigned char* b, u64 b_bytes, int b_hint, int b_ahead, int b_work,
    const unsigned char* p, u64 p_bytes, int p_mode, u32 p_line,
    u64* stamps, u32* sums) {
    extern __shared__ __align__(128) unsigned char ring[];
    __shared__ pf_bars bars[2];
    __shared__ u64 spare;
    __shared__ u32 gaveup;
    __shared__ u32 acc[2];
    const u32 tid = threadIdx.x, blk = blockIdx.x;
    if (tid == 0) {
        for (int o = 0; o < 2; o++) {
            pf_bar_init(&bars[o].load[0], 1);
            pf_bar_init(&bars[o].load[1], 1);
            pf_bar_init(&bars[o].done[0], PF_CONSUMERS);
            pf_bar_init(&bars[o].done[1], PF_CONSUMERS);
            pf_bar_init(&bars[o].end, PF_CONSUMERS);
        }
        pf_bar_init(&spare, 1);
        gaveup = 0;
        acc[0] = acc[1] = 0;
    }
    __syncthreads();
    if (tid >= PF_CONSUMERS) {
        u32 v = pf_prefetch(p + blk * p_bytes, p_bytes, p_mode, p_line, ring + 2 * PF_TILE, &spare, &gaveup);
        if (p_mode == 3) atomicAdd(&sums[blk * 4 + 2], v);
    } else {
        if (tid == 0) stamps[blk * 8 + 0] = pf_now();
        u32 v = pf_consume(a + blk * a_bytes, a_bytes, a_hint, 0, a_work, ring, &bars[0], &gaveup);
        if (tid == 0) stamps[blk * 8 + 1] = pf_now();
        atomicAdd(&acc[0], v);
        v = pf_consume(b + blk * b_bytes, b_bytes, b_hint, b_ahead, b_work, ring, &bars[1], &gaveup);
        if (tid == 0) stamps[blk * 8 + 2] = pf_now();
        atomicAdd(&acc[1], v);
    }
    __syncthreads();
    if (tid == 0) {
        stamps[blk * 8 + 3] = pf_smid() + 1;
        stamps[blk * 8 + 4] = gaveup;
        sums[blk * 4 + 0] = acc[0];
        sums[blk * 4 + 1] = acc[1];
    }
}

// pf_fill writes word i of dst as i*2654435761 + seed.
extern "C" __global__ void pf_fill(u32* dst, u64 words, u32 seed) {
    const u64 step = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += step)
        dst[i] = (u32)i * 2654435761u + seed;
}

// pf_feat tries instruction PF_FEATURE on one tile of src with one block
// of 32 threads and copies src[tid] to out[tid] by way of it. out[32] and
// out[33] get the two halves of any policy descriptor it made. Feature 0
// measures the timer instead: out[0] is the smallest step seen between
// two globaltimer reads, out[1] the largest, out[2] the time of 4096 reads.
extern "C" __global__ void pf_feat(const u32* src, u32* out) {
    __shared__ __align__(128) u32 tile[PF_TILE / 4];
    __shared__ u64 bar;
    const u32 tid = threadIdx.x;
    u32 v = 0;
    u64 policy = 0;
#if PF_FEATURE == 0
    if (tid == 0) {
        u64 first = pf_now(), prev = first, lo = ~0ull, hi = 0;
        for (int i = 0; i < 4096; i++) {
            u64 t = pf_now();
            if (t != prev) {
                if (t - prev < lo) lo = t - prev;
                if (t - prev > hi) hi = t - prev;
            }
            prev = t;
        }
        out[0] = (u32)lo;
        out[1] = (u32)hi;
        out[2] = (u32)(prev - first);
    }
    return;
#elif (PF_FEATURE >= 1 && PF_FEATURE <= 3) || PF_FEATURE == 12
    // 1: bulk copy; 2, 3: bulk copy with an evict_first, evict_last hint.
    // 12: with an evict_normal hint.
    u32 gaveup = 0;
    if (tid == 0) pf_bar_init(&bar, 1);
    __syncthreads();
    const int hint = PF_FEATURE == 12 ? 3 : PF_FEATURE - 1;
    policy = pf_policy(hint);
    if (tid == 0) {
        pf_bar_expect(&bar, PF_TILE);
        pf_load(tile, src, &bar, hint, policy);
    }
    if (!pf_bar_wait(&bar, 0, &gaveup)) return;
    v = tile[tid];
#elif PF_FEATURE == 4 || PF_FEATURE == 5
    // ld.global with an evict_first, evict_last hint.
    policy = pf_policy(PF_FEATURE - 3);
    asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(src + tid), "l"(policy) : "memory");
#elif PF_FEATURE == 6
    if (tid == 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(PF_TILE) : "memory");
    v = src[tid];
#elif PF_FEATURE == 7
    policy = pf_policy(2);
    if (tid == 0)
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                     :: "l"(src), "r"(PF_TILE), "l"(policy) : "memory");
    v = src[tid];
#elif PF_FEATURE == 8
    asm volatile("prefetch.global.L2 [%0];" :: "l"(src + 32 * tid) : "memory");
    v = src[tid];
#elif PF_FEATURE == 9
    asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(src + 32 * tid) : "memory");
    v = src[tid];
#elif PF_FEATURE == 10
    asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(src + 32 * tid) : "memory");
    v = src[tid];
#elif PF_FEATURE == 11
    asm volatile("ld.global.L1::evict_first.b32 %0, [%1];" : "=r"(v) : "l"(src + tid) : "memory");
#endif
    out[tid] = v;
    if (tid == 0) {
        out[32] = (u32)policy;
        out[33] = (u32)(policy >> 32);
    }
    (void)bar;
    (void)tile;
}
