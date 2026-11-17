// kernel.cu: the SM topology probe's kernels. See doc.go.
//
// Both kernels take one block per SM. Every block reads %smid when it
// starts and takes its role from it: the block on SM vsm is the victim,
// the block on SM ism the interferer, a block on both is the positive
// control, and every other block returns at once. Every block reads %smid
// again when it ends. Thread 0 of block b writes out[8b..8b+7]:
//
//	0  %smid at the start, plus one
//	1  %smid at the end, plus one
//	2  role: 1 victim, 2 interferer, 3 both
//	3  victim: %globaltimer ns in the timed work; interferer: ns it ran
//	4  victim: timed units (passes or loads); interferer: units it ran
//	5  %globaltimer when the timed work (victim) or the interference
//	   (interferer) began
//	6  %globaltimer when it ended
//	7  bit 0: a bounded wait ran out; the rest: a value that depends on
//	   the work, so the compiler keeps it
//
// ctl is two words the roles signal through; the host clears it before
// each launch. Every wait is bounded by the bound argument.
//
// The probe prepends smt_block_a and smt_block_b, two straight-line
// functions over four 32-bit variables, to this file.

typedef unsigned long long u64;
typedef unsigned int u32;

#define SMT_OUT 8
#define SMT_NODE_WORDS 32u // a chain node is 128 bytes
#define SMT_LINE_WORDS 16u // the stream reads one word in 64 bytes

static __device__ __forceinline__ u64 smt_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ u32 smt_smid() {
    u32 s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

static __device__ __forceinline__ void smt_report(u64* out, u32 sm0, u32 role, u64 ns, u64 units,
                                                  u64 begin, u64 end, u64 tail) {
    u32 sm1 = smt_smid();
    if (threadIdx.x != 0) return;
    u64* o = out + (u64)blockIdx.x * SMT_OUT;
    o[0] = sm0 + 1; o[1] = sm1 + 1; o[2] = role; o[3] = ns;
    o[4] = units; o[5] = begin; o[6] = end; o[7] = tail;
}

// smt_icache is the instruction cache pair. The victim runs block A warm
// times and on until the interferer has finished one pass, then passes
// more times, and sums the %globaltimer time spent inside A over those.
// The interferer runs block B (kind 1) or a short register-only loop
// (kind 0) each pass until the victim is done. On the control block each
// pass runs A and then the interferer's work. A and B each appear once,
// in one loop that is not unrolled, so the kernel's code holds one copy
// of each.
extern "C" __global__ void smt_icache(u64* out, volatile u32* ctl, u32 seed, int vsm, int ism,
                                      int kind, int warm, int passes, int bound) {
    const u32 sm0 = smt_smid();
    const u32 role = ((int)sm0 == vsm ? 1u : 0u) | ((int)sm0 == ism ? 2u : 0u);
    u32 v0 = seed + threadIdx.x, v1 = seed ^ 0x85ebca6bu, v2 = seed + 0xc2b2ae35u, v3 = ~seed;
    u64 ns = 0, units = 0, begin = 0, end = 0;
    if (role == 0) {
        smt_report(out, sm0, 0, 0, 0, 0, 0, 0);
        return;
    }
    bool timing = false;
    int p = 0;
#pragma unroll 1
    for (; p < bound; ++p) {
        if (role & 1) {
            if (!timing && p >= warm && (role == 3 || ctl[0])) {
                timing = true;
                begin = smt_now();
            }
            if (timing && units == (u64)passes) break;
            const u64 a = smt_now();
            smt_block_a(v0, v1, v2, v3);
            const u64 b = smt_now();
            if (timing) {
                ns += b - a;
                ++units;
            }
        } else if (ctl[1]) {
            break;
        }
        if (role & 2) {
            if (kind) {
                smt_block_b(v0, v1, v2, v3);
            } else {
#pragma unroll 1
                for (int i = 0; i < 256; ++i) v0 = v0 * 1664525u + 1013904223u + v1;
            }
            if (role == 2) {
                if (p == 0) {
                    begin = smt_now();
                    if (threadIdx.x == 0) {
                        ctl[0] = 1;
                        __threadfence();
                    }
                }
                ++units;
            }
        }
    }
    end = smt_now();
    if (role == 2) ns = end - begin;
    if ((role & 1) && threadIdx.x == 0) {
        ctl[1] = 1;
        __threadfence();
    }
    smt_report(out, sm0, role, ns, units, begin, end,
               (p == bound ? 1ull : 0ull) | ((u64)(v0 ^ v1 ^ v2 ^ v3) << 8));
}

// smt_l2 is the L2 pair. Thread 0 of the victim follows a chain of nodes
// (each node holds the index of the next; the chain is one cycle through
// all of them) once to bring it into L2, waits for the interferer, and
// times following it again. The interferer waits for the first pass, then
// reads one word in every 64 bytes of a stream several times the size of
// L2 (kind 1), or spins on the timer for null_ns touching no memory
// (kind 0). On the control block the same block does both.
extern "C" __global__ void smt_l2(u64* out, volatile u32* ctl, const u32* chain, const u32* stream,
                                  int vsm, int ism, int kind, u32 nodes, u32 lines, u64 null_ns,
                                  int bound) {
    const u32 sm0 = smt_smid();
    const u32 role = ((int)sm0 == vsm ? 1u : 0u) | ((int)sm0 == ism ? 2u : 0u);
    u32 x = 0, acc = 0, late = 0;
    u64 ns = 0, units = 0, begin = 0, end = 0;
    if (role == 0) {
        smt_report(out, sm0, 0, 0, 0, 0, 0, 0);
        return;
    }
    if ((role & 1) && threadIdx.x == 0) {
#pragma unroll 1
        for (u32 k = 0; k < nodes; ++k) x = chain[(u64)x * SMT_NODE_WORDS];
        ctl[0] = 1;
        __threadfence();
    }
    if (role & 2) {
        if (role == 3) {
            __syncthreads();
        } else {
            int w = 0;
#pragma unroll 1
            for (; w < bound; ++w)
                if (ctl[0]) break;
            if (w == bound) late = 1;
        }
        const u64 i0 = smt_now();
        if (kind) {
#pragma unroll 1
            for (u32 i = threadIdx.x; i < lines; i += blockDim.x) acc += stream[(u64)i * SMT_LINE_WORDS];
        } else {
            int w = 0;
#pragma unroll 1
            for (; w < bound; ++w)
                if (smt_now() - i0 >= null_ns) break;
            if (w == bound) late = 1;
        }
        __syncthreads();
        const u64 i1 = smt_now();
        if (role == 2) {
            ns = i1 - i0;
            units = kind ? lines : 0;
            begin = i0;
            end = i1;
        }
        if (threadIdx.x == 0) {
            ctl[1] = 1;
            __threadfence();
        }
    }
    if ((role & 1) && threadIdx.x == 0) {
        int w = 0;
#pragma unroll 1
        for (; w < bound; ++w)
            if (ctl[1]) break;
        if (w == bound) late = 1;
        begin = smt_now();
#pragma unroll 1
        for (u32 k = 0; k < nodes; ++k) x = chain[(u64)x * SMT_NODE_WORDS];
        end = smt_now();
        ns = end - begin;
        units = nodes;
    }
    smt_report(out, sm0, role, ns, units, begin, end, (u64)late | ((u64)(x ^ acc) << 8));
}
