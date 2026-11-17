// smrank.cu: per-SM timings, keyed by %smid. See smrank.go.
//
// sr_map runs a table of small sections on one thread per SM and writes
// each section's %globaltimer span. A section is a chain of dependent
// steps, so its steps cannot overlap and span / steps is the time of one.

typedef unsigned long long u64;
typedef unsigned int u32;

// The global chain's size can be set when compiling.
#ifndef SR_N
#define SR_N 1024 // nodes of the global chain, a power of two
#endif
#ifndef SR_LINE
#define SR_LINE 256 // bytes between the nodes of the global chain
#endif
#define SR_STEPS (SR_N - 1) // steps of the global chain: one short of the cycle, so it ends off node 0
#define SR_SM_N 1024        // nodes of the shared-memory chain
#define SR_OPS 4096         // steps of the compute chain
#define SR_SETTLE 30000 // ns every block waits, so that all are resident
#define SR_SLOTS 16    // output words per block

static __device__ __forceinline__ u64 sr_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ u32 sr_smid() {
    u32 s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// sr_next is a chain of n nodes: node i points to node 5i+1 mod n, which
// visits every node once before it returns to node 0. A chain over
// memory that does not hold the links ends somewhere else.
static __device__ __forceinline__ u32 sr_next(u32 i, u32 n) { return (5 * i + 1) % n; }

// sr_chase follows steps links from node 0 of the chain at r and returns
// the node it ends on. With na set the loads do not allocate in L1.
static __device__ __noinline__ u32 sr_chase(const unsigned char* r, u32 steps, int na) {
    u32 i = 0;
    if (na) {
#pragma unroll 1
        for (u32 k = 0; k < steps; k++)
            asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(i) : "l"(r + (u64)i * SR_LINE) : "memory");
    } else {
#pragma unroll 1
        for (u32 k = 0; k < steps; k++)
            i = *(const volatile u32*)(r + (u64)i * SR_LINE);
    }
    return i;
}

// sr_fill writes the chain into each of the slices slices of dst.
extern "C" __global__ void sr_fill(unsigned char* dst, u32 slices) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= slices * SR_N) return;
    *(u32*)(dst + (u64)(i / SR_N) * SR_N * SR_LINE + (u64)(i % SR_N) * SR_LINE) = sr_next(i % SR_N, SR_N);
}

// sr_disturb reads words words of d, to push everything else out of L2.
extern "C" __global__ void sr_disturb(const u32* d, u64 words, u32* sink) {
    const u64 step = (u64)gridDim.x * blockDim.x;
    u32 acc = 0;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < words; i += step) acc += d[i];
    if (acc == 0x5a5a5a5a) *sink = acc;
}

// sr_map: thread 0 of each block reads its SM number, waits SR_SETTLE,
// and, if it is the first block on its SM and solo is negative or its SM,
// runs the sections on slice (smid + shift) mod slices of chain. claim has
// one zeroed word per SM. With plain set every global load is a plain
// one. Output words, per block:
//
//	0  smid+1                    1  1 if the block ran the sections
//	2  smid+1 again, at the end  3  the node the chains ended on, summed
//	4  compute chain: SR_OPS multiply-adds
//	5  shared-memory load chain: SR_SM_N-1 loads
//	6  global chain, L1::no_allocate loads, first pass: L2 misses after a
//	   disturbing stream
//	7, 8, 9  the same again: L2 hits
//	10 the same with plain loads, which may allocate in L1
//	11 the same again, plain
//	12 a no_allocate pass again, twice as long on SMs whose number is a
//	   multiple of 4: the positive control
//	13 the slice used            14 the compute chain's result
extern "C" __global__ void sr_map(const unsigned char* chain, u32 slices, u32 shift, int solo, u32* claim, u64* out, u32 seed, u32 plain) {
    __shared__ u32 links[SR_SM_N];
    if (threadIdx.x != 0) return;
    u64* o = out + (u64)blockIdx.x * SR_SLOTS;
    const u32 sm = sr_smid();
    o[0] = sm + 1;
    const u64 start = sr_now();
    for (int i = 0; i < (1 << 24) && sr_now() - start < SR_SETTLE; i++) {
    }
    if ((solo >= 0 && sm != (u32)solo) || atomicCAS(&claim[sm], 0u, blockIdx.x + 1) != 0) {
        o[2] = sr_smid() + 1;
        return;
    }
    const u32 slice = (sm + shift) % slices;
    const unsigned char* r = chain + (u64)slice * SR_N * SR_LINE;
    u32 ends = 0;

    u64 t = sr_now();
    u32 x = seed;
#pragma unroll 1
    for (int k = 0; k < SR_OPS; k++) x = x * 1664525u + 1013904223u;
    o[4] = sr_now() - t;

    for (u32 i = 0; i < SR_SM_N; i++) links[i] = sr_next(i, SR_SM_N) ^ (x & 0);
    volatile u32* l = links;
    t = sr_now();
    u32 j = 0;
#pragma unroll 1
    for (int k = 0; k < SR_SM_N - 1; k++) j = l[j];
    o[5] = sr_now() - t;
    ends += j;

    for (int pass = 0; pass < 7; pass++) {
        const u32 steps = pass == 6 && sm % 4 == 0 ? 2 * SR_STEPS : SR_STEPS;
        t = sr_now();
        const u32 end = sr_chase(r, steps, !plain && (pass < 4 || pass == 6));
        o[6 + pass] = sr_now() - t;
        ends += end;
    }
    o[13] = slice;
    o[14] = x;
    o[3] = ends;
    o[2] = sr_smid() + 1;
    o[1] = 1;
}
