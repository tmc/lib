// cudaprofile.cuh: per-SM span rings written from inside a kernel.
//
// A traced kernel takes the buffer that cudaprofile.NewBuffer laid out
// on the host and brackets each span with a begin and an end:
//
//	unsigned long long t = cudaprofile_begin();
//	...                                   // phase 1
//	cudaprofile_end(prof, 1, t);
//
// When a caller has already sampled both endpoints with cudaprofile_now
// (for example to keep recording overhead outside adjacent spans),
// cudaprofile_record(prof, id, start, end) writes the [start, end] span
// directly.
//
// cudaprofile_begin reads %globaltimer in every lane that calls it.
// cudaprofile_end and cudaprofile_record record one event per warp: the
// lowest active lane reserves a slot in the ring of its SM (%smid modulo
// the ring count) with one atomicAdd, and writes the start, the end, the
// SM, the linear block index, the warp index within the block and the id.
// A full ring counts the event as dropped and stores nothing; a recording
// warp never waits. To record once per block, call cudaprofile_end or
// cudaprofile_record from one warp (or thread 0) only.
//
// A null buffer makes cudaprofile_end and cudaprofile_record no-ops, so
// one kernel serves traced and untraced launches. Defining
// CUDAPROFILE_DISABLE before including this header compiles all calls to
// nothing.
//
// The header includes nothing, so NVRTC compiles it without the toolkit
// headers. Under cudahostemu a host nanosecond clock stands in for
// %globaltimer, every thread runs on SM 0, and lane 0 of each warp
// records.
#pragma once

#define CUDAPROFILE_MAGIC 0x46525043u // "CPRF"
#define CUDAPROFILE_VERSION 1u
#define CUDAPROFILE_SEAL 0x4c414553u // "SEAL"
#ifndef CUDAPROFILE_MAX_STACK
#define CUDAPROFILE_MAX_STACK 8
#endif

// The buffer is a cudaprofile_header, rings counters, then rings rings of
// capacity events each. All fields are little-endian.
struct cudaprofile_header {
    unsigned int magic;
    unsigned int version;
    unsigned int rings;
    unsigned int capacity;   // events per ring
    unsigned int event_size; // sizeof(cudaprofile_event)
    unsigned int reserved0;
    unsigned long long reserved1;
};

struct cudaprofile_event {
    unsigned long long start, end; // %globaltimer, ns
    unsigned int smid;
    unsigned int block; // linear block index
    unsigned short id;
    unsigned short warp; // warp index within the block
    unsigned int seal;   // CUDAPROFILE_SEAL, written last
};

#if defined(CUDAHOSTEMU)
#include <chrono>
inline unsigned long long cudaprofile_now() {
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline unsigned int cudaprofile_smid() { return 0; }
#define CUDAPROFILE_DEV inline
#else
__device__ __forceinline__ unsigned long long cudaprofile_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned int cudaprofile_smid() {
    unsigned int s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}
#define CUDAPROFILE_DEV __device__ __forceinline__
#endif

CUDAPROFILE_DEV unsigned long long cudaprofile_begin() {
#if defined(CUDAPROFILE_DISABLE)
    return 0;
#else
    return cudaprofile_now();
#endif
}

CUDAPROFILE_DEV void cudaprofile_record(void* prof, unsigned short id, unsigned long long start, unsigned long long end) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
    const unsigned int t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#if defined(CUDAHOSTEMU)
    if (t % 32 != 0)
        return;
    const unsigned int sm = cudaprofile_smid();
    cudaprofile_header* h = (cudaprofile_header*)prof;
    const unsigned int rings = h->rings, capacity = h->capacity;
    const unsigned int ring = sm % rings;
    unsigned long long* count = (unsigned long long*)(h + 1) + ring;
    const unsigned long long slot = atomicAdd(count, 1ull);
    if (slot >= capacity)
        return;
    cudaprofile_event* e =
        (cudaprofile_event*)((unsigned long long*)(h + 1) + rings) + (unsigned long long)ring * capacity + slot;
    e->start = start;
    e->end = end;
    e->smid = sm;
    e->block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    e->id = id;
    e->warp = (unsigned short)(t / 32);
    __atomic_store_n(&e->seal, CUDAPROFILE_SEAL, __ATOMIC_RELEASE);
#else
    const unsigned int mask = __activemask();
    if (t % 32 == (unsigned int)(__ffs(mask) - 1)) {
        const unsigned int sm = cudaprofile_smid();
        cudaprofile_header* h = (cudaprofile_header*)prof;
        const unsigned int rings = h->rings, capacity = h->capacity;
        const unsigned int ring = sm % rings;
        unsigned long long* count = (unsigned long long*)(h + 1) + ring;
        const unsigned long long slot = atomicAdd(count, 1ull);
        if (slot < capacity) {
            cudaprofile_event* e =
                (cudaprofile_event*)((unsigned long long*)(h + 1) + rings) + (unsigned long long)ring * capacity + slot;
            e->start = start;
            e->end = end;
            e->smid = sm;
            e->block = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
            e->id = id;
            e->warp = (unsigned short)(t / 32);
            __threadfence_system();
            *(volatile unsigned int*)&e->seal = CUDAPROFILE_SEAL;
        }
    }
    __syncwarp(mask);
#endif
#endif
}

CUDAPROFILE_DEV void cudaprofile_end(void* prof, unsigned short id, unsigned long long start) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
    const unsigned int t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#if defined(CUDAHOSTEMU)
    if (t % 32 != 0)
        return;
    cudaprofile_record(prof, id, start, cudaprofile_now());
#else
    const unsigned int mask = __activemask();
    if (t % 32 == (unsigned int)(__ffs(mask) - 1)) {
        cudaprofile_record(prof, id, start, cudaprofile_now());
    }
    __syncwarp(mask);
#endif
#endif
}

// cudaprofile_mark records an instant point marker (start == end).
CUDAPROFILE_DEV void cudaprofile_mark(void* prof, unsigned short id) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr)
        return;
    const unsigned long long t = cudaprofile_now();
    cudaprofile_record(prof, id, t, t);
#endif
}

// cudaprofile_token represents an in-flight span token or an inactive
// cross-iteration sentinel token (matching iket.range_start /
// iket.sentinel_token / iket.range_end).
struct cudaprofile_token {
    unsigned long long start;
    unsigned short id;
    unsigned short active;
};

CUDAPROFILE_DEV cudaprofile_token cudaprofile_sentinel_token(unsigned short id) {
    cudaprofile_token tok;
    tok.start = 0ull;
    tok.id = id;
    tok.active = 0;
    return tok;
}

CUDAPROFILE_DEV cudaprofile_token cudaprofile_range_start(unsigned short id) {
    cudaprofile_token tok;
#if defined(CUDAPROFILE_DISABLE)
    tok.start = 0ull;
    tok.id = id;
    tok.active = 0;
#else
    tok.start = cudaprofile_now();
    tok.id = id;
    tok.active = 1;
#endif
    return tok;
}

CUDAPROFILE_DEV void cudaprofile_range_end(void* prof, cudaprofile_token tok) {
#if !defined(CUDAPROFILE_DISABLE)
    if (tok.active == 0)
        return;
    cudaprofile_end(prof, tok.id, tok.start);
#endif
}

// cudaprofile_stack holds up to CUDAPROFILE_MAX_STACK nested LIFO ranges for
// cudaprofile_range_push and cudaprofile_range_pop.
struct cudaprofile_stack {
    unsigned long long start[CUDAPROFILE_MAX_STACK];
    unsigned short id[CUDAPROFILE_MAX_STACK];
    int depth;
};

CUDAPROFILE_DEV void cudaprofile_stack_init(cudaprofile_stack* s) {
    if (s != nullptr)
        s->depth = 0;
}

CUDAPROFILE_DEV void cudaprofile_range_push(cudaprofile_stack* s, unsigned short id) {
#if !defined(CUDAPROFILE_DISABLE)
    if (s == nullptr || s->depth >= CUDAPROFILE_MAX_STACK)
        return;
    const int d = s->depth++;
    s->start[d] = cudaprofile_now();
    s->id[d] = id;
#endif
}

CUDAPROFILE_DEV void cudaprofile_range_pop(void* prof, cudaprofile_stack* s) {
#if !defined(CUDAPROFILE_DISABLE)
    if (s == nullptr || s->depth <= 0)
        return;
    const int d = --s->depth;
    cudaprofile_end(prof, s->id[d], s->start[d]);
#endif
}

// cudaprofile_block_filter returns prof when blockIdx matches (bx, by, bz)
// and nullptr otherwise, gating all downstream recording to a single block.
CUDAPROFILE_DEV void* cudaprofile_block_filter(void* prof, unsigned int bx, unsigned int by, unsigned int bz) {
    if (blockIdx.x == bx && blockIdx.y == by && blockIdx.z == bz)
        return prof;
    return nullptr;
}

#ifndef CUDAPROFILE_SMEM_CAP
#define CUDAPROFILE_SMEM_CAP 64
#endif

// cudaprofile_smem_slot holds one span buffered in shared memory prior to
// flushing to the global per-SM ring.
struct cudaprofile_smem_slot {
    unsigned long long start;
    unsigned long long end;
    unsigned short id;
    unsigned short warp;
};

// cudaprofile_smem_ring buffers up to CUDAPROFILE_SMEM_CAP spans in on-chip
// shared memory with zero global memory traffic during hot loops.
struct cudaprofile_smem_ring {
    unsigned int count;
    cudaprofile_smem_slot slots[CUDAPROFILE_SMEM_CAP];
};

CUDAPROFILE_DEV void cudaprofile_smem_init(cudaprofile_smem_ring* s) {
    if (s != nullptr)
        s->count = 0;
}

CUDAPROFILE_DEV void cudaprofile_smem_record(cudaprofile_smem_ring* s, unsigned short id, unsigned long long start, unsigned long long end) {
#if !defined(CUDAPROFILE_DISABLE)
    if (s == nullptr)
        return;
    const unsigned int t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#if defined(CUDAHOSTEMU)
    if (t % 32 != 0)
        return;
    const unsigned int slot = atomicAdd(&s->count, 1u);
    if (slot >= (unsigned int)CUDAPROFILE_SMEM_CAP)
        return;
    s->slots[slot].start = start;
    s->slots[slot].end = end;
    s->slots[slot].id = id;
    s->slots[slot].warp = (unsigned short)(t / 32);
#else
    const unsigned int mask = __activemask();
    if (t % 32 == (unsigned int)(__ffs(mask) - 1)) {
        const unsigned int slot = atomicAdd(&s->count, 1u);
        if (slot < (unsigned int)CUDAPROFILE_SMEM_CAP) {
            s->slots[slot].start = start;
            s->slots[slot].end = end;
            s->slots[slot].id = id;
            s->slots[slot].warp = (unsigned short)(t / 32);
        }
    }
    __syncwarp(mask);
#endif
#endif
}

CUDAPROFILE_DEV void cudaprofile_smem_flush(void* prof, cudaprofile_smem_ring* s, unsigned short flush_id) {
#if !defined(CUDAPROFILE_DISABLE)
    if (prof == nullptr || s == nullptr)
        return;
    const unsigned int t = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
#if defined(CUDAHOSTEMU)
    if (t % 32 != 0)
        return;
    const unsigned long long t0 = cudaprofile_now();
    const unsigned int raw = s->count;
    const unsigned int n = raw < (unsigned int)CUDAPROFILE_SMEM_CAP ? raw : (unsigned int)CUDAPROFILE_SMEM_CAP;
    for (unsigned int i = 0; i < n; i++) {
        cudaprofile_record(prof, s->slots[i].id, s->slots[i].start, s->slots[i].end);
    }
    s->count = 0;
    if (flush_id != 0) {
        cudaprofile_record(prof, flush_id, t0, cudaprofile_now());
    }
#else
    const unsigned int mask = __activemask();
    if (t % 32 == (unsigned int)(__ffs(mask) - 1)) {
        const unsigned long long t0 = cudaprofile_now();
        const unsigned int raw = s->count;
        const unsigned int n = raw < (unsigned int)CUDAPROFILE_SMEM_CAP ? raw : (unsigned int)CUDAPROFILE_SMEM_CAP;
        for (unsigned int i = 0; i < n; i++) {
            cudaprofile_record(prof, s->slots[i].id, s->slots[i].start, s->slots[i].end);
        }
        s->count = 0;
        if (flush_id != 0) {
            cudaprofile_record(prof, flush_id, t0, cudaprofile_now());
        }
    }
    __syncwarp(mask);
#endif
#endif
}
