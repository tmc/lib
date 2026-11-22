// The replay kernel: each fiber walks its own events of a trace, in
// program order, through detsched.h's tracked accesses and barrier.
//
// prog holds, for each fiber (cta*nthreads + tid), the u32 index of its
// first event and its event count, then the events: kind, size, offset,
// seq, site. gate holds one u32 per CTA: the sequence number of the next
// access the trace logged in that CTA. A fiber waits for its access's
// turn through an untracked read, which orders nothing in detsched's
// happens-before model, so the replay keeps the trace's order of
// accesses, and with it the conflict kinds, without adding an edge.
// Barriers are not gated: the device logs a barrier after it returns.
//
// Each access passes file "racedet" and the event's index plus one as its
// line, so the site ids detsched reports name the events.
//
// RACEDET_REPLAY_MUTATE is the self-mutation check: 1 drops the
// __syncthreads call, 2 drops the stores.

#ifndef RACEDET_REPLAY_MUTATE
#define RACEDET_REPLAY_MUTATE 0
#endif

struct racedet_u128 {
    unsigned long long lo, hi;
};

template <typename T>
static void racedet_access(unsigned char* s, unsigned off, bool store, unsigned site) {
    T* p = reinterpret_cast<T*>(s + off);
    if (store) {
#if RACEDET_REPLAY_MUTATE != 2
        T v{};
        eg_det_store(p, v, "racedet", site);
#endif
        return;
    }
    (void)eg_det_load(p, "racedet", site);
}

__global__ void racedet_replay(const unsigned* prog, unsigned* gate) {
    unsigned char* s = (unsigned char*)eg_emu_dynamic_smem();
    const unsigned nthreads = blockDim.x * blockDim.y * blockDim.z;
    const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const unsigned fiber = cta * nthreads + tid;
    const unsigned beg = prog[2 * fiber];
    const unsigned n = prog[2 * fiber + 1];
    volatile unsigned* g = gate + cta;
    for (unsigned i = 0; i < n; i++) {
        const unsigned* e = prog + beg + 5 * i;
        const unsigned kind = e[0], size = e[1], off = e[2], seq = e[3], site = e[4];
        if (kind == 3) {
#if RACEDET_REPLAY_MUTATE != 1
            __syncthreads();
#endif
            continue;
        }
        eg_det_spin_until([&] { return *g == seq; });
        const bool store = kind == 2;
        switch (size) {
        case 1: racedet_access<unsigned char>(s, off, store, site); break;
        case 2: racedet_access<unsigned short>(s, off, store, site); break;
        case 4: racedet_access<unsigned>(s, off, store, site); break;
        case 8: racedet_access<unsigned long long>(s, off, store, site); break;
        case 16: racedet_access<racedet_u128>(s, off, store, site); break;
        }
        *g = seq + 1;
    }
}
