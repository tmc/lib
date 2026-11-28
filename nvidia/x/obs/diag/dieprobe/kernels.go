package dieprobe

const kernels = `
extern "C" __global__ __launch_bounds__(128, 1)
void topology(unsigned *out) {
    if (threadIdx.x != 0) return;
    unsigned sm, domain = 0;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
#ifdef DIEPROBE_DOMAINS
    domain = cudamega_locality_domain_id();
#endif
    out[2 * blockIdx.x] = sm;
    out[2 * blockIdx.x + 1] = domain;
}

__device__ unsigned long long ticks() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

extern "C" __global__ void init_ring(unsigned *p, unsigned n) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[8 * i] = (i + 4099u) & (n - 1u);
}

extern "C" __global__ void chase(const unsigned *p, unsigned n, unsigned long long *out) {
    unsigned index = 0;
    unsigned steps = n > 4096 ? n : 4096;
    unsigned long long begin = ticks();
    for (unsigned i = 0; i < steps; i++) {
        const unsigned *addr = p + 8 * index;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(index) : "l"(addr) : "memory");
    }
    out[0] = ticks() - begin;
    out[1] = index;
}

extern "C" __global__ void write_latency(unsigned *p, unsigned n, unsigned long long *out) {
    unsigned long long begin = ticks();
    for (unsigned i = 0; i < (n > 4096 ? n : 4096); i++) {
        unsigned *addr = p + 8 * ((i * 4099u) & (n - 1u));
        asm volatile("st.global.wb.u32 [%0], %1; membar.gl;" :: "l"(addr), "r"(i) : "memory");
    }
    out[0] = ticks() - begin;
}

extern "C" __global__ void stream_read(const unsigned *p, unsigned n, unsigned long long *out) {
    unsigned v = 0;
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned i = id; i < n; i += gridDim.x * blockDim.x) {
        unsigned x;
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(x) : "l"(p+i) : "memory");
        v ^= x;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

extern "C" __global__ void stream_write(unsigned *p, unsigned n, unsigned long long *out) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    for (unsigned i = id; i < n; i += gridDim.x * blockDim.x) p[i] = i;
}

extern "C" __global__ void collective(unsigned *p, unsigned n, unsigned long long *out) {
    unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned v = p[1 + id % (n - 1)];
    for (unsigned i = 0; i < 4096; i++) {
        v += __shfl_xor_sync(0xffffffffu, v ^ i, 1);
    }
    out[id] = v;
    if (threadIdx.x == 0) atomicAdd(p, v);
}
`
