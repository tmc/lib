// Litmus kernels for racedet's instrumentation and device tests: each
// seeded race has a fixed twin that differs only by __syncthreads.
// Volatile shared memory keeps the compiler from deleting stores no
// thread reads. Launch each with one CTA of 64 threads, or two CTAs for
// the _cta1 kernels.
//
// litmus.sm_121a.ptx is this file compiled by the go:generate line in
// ../instrument.go.

// smem returns p's shared address. It is not
// __cvta_generic_to_shared, whose internal-linkage name in the debug
// info hashes the source file's absolute path.
__device__ __forceinline__ unsigned smem(const void* p) {
    unsigned a;
    asm("{ .reg .u64 g; cvta.to.shared.u64 g, %1; cvt.u32.u64 %0, g; }" : "=r"(a) : "l"(p));
    return a;
}

extern "C" {

// Thread 0 and thread 32 write the same word.
__global__ void waw(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[3] = 1;
    if (t == 32) v[3] = 2;
    out[t] = t;
}

__global__ void waw_fixed(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[3] = 1;
    __syncthreads();
    if (t == 32) v[3] = 2;
    out[t] = t;
}

// Thread 0 writes a word thread 32 reads.
__global__ void raw(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[3] = 7;
    unsigned x = 0;
    if (t == 32) x = v[3];
    out[t] = x;
}

__global__ void raw_fixed(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[3] = 7;
    __syncthreads();
    unsigned x = 0;
    if (t == 32) x = v[3];
    out[t] = x;
}

// Every thread writes its own word, then reads its neighbour's.
__global__ void neighbour(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    v[t] = t * 3;
    out[t] = v[(t + 1) & 63];
}

__global__ void neighbour_fixed(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    v[t] = t * 3;
    __syncthreads();
    out[t] = v[(t + 1) & 63];
}

// Each thread stores 16 bytes; thread 33 reads thread 1's in the seeded
// kernel.
__global__ void vec4(unsigned* out) {
    __shared__ uint4 s[64];
    const unsigned t = threadIdx.x;
    const unsigned a = smem(&s[t]);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(t), "r"(t + 1), "r"(t + 2), "r"(t + 3) : "memory");
    unsigned x = 0;
    if (t == 33) x = reinterpret_cast<volatile unsigned*>(s)[4 * 1 + 2];
    out[t] = x;
}

__global__ void vec4_fixed(unsigned* out) {
    __shared__ uint4 s[64];
    const unsigned t = threadIdx.x;
    const unsigned a = smem(&s[t]);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(t), "r"(t + 1), "r"(t + 2), "r"(t + 3) : "memory");
    __syncthreads();
    unsigned x = 0;
    if (t == 33) x = reinterpret_cast<volatile unsigned*>(s)[4 * 1 + 2];
    out[t] = x;
}

// Only CTA 1 races; CTA 0 writes the same offset of its own shared
// memory, which is no race.
__global__ void waw_cta1(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[5] = blockIdx.x;
    if (blockIdx.x == 1 && t == 40) v[5] = 9;
    out[blockIdx.x * blockDim.x + t] = t;
}

__global__ void waw_cta1_fixed(unsigned* out) {
    __shared__ unsigned s[64];
    volatile unsigned* v = s;
    const unsigned t = threadIdx.x;
    if (t == 0) v[5] = blockIdx.x;
    __syncthreads();
    if (blockIdx.x == 1 && t == 40) v[5] = 9;
    out[blockIdx.x * blockDim.x + t] = t;
}

// Two lanes of warp 0 write the same byte.
__global__ void warp(unsigned* out) {
    __shared__ unsigned char s[64];
    volatile unsigned char* v = s;
    const unsigned t = threadIdx.x;
    if (t == 1 || t == 2) v[9] = (unsigned char)t;
    out[t] = t;
}

__global__ void warp_fixed(unsigned* out) {
    __shared__ unsigned char s[64];
    volatile unsigned char* v = s;
    const unsigned t = threadIdx.x;
    if (t == 1) v[9] = 1;
    __syncthreads();
    if (t == 2) v[9] = 2;
    out[t] = t;
}

}
