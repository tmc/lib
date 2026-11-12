// Kernels of the kernelrankdevice suite.
//
// Every kernel takes a pair of cells, stamps, as its last parameter.
// Thread 0 of each block reads %globaltimer on entry and again once the
// whole block has finished, and folds the readings into the pair: after
// a launch stamps[0] is the earliest entry and stamps[1] the latest
// exit, in device nanoseconds. The host presets the pair to {~0, 0}.

#define NOW(t) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t))

#define ENTER(stamps)                             \
    do {                                          \
        if (threadIdx.x == 0) {                   \
            unsigned long long t_;                \
            NOW(t_);                              \
            atomicMin(&(stamps)[0], t_);          \
        }                                         \
    } while (0)

#define LEAVE(stamps)                             \
    do {                                          \
        __syncthreads();                          \
        if (threadIdx.x == 0) {                   \
            unsigned long long t_;                \
            NOW(t_);                              \
            atomicMax(&(stamps)[1], t_);          \
        }                                         \
    } while (0)

// stream makes passes sweeps over n elements: c[i] = a[i]*s + b[i] + pass,
// followed by reps dependent multiply-adds that leave the value unchanged
// when one is 1 and zero is 0. The grid strides over the arrays.
extern "C" __global__ void stream(const float *a, const float *b, float *c, unsigned long long n,
                                  int passes, int reps, float s, float one, float zero,
                                  unsigned long long *stamps)
{
    ENTER(stamps);
    unsigned long long first = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (int p = 0; p < passes; p++) {
        for (unsigned long long i = first; i < n; i += step) {
            float x = a[i] * s + b[i] + (float)p;
            for (int r = 0; r < reps; r++)
                x = x * one + zero;
            c[i] = x;
        }
    }
    LEAVE(stamps);
}

// spread divides chunks chunks of blockDim.x elements evenly over the
// grid. Each thread loads one element of each of its block's chunks, runs
// 4*reps dependent multiply-adds on it and sums the results.
extern "C" __global__ void spread(const float *src, float *out, int chunks, int reps, float one,
                                  float zero, unsigned long long *stamps)
{
    ENTER(stamps);
    int per = chunks / gridDim.x;
    float acc = 0;
    for (int k = 0; k < per; k++) {
        float x = src[((unsigned long long)blockIdx.x * per + k) * blockDim.x + threadIdx.x];
        for (int r = 0; r < reps; r++) {
            x = x * one + zero;
            x = x * one + zero;
            x = x * one + zero;
            x = x * one + zero;
        }
        acc += x;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
    LEAVE(stamps);
}

// gather makes iters loads per thread. The 32 lanes of a warp load one
// 128-byte line together, at a hashed line index below lines.
extern "C" __global__ void gather(const float *src, float *out, unsigned int lines, int iters,
                                  float one, unsigned long long *stamps)
{
    ENTER(stamps);
    unsigned int thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int warp = thread / 32, lane = thread % 32;
    float acc = 0;
    for (int it = 0; it < iters; it++) {
        unsigned int h = warp * 2654435761u + (unsigned int)it * 40503u;
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        acc += src[(unsigned long long)(h % lines) * 32 + lane] * one;
    }
    out[thread] = acc;
    LEAVE(stamps);
}

// gemv computes y = W x, one row per thread, with W stored by column.
// UNROLL is replaced by the unroll factor before compilation.
extern "C" __global__ void gemv(const float *w, const float *x, float *y, int rows, int k,
                                unsigned long long *stamps)
{
    ENTER(stamps);
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        float acc = 0;
#pragma unroll UNROLL
        for (int j = 0; j < k; j++)
            acc += w[(unsigned long long)j * rows + row] * x[j];
        y[row] = acc;
    }
    LEAVE(stamps);
}
