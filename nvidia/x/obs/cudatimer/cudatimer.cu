// cudatimer.cu: probes of the SM timer registers. See package cudatimer.
//
// Every probe reads with one reader per warp (lane 0), so a warp's reads are
// one sequence. Kernels that stamp rows use cudaphase.h (supplied as a
// header by the Go package).

#include "cudaphase.h"

typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ u64 gt64() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}
__device__ __forceinline__ u32 gtlo() {
    u32 v;
    asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(v) :: "memory");
    return v;
}
__device__ __forceinline__ u32 gthi() {
    u32 v;
    asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(v) :: "memory");
    return v;
}
__device__ __forceinline__ u64 sm_clock64() {
    u64 c;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory");
    return c;
}
__device__ __forceinline__ u32 clklo() {
    u32 v;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(v) :: "memory");
    return v;
}
__device__ __forceinline__ u32 clkhi() {
    u32 v;
    asm volatile("mov.u32 %0, %%clock_hi;" : "=r"(v) :: "memory");
    return v;
}
__device__ __forceinline__ u32 laneid() {
    u32 v;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(v));
    return v;
}
__device__ __forceinline__ u32 smid() {
    u32 v;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
    return v;
}
__device__ __forceinline__ void spin(u64 cycles) {
    u64 c0 = sm_clock64();
    while (sm_clock64() - c0 < cycles) {
    }
}
__device__ __forceinline__ u32 reader() {
    return (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
}

// timer_steps: each reader stores n consecutive reads of %globaltimer
// (source 0) or %clock64 (source 1), spinning gap cycles between reads.
extern "C" __global__ void timer_steps(u64 *out, u32 n, u32 source, u32 gap) {
    if (laneid() != 0)
        return;
    u64 *o = out + (u64)reader() * n;
    if (source == 0) {
        for (u32 i = 0; i < n; i++) {
            o[i] = gt64();
            if (gap)
                spin(gap);
        }
    } else {
        for (u32 i = 0; i < n; i++) {
            o[i] = sm_clock64();
            if (gap)
                spin(gap);
        }
    }
}

// Tear modes. Each is its own kernel so its loop holds only its reads.
enum { GT64, GTSplit, GTRetry, GTDelayed, ClockSplit, Clock64 };

template <int M> __device__ __forceinline__ u64 readTimer(u32 delay) {
    if (M == GT64)
        return gt64();
    if (M == GTSplit) {
        u32 lo = gtlo();
        u32 hi = gthi();
        return (u64)hi << 32 | lo;
    }
    if (M == GTRetry) {
        u32 hi, lo, h2;
        do {
            hi = gthi();
            lo = gtlo();
            h2 = gthi();
        } while (hi != h2);
        return (u64)hi << 32 | lo;
    }
    if (M == GTDelayed) {
        u32 lo = gtlo();
        spin(delay);
        u32 hi = gthi();
        return (u64)hi << 32 | lo;
    }
    if (M == ClockSplit) {
        u32 lo = clklo();
        u32 hi = clkhi();
        return (u64)hi << 32 | lo;
    }
    return sm_clock64();
}

// TearWindow is the number of reads kept around the first change of the
// high word: two before it, the read that changed it, and the rest after.
#define TEAR_WINDOW 16
#define TEAR_ROW (8 + TEAR_WINDOW)

// tear reads until cycles SM cycles have passed. Its row holds reads,
// backward steps, whether the high word changed, the first backward pair,
// the largest backward step, smid+1, and the window of reads.
template <int M> __device__ void tear(u64 *rows, u64 cycles, u32 delay) {
    if (laneid() != 0)
        return;
    u64 *row = rows + (u64)reader() * TEAR_ROW;
    u64 *win = row + 8;
    u64 c0 = sm_clock64();
    u64 v = readTimer<M>(delay);
    u32 hi0 = (u32)(v >> 32);
    u64 p1 = v, p2 = v, n = 1, back = 0, fp = 0, fc = 0, maxback = 0;
    u32 kept = 0;
    for (;;) {
        u64 prev = v;
        v = readTimer<M>(delay);
        n++;
        if (v < prev) {
            if (back == 0) {
                fp = prev;
                fc = v;
            }
            back++;
            if (prev - v > maxback)
                maxback = prev - v;
        }
        if (kept == 0 && (u32)(v >> 32) != hi0) {
            win[0] = p2;
            win[1] = prev;
            kept = 2;
        }
        if (kept != 0 && kept < TEAR_WINDOW)
            win[kept++] = v;
        p2 = p1;
        p1 = v;
        if (sm_clock64() - c0 >= cycles)
            break;
    }
    row[0] = n;
    row[1] = back;
    row[2] = kept != 0;
    row[3] = fp;
    row[4] = fc;
    row[5] = maxback;
    row[6] = smid() + 1;
    row[7] = kept;
}

extern "C" __global__ void timer_tear_gt64(u64 *r, u64 c, u32 d) { tear<GT64>(r, c, d); }
extern "C" __global__ void timer_tear_gtsplit(u64 *r, u64 c, u32 d) { tear<GTSplit>(r, c, d); }
extern "C" __global__ void timer_tear_gtretry(u64 *r, u64 c, u32 d) { tear<GTRetry>(r, c, d); }
extern "C" __global__ void timer_tear_gtdelayed(u64 *r, u64 c, u32 d) { tear<GTDelayed>(r, c, d); }
extern "C" __global__ void timer_tear_clocksplit(u64 *r, u64 c, u32 d) { tear<ClockSplit>(r, c, d); }
extern "C" __global__ void timer_tear_clock64(u64 *r, u64 c, u32 d) { tear<Clock64>(r, c, d); }

// timer_rate runs for ns nanoseconds of %globaltimer. Thread 0 of each
// block stamps its row in cudaphase layout: slot 0 and 3 cycles, 8 and 9
// globaltimer, 10 and 11 smid+1. With load set every thread runs an FFMA
// chain; otherwise only warp 0 spins on the timer. Thread 0 of block 0
// also stores up to nseries (cycles, globaltimer) pairs, one per period ns.
extern "C" __global__ void timer_rate(u64 *rows, u64 *series, u32 nseries, u64 period, u64 ns, u32 load, float *sink) {
    if (!load && threadIdx.x >= 32)
        return;
    bool stamp = threadIdx.x == 0;
    bool sample = stamp && blockIdx.x == 0;
    u64 c0 = sm_clock64(), t0 = gt64();
    u32 s0 = smid();
    CUDAPHASE_MARK(rows, 0, c0);
    CUDAPHASE_MARK(rows, 8, t0);
    CUDAPHASE_MARK(rows, 10, s0 + 1);
    u64 next = t0, t = t0;
    u32 k = 0;
    float a = threadIdx.x, b = 1.0001f, c = 0.9999f;
    for (;;) {
        if (load) {
#pragma unroll
            for (int i = 0; i < 256; i++)
                a = a * b + c;
        }
        u64 cy = sm_clock64();
        t = gt64();
        if (sample && t >= next && k < nseries) {
            series[2 * k] = cy;
            series[2 * k + 1] = t;
            k++;
            next += period;
        }
        if (t - t0 >= ns)
            break;
    }
    u64 c1 = sm_clock64(), t1 = gt64();
    CUDAPHASE_MARK(rows, 3, c1);
    CUDAPHASE_MARK(rows, 9, t1);
    CUDAPHASE_MARK(rows, 11, smid() + 1);
    if (a == 12345.0f)
        sink[0] = a;
}

// Spins give up after this many cycles (about 2 s at 3 GHz) and set err.
#define SPIN_LIMIT (6ull << 30)

// timer_release: lane 0 of warps 0 and 1 of each block read %globaltimer
// once per release. Warp 0 checks the block in with an atomic; the last
// to arrive sets flag. Block late waits lateCycles before reading. Each
// release writes a row of four values per block: warp 0's read, warp 1's
// read, smid+1, and 1 if this block released.
extern "C" __global__ void timer_release(u64 *out, u32 *arrive, u32 *flag, u32 iters, u32 late, u64 lateCycles, u32 *err) {
    u32 warp = threadIdx.x >> 5;
    if (laneid() != 0 || warp > 1)
        return;
    volatile u32 *f = flag;
    for (u32 i = 0; i < iters; i++) {
        u32 released = 0;
        if (warp == 0 && atomicAdd(arrive, 1) == (i + 1) * gridDim.x - 1) {
            __threadfence();
            *f = i + 1;
            released = 1;
        }
        u64 c0 = sm_clock64();
        while (*f < i + 1) {
            if (sm_clock64() - c0 > SPIN_LIMIT) {
                atomicOr(err, 1);
                return;
            }
        }
        if (blockIdx.x == late)
            spin(lateCycles);
        u64 t = gt64();
        u64 *o = out + ((u64)i * gridDim.x + blockIdx.x) * 4;
        o[warp] = t;
        if (warp == 0) {
            o[2] = smid() + 1;
            o[3] = released;
        }
    }
}

// timer_pingpong: block 0 exchanges rounds messages with each other block
// in turn. Block 0 reads t1, posts it, waits for the reply and reads t3;
// the peer reads t2 on receipt and replies. A message is round+1 in the
// top 16 bits over the low 48 bits of the time read before sending it,
// so a send cannot be issued before its timer read. Peer slow waits
// slowCycles between t2 and its reply. Each (block, round) row holds
// t1, t2, t3 and the peer's smid+1; row (0, 0) holds block 0's smid+1.
extern "C" __global__ void timer_pingpong(u64 *rows, u64 *mail, u32 rounds, u32 slow, u64 slowCycles, u32 *err) {
    if (threadIdx.x != 0)
        return;
    const u64 low = (1ull << 48) - 1;
    if (blockIdx.x == 0) {
        rows[3] = smid() + 1;
        for (u32 k = 1; k < gridDim.x; k++) {
            volatile u64 *ping = mail + 2 * k;
            volatile u64 *pong = ping + 1;
            for (u32 r = 0; r < rounds; r++) {
                u64 tag = (u64)(r + 1) << 48;
                u64 t1 = gt64();
                *ping = tag | (t1 & low);
                u64 c0 = sm_clock64();
                while ((*pong & ~low) != tag) {
                    if (sm_clock64() - c0 > SPIN_LIMIT) {
                        atomicOr(err, 2);
                        return;
                    }
                }
                u64 t3 = gt64();
                u64 *o = rows + ((u64)k * rounds + r) * 4;
                o[0] = t1;
                o[2] = t3;
            }
        }
        return;
    }
    u32 k = blockIdx.x;
    volatile u64 *ping = mail + 2 * k;
    volatile u64 *pong = ping + 1;
    u64 c0 = sm_clock64();
    for (u32 r = 0; r < rounds; r++) {
        u64 tag = (u64)(r + 1) << 48;
        while ((*ping & ~low) != tag) {
            if (sm_clock64() - c0 > 4 * SPIN_LIMIT) {
                atomicOr(err, 4);
                return;
            }
        }
        u64 t2 = gt64();
        if (k == slow)
            spin(slowCycles);
        *pong = tag | (t2 & low);
        u64 *o = rows + ((u64)k * rounds + r) * 4;
        o[1] = t2;
        o[3] = smid() + 1;
    }
}
