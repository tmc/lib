// Standalone CUDA harness for the native CLC launch qualification.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <set>
#include <utility>
#include <vector>

constexpr int tiles = 1024;
constexpr int threads = 128;
constexpr int shared_bytes = 96 * 1024;

static void check(cudaError_t result, const char *op) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(result));
        std::exit(1);
    }
}
#define CUDA(expr) check((expr), #expr)

struct CTA {
    unsigned long long start, finish;
    unsigned sm, done;
};

__device__ unsigned long long global_time() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ void cancel_next(uint4 *response, unsigned long long *bar) {
    const auto dst = (unsigned)__cvta_generic_to_shared(response);
    const auto mbar = (unsigned)__cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%1], 16;\n\t"
                 "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes."
                 "b128 [%0], [%1];" ::"r"(dst),
                 "r"(mbar)
                 : "memory");
}

__device__ int canceled_tile(const uint4 *result, unsigned long long *bar, unsigned phase) {
    const unsigned mbar = __cvta_generic_to_shared(bar);
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p;\n\t"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                     "selp.u32 %0, 1, 0, p; }"
                     : "=r"(ready)
                     : "r"(mbar), "r"(phase)
                     : "memory");
    } while (!ready);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    uint4 r = *result;
    unsigned long long lo = ((unsigned long long)r.y << 32) | r.x;
    unsigned long long hi = ((unsigned long long)r.w << 32) | r.z;
    int tile;
    asm volatile("{ .reg .pred p; .reg .b128 r;\n\t"
                 "mov.b128 r, {%1, %2};\n\t"
                 "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, r;\n\t"
                 "mov.s32 %0, -1;\n\t"
                 "@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %0, r; }"
                 : "=r"(tile)
                 : "l"(lo), "l"(hi));
    // Order this response read before the next async write to the slot.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    return tile;
}

template <bool Steal>
__global__ __launch_bounds__(threads, 1) void clc_tile(unsigned *out, unsigned *visits,
                                                       CTA *stats) {
    __shared__ uint4 response;
    __shared__ unsigned long long bar;
    __shared__ int next;
    __shared__ unsigned sum[threads];
    const int lane = threadIdx.x;
    int tile = blockIdx.x;
    unsigned phase = 0, sm = 0, done = 0;
    unsigned long long start = 0;
    if (lane == 0) {
        start = global_time();
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        if (Steal) {
            unsigned ptr = __cvta_generic_to_shared(&bar);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(ptr) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
    }
    for (;;) {
        if (Steal && lane == 0)
            cancel_next(&response, &bar);
        // Integer dot products yield exact results across launch schedules.
        // Vary the number of terms by tile to expose the wave tail.
        unsigned value = 0;
        for (unsigned k = 0; k < 128u + (tile & 31u) * 64u; ++k) {
            unsigned a = (k ^ (lane * 13u + tile)) & 255u;
            unsigned b = ((k >> 3) + tile * 17u + lane) & 255u;
            value += a * b;
        }
        sum[lane] = value;
        __syncthreads();
        for (int stride = threads / 2; stride; stride /= 2) {
            if (lane < stride)
                sum[lane] += sum[lane + stride];
            __syncthreads();
        }
        if (lane == 0) {
            atomicAdd(visits + tile, 1);
            out[tile] = sum[0];
            ++done;
            if (Steal)
                next = canceled_tile(&response, &bar, phase);
        }
        if (!Steal)
            break;
        __syncthreads();
        tile = next;
        // All lanes must read next before thread zero can overwrite it.
        __syncthreads();
        if (tile < 0)
            break;
        if (tile >= tiles)
            asm volatile("trap;");
        phase ^= 1;
    }
    if (lane == 0)
        stats[blockIdx.x] = {start, global_time(), sm, done};
}

struct Arm {
    std::vector<unsigned> output;
    int missing, duplicate, active, sm_count, peak, stolen;
    double ms, tail_us;
};

static Arm run(int arm, unsigned *out, unsigned *visits, CTA *stats, cudaEvent_t begin,
               cudaEvent_t end) {
    CUDA(cudaMemset(out, 0, tiles * sizeof(*out)));
    CUDA(cudaMemset(visits, 0, tiles * sizeof(*visits)));
    CUDA(cudaMemset(stats, 0, tiles * sizeof(*stats)));
    CUDA(cudaEventRecord(begin));
    if (arm == 1)
        clc_tile<true><<<tiles, threads, shared_bytes>>>(out, visits, stats);
    else
        clc_tile<false><<<arm == 0 ? 4 : tiles, threads, shared_bytes>>>(out, visits, stats);
    CUDA(cudaGetLastError());
    CUDA(cudaEventRecord(end));
    CUDA(cudaEventSynchronize(end));
    float ms;
    CUDA(cudaEventElapsedTime(&ms, begin, end));
    Arm result{};
    result.ms = ms;
    result.output.resize(tiles);
    std::vector<unsigned> counts(tiles);
    std::vector<CTA> physical(tiles);
    CUDA(cudaMemcpy(result.output.data(), out, tiles * sizeof(*out), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(counts.data(), visits, tiles * sizeof(*visits), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(physical.data(), stats, tiles * sizeof(*stats), cudaMemcpyDeviceToHost));
    for (unsigned n : counts) {
        result.missing += n == 0;
        result.duplicate += n > 1;
    }
    unsigned long long first = ~0ull, last = 0;
    std::set<unsigned> sms;
    std::vector<std::pair<unsigned long long, int>> changes;
    for (const CTA &cta : physical) {
        if (!cta.done)
            continue;
        if (cta.start >= cta.finish)
            std::exit(1);
        ++result.active;
        result.stolen += cta.done - 1;
        sms.insert(cta.sm);
        first = std::min(first, cta.finish);
        last = std::max(last, cta.finish);
        changes.emplace_back(cta.start, 1);
        changes.emplace_back(cta.finish, -1);
    }
    std::sort(changes.begin(), changes.end());
    int concurrent = 0;
    for (auto change : changes) {
        concurrent += change.second;
        result.peak = std::max(result.peak, concurrent);
    }
    result.sm_count = sms.size();
    if (result.active)
        result.tail_us = (last - first) / 1000.0;
    return result;
}

int main() {
    CUDA(cudaSetDevice(0));
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop, 0));
    int driver, runtime;
    CUDA(cudaDriverGetVersion(&driver));
    CUDA(cudaRuntimeGetVersion(&runtime));
    std::printf("gpu=%s sm=%d.%d sms=%d driver_api=%d runtime=%d\n", prop.name, prop.major,
                prop.minor, prop.multiProcessorCount, driver, runtime);
    if (prop.major != 10 || prop.minor != 3) {
        std::fprintf(stderr, "CLC gate requires SM 10.3\n");
        return 1;
    }
    CUDA(cudaFuncSetAttribute(clc_tile<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes));
    CUDA(cudaFuncSetAttribute(clc_tile<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              shared_bytes));
    unsigned *out, *visits;
    CTA *stats;
    CUDA(cudaMalloc(&out, tiles * sizeof(*out)));
    CUDA(cudaMalloc(&visits, tiles * sizeof(*visits)));
    CUDA(cudaMalloc(&stats, tiles * sizeof(*stats)));
    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));

    std::vector<double> times[3], tails[3];
    constexpr const char *names[] = {"A-truncated", "B-clc", "C-plain"};
    for (int round = 0; round < 10; ++round) {
        Arm results[3];
        for (int i = 0; i < 3; ++i) {
            int a = (i + round) % 3;
            results[a] = run(a, out, visits, stats, begin, end);
            const Arm &r = results[a];
            std::printf("arm=%s round=%d warmup=%d ms=%.6f tail_us=%.3f physical_ctas=%d "
                        "peak_ctas=%d sms=%d stolen=%d missed=%d duplicated=%d\n",
                        names[a], round, round == 0, r.ms, r.tail_us, r.active, r.peak, r.sm_count,
                        r.stolen, r.missing, r.duplicate);
            if (round) {
                times[a].push_back(r.ms);
                tails[a].push_back(r.tail_us);
            }
        }
        const Arm &a = results[0], &b = results[1], &c = results[2];
        if (a.missing != tiles - 4 || a.duplicate || a.active != 4 || a.stolen || b.missing ||
            b.duplicate || b.active <= 4 || b.peak <= 4 || b.stolen == 0 ||
            b.active + b.stolen != tiles || c.missing || c.duplicate || c.stolen ||
            c.active != tiles || b.output != c.output ||
            !std::equal(a.output.begin(), a.output.begin() + 4, c.output.begin())) {
            std::fprintf(stderr, "CLC coverage, scheduling or output check failed\n");
            return 1;
        }
    }
    for (int a = 0; a < 3; ++a) {
        std::sort(times[a].begin(), times[a].end());
        std::sort(tails[a].begin(), tails[a].end());
        std::printf("summary arm=%s n=9 median_ms=%.6f median_tail_us=%.3f\n", names[a],
                    times[a][4], tails[a][4]);
    }
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(out));
    CUDA(cudaFree(visits));
    CUDA(cudaFree(stats));
    std::puts("CLC native exact-once and output parity PASS");
}
