//go:build ignore

// Route C libFuzzer target compiled separately by Homebrew LLVM clang++ with:
//   -std=c++20 -O1 -g -fsanitize=fuzzer-no-link,address,undefined
//   -fno-sanitize-recover=undefined -fno-omit-frame-pointer
//   -I.../nvidia/x/nn/hostemu -DKF_TARGET=KF_TARGET_K3|KF_TARGET_K1
//   -DKERNEL_FIXED=0|1
//
// The //go:build ignore line keeps go build / cgo from compiling this file
// with the default host compiler; build.sh compiles target.cc into target.o
// and links it with the Go c-archive harness.a.

#define EG_DET_LIBFUZZER 1
#include "detsched.h"
#include "target.h"

#include <cstdlib>
#include <cstring>

#ifndef KF_TARGET
#define KF_TARGET KF_TARGET_K3
#endif

#ifndef KERNEL_FIXED
#define KERNEL_FIXED 0
#endif

#if KF_TARGET == KF_TARGET_K3

// K3: ragged-tile scale (tile=32). Buggy variant omits the tail bounds check
// `if (idx < n)`, causing an exact-size heap buffer overflow on ragged n.
static __global__ void k3_ragged_tile(const float* x, float* y, int n, float scale) {
    const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
#if KERNEL_FIXED
    if (idx < n) {
        y[idx] = x[idx] * scale;
    }
#else
    (void)n;
    y[idx] = x[idx] * scale;
#endif
}

#elif KF_TARGET == KF_TARGET_K1

// K1: two-phase FP32 RMS-norm grid reduction matching kernelfuzz.K1GridResetSrc.
// With KERNEL_FIXED=0, block 0 zeroes *acc before the closing grid.sync() while
// peer blocks may still read *acc. With KERNEL_FIXED=1, the reset happens after
// the closing grid.sync().
static __global__ void k1_grid_reset(const float* x, float* y, float* acc, int per_block, float eps) {
    auto grid = cooperative_groups::this_grid();
    CUDAHOSTEMU_SHARED(float, s_part, [1]);
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const int total_n = static_cast<int>(gridDim.x) * per_block;
    const float* xs = x + static_cast<size_t>(b) * static_cast<size_t>(per_block);
    float* ys = y + static_cast<size_t>(b) * static_cast<size_t>(per_block);

    if (t == 0) {
        s_part[0] = 0.0f;
    }
    __syncthreads();
    float local_sq = 0.0f;
    for (int i = t; i < per_block; i += static_cast<int>(blockDim.x)) {
        float v = xs[i];
        local_sq += v * v;
    }
    atomicAdd(&s_part[0], local_sq);
    __syncthreads();
    if (t == 0) {
        atomicAdd(acc, s_part[0]);
    }
    grid.sync();

    float sum_sq = __ldcg(acc);
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(total_n) + eps);
    for (int i = t; i < per_block; i += static_cast<int>(blockDim.x)) {
        ys[i] = xs[i] * inv_rms;
    }
    __syncthreads();
#if !KERNEL_FIXED
    if (b == 0 && t == 0) {
        eg_det_store(acc, 0.0f);
    }
#endif
    grid.sync();
#if KERNEL_FIXED
    if (b == 0 && t == 0) {
        eg_det_store(acc, 0.0f);
    }
#endif
}

#else
#error "KF_TARGET must be KF_TARGET_K3 or KF_TARGET_K1"
#endif

extern "C" int kf_target_mode(void) {
    return KF_TARGET;
}

extern "C" int kf_target_fixed(void) {
    return KERNEL_FIXED ? 1 : 0;
}

extern "C" int kf_run_k3(const float* in_x, float* out_y, int n, int tile, float scale) {
#if KF_TARGET == KF_TARGET_K3
    if (!in_x || !out_y || n <= 0 || tile <= 0) {
        return -1;
    }
    const size_t nbytes = static_cast<size_t>(n) * sizeof(float);
    // Exact-size heap allocations per call so ASan redzones immediately catch
    // any 1-element out-of-bounds read or write on ragged tile tails.
    float* dx = static_cast<float*>(std::malloc(nbytes));
    float* dy = static_cast<float*>(std::malloc(nbytes));
    if (!dx || !dy) {
        std::free(dx);
        std::free(dy);
        return -2;
    }
    std::memcpy(dx, in_x, nbytes);
    std::memset(dy, 0xff, nbytes);

    const int grid_x = (n + tile - 1) / tile;
    gridDim = dim3(static_cast<unsigned>(grid_x), 1u, 1u);
    blockDim = dim3(static_cast<unsigned>(tile), 1u, 1u);
    for (int b = 0; b < grid_x; ++b) {
        blockIdx = dim3(static_cast<unsigned>(b), 0u, 0u);
        for (int t = 0; t < tile; ++t) {
            threadIdx = dim3(static_cast<unsigned>(t), 0u, 0u);
            k3_ragged_tile(dx, dy, n, scale);
        }
    }

    std::memcpy(out_y, dy, nbytes);
    std::free(dx);
    std::free(dy);
    return 0;
#else
    (void)in_x;
    (void)out_y;
    (void)n;
    (void)tile;
    (void)scale;
    return -1;
#endif
}

extern "C" uint32_t kf_run_k1(const float* in_x, float* out_y,
                              int grid_x, int block_x, int per_block, float eps,
                              const uint8_t* sched_tape, size_t sched_len,
                              uint64_t* out_schedule_hash, uint32_t* out_hazards) {
#if KF_TARGET == KF_TARGET_K1
    if (!in_x || !out_y || grid_x <= 0 || block_x <= 0 || per_block <= 0) {
        return EG_DET_STATUS_INVALID;
    }
    const size_t total_n = static_cast<size_t>(grid_x) * static_cast<size_t>(per_block);
    const size_t nbytes = total_n * sizeof(float);

    float* dx = static_cast<float*>(std::malloc(nbytes));
    float* dy = static_cast<float*>(std::malloc(nbytes));
    float* dacc = static_cast<float*>(std::malloc(sizeof(float)));
    if (!dx || !dy || !dacc) {
        std::free(dx);
        std::free(dy);
        std::free(dacc);
        return EG_DET_STATUS_INVALID;
    }
    std::memcpy(dx, in_x, nbytes);
    std::memset(dy, 0xff, nbytes);
    *dacc = 0.0f;

    static eg_det_runtime rt;
    rt.sm_count = static_cast<unsigned>(grid_x > 48 ? grid_x : 48);
    rt.blocks_per_sm = 1u;
    rt.shared_bytes = 0;
    rt.max_steps = 200000u;
    rt.record_l2 = true;
    rt.tape.reset_tape(sched_tape, sched_len);

    const eg_det_status st = eg_det_run_launch(
        rt,
        dim3(static_cast<unsigned>(grid_x), 1u, 1u),
        dim3(static_cast<unsigned>(block_x), 1u, 1u),
        [&] { k1_grid_reset(dx, dy, dacc, per_block, eps); });

    std::memcpy(out_y, dy, nbytes);
    if (out_schedule_hash) {
        *out_schedule_hash = rt.schedule_hash;
    }
    if (out_hazards) {
        *out_hazards = static_cast<uint32_t>(rt.hazards.size());
    }

    std::free(dx);
    std::free(dy);
    std::free(dacc);
    return static_cast<uint32_t>(st);
#else
    (void)in_x;
    (void)out_y;
    (void)grid_x;
    (void)block_x;
    (void)per_block;
    (void)eps;
    (void)sched_tape;
    (void)sched_len;
    (void)out_schedule_hash;
    (void)out_hazards;
    return EG_DET_STATUS_INVALID;
#endif
}
