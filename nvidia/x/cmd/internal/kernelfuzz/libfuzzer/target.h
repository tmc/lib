#ifndef NVIDIA_KERNELFUZZ_LIBFUZZER_TARGET_H
#define NVIDIA_KERNELFUZZ_LIBFUZZER_TARGET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Target IDs compiled into target.o via -DKF_TARGET=...
#define KF_TARGET_K3 1
#define KF_TARGET_K1 2

// kf_target_mode returns the active target (KF_TARGET_K3 or KF_TARGET_K1).
int kf_target_mode(void);

// kf_target_fixed returns 1 when compiled with -DKERNEL_FIXED=1, else 0.
int kf_target_fixed(void);

// kf_run_k3 executes k3_ragged_tile on exact-size heap allocations of n floats
// so ASan detects 1-element out-of-bounds reads and writes on ragged shapes.
// Returns 0 on success.
int kf_run_k3(const float* in_x, float* out_y, int n, int tile, float scale);

// kf_run_k1 executes k1_grid_reset on detsched's deterministic fiber engine
// under ASan+UBSan with L2 conflict-pair coverage registered in libFuzzer.
// Returns the eg_det_status code (0 = EG_DET_STATUS_OK).
uint32_t kf_run_k1(const float* in_x, float* out_y,
                   int grid_x, int block_x, int per_block, float eps,
                   const uint8_t* sched_tape, size_t sched_len,
                   uint64_t* out_schedule_hash, uint32_t* out_hazards);

#ifdef __cplusplus
}
#endif

#endif  // NVIDIA_KERNELFUZZ_LIBFUZZER_TARGET_H
