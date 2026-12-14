// Package ptxlib provides tested, zero-header CUDA C++ / inline PTX building
// blocks and explicit NVRTC compiler presets for NVIDIA Blackwell GPUs.
//
// This package is experimental and outside the compatibility promise.
//
// Each [Snippet] targets a specific SASS anti-pattern observed during
// sm_121a kernel forensics:
//
//   - [FastMath]: fast_rcp_ftz, fast_exp2_ftz, fast_sigmoid_f32, and
//     fast_sigmoid_bf16x2 (emits MUFU.RCP / MUFU.EX2 with 0 CALL.REL.NOINC).
//   - [StMatrix]: stmatrix_m8n8_x4 and stmatrix_m8n8_x4_trans (emits
//     STSM.16.MT88.4 instead of 64 scalar STS.U16 stores).
//   - [RedGlobalVec]: red_global_v2_f32_add and red_global_v4_f32_add (emits
//     REDG.E.ADD.F32x2 / REDG.E.ADD.F32x4 instead of scalar REDG.F32 atomics).
//   - [CPAsyncPipeline]: cp_async_cg_16, cp_async_commit_group, and
//     cp_async_wait_group<N> / PTXLIB_CP_ASYNC_WAIT_GROUP(N) for pipelined
//     stage overlap without full DEPBAR.LE 0 drains.
//   - [TMABulkCopy]: mbarrier helpers and tma_1d_bulk_copy guarded by
//     __CUDA_ARCH__ >= 1200 (emits UBLKCP.S.G).
//   - [MXFP8QMMA]: cvt_f32x2_to_e4m3x2 and mxfp8_qmma_sf_16832 guarded by
//     __CUDA_ARCH__ >= 1200 (emits QMMA.SF.16832).
//
// Compile-flag presets ([FastMathPreset] and [IEEEExactPreset]) make math
// precision explicit so hot kernels never silently inherit software IEEE-754
// division slowpaths.
//
// Usage:
//
//	src := ptxlib.Compose(ptxlib.FastMath(), ptxlib.StMatrix()) + myKernel
//	flags := ptxlib.FastMathPreset("sm_121a").WithMaxRegs(128).Flags()
package ptxlib
