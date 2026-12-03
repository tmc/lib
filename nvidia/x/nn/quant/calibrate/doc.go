// SPDX-License-Identifier: Apache-2.0

// Package calibrate implements post-training NVFP4 and INT4 weight and activation
// calibration, NVIDIA ModelOpt safetensors export, exact float64 teacher-forced
// perplexity and KL-divergence evaluation, and VRAM/latency reporting.
//
// Calibration supports four methods selected by [Method]:
//
//   - [MethodAbsMax]: block or group maximum scaling (baseline).
//   - [MethodMSE]: Four-Over-Six (4/6) and clip-ratio grid search minimizing
//     per-block reconstruction error (or activation-weighted error when
//     [ActStats] is supplied).
//   - [MethodAWQ]: activation-aware per-channel scaling s_j = rms(x_j)^alpha
//     grid-searched over alpha in [0, 1] to minimize output error.
//   - [MethodSmoothQuant]: per-channel outlier migration
//     s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha) for W4A16 and W4A4 paths.
//
// Output formats are selected by [Format]: [FormatNVFP4] produces two-level
// E2M1 + unsigned FP8 E4M3 per-16 block scale + FP32 tensor scale weights
// compatible with [quant.NVFP4Weight] and [ckpt.ReadNVFP4Linear]; [FormatINT4]
// produces symmetric signed 4-bit group-wise weights ([INT4Weight]).
//
// # Evidence Discipline
//
// Analytical VRAM summaries are labeled [EvidenceDerived]. On a host without a
// native GPU run, [UnmeasuredLatency] reports [EvidenceUnmeasured] and
// [HardwareLatencyStatus] wraps [cuda.ErrHardwarePending]. Only an env-gated
// GPU execution under gpu-lock produces [EvidenceMeasured] device timings.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package calibrate
