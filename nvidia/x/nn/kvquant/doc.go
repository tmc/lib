// SPDX-License-Identifier: Apache-2.0

// Package kvquant implements a pure-Go CPU reference for NVFP4 and MXFP4
// KV-cache quantization and single-query decode attention.
//
// The package models the microscaling FP4 numerics used by Blackwell
// block-scaled Tensor Cores without requiring a GPU or cgo:
//
//   - NVFP4: 16-element blocks of E2M1 values with an 8-bit FP8 E4M3 scale.
//   - MXFP4: 32-element blocks of E2M1 values with an 8-bit E8M0 power-of-two scale.
//   - Dual-residual query quantization: represents the query as the sum of two
//     FP4 blocks, quantizing the first term's rounding residual.
//   - Underflow-aware probability scaling: folds a constant factor c = 8 into
//     the online-softmax exponent and selects scale divisor 2 instead of 6 for
//     small probability blocks (max(p) <= tau/c, tau = 21/1024), preventing
//     E4M3 scales from flushing to zero when max(p) < 6*2^-10.
//   - Outlier-aware key quantization: combines static per-channel mean
//     subtraction, normalized Walsh-Hadamard rotation, and per-block scale
//     search (Four-Over-Six for NVFP4, adjacent exponents for MXFP4).
//   - FP64 reference attention ([AttentionFP64]) for evaluating quantization
//     error on CPU.
//
// This package is CPU-only; it does not load a CUDA driver or execute device
// kernels.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package kvquant
