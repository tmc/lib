// Package mmaarith implements bit-exact scalar reference arithmetic for NVIDIA
// Blackwell fifth-generation Tensor Core (tcgen05) MMA instructions using pure
// integer arithmetic. No host float32 or float64 operations are used anywhere
// in this package.
//
// # Arithmetic Model
//
// Each dot product follows the shared 25-bit raw-exponent window model derived
// from github.com/sf-tensor/tcgen05 (commit d96b821, MIT License):
//
//  1. Decode every finite input operand as (signed_mantissa, value_exponent,
//     raw_exponent), where raw_exponent is the unbiased encoded exponent
//     (using the minimum normal exponent for subnormals).
//  2. Resolve special values before finite accumulation: any input or scale NaN,
//     infinity times zero, or opposite-signed infinities yield [CanonicalNaN]
//     (0x7fffffff); otherwise infinite contributions yield +/-Inf.
//  3. Determine the shared accumulation window exponent from the maximum raw
//     exponent across nonzero products and nonzero accumulator C, minus 25
//     fractional bits (for BF16, the window raw exponent is clamped below at
//     -133 before subtracting 25).
//  4. Truncate each product and C independently toward zero into signed integer
//     units of 2^quantum_exp, sum those integer units exactly, and convert the
//     final signed integer sum to IEEE float32 by rounding toward zero (truncation
//     of magnitude). An exact zero result is canonicalized to +0 (0x00000000).
//
// # Supported Scope and Non-Applicability
//
// This package implements the 25-bit raw-exponent window paths only:
//
//   - [BF16Dot]: kind::f16 BF16 x BF16 -> F32 (K=16, window raw-exponent floor
//     -133). Callers converting from F32 container words must pre-truncate the
//     low 16 bits (uint16(word >> 16)) before classification; an F32 NaN whose
//     payload lives only in bits 0..15 therefore arrives as BF16 infinity.
//   - [F16Dot]: kind::f16 IEEE FP16 x FP16 -> F32 (K=16, no -133 window floor).
//   - [MXF8Dot]: kind::mxf8f6f4 scale_vec::1X E4M3 x E4M3 with UE8M0 block
//     scales -> F32 (K=32, no -133 window floor). When all 32 products are zero
//     and no NaN/Inf is present, -0 C canonicalizes to +0 and any nonzero finite
//     C is returned verbatim.
//
// The 25-bit raw-exponent window applies ONLY to kind::f16 (BF16/F16) and
// kind::mxf8f6f4 (scale_vec::1X). NEVER reuse this 25-bit window model for
// NVFP4 (UE4M3) or MXF4/MXF4NVF4 (UE8M0) paths, which use wider 39-bit product
// windows, 35-bit scale-floor and C-dominant merge windows, K=4/K=16 group
// reductions, and subnormal group floors.
//
// # Validation Status
//
// This implementation is verified against frozen NVIDIA B200 (sm_100a) hardware
// result words extracted from github.com/sf-tensor/tcgen05 (commit d96b821) in
// testdata/b200_hardware_vectors.json, and cross-checked against sf-tensor
// model predictions in testdata/sftensor_model_vectors.json. Hardware
// validation on NVIDIA GB300 (sm_103a) is pending Lane 6.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package mmaarith
