// Package mmaarith models NVIDIA Blackwell tcgen05 dot and accumulator
// arithmetic with integers. The dot functions accept and return raw bit
// patterns. The GEMM schedule functions apply those steps in kernel order
// and reduce Split-K partials in FP32 round-to-nearest-even order.
//
// [BF16Dot], [F16Dot] and [MXF8Dot] use a 25-bit raw-exponent window.
// BF16 and MXF8 clamp the exponent to at least −133 before setting the
// window. The MXF8 floor was measured on GB300 (sm_103a).
//
// The arithmetic derives from github.com/sf-tensor/tcgen05 at d96b821
// (MIT License). See testdata/SOURCES for the origin of the B200 and GB300
// hardware observations and the independent software predictions.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package mmaarith
