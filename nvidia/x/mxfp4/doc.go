// Package mxfp4 provides OCP Microscaling FP4 (E2M1) quantization,
// dequantization, and CUDA fused GEMV kernels.
//
// MXFP4 packs two 4-bit floating-point weights per byte with per-group (typically 32 elements)
// floating-point scale factors. Actual storage and bandwidth savings depend on
// scale representation, padding, kernel shape, and device execution.
//
// The element encoding is OCP E2M1, but the block scale is not: the OCP
// Microscaling specification stores one E8M0 byte per block, a power of two,
// while this package stores an arbitrary float32 (the group's maximum
// magnitude divided by 6). Data written here therefore does not interchange
// with a conformant MXFP4 consumer in either direction, and a 32-element group
// costs 20 bytes rather than 17. Float32 and E8M0 scales define different
// quantization grids; accuracy depends on the input and must be measured.
//
// Elements round as cvt.rn.satfinite.e2m1x2.f32 does: to nearest, ties to
// even, saturating to ±6 (see [cudadtype.E2M1bits]).
//
// The CUDA engine is experimental and has no production consumer in this
// repository. Its numerical tests and opt-in hardware benchmark do not establish
// model-level accuracy or performance; adoption requires a matched
// model-workload campaign against the production precision path. Block-scaled
// Blackwell Tensor Core lowering
// (mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
// with conformant E8M0 ue8m0 scales on the sm_120 family, sm_120a and sm_121a,
// and a LUT fallback elsewhere, sm_100a included) is tracked alongside the float32-scaled path so
// callers can test bit-exact OCP E2M1+E8M0 interchange.
//
// NVFP4 weights use 16-element blocks with unsigned E4M3 scales and one
// float32 tensor scale: [PackNVFP4Weight] prepacks a linear-layer weight,
// [NVFP4Weight.GEMV] is the host oracle, and [EmitNVFP4GEMV] emits a decode
// GEMV on
// mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// for the sm_120 family (sm_120a, sm_121a). The emitted kernel has been
// checked as text and against a host model of its fragments, not on hardware.
package mxfp4
