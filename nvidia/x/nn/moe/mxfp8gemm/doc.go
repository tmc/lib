// Package mxfp8gemm multiplies MXFP8 matrices group by group, as a
// mixture-of-experts layer does, on the tensor cores of sm_100a and sm_103a:
// each group of rows of x, the tokens routed to one expert, by that expert's
// weights. It defines the exact product and emits a kernel that computes it.
//
// # Semantics
//
// x and w are MXFP8 matrices ([Matrix]): E4M3 elements (OCP float8_e4m3fn,
// largest 448, no infinities, NaN 0x7f and 0xff) with one E8M0 scale byte
// per 32 consecutive elements of a row, 2^(s−127), NaN 0xff. With G groups
// whose boundaries are offsets[0..G] and N = w.Rows/G weight rows per group,
// [Reference] computes, for each row r of group g,
//
//	out[r, n] = Σ_k x[r, k] · w[g·N + n, k]
//
// exactly, and rounds it once to float32, to nearest even, with subnormals
// and with ±Inf beyond the largest float32. A NaN element or scale in a
// product makes the output NaN. A BF16 output is that float32 rounded to
// BF16, to nearest even.
//
// # Tolerance
//
// A tensor core does not round once. An implementation's float32 output
// must be within [Tolerance](K, mag) = K·2^-23·mag of the reference, where
// mag is the sum of the K products' magnitudes: twice the worst case of
// forming each product exactly and adding them in float32 in any order.
// [Result.Compare] applies the bound, and for BF16 outputs adds the
// rounding to BF16. Float32 sums of random rows in index order land within
// 1% of the bound; an accumulator holding fewer bits than float32 would
// not.
//
// An FP32 accumulator can overflow on the way to a finite sum when block
// scales are large; the reference, which is exact, does not.
//
// # Kernel
//
// [GroupedGEMM] configures a kernel for the datacenter Blackwell tensor
// cores, sm_100a and sm_103a (GB300), and returns its source, its launch
// geometry and the two tensor maps it takes. The source compiles with nvcc,
// with NVRTC, and on the host under cudahostemu, whose umma.h emulates each
// tcgen05 instruction at the level of its descriptors.
//
// A CTA of four warps computes 128 weight rows by Tile token rows of one
// group, Tile being 16 to 256: the MMA's M is the weight rows and its N the
// tokens, so a group of a few rows wastes little. K advances 128 elements
// a stage through a ring of up to 8 stages. Warp 0 loads both operands by
// TMA with the 128-byte swizzle; warp 2 loads their E8M0 scales and lays
// them out as CUTLASS's 512-byte chunks; warp 1 copies the scales into
// tensor memory (tcgen05.cp.32x128b.warpx4) and issues four
// tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X per
// stage, the k-th selecting scale byte k through the instruction
// descriptor's scale-factor ids; all four warps then read the FP32
// accumulator from tensor memory and store float32 or BF16. Each CTA finds
// its group by a warp scan of offsets, so the grid needs only the number
// of rows and groups, and the routing can stay on the device.
//
// The K order of every output is fixed and there is no split K, so a row's
// output does not depend on the rows that share its launch, provided the
// tensor core computes each element independently of its neighbours.
//
// # What the emulator shows
//
// Under cudahostemu the kernel's own source runs: tile search, TMA boxes
// and swizzle, mbarrier phases (adversarially: a box reads NaN until its
// phase is waited on), shared-memory and instruction descriptors, scale
// copies, accumulate flags and the epilogue. Mutations of each are caught.
// What it cannot show is how the hardware reads what the kernel gives it:
// the operand and scale layouts, the descriptor bit positions and the
// rounding are CUTLASS's conventions, modeled, not measured. They agree,
// by reading, with CUTLASS's block-scaled descriptor and with DeepGEMM's
// sm100 FP8 GEMM, which uses the same scale layout and scale-factor ids.
// The census in testdata shows that nvcc 13.0.88, as on a GB300 host,
// assembles the kernel for sm_100a and sm_103a into UTCQMMA, UTCCP and
// UTMALDG without spills.
//
// # Status
//
// CPU-verified, GPU-unverified: the kernel has never run on a device.
// With CUDATEST_NATIVE=1 on an sm_103a (or, with MXFP8GEMM_ARCH, sm_100a)
// host with nvcc, TestGroupedGEMMNative checks the emulated cases, batch
// invariance and 512-expert MoE shapes against the reference, and
// BenchmarkGroupedGEMMNative reports their throughput.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package mxfp8gemm
