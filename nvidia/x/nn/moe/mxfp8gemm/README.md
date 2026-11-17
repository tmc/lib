# mxfp8gemm

A grouped MXFP8 GEMM for the tcgen05 tensor cores of sm_100a and sm_103a
(GB300), and the exact product it is held to. It is the primitive under
MoE tensor-core prefill (rows grouped by expert, chunks of 2K–16K
tokens) and batched verification (B×8 rows).

**Status: CPU-verified, GPU-unverified.** The reference is checked against
`math/big`. The kernel's own source runs correctly under the host emulator;
nvcc 13.0.88 compiles it for sm_100a and sm_103a, and NVRTC 13.0 for sm_103a.
It has never run on a GPU.

## Semantics

`x` [rows, K] and `w` [G·N, K] are E4M3 bytes, with one E8M0 scale per 32
elements of a row. Group g covers rows `offsets[g]..offsets[g+1]` of x and
uses weight rows `g·N..(g+1)·N`:

    out[r, n] = Σ_k x[r, k] · w[g·N + n, k]

`Reference` computes this exactly and rounds it once to float32, to nearest
even, with subnormals and with ±Inf on overflow. A NaN element (0x7f, 0xff)
or scale (0xff) makes the output NaN. A BF16 output is that float32 rounded
to BF16. Rows outside every group are not written.

## Tolerance

A tensor core does not round once. A float32 output must be within

    Tolerance(K, mag) = K · 2^-23 · mag,   mag = Σ_k |x[r,k] · w[n,k]|

of the reference: twice the worst case of float32 summation in any order.
`Result.Compare` reports the worst error as a fraction of this bound, adding
the BF16 rounding for BF16 outputs. Float32 sums of random 1920-element rows
reach 0.5% of it; an accumulator narrower than float32 would exceed it, and
the native test reports by how much.

## Kernel

    g := mxfp8gemm.GroupedGEMM{Name: "experts_gate_up", N: 3840, K: 1920, Tile: 64, Out: mxfp8gemm.BF16}
    src, _ := g.Source()             // nvcc, NVRTC or cudahostemu
    grid, block, _ := g.Grid(rows, groups)
    smem, _ := g.SharedBytes()       // raise the kernel's dynamic shared memory limit to this
    tmW, tmX, _ := g.TensorMaps(rows, groups) // for cuTensorMapEncodeTiled

Entry point: `(tm_w, tm_x, w_sf, x_sf, offsets, groups, out)`. N and K are
multiples of 128; scales are 4-byte aligned. `Launcher` returns an nvcc
host function that does all of the above.

| | |
|---|---|
| instruction | `tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X`, E4M3 × E4M3, UE8M0 |
| CTA tile | M = 128 weight rows, N = Tile tokens (16–256), K = 128 per stage, 4 MMAs |
| pipeline | up to 8 stages; warp 0 TMA, warp 2 scales, warp 1 MMA, 4 warps epilogue |
| operands | TMA boxes of 128 bytes × rows, 128-byte swizzle, K-major |
| scales | CUTLASS 512-byte chunks (row i at 16·(i%32)+4·(i/32)), `tcgen05.cp.32x128b.warpx4`, byte k chosen by the descriptor's scale-factor ids |
| grid | N/128 × (rows + groups·(Tile−1))/Tile; each CTA finds its group by a warp scan of offsets |
| resources | 32–40 registers, no spills; 1 CTA/SM |

Weight rows are the MMA's M, so an expert with few tokens wastes little:
an 8K-token chunk over 512 experts, top-4, averages 64 rows per expert.

## Tests

| test | needs | shows |
|---|---|---|
| `TestDot*`, `TestReference`, `TestCompare` | Go | reference against `big.Rat`; ties, NaN, overflow, subnormals |
| `TestGroupedGEMMEmulated` | C++20 compiler | five configurations against the reference, rows outside groups untouched |
| `TestGroupedGEMMEmulatedMutations` | C++20 compiler | 13 mutations (barriers, scale ids and layout, descriptors, tile search) are caught |
| `TestGroupedGEMMEmulatedInvariance` | C++20 compiler | a row's bits do not depend on its batch |
| `TestCompiled` | Go | recorded nvcc 13.0.88 output: budgets and SASS opcodes for sm_100a, sm_103a |
| `TestNVRTC` | libnvrtc | NVRTC compiles every configuration for sm_103a |
| `TestGroupedGEMMNative`, `BenchmarkGroupedGEMMNative` | GPU, nvcc, `CUDATEST_NATIVE=1` | see below |

`testdata/gen.sh` rerecords the compile census in the CUDA 13.0.1 image;
rerun it after changing the kernel, or `TestCompiled` fails.

## What only a GPU can show

The emulator runs the kernel's source, but models the hardware with
CUTLASS's conventions. Items 1–4 agree, by reading the source, with
CUTLASS's `cute/arch/mma_sm100_desc.hpp` (`InstrDescriptorBlockScaled`,
`make_runtime_instr_desc_block_scaled`) and DeepGEMM's sm100 FP8 GEMM
(`impls/sm100_fp8_fp4_gemm_1d1d.cuh`, `mma/sm100.cuh`; DeepGEMM 1fc9c66,
vendored in DeepInfer): the same descriptor bits, scale chunk layout (its
"UTCCP transposer"), `sf_id = (K offset % 128)/32`, scale columns, K
advance and accumulate flag. None of it has run here:

1. the scale-factor placement in tensor memory and its selection by sf_id;
2. the instruction descriptor's bit positions for block scaling;
3. the 128-byte-swizzled K-major E4M3 operands, advanced 32 bytes a step;
4. Tile 256, whose B scales take two chunks;
5. the accumulation's precision, which the tolerance bounds;
6. batch invariance on the tensor core;
7. throughput.

The native test checks 1–6 against the reference; the benchmark measures 7.
