# `ptxlib` — Safe-by-Default `sm_121a` Kernel Idioms & Prevention Checklist

`nvidia/x/swepretrain/ptxlib` exports zero-header CUDA C++ / inline PTX helpers
and explicit NVRTC compile-flag presets designed to prevent the recurring
`sm_121a` (Blackwell GB10) SASS regressions found during kernel forensics.

## Kernel-Authoring Prevention Checklist (`sm_121a`)

Run through every item below before landing any new or modified CUDA kernel:

1. **Choose an explicit NVRTC math preset — never leave division precision implicit.**
   - Hot training kernels: `ptxlib.FastMathPreset("sm_121a")` (`--use_fast_math`, `--ftz=true`, `--prec-div=false`, `--prec-sqrt=false`, `--fmad=true`).
   - Mixed modules (activations + `rsqrtf` norms): `ptxlib.FastDivOnlyPreset("sm_121a")` (`--ftz=true`, `--prec-div=false`, `--prec-sqrt=true`, `--fmad=true`).
   - Reference / parity / optimizer kernels: `ptxlib.IEEEExactPreset("sm_121a")` (`--ftz=false`, `--prec-div=true`, `--prec-sqrt=true`, `--fmad=false`).
   - Use `fast_rcp_ftz` / `fast_sigmoid_bf16x2` (`ptxlib.FastMath()`) instead of `1.0f / (1.0f + expf(...))` so SASS emits `MUFU.RCP` / `MUFU.EX2` with **`0 CALL.REL.NOINC`**.

2. **Avoid scalar shared-memory matrix stores (`STS.U16`).**
   - Replace per-element `smem[r][c] = bf16` tile stores with `stmatrix_m8n8_x4` / `stmatrix_m8n8_x4_trans` (`ptxlib.StMatrix()`), which compiles to **`STSM.16.MT88.4`** on `sm_90+` / `sm_121a` (replaces 64 scalar `STS.U16` per tile).

3. **Vectorize global L2 FP32 atomic reductions.**
   - Replace scalar `red.global.add.f32` loops with `red_global_v2_f32_add` (8-byte aligned) or `red_global_v4_f32_add` (16-byte aligned) (`ptxlib.RedGlobalVec()`), compiling to **`REDG.E.ADD.F32x2`** / **`REDG.E.ADD.F32x4`** (2x–4x fewer L2 atomic transactions).

4. **Pipeline `cp.async` stages instead of draining with `wait_group 0`.**
   - Use `cp_async_wait_group<1>()` or `PTXLIB_CP_ASYNC_WAIT_GROUP(1)` (`ptxlib.CPAsyncPipeline()`) inside steady-state K/V loops so the next stage overlaps with Tensor Core compute; skip the wait on the final unrolled stage and reserve `wait_group 0` (`DEPBAR.LE 0`) for epilogue drains only.

5. **Guard register count against occupancy cliffs and spills.**
   - Check `ptxas -v` register counts and stack frame/spill bytes (`0 B` spills) against `sm_121a`'s `65,536`-reg / `48`-warp table, and cap with `.WithMaxRegs(128)` when a `block=256` kernel creeps to `129` registers (which halves resident CTAs/SM).

6. **Target `sm_121a` Blackwell primitives — not SM90a `WGMMA` or SM100a `tcgen05`.**
   - Guard Blackwell-only primitives with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200`.
   - Supported natively on `sm_121a`: `tma_1d_bulk_copy` (`UBLKCP.S.G`, `ptxlib.TMABulkCopy()`) and `mxfp8_qmma_sf_16832` (`QMMA.SF.16832`, `ptxlib.MXFP8QMMA()`).
   - Unsupported on `sm_121a`: Hopper `wgmma.mma_async` (SM90a only) and datacenter Blackwell `tcgen05` / `UMMA` (SM100a only).

7. **Guard compute microbenchmarks against `ptxas` dead-code elimination (DCE).**
   - Always use runtime-dependent inputs and an all-thread live sink, and verify emitted `FFMA`/`HMMA` instruction counts before trusting a measured TFLOP/s ceiling.

## Offline `sm_121a` Verification (CPU-Only, No GPU Lock Needed)

```sh
# Local on a CUDA 13.4 host:
PTXLIB_VERIFY_OFFLINE=1 go test -v -run TestOfflineSM121SASSVerification ./x/swepretrain/ptxlib

# From a workstation via SSH to dgx (CPU-only, MemoryMax=48G):
PTXLIB_VERIFY_OFFLINE=1 PTXLIB_VERIFY_SSH=dgx go test -v -run TestOfflineSM121SASSVerification ./x/swepretrain/ptxlib
```
