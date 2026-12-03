// Package sanpatch provides an in-process CUDA Compute Sanitizer device-patching
// oracle built on the Compute Sanitizer public API.
//
// Wrapping a Go fuzz target with the external compute-sanitizer launcher leaves
// exec'd fuzz workers unsanitized because compute-sanitizer does not follow
// exec'd child processes. Package sanpatch instead loads libsanitizer-public.so
// in-process, compiles and verifies a device-side bounds-checking patch cubin,
// attaches it on module load, and inspects per-launch violation counters via
// sanitizer callback-safe memory APIs.
//
// # Non-poisoning detection and standing caveat
//
// The embedded device patch checks every instrumented global memory access
// against up to [MaxRanges] registered device address ranges before the access
// executes. When an access falls outside all registered ranges, the patch
// records the first offending PC, address, size, and flags and returns
// SANITIZER_PATCH_ERROR, which exits the warp before the illegal access reaches
// memory so the CUDA context is not poisoned.
//
// Standing caveats:
//   - A clean verdict from a patched launch means "no violation before the
//     first warp exit", not "no violation" anywhere in the kernel. Once a warp
//     exits on a violation, downstream instructions in that warp do not run.
//   - SANITIZER_PATCH_ERROR exits only the offending warp. In a kernel with
//     intra-CTA barriers such as __syncthreads(), an early-exited warp can
//     leave sibling warps waiting at the barrier and hang the launch unless
//     paired with a launch timeout.
//   - [Oracle] stages one [Tracker] per CUDA context. Launches on a given
//     context must be serialized with [Oracle.Snapshot] (at most one in-flight
//     launch per context).
//
// # Controls and liveness
//
// Before any patch cubin is passed to the sanitizer library, [VerifyPatchCubin]
// parses its ELF symbol table in pure Go and requires exactly one defined
// STT_FUNC entry for the patch symbol (Control 0). Inside each fuzz worker,
// callers must run one warm-up launch and assert [CheckLiveness] so a
// wrong-arch or unpatched worker fails closed instead of silently reporting
// clean runs.
//
// # Scope limits
//
// Package sanpatch provides a memory-access oracle, not device control-flow
// coverage. In Compute Sanitizer, SANITIZER_INSTRUCTION_BLOCK_ENTER fires per
// thread on CUDA thread-block (CTA) entry rather than per CFG basic block, so
// it is intentionally not used as a coverage signal here. Native GPU tests are
// env-gated on SANPATCH_NATIVE=1 under gpu-lock (inherited GPU_LOCK_HELD);
// host tests verify ELF symbol checks, tracker layout parity, bounds
// arithmetic, and fail-closed liveness without requiring a GPU.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package sanpatch
