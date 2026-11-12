// Package cudammap maps read-only model files (.gguf and .safetensors) from
// disk into a process's address space and registers their page-aligned spans
// for zero-copy GPU device access on coherent unified-memory targets such as
// Grace-Blackwell (sm_121a GB10 and sm_100a GB200).
//
// [MapReadOnly] maps a file read-only with
// [github.com/tmc/lib/nvidia/x/filemap] and validates its layout. A
// safetensors header is read by [github.com/tmc/lib/nvidia/x/safetensors],
// which accepts only files whose tensors exactly tile the data section, and a
// GGUF header by [github.com/tmc/lib/gguf], which accepts only version 3 with
// aligned, in-order, non-overlapping tensors.
// [MappedFile.Register] then registers the mapping with a live device using
// CU_MEMHOSTREGISTER_DEVICEMAP (and CU_MEMHOSTREGISTER_READ_ONLY where the
// device requires it), so kernels read tensor bytes through
// [MappedFile.DeviceSlice] without host-RAM duplication, device allocation,
// or cuMemcpyHtoD copies. Register refuses a device that is neither
// integrated with host memory nor reads it through the host page tables,
// rather than serving weights across a non-coherent bus.
//
// Capabilities are reported with the x/cudaerrors vocabulary:
//   - Measured zero-copy device reads require a live device context and an
//     explicit verification kernel readback receipt.
//   - Non-coherent or unsupported registration flags wrap
//     [github.com/tmc/lib/nvidia/x/cudaerrors.ErrUnsupported].
//   - Host-only validation of header offsets, tensor alignment, and page spans
//     without a bound CUDA device wraps
//     [github.com/tmc/lib/nvidia/x/cudaerrors.ErrHardwarePending] for device
//     pointer resolution.
//
// Ownership of a [MappedFile] lasts until Close is called; callers must ensure
// all GPU streams reading from its device pointers have synchronized before
// calling Close. The zero value of [MappedFile] is not usable; construct one
// with [MapReadOnly] or [InspectLayout].
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudammap
