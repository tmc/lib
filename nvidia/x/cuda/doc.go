// Package cuda provides Idiomatic Go device, context, stream, event, module,
// memory, kernel launch, data-type, and capability-sentinel primitives over
// the NVIDIA CUDA Driver API.
//
// # Lifecycle and Resource Teardown
//
// Every resource-owning handle in package cuda implements [io.Closer] with an
// idempotent, nil-safe Close() error method: [Device], [Context], [Stream],
// [Event], [EventTimer], [Module], [Slice], [HostAllocation],
// [MappedAllocation], [MappedStreamBridge], [Completion], [Pool], and [Arena].
// [Arena.Release] rolls back a scoped [Mark] within a live arena, while
// [Arena.Close] releases all backing allocations.
//
// # Module Binding and Kernel Launch
//
// [LoadModule] loads a PTX, cubin, or fatbin image onto a [Device], and [Bind]
// resolves exported *Kernel fields tagged with `cuda:"symbol"`. Every [Kernel]
// synchronizes launches against [Module.Close] and provides a fluent launch
// builder directly:
//
//	err := k.Grid(blocks, 1, 1).Block(256, 1, 1).SharedMem(smem).On(stream).Launch(dst, src, int32(n))
//
// For driver-level code holding a raw [github.com/tmc/lib/nvidia/driver.Function],
// [RawKernel] and [BindRaw] provide the same builder without module-ownership tracking.
//
// # Typed Memory and Sentinels
//
// [Slice], [Alloc], [AllocAsync], [AllocManaged], [AllocHost], [AllocMapped],
// [Pool], and [Arena] manage typed device and pinned-host buffers. [DType] and
// its bit-exact host codecs ([BF16bits], [F16bits], [E4M3bits], [E2M1bits])
// describe device storage formats. [ErrUnsupported] and [ErrHardwarePending]
// are the shared capability sentinels matched with [errors.Is].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cuda
