// Package cudamem provides typed abstractions for GPU device allocations,
// host-pinned memory, streaming I/O, and stream-ordered memory pools.
//
// # Generic Device Slices
//
// [Slice] represents a typed contiguous array allocated in GPU device memory.
// It wraps a [driver.DevicePtr] with element-size and bounds information for
// checked slicing and transfers. Raw pointers and kernel accesses remain the
// caller's responsibility. A pinned host slice view is valid only until its
// allocation is freed; callers must serialize access to that view with Free.
//
// # Grouped Allocations
//
// [Arena] holds allocations that share a lifetime. Buffers come from [AllocIn], which
// records the first failure instead of returning it, so a structure of many buffers is
// checked once with [Arena.Err] and released once with [Arena.Free].
//
// # Garbage Collection & Memory Pinning
//
// When transferring data between host Go memory and GPU device memory ([Slice.CopyFromHost],
// [Slice.CopyToHost]), package cudamem uses [runtime.Pinner] to keep the Go
// backing array pinned for the duration required by the CUDA call. Asynchronous
// copies retain the pin until stream completion.
//
// # Standard Library Streaming I/O
//
// [Reader] implements [io.Reader] and [io.WriterTo]; [Writer] implements
// [io.Writer] and [io.ReaderFrom]. Transfers between device memory and these
// interfaces use host staging buffers. They do not provide direct file or
// network DMA into device memory.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
//
// # Locality domains
//
// A GPU with more than one CUDA locality domain, a B200-, GB200- or
// GB300-class part, places each allocation in one domain's memory.
// [AllocLocalized] allocates in a chosen domain through cuMemCreate, and
// [NewLocalizedPool] makes a stream-ordered pool that does, for
// [AllocFromPool]. [LocalityDomain] and [Slice.LocalityDomain] read the
// domain back from the driver, and [Pool.LocalityDomain] a pool's. On a
// device with one domain the driver makes domain 0 ordinary device memory
// and reports it as [NotLocalized].
//
// # Layout-aware copies
//
// [PlanCopy] checks layout compatibility, destination aliases and a contiguous
// transfer width before [Copy] moves any data. This planner covers host-visible
// and device-to-device copies described by [cudalayout.Layout]. It is not a TMA
// descriptor builder and does not model shared-memory bank conflicts.
package cudamem
