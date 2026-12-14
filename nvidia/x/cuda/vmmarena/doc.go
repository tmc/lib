// Package vmmarena provides a per-allocation-handle CUDA Virtual Memory
// Management (VMM) bump arena, allocation boundary discovery, and
// segment-bounded memory region coalescing for GPU weight transfers.
//
// An [Arena] reserves a contiguous virtual address range once via
// cuMemAddressReserve and backs each [Arena.Alloc] with a separate
// granularity-aligned physical allocation (cuMemCreate, cuMemMap,
// cuMemSetAccess). [Arena.Free] unmaps and releases individual chunks,
// leaving virtual-address holes while keeping the high-water bump range
// [Arena.RegisteredRange] monotonic. [Arena.ExportDMABuf] requires the
// entire range to be mapped and rejects ranges with holes.
//
// [DiscoverAllocations] queries cuMemGetAddressRange to identify unique
// backing allocations without merging adjacent cudaMalloc blocks, and rejects
// any tensor range extending past its containing allocation. [CoalesceRegions]
// merges adjacent active blocks only within the same non-expandable allocator
// segment, falling back to the original ranges on any unrecognized overlap.
//
// On non-Linux hosts, [DefaultBackend] and [DefaultAddressRangeProber] return
// errors wrapping [cuda.ErrUnsupported]. Hardware VMM and dmabuf behavior on
// Linux GPUs is gated behind LIB_NVIDIA_NATIVE_VMMARENA=1 and GPU_LOCK_HELD.
//
// Basic usage:
//
//	func useArena() (err error) {
//		backend, err := vmmarena.DefaultBackend(0)
//		if backend == nil {
//			return err
//		}
//		owner := backend.(io.Closer)
//		defer func() { err = errors.Join(err, owner.Close()) }()
//		if err != nil {
//			return err
//		}
//		arena, err := vmmarena.New(1<<30, backend)
//		if arena != nil {
//			owner = arena
//		}
//		if err != nil {
//			return err
//		}
//		_, err = arena.Alloc(4 << 20)
//		return err
//	}
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package vmmarena
