// Package cudabulkload copies byte ranges of files into device memory the
// caller has already allocated, at offsets the caller gives, and checks
// that the bytes arrived.
//
// [Load] takes a list of [Range] values (file, offset, length, device
// offset), a [Device] and a [Backend]:
//
//   - [Buffered] reads through the page cache and copies a chunk at a time.
//   - [Direct] reads with O_DIRECT from several goroutines into a ring of
//     page-locked staging buffers and copies them asynchronously. Offsets,
//     lengths and buffers of O_DIRECT reads are multiples of [Align]; the
//     unaligned head and tail of a range are read through the page cache.
//     Where a file cannot be opened with O_DIRECT, which includes every
//     system but Linux, the backend reads through the page cache and the
//     result's Mode says so.
//   - [CuFile] reads with cuFile into device memory. The result's Mode
//     says whether the reads ran as GPUDirect Storage or in cuFile's
//     compatibility mode, from cuFile's own read counters; see [Transport].
//   - [Mmap] maps each file with package filemap and copies from the
//     mapping into the same ring of staging buffers from several
//     goroutines.
//
// [Options].Inspect sees each chunk of file bytes between the read and the
// copy, under every backend but CuFile, and can stop the load: a caller
// loading float8_e4m3fn weights can refuse NaN codes with
// [github.com/tmc/lib/nvidia/x/cudadtype.IndexE4M3NaN], naming the range
// and offset. The bytes are
// copied unchanged; Inspect only looks.
//
// The [Result] gives bytes and seconds for every load. It gives a rate
// only for a load that was verified. Verification is independent of the
// copy: after the load, the device is read back and compared with a second
// read of the file, so a transfer that reported success and delivered other
// bytes is caught. [VerifyAll] compares every byte and records a SHA-256
// per range, [VerifySample] compares fixed windows of each range, and
// [VerifyNone] skips the check and labels the result unverified. The
// second read of the file comes through the page cache: verification
// proves that the device holds what the operating system returns for the
// file, not that the storage medium is sound.
//
// [Memory] is the CUDA [Device], built on package cudamem. [BoundRanges]
// turns a [ckptbind.Receipt] into ranges and [NewRecord] joins the receipt
// with the load's result, so a checkpoint is bound, loaded and recorded
// once.
//
// Usage:
//
//	mem, err := cudabulkload.NewMemory(dst, stream)
//	defer mem.Close()
//	res, err := cudabulkload.Load(ctx, mem, ranges, cudabulkload.Options{Backend: cudabulkload.Direct})
//	fmt.Println(res)
//
// # Devices
//
// The loading logic is tested without a GPU against an in-memory Device.
// Memory has been run with all three backends on an NVIDIA GB10 (DGX
// Spark, linux/arm64, CUDA 13.5, cuFile 1.20), where cuFile ran in
// compatibility mode; GPUDirect Storage itself has not been run. Memory
// uses only cuMemAllocHost, cuMemcpyHtoDAsync, cuMemcpyDtoH and cuFileRead
// and has no device-specific path, but on a device not listed here its
// rates and its cuFile mode are unmeasured; command bulkload measures them.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudabulkload
