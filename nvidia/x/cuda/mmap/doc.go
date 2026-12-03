// Package mmap provides read-only memory-mapped host weight files with CUDA
// host-memory registration, multi-backend bulk file-to-device loading, and
// chunked hardware/host tensor decompression.
//
// Use [MapReadOnly] and [MappedFile.Register] to map and pin model weight files for
// zero-copy or asynchronous H2D transfers, [Load], [NewMemory], [BatchFileDevice],
// and [ProbeGDS] to stream byte ranges into device memory across buffered,
// O_DIRECT, mmap, or cuFile (sequential and batch GDS) backends with optional
// verification and strict direct enforcement, and [Compress] or
// [Tensor.BatchParams] to stage chunked LZ4/Deflate payloads for
// cuMemBatchDecompressAsync.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package mmap
