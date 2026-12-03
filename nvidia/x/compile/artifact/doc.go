// Package artifact provides deterministic manifests, multi-root tar bundling,
// settle-gated publication, pod-local install coordination, and bounded chunk
// lease management for compiled GPU caches (such as CUDA graphs, Triton,
// DeepGEMM, FlashInfer, CuTe DSL, and torch.compile caches).
//
// [BuildManifest] walks a directory tree, skips symlinks, computes per-file and
// per-chunk Castagnoli CRC32C checksums, and seals the canonical JSON encoding
// with SHA-256 via [Manifest.Seal]. [PackRoots] and [ExtractTar] bundle and
// validate multi-root tar archives with path-traversal, symlink-escape, and
// byte-limit guards. [SettleGate] gates publication on engine readiness and a
// stable directory signature window. [Coordinator] serializes pod-local
// install-once markers and non-blocking publish leases using file locks keyed
// by an opaque source ID. [ChunkLeasePool] bounds concurrent in-flight chunk
// leases with TTL expiration over pluggable [Transport] backends.
//
// File locking uses POSIX flock on Unix platforms and returns an error wrapping
// [github.com/tmc/lib/nvidia/x/cuda.ErrUnsupported] on platforms without flock.
// RDMA or device-backed [Transport] implementations are outside this package
// and should wrap [github.com/tmc/lib/nvidia/x/cuda.ErrHardwarePending] or
// [github.com/tmc/lib/nvidia/x/cuda.ErrUnsupported] as appropriate.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package artifact
