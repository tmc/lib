// Package cudalsp implements a pure-Go Language Server Protocol (LSP 3.17)
// server and multi-language analysis engine for GPU kernel development.
//
// It indexes six coupled domains within a single immutable [Snapshot] per
// workspace revision:
//
//   - Go host launch sites (*.go) via go/parser, go/types, and [launchgo.Scan]
//   - CUDA C/C++ sources (*.cu, *.cuh, *.c, *.h, *.cc, *.cpp, *.hpp) via a
//     pluggable [CUDAFrontend] with a built-in [cudacallgraph] fallback,
//     [budget.KernelFacts], and [hotswap] contract checks
//   - Tile IR modules (*.tileir, *.mlir) via [tileir]
//   - PTX assemblies (*.ptx) via [ptx], [ptxast], and [hotswap]
//   - SASS disassemblies (*.sass) and decoded CUBINs (*.cubin) via [sass]
//     and [cubin]
//   - Profile advice reports via [advise.Report] with [obsevidence.Class]
//     provenance enforcement
//
// # Provenance Invariant
//
// Artifacts across layers (Go, CUDA, Tile IR, PTX, SASS, and profile reports)
// are joined only through explicit provenance: content SHA-256 digests,
// registered [ProvenanceLink] compilation records, [lineinfo] attribution, and
// validated [obsevidence.EvidenceIdentity] bindings. Bare symbol names alone
// never join two artifacts; missing provenance is reported explicitly as an
// [UnresolvedReason] or hint diagnostic.
//
// Profile reports attached via [Engine.AttachProfile] or the
// cudalsp/attachProfile request are validated with [advise.Report.ValidateEvidence]
// before any finding is projected onto source coordinates. Unmeasured metrics
// are never fabricated.
//
// # Transport and Security
//
// [ListenAndServe] serves JSON-RPC 2.0 Content-Length framed LSP connections
// over stdio, unix domain sockets (unix:/path), or loopback TCP addresses
// (tcp:127.0.0.1:port or tcp:[::1]:port). Non-loopback TCP addresses are
// refused so remote GPU workflows forward explicitly over SSH.
//
// # Virtual Documents
//
// Compiled lowerings and attached profile summaries are exposed as read-only
// virtual documents under the cudalsp:// URI scheme (for example,
// cudalsp://compile/<digest>/<entry>.ptx) and retrieved via the
// cudalsp/virtualDocument request.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cudalsp
