// Package weightdist implements peer-to-peer model weight
// discovery, canonical source identity hashing, fail-closed accelerator
// compatibility, Grove datacenter topology policy, stateless source selection,
// metadata registry coordination, and per-worker tensor manifest serving.
//
// All functionality in this package is pure Go with zero cgo and zero external
// dependencies outside the Go standard library.
//
// # Source Identity
//
// [ComputeSourceID] computes the 16-character lowercase hexadecimal SHA-256
// mx_source_id from a [SourceIdentity] via [CanonicalJSON], bit-identical to
// ModelExpress's Rust and Python implementations. [ValidateWorkerID] enforces
// the Kubernetes DNS-1123 subdomain and 63-byte label-value rules.
//
// # Compatibility and Selection
//
// [AcceleratorCompatible] implements the fail-closed cross-family transfer
// gate controlled by [CompatPolicy]. [ApplyTopologyPolicy] enforces Grove
// 7-level datacenter transfer-domain policies ([GroveTopologyDomains]).
// [Selector] implementations ([NewRandomSelector], [NewRendezvousSelector],
// [NewLoadAwareSelector], [NewTopologyAwareSelector]) rank candidate peers
// without server-side state; rendezvous hashing uses an embedded RFC 7693
// BLAKE2b-64 implementation matching ModelExpress Python.
//
// # Coordination and Transport
//
// [Store] abstracts central metadata discovery, implemented in-memory by
// [MemoryStore] and over stdlib HTTP+JSON by [NewHTTPHandler] and
// [NewHTTPClient]. [ReapOnce] drives stale detection and garbage collection.
// [WorkerManifestHandler] serves per-worker tensor manifests with bounded
// [TensorReadLease] draining, and [ResolveK8sServiceEndpoint] resolves
// decentralized Kubernetes Service rank patterns.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package weightdist
