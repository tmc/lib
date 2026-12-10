// Package httpapi exposes [github.com/tmc/lib/nvidia/x/compile/hotswap.Service] as bounded JSON over HTTP.
//
// New accepts an application service and registries of named native resources.
// Clients receive opaque lifetime handles, never raw CUDA pointers. The
// application must keep its resources live until Handler.Close succeeds.
// Optional StageService endpoints use application-owned StageBinding entries.
// A caller supplies stage_code, never compiler paths, context schemas or native
// pointers. RunStage returns only a completion handle; wait releases its owners.
//
// Listen accepts unix:/absolute/socket or tcp:host:port. Use an SSH forward for
// remote TCP access; this package does not provide authentication or TLS.
// Subscribe uses /v1/events with a since cursor, as SSE or JSON lines selected
// by Accept: application/x-ndjson. Client.Events owns the response body and must
// be closed on disconnect.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package httpapi
