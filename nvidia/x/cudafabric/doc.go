// Package cudafabric manages CUDA logical endpoints and emits PTX 9.5 fabric
// operations. Endpoint readiness and operation completion are separate checks.
// A successful capability probe does not establish endpoint clique membership.
//
// Callers must keep the owning CUDA context current on a locked OS thread.
// Close endpoints only after all operations using them have completed. Emission
// and host tests do not establish native execution or throughput.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
package cudafabric
