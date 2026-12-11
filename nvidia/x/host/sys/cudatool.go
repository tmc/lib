package sys

import "github.com/tmc/lib/nvidia/internal/cudatool"

// ErrToolNotFound reports that no executable was found for a CUDA toolkit tool.
var ErrToolNotFound = cudatool.ErrToolNotFound

// LookCUDATool locates an executable for a CUDA toolkit tool (such as "nvcc",
// "ptxas", "nvdisasm", or "compute-sanitizer").
//
// When explicit is non-empty, it is resolved directly via PATH lookup without
// consulting toolkit search directories. When explicit is empty, CUDA_HOME,
// CUDA_PATH, CUDA_ROOT, /usr/local/cuda, versioned /usr/local/cuda-* installs
// (newest first), standard Linux toolkit roots, and PATH are searched in order.
// Missing tools return an error wrapping [ErrToolNotFound].
func LookCUDATool(tool, explicit string) (string, error) {
	return cudatool.LookTool(tool, explicit)
}
