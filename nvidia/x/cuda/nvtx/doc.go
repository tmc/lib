// Package nvtx provides a pure-Go, zero-cgo implementation of NVIDIA Tools Extension (NVTX v3).
//
// NVTX v3 is a header-only instrumentation protocol. When running under profilers such
// as NVIDIA Nsight Systems (nsys) or Nsight Compute (ncu), the profiler sets the
// NVTX_INJECTION64_PATH environment variable to inject the profiling library.
// When NVTX_INJECTION64_PATH is unset and an NVTX v3.7 runtime marker file is
// present (/run/nvidia/nvtx/nvtx-cuda.yaml or $XDG_RUNTIME_DIR/nvidia/nvtx/nvtx-cuda.yaml,
// as used by the Nsight Perf SDK), the package opens libcuda.so.1 and queries
// cuNvtxGetInjectionInitializer.
//
// When no injection provider is configured, calls are safe no-ops without a native
// provider invocation.
// When attached, the injection provider is dynamically loaded via purego, enabling high-resolution
// timeline markers, nested ranges, domains, CUDA resource naming, and thread naming for Nsight timelines.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package nvtx
