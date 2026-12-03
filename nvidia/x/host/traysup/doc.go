// Package traysup implements a hardened local process supervisor for GPU
// development pods.
//
// A [Supervisor] manages a single worker process in an isolated process group
// (and optional separate UID/GID on Unix) behind a loopback-only HTTP control
// API. Every control endpoint—including read-only endpoints—requires a
// per-session random bearer token verified in constant time, an exact loopback
// Host header, no Origin header, and no cross-site Sec-Fetch-Site header.
//
// # Capability Tiers
//
// The supervisor starts with a fixed capability [Tier] that cannot be raised
// through the control API:
//
//   - [TierObserve]: read-only access to /status, /logs, /receipts, and /provenance.
//   - [TierKernel] (default): observe plus /pull into allowlisted directories,
//     hot-patch, and start/stop/restart using a fixed launch profile.
//   - [TierConfig]: kernel plus allowlisted profile selection and flag overrides.
//   - [TierCode]: config plus free-form worker argv and environment variables.
//
// Below [TierCode], free-form argv and dangerous environment variables
// (LD_*, PYTHON*, PATH, CUDA_INJECTION*, *_PRELOAD, GCONV_PATH, HOSTALIASES,
// LOCPATH) are rejected.
//
// # CUDA Forward Compatibility
//
// The cuda_compat setting ("base", "13.4", or "13.5") prepends a forward-compat
// library directory to the worker environment only; the supervisor's own
// environment is never mutated. [CheckLoadedLibCUDA] parses /proc/<pid>/maps to
// verify that the loaded libcuda.so path matches the requested mode.
//
// # Kubernetes RBAC Boundary
//
// Port-forwarding to the loopback control API requires pods/portforward, which
// is a distinct Kubernetes RBAC subresource from pods/exec. Use [RBACCheck] and
// [VerifyPortForwardExecBoundary] to verify both subresources explicitly before
// treating port-forward access as exec-equivalent.
//
// # Telemetry and Receipts
//
// Each supervisor session has an immutable run_id, and each edit, patch, or
// restart attempt advances a monotonic generation_id independently of
// serving_generation_id. Every terminal attempt emits an unsampled [Receipt]
// with [StageTimings] (omitting unmeasured stages rather than reporting 0) and
// six SHA-256 [Digests]. Per-cell probe summaries are recorded as deduplicated
// [ProbeCellEvent] values with explicit comparability flags.
//
// Basic usage:
//
//	sup, err := traysup.New(traysup.Config{
//		Tier:          traysup.TierKernel,
//		ListenAddr:    "127.0.0.1:8080",
//		TokenFile:     "/run/traysup/token",
//		AllowPullDirs: []string{"/var/cache/traysup/overlay"},
//	})
//	if err != nil {
//		log.Fatal(err)
//	}
//	defer sup.Shutdown()
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package traysup
