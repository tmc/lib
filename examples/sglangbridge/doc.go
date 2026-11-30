// Package sglangbridge defines typed manifests, parity verification, and an
// embedded Python shim for single-op SGLang CUDA kernel overrides.
//
// An [OverrideConfig] describes one or more [OpSpec] entries that redirect a
// PyTorch custom operator (for example, "sgl_kernel::rmsnorm") to a compiled
// CUBIN symbol via torch.library.impl and live CUBIN reloading without
// restarting the SGLang worker.
//
// [MarshalManifest] and [ParseManifest] serialize and validate JSON manifests
// shared with the embedded sglang_override.py shim. [WriteShim] materializes
// the shim into a target directory. [CheckParity] and [VerifyParityReceipt]
// compare stock and override outputs with explicit max-abs, RMSE, and
// non-finite guards aligned with the replay metrics in
// github.com/tmc/lib/nvidia/x/compile/hotswap.
//
// Host tests validate manifest schemas, parity verdicts, and the Python shim's
// mock-mode registration and live reload path. Real CUDA kernel execution via
// libcuda and torch.library.impl on a GPU device is hardware-pending until
// qualified on a target GPU host.
package sglangbridge
