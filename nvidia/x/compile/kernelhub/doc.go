// Package kernelhub reads GPU kernels published on the Hugging Face kernel
// hub, so that Go programs can check and launch them.
//
// A hub kernel is a repository of type kernel. Version N is the branch vN,
// and build/<variant>/ holds one build per framework, compute backend, CPU
// and operating system, such as torch213-cxx11-cu132-aarch64-linux. Each
// variant has a metadata.json with SHA-256 digests of its files, and a
// Python extension module whose .nv_fatbin section carries one cubin per
// GPU architecture.
//
// kernelhub never loads that module. [Client.Fetch] downloads a variant and
// checks every file against the digests in its metadata; [Images] reads the
// fatbin out of the module with debug/elf; [Select] picks the image for a
// device; [Kernels] lists the entry points of a cubin with their parameters
// and demangled names. Launching is the caller's: a kernel's grid, block and
// argument conventions live in the C++ wrapper the module was built from,
// not in the published files.
//
// Signatures (metadata.json.sigstore) are not verified.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package kernelhub
