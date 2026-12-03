// Package nvrtc compiles CUDA C++ sources via libnvrtc and provides a
// content-addressed on-disk artifact cache for compiled PTX, CUBIN, and LTO-IR
// outputs.
//
// [Compile] compiles CUDA C++ source text with explicit target architecture,
// header, define, and debug/line-info options without invoking a host C++
// driver. [Cache] stores and retrieves compiled artifacts keyed by full input,
// flag, target, and [CacheCompilerIdentity] digests using atomic write-rename
// and bounded LRU eviction.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package nvrtc
