// SPDX-License-Identifier: Apache-2.0

// Package nvbitcov provides basic-block and CFG-edge coverage collection for
// GPU kernels via an external NVBit installation and a thin C++ c-archive host.
//
// Pure Go binaries using purego/dlopen bypass NVBit's driver startup hooks and
// observe zero instrumented launches. Linking the Go harness with
// -buildmode=c-archive behind tool/carchive_main.cpp restores full NVBit
// instrumentation under both LD_PRELOAD and CUDA_INJECTION64_PATH.
//
// NVBit is never vendored, copied, disassembled, or patched. Callers supply the
// path to an existing NVBit installation through NVBIT_PATH (or a flag passed
// to [LocateNVBit] / [BuildTool]). When NVBIT_PATH is unset, builds and native
// tests skip cleanly without failing.
//
// Coverage maps record per-kernel basic-block hit counts alongside a 65,536-slot
// edge coverage table aligned with [github.com/tmc/lib/nvidia/x/isa/sass.EdgeIndex]
// and can be folded into fixed-size counter slices for kernelfuzz coverage
// guidance.
//
// Third-party license notices for NVBit public headers (BSD-3-Clause) and the
// cuFuzz edge-hash design (Apache-2.0) appear in NOTICE.
package nvbitcov
