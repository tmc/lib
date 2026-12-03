// Package elfinspect reads ELF headers, sections, segments, and symbol tables.
// It preserves file metadata without loading code or interpreting symbol names
// as an admission policy. In particular, GNU-unique bindings remain raw value
// 10, and TLS, undefined, absolute, and common symbols remain distinct.
//
// Read reports absent symbol tables explicitly. Neither a present table nor
// any section or PT_LOAD mapping proves runtime storage or loaded addresses.
// [ReadFunction] copies the file bytes of one uniquely named STT_FUNC symbol
// without applying relocations.
//
// For CUDA images, [OpenCubin] opens a cubin whose legacy header carries
// the toolkit version in e_version (CUDA 12.9 writes 129), which
// [debug/elf.NewFile] rejects, and [Arch] reads the SM its header records.
// [NVInfoRecords] splits a .nv.info section into its EIATTR records, and
// [Kernels] decodes each entry point's required and maximum CTA shape,
// register ceiling and count, stack frame, static shared memory and
// parameter layout.
// Tests check both against cuobjdump -elf for cubins in testdata/cuobjdump.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package elf
