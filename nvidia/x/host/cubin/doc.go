// Package cubin reads, edits and writes CUDA ELF images (cubins).
//
// [Parse] decodes a 64-bit little-endian cubin into a [File]: its
// sections, program headers, symbols, relocations and the EIATTR
// records of its .nv.info sections. [File.Bytes] serializes the model.
// The writer lays the file out as the CUDA toolchain does: sections in
// file order at their alignment, the section header table after the
// last section and the program header table after it, with each
// segment spanning the sections it covered when read. Zero padding the
// toolchain left beyond alignment is kept. A file that is parsed and
// written unchanged comes back byte for byte; the tests check this for
// every cubin in the module and for a corpus built from the module's
// CUDA sources with several toolkits and targets.
//
// The layout facts the package relies on, such as which section types
// hold no file bytes, come from observing cubins that nvcc, ptxas and
// nvJitLink write; they are not taken from NVIDIA documentation.
package cubin
