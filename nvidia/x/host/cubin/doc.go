// Package cubin reads, edits and writes CUDA ELF images (cubins).
//
// [Parse] decodes a 64-bit little-endian cubin into a [File]: its
// sections, program headers, symbols, relocations and the EIATTR
// records of its .nv.info sections. [File.Bytes] serializes the model.
// The writer lays the file out as the CUDA toolchain does: sections in
// file order at their alignment, the section header table after the
// last section and the program header table after it, with each
// segment spanning the sections it covered when read. Padding the
// toolchain left beyond alignment is kept. A file that is parsed and
// written unchanged comes back byte for byte; the tests check this for
// every cubin in the module and for a corpus built from the module's
// CUDA sources with several toolkits and targets.
//
// Methods on File edit the model in place and keep sizes, indices and
// segments consistent:
//   - [File.Text] and [File.ReplaceText] read and replace a kernel's code,
//     its relocations, and the attributes that hold code offsets, such as
//     the EXIT offsets.
//   - [File.SetKernelAttr] and [File.SetModuleAttr] add or change
//     attributes, such as a required block shape or a register count.
//   - [File.AddSection], [File.AddSymbol] and [File.AddSegment] add
//     contents; a section is extended by changing its Data or Size.
//   - [File.RenameSymbol], [File.RenameKernel] and [File.RemoveSymbol]
//     edit the symbol table, renumbering references where needed.
//
// An edit the package cannot keep consistent is refused: for example,
// replacing the code of a kernel whose .nv.capmerc copy would go stale
// (see [File.StripCapmerc]), or removing a symbol that something refers
// to.
//
// [Link] links relocatable cubins, as nvcc -rdc writes them, into an
// executable cubin, as nvJitLink does for the cases it handles: calls,
// device globals, constant-bank variables, shared memory, weak
// definitions and kernels' jump tables across objects. It lays out
// shared memory its own way, not as nvJitLink does. It returns an
// [*UnsupportedError] for the rest, such as a jump table in a function
// that is not a kernel, so that a caller can fall back to nvJitLink.
// Its output keeps the code the objects hold, where nvJitLink sometimes
// rewrites it, and leaves out the .nv.merc and .nv.capmerc sections.
//
// The layout facts the package relies on, such as which section types
// hold no file bytes and which attributes hold symbol indices or code
// offsets, come from observing cubins that nvcc, ptxas and
// nvJitLink write; they are not taken from NVIDIA documentation.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package cubin
