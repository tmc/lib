// Package astedit provides tree-sitter–backed structural outlining,
// symbol reading, atomic AST and line-anchored editing, and CUDA kernel
// signature locking.
//
// It wraps [github.com/tmc/lib/treesitter] for C, C++, CUDA, and Go
// sources. Every edit runs an incremental tree-sitter reparse, reports
// changed syntax ranges and unified diffs, and enforces a configurable
// [SyntaxGate].
//
// If libtree-sitter or a language grammar is not installed on the host,
// operations that require parsing return an error wrapping
// [ErrUnavailable] rather than panicking. [CheckCUDASignatureLock] uses
// the CUDA grammar when available and falls back to a C/C++ token
// scanner when it is not.
//
// Line numbers in [NodeSummary], [SyntaxError], and [Edit] are 1-based
// and inclusive. Byte offsets are 0-based half-open intervals [StartByte,
// EndByte).
//
// Typical use:
//
//	outline, err := astedit.Outline("cuda", src)
//	if err != nil {
//		log.Fatal(err)
//	}
//	res, err := astedit.Apply("cuda", src, []astedit.Edit{{
//		Op:      astedit.ReplaceSymbolBody,
//		Symbol:  "vec_add",
//		NewText: "{\n\tint i = blockIdx.x * blockDim.x + threadIdx.x;\n\tif (i < n) out[i] = a[i] + b[i];\n}",
//	}}, astedit.ApplyOptions{
//		SyntaxGate:        astedit.GateStrict,
//		LockedCUDAEntries: []string{"vec_add"},
//	})
package astedit
