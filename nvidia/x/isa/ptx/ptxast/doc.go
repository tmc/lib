// Package ptxast is a typed syntax tree for PTX, with a parser and a
// printer.
//
// A Module holds module directives, variable declarations and functions
// in source order. Function bodies hold instructions with typed operands
// (registers, immediates, addresses with offsets, vectors, predicates),
// guard predicates, labels, register declarations and nested blocks.
// Print writes a Module back out, and parsing the output yields the same
// tree, so a program can parse PTX, change the tree and print it:
//
//	m, err := ptxast.Parse(src)
//	...
//	for _, f := range m.Funcs() {
//		ptxast.Inspect(f.Body, func(s ptxast.Stmt) bool { ... })
//	}
//	ptxast.Print(os.Stdout, m)
//
// Constructs the tree does not model, such as .section blocks, are kept
// verbatim as Raw; comments are dropped. Package ptx, the parent, holds
// the ISA tables; ptxbuild builds modules, and ptxpass analyses and
// rewrites them.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package ptxast
