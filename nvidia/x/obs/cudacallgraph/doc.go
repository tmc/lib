// Package cudacallgraph links host launches, GPU source, and recorded artifacts.
// CUDA C, Tile IR, PTX, cubins, and SASS listings can be inspected without a
// device or compiler. Unresolved links remain explicit; a matching symbol name
// alone does not establish that two artifacts came from the same compilation.
package cudacallgraph
