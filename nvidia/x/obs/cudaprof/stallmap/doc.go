// Package stallmap attributes a kernel's PC sampling stalls to its SASS
// instructions and source lines.
//
// [Build] joins per-instruction samples, as [limiter.Collect] keeps them
// under Options.KeepPCs, onto the kernel's disassembly. The result is a
// [Map] whose JSON form (schema cudaprof-stallmap/v1) lists every
// instruction with its stall mix and totals each source line, so a reader
// or a viewer can see where a kernel waits and why:
//
//	dis, _ := sass.ParseString(nvdisasmText) // nvdisasm -g of a -lineinfo cubin
//	m, err := stallmap.Build("decode", in.PCs, dis.Functions[0], cubin)
//	for _, l := range m.Hot(3) {
//		fmt.Println(l.File, l.Line, l.Samples, l.Top)
//	}
//
// File names are base names; a map never carries a directory.
package stallmap
