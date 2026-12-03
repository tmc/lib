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
// A Map describes one kernel; a capture of several kernels is written as
// JSON lines, one Map per line. File names are base names; a map never
// carries a directory. Stall reasons are CUPTI's names with the
// "smsp__pcsamp_warps_issue_stalled_" prefix dropped; the "_not_issued"
// companion counts are dropped too, since each repeats part of another
// reason, so a PC's samples are the sum of its stalls.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package stallmap
