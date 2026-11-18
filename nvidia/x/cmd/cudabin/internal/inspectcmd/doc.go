// Cudainspect reports static facts and SASS effect contracts for kernels in a CUBIN.
//
// Usage:
//
//	cudainspect report -symbol NAME [-require a,b] [-optional c] [-sass FILE] [-max-bytes N] FILE.cubin
//	cudainspect contract [-arch ARCH] [-symbol NAME] [-require clauses] [-sass FILE] [-max-bytes N] FILE.cubin|FILE.fatbin
//
// The report subcommand writes a [cudainspect.Report] as JSON to standard
// output. -require and -optional name features, comma separated, ignoring
// spaces around each name; -sass supplies cuobjdump -sass or nvdisasm output
// for the same image, from which the instruction features come. Cudainspect
// report runs no tools and loads nothing.
//
// The contract subcommand derives each selected kernel's [sass.Contract]
// (target, resources, alignment, access, async, waits) as JSON, reading -sass,
// a sidecar .sass file beside FILE.cubin, or nvdisasm output, and checking
// listed instruction encodings against .text.<kernel>.
//
// The exit status is 0 when every required feature or clause has a value, 1 when a
// required feature or clause has none (the JSON output is still written), and 2 when the
// input is refused or the command line is wrong.
//
// [cudainspect.Report]: https://pkg.go.dev/github.com/tmc/lib/nvidia/x/cudainspect#Report
// [sass.Contract]: https://pkg.go.dev/github.com/tmc/lib/nvidia/x/isa/sass#Contract
package inspectcmd
