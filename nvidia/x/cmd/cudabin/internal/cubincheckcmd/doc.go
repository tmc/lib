// Cubincheck reads cubins and checks each one before a run loads it.
//
// Usage:
//
//	cubincheck [-sm N] [-json] path...
//
// Each path is a cubin, or a directory whose *.cubin files are read. For
// each cubin, cubincheck reports the SM its ELF header records and, for
// each kernel, the CTA shape it requires (REQNTID), registers per thread,
// static shared memory and parameter bytes, as [elfinspect.Kernels] reads
// them. A legacy header with the toolkit version in e_version, as CUDA 12
// nvcc writes, is read.
//
// A cubin fails when it cannot be read, when its .nv.info is malformed,
// and, with -sm, when its header records a different SM. Cubincheck loads
// nothing and needs no GPU.
//
// The exit status is 0 if every cubin passed, 1 if any failed, and 2 for
// a usage error or a path that names no cubin.
//
// [elfinspect.Kernels]: https://pkg.go.dev/github.com/tmc/lib/nvidia/x/elfinspect#Kernels
package cubincheckcmd
