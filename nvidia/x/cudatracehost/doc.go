// Package cudatracehost collects Linux CUDA host API observations through
// tracefs uprobes. It does not measure GPU completion or execute device BPF.
//
// Collection supports Linux amd64 SysV functions in resolved library files.
// Select exactly one API layer to avoid counting runtime-to-driver nesting as
// independent operations. Allocation output pointers, CUDA context lifetimes,
// device duration and pre-attachment history remain unavailable. Trace loss
// accounting and target exit are separate from API success.
package cudatracehost
