// Package cudainject builds the CUPTI injection agent and reads its artifacts.
// Building requires Linux, a C11 compiler, and a CUDA toolkit with CUPTI 12.8
// or newer. Reading artifacts does not require CUDA or a GPU.
//
// BuildAgent compiles the agent sources embedded in this package.
// WriteAgentSource writes them with a build.sh for a machine that has a C
// compiler and the toolkit but no Go toolchain. Either way the agent is
// stamped with SourceRevision, a digest of those sources. The build is
// established on an NVIDIA GB10 (arm64) with the CUDA 13.5 toolkit; on
// another device or toolkit a successful compile says nothing about whether
// the driver accepts the agent, which the capability record of a capture
// reports.
//
// WireVersion describes injection records, not the separate capture manifest
// version checked by ReadCapture. Decoder.Stats reports missing sequence
// records and cumulative producer drops; an empty read is not evidence of loss
// free execution. Record identities separate sessions, processes and agent
// generations. Correlation IDs are meaningful only within that identity.
//
// The existing agent enables its periodic flush worker when the injected
// process sets CUDAPROF_FLUSH_INTERVAL_MS to a positive integer. The default is
// exit draining. Periodic flushing does not guarantee that every provider
// produces data or that a killed process leaves a complete journal.
package cudainject
