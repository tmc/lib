// Package nvdisasmoracle runs NVIDIA's nvdisasm disassembler as an independent
// ground-truth oracle for SASS decoders, micro-assemblers, and static analyses.
//
// Callers configure the executable or remote/VM command prefix through the
// [EnvCommand] ("NVDISASM_CMD") environment variable and optionally persist
// SHA-256-keyed results in [EnvCacheDir] ("NVDISASM_CACHE"). Cache keys are
// scoped to the full command invocation and a verified or caller-pinned tool
// identity ([Oracle.ToolIdentity]), preventing silent reuse across toolkits,
// command changes, or in-place executable replacements. When NVDISASM_CMD is
// unset, [FromEnv] reports false so gated tests skip cleanly.
//
// [WrapCUBIN] packages raw 16-byte instruction words into a minimal 64-bit
// EM_CUDA ELF image (OSABI 0x41, ABI version 1) so nvdisasm modes that require
// an ELF container (--print-life-ranges, --output-control-flow-graph-with-basic-blocks)
// can inspect assembled instruction sequences without nvcc or ptxas.
package nvdisasmoracle
