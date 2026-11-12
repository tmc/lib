// Package tileiras provides programmatic invocation and diagnostics parsing
// for NVIDIA's tileiras optimizing Tile IR assembler.
//
// tileiras translates CUDA Tile IR bytecode into ELF CUBIN machine code and
// can package outputs into fatbinaries (.fatbin). It parses compiler
// optimization remarks to detect TMA instruction-selection bottlenecks,
// Tensor Core MMA mapping, and optimization hint diagnostics.
//
// # Remarks & TMA Diagnostics
//
// When remarks are enabled with WithRemarks, tileiras produces structured
// diagnostic remarks explaining compiler decisions, such as whether a load/store
// was promoted to Tensor Memory Accelerator (TMA) hardware instructions or
// fell back due to stride, alignment, or shape constraints:
//
//	res, err := tileiras.Assemble(ctx, bytecode,
//		tileiras.WithGPUName("sm_90"),
//		tileiras.WithRemarks("all"),
//	)
//	for _, fail := range res.TMAFailures() {
//		log.Printf("TMA bottleneck at %s:%d: %s", fail.File, fail.Line, fail.Remark)
//	}
//
// # GPU names
//
// tileiras --gpu-name takes an unsuffixed architecture name such as "sm_121".
// It rejects the architecture-specific spelling "sm_121a", which is the spelling
// ptxas and nvdisasm require for the same target. Assemble reports ErrArchSuffix
// for a suffixed name instead of invoking the assembler.
//
// # Driver JIT
//
// Load skips the assembler: it passes bytecode to the CUDA driver, which
// compiles it into a loaded module. Only a driver with a Tile IR compiler
// can, such as cuda-compat 13.5's (cuDriverGetVersion 13050, opt-in with
// LD_LIBRARY_PATH=/usr/local/cuda-13.5/compat); others return a
// DriverJITError matching ErrDriverCannotJITTileIR. The driver produces no
// CUBIN, remarks or fatbinary, so Assemble remains the way to get those.
//
// Load refuses bytecode that is not framed as a whole module, which the
// driver would read past the end of, with an error matching
// ErrMalformedBytecode.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package tileiras
