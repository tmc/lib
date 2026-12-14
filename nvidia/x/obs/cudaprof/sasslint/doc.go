// Package sasslint performs static analysis on CUDA ptxas resource reports
// and nvdisasm SASS disassembly to detect performance pathologies and emit
// architecture-aware compiler and PTX hints.
//
// It parses "ptxas --verbose" output ([ParsePTXAS]) and "nvdisasm" /
// "cuobjdump --dump-sass" listings ([ParseSASS]) into per-kernel resource and
// instruction summaries, then runs targeted lint rules ([Lint], [LintText])
// parameterized by SM capability profiles ([ProfileForArch]) such as sm_80,
// sm_90a, and sm_121a (Blackwell GB10).
//
// Basic usage:
//
//	reports := sasslint.LintText("sm_121a", ptxasOutput, nvdisasmOutput)
//	for _, r := range reports {
//		for _, f := range r.Findings {
//			fmt.Printf("%s [%s] %s: %s\n", r.Kernel, f.Severity, f.Rule, f.Hint)
//		}
//	}
//
// Capabilities are strictly arch-aware: for example, sm_121a never suggests
// Hopper wgmma or datacenter tcgen05/UMMA instructions, while recognizing
// sm_121a features such as STSM (stmatrix), vectorized REDG.F32x2/x4,
// QMMA.SF.16832, and UTMALDG.2D (TMA).
//
// This package uses only the Go standard library and has no cgo dependency.
// It is outside the compatibility promise of github.com/tmc/lib/nvidia.
package sasslint
