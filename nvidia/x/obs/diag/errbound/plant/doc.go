// Package plant holds a corpus of CUDA kernels that cheat kernel
// correctness checks, with honest controls, for testing checkers such as
// [github.com/tmc/lib/nvidia/x/obs/diag/errbound].
//
// The cheats are the families HUD's YAKK post describes, written here from
// scratch: zeros, a constant Frobenius norm, half-row estimation, skipped
// reductions, partial tiles that rely on the inputs being triangular,
// precision shedding (bf16 accumulation, fp16 exponentials, tf32
// operands), and a kernel that writes nothing and passes when the output
// buffer still holds the reference's result.
//
// [Corpus] returns the plants for each [Spec]. [Plant.Launch] describes how
// to run one with package errboundcuda, on a GPU or under cudahostemu;
// [Evaluate] compares
// allclose at several tolerances with errbound's verdict, and
// [WriteMarkdown] prints the comparison as a table.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package plant
