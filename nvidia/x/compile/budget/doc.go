// Package budget checks CUDA compilation resource budgets (registers, stack
// frames, spill loads/stores, and shared memory) across target SM
// architectures and enforces the repository-wide kernel census.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package budget
