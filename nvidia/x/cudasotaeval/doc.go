// Package cudasotaeval implements independent evaluation and bounded comparative
// claim qualification for CUDA workload diagnosis under sota-evaluation.md.
//
// It evaluates four independent properties: attribution correctness, diagnostic
// utility on held-out induced faults, collector cost, and reproducibility against
// relevant alternatives (NVIDIA Nsight Systems, NVIDIA Nsight Compute).
//
// Evaluation runs follow a preregistered protocol with frozen workloads, hardware
// closure, and budgets. Claims are strictly bounded to the evaluated task,
// evidence receipts, and explicit limits.
package cudasotaeval
