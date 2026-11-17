package lower

import "github.com/tmc/lib/nvidia/x/nn/spec"

// MTPPagedAttention configures a multi-token / speculative tree-verification paged attention kernel.
type MTPPagedAttention = spec.MTPPagedAttention

// MTPPagedCache holds host-side inputs for [MTPPagedAttention.EvalHost].
type MTPPagedCache = spec.MTPPagedCache

// CausalDraftMask forwards to [spec.CausalDraftMask].
func CausalDraftMask(qTokens int) []uint64 { return spec.CausalDraftMask(qTokens) }

// TreeDraftMask forwards to [spec.TreeDraftMask].
func TreeDraftMask(parent []int) ([]uint64, error) { return spec.TreeDraftMask(parent) }
