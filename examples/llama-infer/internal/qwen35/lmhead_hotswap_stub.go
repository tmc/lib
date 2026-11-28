//go:build darwin || tpu

package qwen35

import (
	"context"
	"errors"
)

// LMHeadHotSwap is a stub on platforms without CUDA driver support.
type LMHeadHotSwap struct{}

// NewLMHeadHotSwap returns an error on non-CUDA platforms.
func NewLMHeadHotSwap(_ *Engine) (*LMHeadHotSwap, error) {
	return nil, errors.New("qwen35: LM-head hotswap requires linux with NVIDIA driver")
}

func (h *LMHeadHotSwap) Generation() uint64 { return 0 }
func (h *LMHeadHotSwap) Launch() error      { return errors.New("qwen35: unsupported platform") }
func (h *LMHeadHotSwap) Swap(_ context.Context, _ LMHeadCandidate) (LMHeadSwapResult, error) {
	return LMHeadSwapResult{}, errors.New("qwen35: unsupported platform")
}
func (h *LMHeadHotSwap) Rollback(_ context.Context) error {
	return errors.New("qwen35: unsupported platform")
}
func (h *LMHeadHotSwap) Close() error { return nil }
