//go:build darwin || tpu

package qwen35

import "errors"

// EngineOptions configures a CUDA Qwen3.5 inference engine.
type EngineOptions struct {
	DeviceOrdinal                          int
	MaxBatch                               int
	MaxSeqLen                              int
	KVQuant                                string
	UseCUDAGraph                           bool
	SelfOptAdvice                          string
	ExactReplay                            bool
	BatchInvariant                         bool
	PrefillFP8MMA                          bool
	PrefillFP8Fuse                         bool
	PrefillFP8RegisterRecurrenceCubin      string
	PrefillTileFP8                         bool
	PrefillTileFP8Panel                    bool
	PrefillTileFP8Overlap                  bool
	PrefillTileFP8Wide                     bool
	PrefillFP8CooperativeCubin             string
	PrefillFP8CooperativeFencedGateCubin   string
	PrefillFP8CooperativeDownCubin         string
	PrefillFP8CooperativeFencedDownCubin   string
	PrefillFP8CooperativeQKVCubin          string
	PrefillFP8CooperativeFencedQKVCubin    string
	PrefillFP8CooperativeFencedOutputCubin string
	PrefillFP8CooperativeFencedInputCubin  string
	MTP                                    bool
	MTPPair                                bool
}

// Engine is a stub on platforms without CUDA driver support.
type Engine struct{}

// NewEngine returns an error on non-CUDA platforms.
func NewEngine(_ string, _ EngineOptions) (*Engine, error) {
	return nil, errors.New("qwen35: CUDA engine requires linux with NVIDIA driver")
}

func (e *Engine) Config() *Config       { return nil }
func (e *Engine) GPUKVBytes() uint64    { return 0 }
func (e *Engine) GPUWeightBytes() int64 { return 0 }
func (e *Engine) ResetSlot(int32) error { return errors.New("qwen35: unsupported platform") }
func (e *Engine) Close()                {}
func (e *Engine) ForwardBatch(_, _, _ []int32, _ bool) ([]int32, [][]float32, error) {
	return nil, nil, errors.New("qwen35: unsupported platform")
}
func (e *Engine) Prefill(_ int32, _ []int32, _ bool) (int32, []float32, error) {
	return 0, nil, errors.New("qwen35: unsupported platform")
}
func (e *Engine) PrefillBatch(_ []int32, _ [][]int32) ([]int32, error) {
	return nil, errors.New("qwen35: unsupported platform")
}

// ForwardMTP reports the unavailable CUDA backend.
func (e *Engine) ForwardMTP(_, _, _ int32, _ bool) ([]int32, error) {
	return nil, errors.New("qwen35: unsupported platform")
}
