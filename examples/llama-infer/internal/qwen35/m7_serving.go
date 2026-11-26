package qwen35

// PackedPairOutput contains the first verified output and, for an accepted
// slot, the following output from the same committed device attempt.
type PackedPairOutput struct {
	First, Second int32
	HasSecond     bool
}

// PackedM7 owns the optional runtime and is the sole caller of its engine
// while enabled. Its caller must close it before closing the original engine.
type PackedM7 interface {
	PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error)
	ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error)
	ForwardPair(tokens, slots, positions []int32, stopOnEOS []bool, permitSecond func() bool) ([]PackedPairOutput, bool, error)
	RetireSlot(int32)
	Close() error
}
