package shortconv

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// Config describes a static depthwise convolution over BF16 inputs.
type Config struct {
	Channels int
	Taps     int

	// Residual adds the current input after accumulating the weighted taps.
	Residual bool
	// Scale multiplies the result before rounding to BF16. Use 1 for identity.
	Scale float32
}

// Kernel holds immutable channel-major taps and may be shared by independent
// sequences. Construct a kernel with [New].
type Kernel struct {
	config  Config
	weights []uint16
}

// New constructs a kernel and copies weights. Each channel has cfg.Taps BF16
// words, ordered from the oldest input to the current input.
func New(cfg Config, weights []uint16) (*Kernel, error) {
	if cfg.Channels <= 0 || cfg.Taps <= 0 {
		return nil, fmt.Errorf("shortconv: channels and taps must be positive")
	}
	if len(weights)%cfg.Channels != 0 || len(weights)/cfg.Channels != cfg.Taps {
		return nil, fmt.Errorf("shortconv: %d weights for %d channels and %d taps",
			len(weights), cfg.Channels, cfg.Taps)
	}
	if math.IsNaN(float64(cfg.Scale)) || math.IsInf(float64(cfg.Scale), 0) {
		return nil, fmt.Errorf("shortconv: scale must be finite")
	}
	return &Kernel{config: cfg, weights: slices.Clone(weights)}, nil
}

// State owns the convolution history of one sequence. Construct it with
// [Kernel.NewState]. A state must not be copied or used concurrently.
type State struct {
	kernel  *Kernel
	history []uint16
}

// NewState constructs an independent state. A nil history starts with zero
// padding. A non-nil history supplies exactly Taps-1 complete BF16 input rows,
// oldest first, and is copied.
func (k *Kernel) NewState(history []uint16) (*State, error) {
	if k == nil || k.config.Channels == 0 {
		return nil, fmt.Errorf("shortconv: uninitialized kernel")
	}
	n := len(k.weights) - k.config.Channels
	if history == nil {
		history = make([]uint16, n)
	} else if len(history) != n {
		return nil, fmt.Errorf("shortconv: history has %d words, want %d", len(history), n)
	} else {
		history = slices.Clone(history)
	}
	return &State{kernel: k, history: history}, nil
}

// History returns a copy of the retained BF16 inputs, in row order from oldest
// to newest. Output values are never stored in the history.
func (s *State) History() []uint16 { return slices.Clone(s.history) }

// Forward consumes complete BF16 input rows following the current history.
// It returns new BF16 output rows and advances history only on success. An
// empty input leaves history unchanged.
//
// Each tap uses a fused multiply-add rounded to FP32. The optional residual
// addition and the scale multiplication each round separately to FP32. The
// output rounds to nearest even in BF16.
func (s *State) Forward(src []uint16) ([]uint16, error) {
	if s == nil || s.kernel == nil {
		return nil, fmt.Errorf("shortconv: uninitialized state")
	}
	cfg := s.kernel.config
	if len(src)%cfg.Channels != 0 {
		return nil, fmt.Errorf("shortconv: %d input words do not form %d-channel rows", len(src), cfg.Channels)
	}
	dst := make([]uint16, len(src))
	for row := 0; row < len(src); row += cfg.Channels {
		for ch := range cfg.Channels {
			taps := s.kernel.weights[ch*cfg.Taps : (ch+1)*cfg.Taps]
			var acc float32
			for i, w := range taps {
				offset := row + ch - (cfg.Taps-1-i)*cfg.Channels
				var x uint16
				if offset < 0 {
					x = s.history[len(s.history)+offset]
				} else {
					x = src[offset]
				}
				// Two BF16 significands have at most 16 product bits.
				// Evaluate the fused operation before rounding to FP32.
				acc = float32(math.FMA(float64(cuda.BF16frombits(x)),
					float64(cuda.BF16frombits(w)), float64(acc)))
			}
			if cfg.Residual {
				acc = float32(acc + cuda.BF16frombits(src[row+ch]))
			}
			dst[row+ch] = cuda.BF16bits(float32(acc * cfg.Scale))
		}
	}
	n := min(len(s.history), len(src))
	copy(s.history, s.history[n:])
	copy(s.history[len(s.history)-n:], src[len(src)-n:])
	return dst, nil
}
