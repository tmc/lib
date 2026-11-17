package timing

import (
	"context"
	"fmt"
	"time"
)

// A Decoder runs one decode step, as
// github.com/tmc/lib/nvidia/x/cudalayer.DecodeMegakernelRunner does. It
// returns when the step's output token is on the host.
type Decoder interface {
	StepDecode(ctx context.Context, tokenID int32, pos int) (int32, error)
}

// A DecodeForeground is a [Foreground] that runs one token of a [Decoder]
// per step, always at position Pos, feeding each step's output token to
// the next. A fixed position keeps every step's work the same: a step at a
// later position reads more of the KV cache. Steps are timed with the host
// clock, in microseconds; the background must report in the same unit.
type DecodeForeground struct {
	Decoder Decoder
	Weights int64 // distinct weight bytes per step, such as cudalayer's DecodeRoofline counts
	Token   int32 // the first step's input token
	Pos     int
	Now     func() time.Time // nil means time.Now
}

func (f *DecodeForeground) now() time.Time {
	if f.Now != nil {
		return f.Now()
	}
	return time.Now()
}

// Step runs one decode step and returns its time in microseconds.
func (f *DecodeForeground) Step(ctx context.Context) (float64, error) {
	t0 := f.now()
	tok, err := f.Decoder.StepDecode(ctx, f.Token, f.Pos)
	if err != nil {
		return 0, fmt.Errorf("decode step: %w", err)
	}
	d := f.now().Sub(t0)
	f.Token = tok
	return float64(d) / float64(time.Microsecond), nil
}

// WeightBytes returns f.Weights.
func (f *DecodeForeground) WeightBytes() int64 { return f.Weights }
