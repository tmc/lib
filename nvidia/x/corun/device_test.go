package corun_test

import (
	"context"
	"errors"
	"math/rand/v2"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/corun"
	"github.com/tmc/lib/nvidia/x/cudalayer"
)

// cudalayer's decode runner is a Decoder.
var _ corun.Decoder = cudalayer.DecodeMegakernelRunner(nil)

// A fakeClock is a host clock that moves only when a fake advances it.
type fakeClock struct{ t time.Time }

func (c *fakeClock) Now() time.Time { return c.t }

func (c *fakeClock) Sleep(ctx context.Context, d time.Duration) error {
	c.t = c.t.Add(d)
	return nil
}

// A fakeDecoder takes step to decode a token, with ±1% noise, and
// returns the token plus one.
type fakeDecoder struct {
	clock *fakeClock
	rng   *rand.Rand
	step  time.Duration
	pos   []int
	fail  error
}

func (d *fakeDecoder) StepDecode(ctx context.Context, tok int32, pos int) (int32, error) {
	if d.fail != nil {
		return 0, d.fail
	}
	f := 1 + 0.02*(d.rng.Float64()-0.5)
	d.clock.t = d.clock.t.Add(time.Duration(f * float64(d.step)))
	d.pos = append(d.pos, pos)
	return tok + 1, nil
}

func TestDecodeForeground(t *testing.T) {
	clock := &fakeClock{}
	d := &fakeDecoder{clock: clock, rng: rand.New(rand.NewPCG(1, 1)), step: 2 * time.Millisecond}
	f := &corun.DecodeForeground{Decoder: d, Weights: 1 << 30, Token: 7, Pos: 12, Now: clock.Now}
	for i := range 3 {
		us, err := f.Step(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		if us < 1980 || us > 2020 {
			t.Errorf("step %d took %v µs, want 2000 ± 1%%", i, us)
		}
	}
	if f.Token != 10 {
		t.Errorf("token %d after three steps from 7, want 10: each step's output feeds the next", f.Token)
	}
	for _, p := range d.pos {
		if p != 12 {
			t.Errorf("decoded at position %d, want every step at 12", p)
		}
	}
	if f.WeightBytes() != 1<<30 {
		t.Errorf("WeightBytes %d", f.WeightBytes())
	}
	d.fail = errors.New("device lost")
	if _, err := f.Step(context.Background()); !errors.Is(err, d.fail) {
		t.Errorf("Step returned %v, want it to wrap the decoder's error", err)
	}
}
