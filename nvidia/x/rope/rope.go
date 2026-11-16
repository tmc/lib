package rope

import (
	"errors"
	"fmt"
	"math"
)

// InvFreq returns the dim/2 default inverse frequencies 1/θ^(2i/dim) in
// float32. As in transformers, the exponent is a float32 quotient, the
// power is rounded to float32, and its reciprocal is rounded again.
func InvFreq(theta float64, dim int) ([]float32, error) {
	if dim <= 0 || dim%2 != 0 {
		return nil, fmt.Errorf("head dimension %d is not a positive even number", dim)
	}
	inv := make([]float32, dim/2)
	for i := range inv {
		e := float32(2*i) / float32(dim)
		p := float32(math.Pow(theta, float64(e)))
		inv[i] = 1 / p
	}
	return inv, nil
}

// Scaling is the rope_scaling block of a checkpoint config.
type Scaling struct {
	// Type is the rope_type: "" or "default" for none, or "llama3".
	Type                          string
	Factor                        float64
	LowFreqFactor                 float64
	HighFreqFactor                float64
	OriginalMaxPositionEmbeddings int
}

// Apply rescales the inverse frequencies inv in place as s says. Type ""
// and "default" leave inv unchanged and "llama3" applies [Smooth]. Apply
// returns an error, leaving inv unchanged, for any other type or for
// invalid llama3 parameters.
func (s Scaling) Apply(inv []float32) error {
	switch s.Type {
	case "", "default":
		return nil
	case "llama3":
		sm := Smooth{Factor: s.Factor, LowFreqFactor: s.LowFreqFactor, HighFreqFactor: s.HighFreqFactor, OriginalMaxPositionEmbeddings: s.OriginalMaxPositionEmbeddings}
		if err := sm.Validate(); err != nil {
			return fmt.Errorf("invalid llama3 rope_scaling: %w", err)
		}
		sm.Scale(inv)
		return nil
	}
	return fmt.Errorf("rope_type %q is unsupported", s.Type)
}

// Smooth is smooth wavelength scaling, the rope_type transformers calls
// llama3: wavelengths longer than OriginalMaxPositionEmbeddings/LowFreqFactor
// are stretched by Factor, those shorter than
// OriginalMaxPositionEmbeddings/HighFreqFactor are kept, and those between
// are blended smoothly.
type Smooth struct {
	Factor                        float64
	LowFreqFactor                 float64
	HighFreqFactor                float64
	OriginalMaxPositionEmbeddings int
}

// Validate reports whether s describes a usable scaling: a positive
// Factor and LowFreqFactor, a HighFreqFactor above LowFreqFactor, and a
// positive OriginalMaxPositionEmbeddings.
func (s Smooth) Validate() error {
	ok := func(x float64) bool { return x > 0 && !math.IsInf(x, 0) }
	switch {
	case !ok(s.Factor):
		return errors.New("factor must be positive")
	case !ok(s.LowFreqFactor) || !ok(s.HighFreqFactor) || s.HighFreqFactor <= s.LowFreqFactor:
		return errors.New("need 0 < low_freq_factor < high_freq_factor")
	case s.OriginalMaxPositionEmbeddings <= 0:
		return errors.New("original_max_position_embeddings must be positive")
	}
	return nil
}

// Scale rescales the inverse frequencies inv in place. It follows
// transformers' _compute_llama3_parameters in float32: torch evaluates a
// scalar divided by a tensor as the tensor's reciprocal times the scalar,
// and the band edges and the smoothing denominator are float64 quotients
// rounded to float32. A wavelength equal to a band edge is in the smooth
// band. Scale assumes s is valid (see [Smooth.Validate]).
func (s Smooth) Scale(inv []float32) {
	orig := float64(s.OriginalMaxPositionEmbeddings)
	lowWavelen := float32(orig / s.LowFreqFactor)
	highWavelen := float32(orig / s.HighFreqFactor)
	factor, low := float32(s.Factor), float32(s.LowFreqFactor)
	span := float32(s.HighFreqFactor - s.LowFreqFactor)
	twoPi, origF := float32(2*math.Pi), float32(orig)
	// Every product is converted explicitly so the compiler cannot fuse
	// it into a multiply-add, which would round once instead of twice.
	for i, f := range inv {
		wavelen := float32((1 / f) * twoPi)
		switch {
		case wavelen < highWavelen:
		case wavelen > lowWavelen:
			inv[i] = f / factor
		default:
			smooth := (float32((1/wavelen)*origF) - low) / span
			inv[i] = float32((1-smooth)*f)/factor + float32(smooth*f)
		}
	}
}
