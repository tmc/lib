// SPDX-License-Identifier: Apache-2.0

package calibrate

import (
	"errors"
	"fmt"
	"math"
)

// ActStats collects streaming per-channel input activation statistics
// (maximum absolute value, mean square, and root mean square) for calibration.
// The zero value is not usable; construct one with [NewActStats].
type ActStats struct {
	inFeatures int
	samples    int64
	maxAbs     []float64
	sumSq      []float64
}

// NewActStats returns an empty activation statistics collector for vectors of
// width inFeatures.
func NewActStats(inFeatures int) (*ActStats, error) {
	if inFeatures <= 0 {
		return nil, fmt.Errorf("calibrate: inFeatures (%d) must be positive", inFeatures)
	}
	return &ActStats{
		inFeatures: inFeatures,
		maxAbs:     make([]float64, inFeatures),
		sumSq:      make([]float64, inFeatures),
	}, nil
}

// InFeatures returns the input channel width configured for s.
func (s *ActStats) InFeatures() int {
	if s == nil {
		return 0
	}
	return s.inFeatures
}

// Samples returns the total number of activation rows observed so far.
func (s *ActStats) Samples() int64 {
	if s == nil {
		return 0
	}
	return s.samples
}

// Observe incorporates a flat row-major batch of activations with shape
// [rows, InFeatures]. Observe validates the entire batch for length and
// finiteness before updating s, so a rejected batch leaves s unchanged.
func (s *ActStats) Observe(activations []float32) error {
	if s == nil {
		return errors.New("calibrate: nil ActStats")
	}
	if s.inFeatures <= 0 {
		return fmt.Errorf("calibrate: uninitialized ActStats (inFeatures=%d)", s.inFeatures)
	}
	if len(activations) == 0 {
		return errors.New("calibrate: empty activations batch")
	}
	if len(activations)%s.inFeatures != 0 {
		return fmt.Errorf("calibrate: activations length (%d) is not a multiple of inFeatures (%d)", len(activations), s.inFeatures)
	}
	for i, v := range activations {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return fmt.Errorf("calibrate: activations[%d] is %v: non-finite values are not allowed", i, v)
		}
	}

	rows := len(activations) / s.inFeatures
	for r := range rows {
		row := activations[r*s.inFeatures : (r+1)*s.inFeatures]
		for c, v := range row {
			f := float64(v)
			abs := math.Abs(f)
			if abs > s.maxAbs[c] {
				s.maxAbs[c] = abs
			}
			s.sumSq[c] += f * f
		}
	}
	s.samples += int64(rows)
	return nil
}

// MaxAbs returns a copy of the per-channel maximum absolute activation value.
func (s *ActStats) MaxAbs() []float64 {
	if s == nil || len(s.maxAbs) == 0 {
		return nil
	}
	out := make([]float64, len(s.maxAbs))
	copy(out, s.maxAbs)
	return out
}

// MeanSq returns the per-channel mean squared activation value, or zeros when
// no samples have been observed.
func (s *ActStats) MeanSq() []float64 {
	if s == nil || len(s.sumSq) == 0 {
		return nil
	}
	out := make([]float64, len(s.sumSq))
	if s.samples == 0 {
		return out
	}
	inv := 1.0 / float64(s.samples)
	for i, v := range s.sumSq {
		out[i] = v * inv
	}
	return out
}

// RMS returns the per-channel root-mean-square activation value, or zeros when
// no samples have been observed.
func (s *ActStats) RMS() []float64 {
	out := s.MeanSq()
	for i, v := range out {
		out[i] = math.Sqrt(v)
	}
	return out
}
