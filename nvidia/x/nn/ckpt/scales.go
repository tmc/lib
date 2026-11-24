package ckpt

import (
	"fmt"
	"math"
	"slices"
)

// ScaleSpec describes one device-resident quantization scale tensor and its
// host-copied values for cold-load host mirror validation.
type ScaleSpec struct {
	Name      string
	Singleton bool
	Values    []float32
}

// ValidateScales verifies that every spec in specs has a unique non-empty
// Name and non-empty Values where every element is finite and strictly
// positive (and length 1 when Singleton is true). It returns the maximum
// value per scale name.
func ValidateScales(specs []ScaleSpec) (map[string]float32, error) {
	out := make(map[string]float32, len(specs))
	for i, s := range specs {
		if s.Name == "" {
			return nil, fmt.Errorf("ckpt: scale spec %d has empty name", i)
		}
		if _, dup := out[s.Name]; dup {
			return nil, fmt.Errorf("ckpt: duplicate scale spec %q", s.Name)
		}
		if len(s.Values) == 0 {
			return nil, fmt.Errorf("ckpt: scale %q has no values", s.Name)
		}
		if s.Singleton && len(s.Values) != 1 {
			return nil, fmt.Errorf("ckpt: singleton scale %q has %d values, want 1", s.Name, len(s.Values))
		}
		maxVal := float32(0)
		for j, v := range s.Values {
			if !(v > 0) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("ckpt: scale %q[%d] = %v, want finite positive value", s.Name, j, v)
			}
			if v > maxVal {
				maxVal = v
			}
		}
		out[s.Name] = maxVal
	}
	return out, nil
}

// PairAccumulator buffers out-of-order streaming tensor pairs (such as an FP8
// weight and its companion weight_scale) keyed by logical tensor name so
// callers commit complete pairs and detect stranded halves via [PairAccumulator.Pending].
type PairAccumulator[T any] struct {
	entries map[string]pairEntry[T]
}

type pairEntry[T any] struct {
	weight    T
	hasWeight bool
	scale     T
	hasScale  bool
}

// Add records either the weight (isScale == false) or the scale (isScale == true)
// for key. When both halves are present, Add removes key from the accumulator
// and returns (weight, scale, true).
func (p *PairAccumulator[T]) Add(key string, isScale bool, v T) (weight, scale T, ready bool) {
	if p.entries == nil {
		p.entries = make(map[string]pairEntry[T])
	}
	e := p.entries[key]
	if isScale {
		e.scale = v
		e.hasScale = true
	} else {
		e.weight = v
		e.hasWeight = true
	}
	if e.hasWeight && e.hasScale {
		delete(p.entries, key)
		return e.weight, e.scale, true
	}
	p.entries[key] = e
	var zero T
	return zero, zero, false
}

// Pending returns the sorted keys that currently have only one half buffered.
func (p *PairAccumulator[T]) Pending() []string {
	if len(p.entries) == 0 {
		return nil
	}
	out := make([]string, 0, len(p.entries))
	for k := range p.entries {
		out = append(out, k)
	}
	slices.Sort(out)
	return out
}
