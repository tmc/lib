// SPDX-License-Identifier: Apache-2.0

package semcache

import (
	"errors"
	"fmt"
	"math"
)

var (
	// ErrEmptyVector reports an empty embedding vector.
	ErrEmptyVector = errors.New("semcache: empty vector")

	// ErrDimensionMismatch reports two vectors with different lengths.
	ErrDimensionMismatch = errors.New("semcache: dimension mismatch")

	// ErrZeroNorm reports a vector whose Euclidean norm is zero.
	ErrZeroNorm = errors.New("semcache: zero-norm vector")

	// ErrInvalidVector reports a vector containing NaN or Inf values.
	ErrInvalidVector = errors.New("semcache: vector contains NaN or Inf")
)

// Normalize returns a newly allocated L2-normalized copy of v.
// It rejects empty vectors, zero-norm vectors, and vectors containing NaN or Inf.
func Normalize(v []float32) ([]float32, error) {
	if len(v) == 0 {
		return nil, ErrEmptyVector
	}
	var sumSq float64
	for i, x := range v {
		f := float64(x)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("normalize index %d: %w", i, ErrInvalidVector)
		}
		sumSq += f * f
	}
	norm := math.Sqrt(sumSq)
	if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return nil, ErrZeroNorm
	}
	out := make([]float32, len(v))
	inv := 1.0 / norm
	for i, x := range v {
		out[i] = float32(float64(x) * inv)
	}
	return out, nil
}

// CosineSimilarity computes the cosine similarity in [-1, 1] between a and b.
// Accumulation is performed in float64. It rejects empty vectors, dimension
// mismatches, zero-norm vectors, and vectors containing NaN or Inf.
func CosineSimilarity(a, b []float32) (float64, error) {
	if len(a) == 0 || len(b) == 0 {
		return 0, ErrEmptyVector
	}
	if len(a) != len(b) {
		return 0, fmt.Errorf("len %d vs %d: %w", len(a), len(b), ErrDimensionMismatch)
	}
	var dot, normA, normB float64
	for i := range a {
		fa := float64(a[i])
		fb := float64(b[i])
		if math.IsNaN(fa) || math.IsInf(fa, 0) {
			return 0, fmt.Errorf("vector a index %d: %w", i, ErrInvalidVector)
		}
		if math.IsNaN(fb) || math.IsInf(fb, 0) {
			return 0, fmt.Errorf("vector b index %d: %w", i, ErrInvalidVector)
		}
		dot += fa * fb
		normA += fa * fa
		normB += fb * fb
	}
	denom := math.Sqrt(normA) * math.Sqrt(normB)
	if denom == 0 || math.IsNaN(denom) || math.IsInf(denom, 0) {
		return 0, ErrZeroNorm
	}
	return clampCosine(dot / denom), nil
}

func l2Norm(v []float32) float64 {
	var sumSq float64
	for _, x := range v {
		f := float64(x)
		sumSq += f * f
	}
	return math.Sqrt(sumSq)
}

func dotProduct(a, b []float32) float64 {
	var sum float64
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

func clampCosine(v float64) float64 {
	if v > 1 {
		return 1
	}
	if v < -1 {
		return -1
	}
	return v
}
