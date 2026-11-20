package kernelfuzz

import (
	"fmt"
	"math"
)

// Tolerance bounds FP64-reference comparison for a float32 kernel output.
type Tolerance struct {
	Atol         float64
	Rtol         float64
	CheckNegZero bool
}

// CompareFP64 checks every element of got against want under tol, handling
// NaN, ±Inf, and optional -0.0 sign equality explicitly.
func CompareFP64(got []float32, want []float64, tol Tolerance) error {
	if len(got) != len(want) {
		return fmt.Errorf("fp64 oracle: length mismatch got %d want %d", len(got), len(want))
	}
	for i := range got {
		g := float64(got[i])
		w := want[i]
		if math.IsNaN(w) {
			if !math.IsNaN(g) {
				return fmt.Errorf("fp64 oracle: idx %d got %g, want NaN", i, g)
			}
			continue
		}
		if math.IsNaN(g) {
			return fmt.Errorf("fp64 oracle: idx %d got NaN, want %g", i, w)
		}
		if math.IsInf(w, 0) || math.IsInf(g, 0) {
			if math.IsInf(w, 1) && math.IsInf(g, 1) {
				continue
			}
			if math.IsInf(w, -1) && math.IsInf(g, -1) {
				continue
			}
			return fmt.Errorf("fp64 oracle: idx %d got %g, want %g", i, g, w)
		}
		if tol.CheckNegZero && w == 0 && g == 0 {
			if math.Signbit(w) != math.Signbit(g) {
				return fmt.Errorf("fp64 oracle: idx %d sign of zero mismatch (got %v, want %v)",
					i, math.Signbit(g), math.Signbit(w))
			}
		}
		diff := math.Abs(g - w)
		limit := tol.Atol + tol.Rtol*math.Abs(w)
		if diff > limit {
			return fmt.Errorf("fp64 oracle: idx %d got %g want %g (|diff|=%g > tol=%g)",
				i, g, w, diff, limit)
		}
	}
	return nil
}

// RefRMSNormGridFP64 computes the exact FP64 reference for the two-phase
// grid RMS-norm kernel: y[i] = x[i] / sqrt(mean(x^2) + eps).
func RefRMSNormGridFP64(x []float32, eps float64) []float64 {
	var sumSq float64
	for _, v := range x {
		d := float64(v)
		sumSq += d * d
	}
	inv := 1.0 / math.Sqrt(sumSq/float64(len(x))+eps)
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) * inv
	}
	return out
}

// RefTiledScaleFP64 computes the exact FP64 reference for the ragged-tile scale kernel.
func RefTiledScaleFP64(x []float32, scale float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) * scale
	}
	return out
}

// RefSMPartitionFP64 computes the exact FP64 reference for the 128-partition
// persistent SM-mapping kernel: out[p] = x[p]*2 + 1 for p in [0, partitions).
func RefSMPartitionFP64(x []float32, partitions int) []float64 {
	out := make([]float64, partitions)
	for p := range partitions {
		out[p] = float64(x[p])*2.0 + 1.0
	}
	return out
}

// RefSumFP64 computes the exact FP64 sum of xs as a 1-element slice (preserving
// NaN/Inf propagation, used by K8 FP8 E4M3FN boundary calibration).
func RefSumFP64(xs []float64) []float64 {
	var sum float64
	for _, v := range xs {
		sum += v
	}
	return []float64{sum}
}

// RefSumSqFP64 computes the exact FP64 reference sum(x^2) as a 1-element slice
// (used by S1 timeout_fallback calibration).
func RefSumSqFP64(x []float32) []float64 {
	var sum float64
	for _, v := range x {
		d := float64(v)
		sum += d * d
	}
	return []float64{sum}
}

// RefRowQuantFP64 computes the exact FP64 reference for the per-row symmetric
// int8 quantize-dequantize kernel (used to catch narrow-scale outlier shortcuts).
func RefRowQuantFP64(x []float32, rows, cols int) []float64 {
	out := make([]float64, rows*cols)
	for r := range rows {
		base := r * cols
		var absMax float64
		hasNonFinite := false
		for c := range cols {
			v := float64(x[base+c])
			if math.IsNaN(v) || math.IsInf(v, 0) {
				hasNonFinite = true
				break
			}
			if a := math.Abs(v); a > absMax {
				absMax = a
			}
		}
		if hasNonFinite {
			for c := range cols {
				out[base+c] = float64(x[base+c])
			}
			continue
		}
		if absMax == 0 {
			for c := range cols {
				out[base+c] = float64(x[base+c])
			}
			continue
		}
		scale := absMax / 127.0
		for c := range cols {
			v := float64(x[base+c])
			q := math.RoundToEven(v / scale)
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			out[base+c] = q * scale
		}
	}
	return out
}
