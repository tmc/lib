package attnres

import (
	"errors"
	"fmt"
	"math"
)

// Mix computes a mixture for each query and token. Sources are contiguous in
// [sourceCount, tokens, width] order, queries in [queryCount, width] order,
// and the returned slice in [queryCount, tokens, width] order. There must be
// at least one source, token, query and column. Every input value must be
// finite, and epsilon must be finite and positive.
//
// For each token, Mix normalizes each source by sqrt(mean(x²) + epsilon),
// scores each normalized source by dot(query, source)/sqrt(width), and
// averages the normalized sources using a max-shifted softmax over scores.
// Queries are supplied unscaled.
//
// Mix uses float64 arithmetic, accumulating columns and sources in increasing
// index order with separate multiply and add rounding. It returns an error if
// a source norm or score overflows. Device reduction trees and low-precision
// conversions can differ from this host result.
func Mix(sources, queries []float64, sourceCount, tokens, width int, epsilon float64) ([]float64, error) {
	if sourceCount <= 0 || tokens <= 0 || width <= 0 {
		return nil, errors.New("source count, token count and width must be positive")
	}
	if len(sources)%width != 0 || len(sources)/width%tokens != 0 ||
		len(sources)/width/tokens != sourceCount {
		return nil, fmt.Errorf("got %d source elements, want shape [%d,%d,%d]", len(sources), sourceCount, tokens, width)
	}
	if len(queries) == 0 || len(queries)%width != 0 {
		return nil, fmt.Errorf("got %d query elements, want nonempty rows of width %d", len(queries), width)
	}
	if len(queries) > math.MaxInt/tokens {
		return nil, errors.New("output size overflows int")
	}
	if epsilon <= 0 || !finite(epsilon) {
		return nil, errors.New("epsilon must be finite and positive")
	}
	for i, q := range queries {
		if !finite(q) {
			return nil, fmt.Errorf("nonfinite query element %d", i)
		}
	}

	out := make([]float64, len(queries)*tokens)
	norm := make([]float64, sourceCount*width)
	scores := make([]float64, sourceCount)
	scale := 1 / math.Sqrt(float64(width))
	for t := range tokens {
		for s := range sourceCount {
			from := (s*tokens + t) * width
			x := sources[from : from+width]
			var squares float64
			for _, v := range x {
				squares += float64(v * v)
			}
			rms := math.Sqrt(squares/float64(width) + epsilon)
			if !finite(rms) {
				return nil, fmt.Errorf("nonfinite norm at source %d token %d", s, t)
			}
			for c, v := range x {
				norm[s*width+c] = v / rms
			}
		}
		for q := range len(queries) / width {
			query := queries[q*width : (q+1)*width]
			peak := math.Inf(-1)
			for s := range sourceCount {
				var dot float64
				for c, v := range norm[s*width : (s+1)*width] {
					dot += float64(query[c] * v)
				}
				scores[s] = dot * scale
				if !finite(scores[s]) {
					return nil, fmt.Errorf("nonfinite score at query %d source %d token %d", q, s, t)
				}
				peak = max(peak, scores[s])
			}
			var sum float64
			for s, score := range scores {
				scores[s] = math.Exp(score - peak)
				sum += scores[s]
			}
			dst := out[(q*tokens+t)*width:][:width]
			for s, score := range scores {
				p := score / sum
				for c, v := range norm[s*width : (s+1)*width] {
					dst[c] += float64(p * v)
				}
			}
		}
	}
	return out, nil
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
