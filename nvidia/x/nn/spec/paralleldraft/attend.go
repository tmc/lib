// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"fmt"
	"math"
)

// Heads describes grouped-query attention: Query heads share KV heads in
// groups of Query/KV, query head h reading KV head h/(Query/KV), and each
// head has Dim values.
type Heads struct {
	Query, KV, Dim int
}

func (h Heads) valid() bool {
	return h.Query > 0 && h.KV > 0 && h.Dim > 0 && h.Query%h.KV == 0
}

// Attend computes softmax(q·kᵀ/√Dim)·v under mask for each query row and
// head. q holds rows of Query×Dim values; k and v hold keys of KV×Dim
// values; mask[i][j] admits key j for query i (see [Mask]). Scores and sums
// are float64. A query that admits no key is an error.
func Attend(q, k, v []float32, mask [][]bool, h Heads) ([]float32, error) {
	if !h.valid() {
		return nil, fmt.Errorf("attend: %w", errShape)
	}
	qw, kw := h.Query*h.Dim, h.KV*h.Dim
	if len(q)%qw != 0 || len(k)%kw != 0 || len(v) != len(k) || len(mask) != len(q)/qw {
		return nil, fmt.Errorf("attend: %w", errShape)
	}
	keys := len(k) / kw
	group := h.Query / h.KV
	scale := 1 / math.Sqrt(float64(h.Dim))
	out := make([]float32, len(q))
	scores := make([]float64, keys)
	for i, admit := range mask {
		if len(admit) != keys {
			return nil, fmt.Errorf("attend: mask row %d has %d keys, want %d", i, len(admit), keys)
		}
		for head := range h.Query {
			qh := q[i*qw+head*h.Dim:][:h.Dim]
			kv := head / group
			peak := math.Inf(-1)
			for j := range keys {
				if !admit[j] {
					continue
				}
				kh := k[j*kw+kv*h.Dim:][:h.Dim]
				var dot float64
				for d, x := range qh {
					dot += float64(x) * float64(kh[d])
				}
				scores[j] = dot * scale
				peak = max(peak, scores[j])
			}
			if math.IsInf(peak, -1) {
				return nil, fmt.Errorf("attend: query %d admits no key", i)
			}
			var sum float64
			for j := range keys {
				if admit[j] {
					scores[j] = math.Exp(scores[j] - peak)
					sum += scores[j]
				}
			}
			o := out[i*qw+head*h.Dim:][:h.Dim]
			for d := range o {
				var acc float64
				for j := range keys {
					if admit[j] {
						acc += scores[j] * float64(v[j*kw+kv*h.Dim+d])
					}
				}
				o[d] = float32(acc / sum)
			}
		}
	}
	return out, nil
}
