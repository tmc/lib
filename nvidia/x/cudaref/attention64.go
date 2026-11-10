package cudaref

import (
	"fmt"
	"math"
)

// An Attention describes scaled dot-product attention for one head, computed
// in float64. It is an oracle for attention kernels: each softmax row is
// materialized in two passes, a maximum and then a normalized sum, so it
// shares no code or recurrence with the online, tiled forms it checks.
type Attention struct {
	// HeadDim is the length of every query, key, and value vector.
	HeadDim int

	// Scale multiplies each query-key dot product. It has no default:
	// most models use 1/math.Sqrt(float64(HeadDim)), and a forgotten
	// scale must not pass silently, so Forward refuses zero.
	Scale float64

	// Mask reports whether query q must not attend key k. A nil Mask
	// lets every query attend every key.
	Mask func(q, k int) bool

	// If HasSink is set, Sink is a logit that joins every softmax
	// denominator without contributing a value, as attention sinks do.
	Sink    float64
	HasSink bool
}

// CausalMask returns a Mask for causal attention in which query q sits at
// key position q+past: it attends keys 0 through q+past. past is the number
// of keys, such as cached context, that precede the first query.
func CausalMask(past int) func(q, k int) bool {
	return func(q, k int) bool { return k > q+past }
}

// Forward returns the attention output for queries q against keys k and
// values v, each row-major with HeadDim columns; k and v have the same number
// of rows. Output row i is the sum over unmasked keys j of p_ij*v_j, where
// p_i is the softmax over those keys of Scale*dot(q_i, k_j), its denominator
// including the sink if there is one. A query that attends no key gets a
// zero row.
func (a Attention) Forward(q, k, v []float64) ([]float64, error) {
	d := a.HeadDim
	if d <= 0 {
		return nil, fmt.Errorf("cudaref: attention head dimension %d", d)
	}
	if a.Scale == 0 || math.IsNaN(a.Scale) || math.IsInf(a.Scale, 0) {
		return nil, fmt.Errorf("cudaref: attention scale %v", a.Scale)
	}
	if len(q)%d != 0 || len(k)%d != 0 || len(v) != len(k) {
		return nil, fmt.Errorf("cudaref: attention lengths q=%d k=%d v=%d for head dimension %d", len(q), len(k), len(v), d)
	}
	nq, nk := len(q)/d, len(k)/d
	out := make([]float64, 0, len(q))
	scores := make([]float64, nk)
	masked := make([]bool, nk)
	for i := range nq {
		qi := q[i*d : (i+1)*d]
		for j := range nk {
			var dot float64
			for x, kx := range k[j*d : (j+1)*d] {
				dot += qi[x] * kx
			}
			scores[j] = a.Scale * dot
			masked[j] = a.Mask != nil && a.Mask(i, j)
		}
		row, err := a.Row(scores, masked, v)
		if err != nil {
			return nil, err
		}
		out = append(out, row...)
	}
	return out, nil
}

// Row returns one output row from scores that are already scaled, one per
// key, and values v with len(scores) rows of HeadDim columns. Key j is
// skipped where masked[j] is set; a nil masked skips none. Scale and Mask are
// not used. If no key is attended, or every attended score is -Inf, Row
// returns a zero row.
func (a Attention) Row(scores []float64, masked []bool, v []float64) ([]float64, error) {
	d := a.HeadDim
	if d <= 0 {
		return nil, fmt.Errorf("cudaref: attention head dimension %d", d)
	}
	if len(v) != len(scores)*d {
		return nil, fmt.Errorf("cudaref: attention values length %d, want %d keys * %d", len(v), len(scores), d)
	}
	if masked != nil && len(masked) != len(scores) {
		return nil, fmt.Errorf("cudaref: attention mask length %d, want %d", len(masked), len(scores))
	}
	out := make([]float64, d)

	m := math.Inf(-1)
	for j, s := range scores {
		if masked != nil && masked[j] {
			continue
		}
		m = math.Max(m, s)
	}
	if math.IsInf(m, -1) {
		return out, nil
	}
	if a.HasSink {
		m = math.Max(m, a.Sink)
	}

	var den float64
	if a.HasSink {
		den = math.Exp(a.Sink - m)
	}
	for j, s := range scores {
		if masked != nil && masked[j] {
			continue
		}
		w := math.Exp(s - m)
		den += w
		for x, vx := range v[j*d : (j+1)*d] {
			out[x] += w * vx
		}
	}
	for x := range out {
		out[x] /= den
	}
	return out, nil
}
