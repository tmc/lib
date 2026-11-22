package ref

import (
	"fmt"
	"math"
)

// RelativeGatedRow gives the inputs for one causal attention head. Scores
// contains one scaled query-key dot product per key. Values has one
// row-major value vector per key, with Attention.HeadDim columns.
//
// Position and KeyPositions are absolute nonnegative token positions.
// KeyPositions must be strictly increasing. Position need not occur in
// KeyPositions. Window zero admits the whole causal prefix. A positive
// Window admits keys whose backward distance is less than Window.
//
// If a key's backward distance d is within RelativeLogits, its score gets
// the additive bias RelativeLogits[d]. Distance zero is the current token.
// Greater distances have zero bias. GateLogits contains one sigmoid logit
// per output channel.
type RelativeGatedRow struct {
	Position, Window int
	KeyPositions     []int
	Scores, Values   []float64
	RelativeLogits   []float64
	GateLogits       []float64
}

// RelativeGated evaluates one [RelativeGatedRow] in float64. It adds the
// relative logits before stable softmax, optionally includes the sink as
// in [Attention.Row], then multiplies each output channel by its sigmoid
// gate. Scale and Mask are unused. An empty visible prefix or all visible
// scores equal to -Inf yields a zero row.
//
// Visible scores, used relative logits, and the optional sink must be
// finite or -Inf. Visible values must be finite. Gate logits may be
// infinite to represent fully open or closed gates.
func (a Attention) RelativeGated(row RelativeGatedRow) ([]float64, error) {
	d := a.HeadDim
	if d <= 0 {
		return nil, fmt.Errorf("cudaref: attention head dimension %d", d)
	}
	if row.Position < 0 || row.Window < 0 {
		return nil, fmt.Errorf("cudaref: relative attention position %d or window %d is negative", row.Position, row.Window)
	}
	n := len(row.KeyPositions)
	if len(row.Scores) != n || len(row.Values)%d != 0 || len(row.Values)/d != n || len(row.GateLogits) != d {
		return nil, fmt.Errorf("cudaref: relative attention lengths scores=%d values=%d gate=%d for %d keys and head dimension %d",
			len(row.Scores), len(row.Values), len(row.GateLogits), n, d)
	}
	if a.HasSink && !validRelativeScore(a.Sink) {
		return nil, fmt.Errorf("cudaref: relative attention sink %v", a.Sink)
	}
	for i, g := range row.GateLogits {
		if math.IsNaN(g) {
			return nil, fmt.Errorf("cudaref: relative attention gate %d is NaN", i)
		}
	}

	lo, hi := 0, n
	earliest := 0
	if row.Window > 0 {
		earliest = max(0, row.Position-(row.Window-1))
	}
	prev := -1
	for j, pos := range row.KeyPositions {
		if pos <= prev {
			return nil, fmt.Errorf("cudaref: relative attention key position %d at index %d follows %d", pos, j, prev)
		}
		prev = pos
		if pos < earliest {
			lo = j + 1
		}
		if pos > row.Position {
			hi = min(hi, j)
		}
	}

	scores := make([]float64, hi-lo)
	for j := lo; j < hi; j++ {
		s := row.Scores[j]
		if distance := row.Position - row.KeyPositions[j]; distance < len(row.RelativeLogits) {
			s += row.RelativeLogits[distance]
		}
		if !validRelativeScore(s) {
			return nil, fmt.Errorf("cudaref: relative attention score %d is %v after bias", j, s)
		}
		scores[j-lo] = s
	}
	values := row.Values[lo*d : hi*d]
	for i, v := range values {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("cudaref: relative attention value %d is %v", lo*d+i, v)
		}
	}
	out, err := a.Row(scores, nil, values)
	if err != nil {
		return nil, err
	}
	for i, g := range row.GateLogits {
		if g >= 0 {
			out[i] *= 1 / (1 + math.Exp(-g))
		} else {
			e := math.Exp(g)
			out[i] *= e / (1 + e)
		}
	}
	return out, nil
}

func validRelativeScore(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 1)
}
