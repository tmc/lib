// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"fmt"
	"math"
)

// A MarkovHead is DSpark's causal head. It corrects each draft row's logits
// with a rank-Rank bias conditioned on the previous token,
//
//	logits'[v] = logits[v] + Σ_k W2[v][k]·W1[prev][k],
//
// and gates the rollout with a confidence probe over the row's hidden state
// and that rank state. W1 and W2 are [Vocab][Rank] row-major; Confidence
// holds Width+Rank weights.
type MarkovHead struct {
	Vocab, Rank, Width int
	W1, W2, Confidence []float32
}

func (m *MarkovHead) valid() bool {
	return m.Vocab > 0 && m.Rank > 0 && m.Width > 0 &&
		len(m.W1) == m.Vocab*m.Rank && len(m.W2) == len(m.W1) && len(m.Confidence) == m.Width+m.Rank
}

// Rollout greedily proposes up to rows tokens, left to right. logits holds
// rows of Vocab backbone logits and hidden rows of Width final hidden
// values; previous is the anchor. Row r's token conditions on row r-1's.
//
// Before accepting row r, Rollout computes the confidence
// σ(Confidence·[hidden[r], W1[prev]]) and stops if it is below threshold;
// a zero threshold never stops. It returns the proposal and the confidence
// of every row it examined, so len(probabilities) can exceed
// len(proposal) by one.
//
// The bias and confidence dot products use fused float32 multiply-adds
// in input order, as in ds4-min's recorded DSpark head reference.
func (m *MarkovHead) Rollout(logits, hidden []float32, rows, previous int, threshold float32) (proposal []int, probabilities []float32, err error) {
	if !m.valid() || rows < 1 || previous < 0 || previous >= m.Vocab || math.IsNaN(float64(threshold)) || threshold < 0 || threshold > 1 {
		return nil, nil, fmt.Errorf("markov rollout: %w", errShape)
	}
	vocab, rank, width := m.Vocab, m.Rank, m.Width
	if len(logits) != rows*vocab || len(hidden) != rows*width {
		return nil, nil, fmt.Errorf("markov rollout: %w", errShape)
	}
	if !finite(logits, hidden, m.W1, m.W2, m.Confidence) {
		return nil, nil, fmt.Errorf("markov rollout: nonfinite input")
	}
	proposal = make([]int, 0, rows)
	probabilities = make([]float32, 0, rows)
	for row := 0; row < rows; row++ {
		state := m.W1[previous*rank : (previous+1)*rank]
		best, bestValue := 0, float32(math.Inf(-1))
		for token := 0; token < vocab; token++ {
			bias := float32(0)
			for k := 0; k < rank; k++ {
				bias = fma32(m.W2[token*rank+k], state[k], bias)
			}
			value := logits[row*vocab+token] + bias
			if math.IsInf(float64(value), 0) || math.IsNaN(float64(value)) {
				return nil, nil, fmt.Errorf("markov rollout: nonfinite bias")
			}
			if value > bestValue {
				best, bestValue = token, value
			}
		}
		z := float32(0)
		for k := 0; k < width; k++ {
			z = fma32(m.Confidence[k], hidden[row*width+k], z)
		}
		for k := 0; k < rank; k++ {
			z = fma32(m.Confidence[width+k], state[k], z)
		}
		if math.IsNaN(float64(z)) || math.IsInf(float64(z), 0) {
			return nil, nil, fmt.Errorf("markov rollout: nonfinite confidence")
		}
		p := float32(1 / (1 + math.Exp(-float64(z))))
		probabilities = append(probabilities, p)
		if p < threshold {
			break
		}
		proposal = append(proposal, best)
		previous = best
	}
	return proposal, probabilities, nil
}

// A FoldedHead is DNeo's fused causal head, as released. For draft position
// p with previous token prev and final hidden state h:
//
//	proj   = HiddenProjection·h
//	latent = a_p·FoldedEmbed[prev] + b_p·LatentProjection·(Codebook[prev] ⊙ proj)
//	logits = (a_p+b_p)·base + OutProjection·latent
//
// where base is the target's lm_head applied to h, a = DSparkScale and
// b = DF2Scale. The first term is DSpark's low-rank head, the second
// DFlash-2's score head evaluated against the whole vocabulary, combined in
// the shared latent space before one up-projection.
//
// Matrices are PyTorch layout, [out][in] row-major: HiddenProjection
// [Rank][Width], Codebook [Vocab][Rank], FoldedEmbed [Vocab][Folded],
// LatentProjection [Folded][Rank], OutProjection [Vocab][Folded].
type FoldedHead struct {
	Vocab, Width, Rank, Folded int

	HiddenProjection, Codebook, FoldedEmbed, LatentProjection, OutProjection []float32
	DSparkScale, DF2Scale                                                    []float32
}

func (f *FoldedHead) valid() bool {
	return f.Vocab > 0 && f.Width > 0 && f.Rank > 0 && f.Folded > 0 &&
		len(f.HiddenProjection) == f.Rank*f.Width &&
		len(f.Codebook) == f.Vocab*f.Rank &&
		len(f.FoldedEmbed) == f.Vocab*f.Folded &&
		len(f.LatentProjection) == f.Folded*f.Rank &&
		len(f.OutProjection) == f.Vocab*f.Folded &&
		len(f.DSparkScale) > 0 && len(f.DF2Scale) == len(f.DSparkScale)
}

// Positions returns the number of draft positions the head has scales for.
func (f *FoldedHead) Positions() int { return len(f.DSparkScale) }

// Project returns HiddenProjection·h.
func (f *FoldedHead) Project(h []float32) ([]float32, error) {
	if !f.valid() || len(h) != f.Width {
		return nil, fmt.Errorf("folded project: %w", errShape)
	}
	return matvec(f.HiddenProjection, h, f.Rank), nil
}

// Latent returns the head's latent code for position p after token prev,
// given proj = Project(h).
func (f *FoldedHead) Latent(proj []float32, prev, p int) ([]float32, error) {
	if !f.valid() || len(proj) != f.Rank || prev < 0 || prev >= f.Vocab || p < 0 || p >= f.Positions() {
		return nil, fmt.Errorf("folded latent: %w", errShape)
	}
	code := f.Codebook[prev*f.Rank:][:f.Rank]
	inter := make([]float32, f.Rank)
	for k := range inter {
		inter[k] = code[k] * proj[k]
	}
	df2 := matvec(f.LatentProjection, inter, f.Folded)
	a, b := f.DSparkScale[p], f.DF2Scale[p]
	embed := f.FoldedEmbed[prev*f.Folded:][:f.Folded]
	latent := make([]float32, f.Folded)
	for i := range latent {
		latent[i] = a*embed[i] + b*df2[i]
	}
	return latent, nil
}

// Logits returns the corrected logits for position p from the base logits
// (Vocab values) and the latent code.
func (f *FoldedHead) Logits(base, latent []float32, p int) ([]float32, error) {
	if !f.valid() || len(base) != f.Vocab || len(latent) != f.Folded || p < 0 || p >= f.Positions() {
		return nil, fmt.Errorf("folded logits: %w", errShape)
	}
	s := f.DSparkScale[p] + f.DF2Scale[p]
	out := matvec(f.OutProjection, latent, f.Vocab)
	for v := range out {
		out[v] += s * base[v]
	}
	return out, nil
}

// Rollout greedily proposes rows tokens: row r takes the argmax of its
// corrected logits after the token chosen at row r-1, row 0 after anchor.
// base holds rows of Vocab target-head logits, hidden rows of Width values.
// Ties go to the lowest token id. For sampled drafting call [FoldedHead.Latent]
// and [FoldedHead.Logits] per row and sample from the result.
func (f *FoldedHead) Rollout(base, hidden []float32, rows, anchor int) ([]int32, error) {
	if !f.valid() || rows < 1 || rows > f.Positions() || len(base) != rows*f.Vocab || len(hidden) != rows*f.Width {
		return nil, fmt.Errorf("folded rollout: %w", errShape)
	}
	out := make([]int32, rows)
	prev := anchor
	for r := range rows {
		proj, err := f.Project(hidden[r*f.Width:][:f.Width])
		if err != nil {
			return nil, err
		}
		latent, err := f.Latent(proj, prev, r)
		if err != nil {
			return nil, err
		}
		logits, err := f.Logits(base[r*f.Vocab:][:f.Vocab], latent, r)
		if err != nil {
			return nil, err
		}
		prev = int(Argmax(logits))
		out[r] = int32(prev)
	}
	return out, nil
}

// Argmax returns the index of the largest value, the lowest on ties, or -1
// if every value is NaN.
func Argmax(x []float32) int32 {
	best, bestValue := int32(-1), float32(0)
	for i, v := range x {
		if v != v {
			continue
		}
		if best < 0 || v > bestValue {
			best, bestValue = int32(i), v
		}
	}
	return best
}

// matvec returns m·x for m [rows][len(x)] row-major, float32 accumulation in
// column order.
func matvec(m, x []float32, rows int) []float32 {
	cols := len(x)
	out := make([]float32, rows)
	for r := range rows {
		row := m[r*cols:][:cols]
		var s float32
		for c, w := range row {
			s += w * x[c]
		}
		out[r] = s
	}
	return out
}
