package parity

import (
	"fmt"
	"math"
)

// An ExactResult is the exact-match contract's verdict and evidence.
type ExactResult struct {
	Verdict    Verdict
	Comparison Comparison
	Floor      Floor
}

func (r ExactResult) String() string {
	return fmt.Sprintf("exact: %v: %v; %v", r.Verdict, r.Comparison, r.Floor)
}

// Exact is the exact-match contract: every request's tokens in got must
// equal ref's. A mismatch fails only if more requests differ than the
// floor allows; see [Floor.Admit].
func Exact(ref, got [][]int32, floor Floor) (ExactResult, error) {
	c, err := Compare(ref, got)
	if err != nil {
		return ExactResult{}, err
	}
	v, err := floor.Admit(c)
	if err != nil {
		return ExactResult{}, err
	}
	return ExactResult{Verdict: v, Comparison: c, Floor: floor}, nil
}

// A Step is one generated position of a token stream.
type Step struct {
	Token int32

	// Logits holds some of the step's logits by token, such as its top k
	// and probe tokens; nil if none were recorded.
	Logits map[int32]float32

	// Gap is the step's top logit less its second, or NaN if unrecorded.
	Gap float32
}

// A Stream is a generated token sequence with whatever logits were
// recorded along it.
type Stream []Step

// Tokens returns the stream's tokens.
func (s Stream) Tokens() []int32 {
	ids := make([]int32, len(s))
	for i, st := range s {
		ids[i] = st.Token
	}
	return ids
}

// A Divergence is the first position at which two streams differ, and
// the reference's logit margin there: its own token's logit less the
// other stream's token's.
type Divergence struct {
	Verdict Verdict
	Step    int // -1 if the streams are equal

	RefToken, GotToken int32 // -1 for a stream that ended

	// Margin is the reference's margin at Step. If Exact is false it is
	// a lower bound, the reference's top-two gap, because the reference
	// recorded no logit for GotToken.
	Margin float32
	Exact  bool

	Tie float32 // the A/A margin floor the verdict used
}

func (d Divergence) String() string {
	if d.Step < 0 {
		return "first divergence: pass: streams equal"
	}
	kind := "margin"
	if !d.Exact {
		kind = "margin >="
	}
	return fmt.Sprintf("first divergence: %v: step %d ref %d got %d, %s %.6g (tie floor %.6g)",
		d.Verdict, d.Step, d.RefToken, d.GotToken, kind, d.Margin, d.Tie)
}

// FirstDivergence is the first-divergence contract. It finds the first
// step at which got differs from ref and classifies it by ref's margin
// there against tie, the largest margin at which an arm was seen to flip
// its own greedy choice A/A:
//
//   - [Pass]: the streams are equal;
//   - [BelowFloor]: the margin is known and below tie, a near-tie the
//     floor cannot tell from a defect;
//   - [Fail]: the margin, or its lower bound, is at least tie, or one
//     stream ends early;
//   - [NoEvidence]: ref recorded neither logit at the step nor a gap
//     at least tie.
//
// Steps after the first divergence are not compared: their inputs differ.
func FirstDivergence(ref, got Stream, tie float32) (Divergence, error) {
	if tie < 0 || math.IsNaN(float64(tie)) || math.IsInf(float64(tie), 0) {
		return Divergence{}, fmt.Errorf("parity: tie floor %g", tie)
	}
	d := Divergence{Step: -1, Tie: tie, RefToken: -1, GotToken: -1}
	n := min(len(ref), len(got))
	i := 0
	for i < n && ref[i].Token == got[i].Token {
		i++
	}
	if i == n {
		if len(ref) == len(got) {
			return d, nil
		}
		d.Step, d.Verdict = n, Fail
		if i < len(ref) {
			d.RefToken = ref[i].Token
		}
		if i < len(got) {
			d.GotToken = got[i].Token
		}
		return d, nil
	}
	d.Step, d.RefToken, d.GotToken = i, ref[i].Token, got[i].Token
	r, ok := ref[i].Logits[d.RefToken]
	g, okg := ref[i].Logits[d.GotToken]
	switch {
	case ok && okg:
		if !finite(r) || !finite(g) {
			return Divergence{}, fmt.Errorf("parity: step %d: nonfinite logits %g, %g", i, r, g)
		}
		if r < g {
			return Divergence{}, fmt.Errorf("parity: step %d: reference chose %d at logit %g over %d at %g", i, d.RefToken, r, d.GotToken, g)
		}
		d.Margin, d.Exact = r-g, true
		if d.Margin < tie {
			d.Verdict = BelowFloor
		} else {
			d.Verdict = Fail
		}
	case finite(ref[i].Gap) && ref[i].Gap >= tie:
		d.Margin, d.Verdict = ref[i].Gap, Fail
	default:
		d.Margin, d.Verdict = ref[i].Gap, NoEvidence
	}
	return d, nil
}

func finite(x float32) bool {
	return !math.IsNaN(float64(x)) && !math.IsInf(float64(x), 0)
}

// A TVResult is the total-variation contract's verdict and evidence.
type TVResult struct {
	Verdict Verdict
	TV      float64
	Bound   float64
	Floor   Spread
}

func (r TVResult) String() string {
	return fmt.Sprintf("total variation: %v: %.6g, bound %.6g, %v", r.Verdict, r.TV, r.Bound, r.Floor)
}

// TotalVariation returns the total-variation distance between two
// next-token distributions, half the L1 distance. Each must be
// nonnegative and sum to 1 within 1e-4.
func TotalVariation(p, q []float64) (float64, error) {
	if len(p) != len(q) {
		return 0, fmt.Errorf("parity: distributions of %d and %d tokens", len(p), len(q))
	}
	if err := checkDistribution(p); err != nil {
		return 0, err
	}
	if err := checkDistribution(q); err != nil {
		return 0, err
	}
	var sum float64
	for i := range p {
		sum += math.Abs(p[i] - q[i])
	}
	return sum / 2, nil
}

func checkDistribution(p []float64) error {
	var sum float64
	for i, x := range p {
		if math.IsNaN(x) || x < 0 || math.IsInf(x, 0) {
			return fmt.Errorf("parity: probability %g at token %d", x, i)
		}
		sum += x
	}
	if math.Abs(sum-1) > 1e-4 {
		return fmt.Errorf("parity: probabilities sum to %g", sum)
	}
	return nil
}

// TVBound is the total-variation contract: the distance between the
// next-token distributions p and q must be at most bound. A distance
// beyond the bound fails only if it also exceeds the floor's A/A spread.
func TVBound(p, q []float64, bound float64, floor Spread) (TVResult, error) {
	tv, err := TotalVariation(p, q)
	if err != nil {
		return TVResult{}, err
	}
	v, err := judge(tv, bound, floor)
	if err != nil {
		return TVResult{}, err
	}
	return TVResult{Verdict: v, TV: tv, Bound: bound, Floor: floor}, nil
}

// A LossResult is the corpus-loss contract's verdict and evidence.
type LossResult struct {
	Verdict  Verdict
	Tokens   int
	Ref, Got float64 // mean negative log-likelihood, nats per token
	Delta    float64 // Got - Ref
	Bound    float64
	Floor    Spread
}

// PPL returns the perplexities of the two arms.
func (r LossResult) PPL() (ref, got float64) {
	return math.Exp(r.Ref), math.Exp(r.Got)
}

func (r LossResult) String() string {
	pr, pg := r.PPL()
	return fmt.Sprintf("corpus loss: %v: %d tokens, %.6g -> %.6g nats (ppl %.6g -> %.6g), delta %+.6g, bound %.6g, %v",
		r.Verdict, r.Tokens, r.Ref, r.Got, pr, pg, r.Delta, r.Bound, r.Floor)
}

// CorpusLoss is the corpus-loss contract. ref and got are the two arms'
// per-token negative log-likelihoods over the same corpus, in nats. The
// candidate's mean loss may exceed the reference's by at most bound; a
// lower loss always passes. An excess beyond the bound fails only if it
// also exceeds the floor's A/A spread.
func CorpusLoss(ref, got []float64, bound float64, floor Spread) (LossResult, error) {
	if len(ref) != len(got) || len(ref) == 0 {
		return LossResult{}, fmt.Errorf("parity: corpus loss over %d and %d tokens", len(ref), len(got))
	}
	r := LossResult{Tokens: len(ref), Bound: bound, Floor: floor}
	for i := range ref {
		if math.IsNaN(ref[i]) || math.IsNaN(got[i]) || ref[i] < 0 || got[i] < 0 || math.IsInf(ref[i], 0) || math.IsInf(got[i], 0) {
			return LossResult{}, fmt.Errorf("parity: token %d losses %g, %g", i, ref[i], got[i])
		}
		r.Ref += ref[i]
		r.Got += got[i]
	}
	r.Ref /= float64(len(ref))
	r.Got /= float64(len(got))
	r.Delta = r.Got - r.Ref
	v, err := judge(max(r.Delta, 0), bound, floor)
	if err != nil {
		return LossResult{}, err
	}
	r.Verdict = v
	return r, nil
}
