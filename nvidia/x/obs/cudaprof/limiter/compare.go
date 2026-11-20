package limiter

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"sort"
	"strings"
)

// A Comparison says how the limiter moved between two candidate kernels.
type Comparison struct {
	// Base and Candidate are the limiter most verdicts of each set named,
	// and BaseAgreement and CandidateAgreement the fraction that named it.
	Base               Limiter `json:"base"`
	Candidate          Limiter `json:"candidate"`
	BaseAgreement      float64 `json:"base_agreement"`
	CandidateAgreement float64 `json:"candidate_agreement"`

	// LimiterChanged reports that the sets name different limiters.
	LimiterChanged bool `json:"limiter_changed"`

	// Duration compares kernel time, in ns; Speedup is base over
	// candidate median duration.
	Duration Change  `json:"duration"`
	Speedup  float64 `json:"speedup,omitempty"`

	// BaseLimiter follows the base limiter's score into the candidate: how
	// much the change relieved what limited the base.
	BaseLimiter Change `json:"base_limiter"`

	// Changes compares every score and evidence fraction both sets hold,
	// those that moved beyond noise first.
	Changes []Change `json:"changes"`

	Notes []string `json:"notes,omitempty"`
}

// A Change compares one quantity between the base and candidate sets.
//
// Base and Candidate are the medians of each set. Noise is the larger of
// the two sets' ranges (max minus min over repeats of the same kernel), the
// A/A spread. Moved reports |Delta| > Noise, and is false when either set
// has a single verdict, since its noise is then unknown.
type Change struct {
	Name      string  `json:"name"`
	Base      float64 `json:"base"`
	Candidate float64 `json:"candidate"`
	Delta     float64 `json:"delta"`
	Noise     float64 `json:"noise"`
	Moved     bool    `json:"moved"`
}

// Compare compares verdicts of a base kernel with verdicts of a candidate.
// Each set holds repeated verdicts of one kernel; give at least two of each
// so that the within-set spread measures noise.
func Compare(base, cand []*Verdict) (*Comparison, error) {
	if len(base) == 0 || len(cand) == 0 {
		return nil, errors.New("compare: empty verdict set")
	}
	if slices.Contains(base, nil) || slices.Contains(cand, nil) {
		return nil, errors.New("compare: nil verdict")
	}
	c := &Comparison{}
	c.Base, c.BaseAgreement = modal(base)
	c.Candidate, c.CandidateAgreement = modal(cand)
	c.LimiterChanged = c.Base != c.Candidate
	repeated := len(base) > 1 && len(cand) > 1
	if !repeated {
		c.Notes = append(c.Notes, "a set has one verdict: noise is unknown and nothing is reported as moved")
	}

	quantity := func(name string, get func(*Verdict) (float64, bool)) (Change, bool) {
		b, okB := values(base, get)
		k, okC := values(cand, get)
		if !okB || !okC {
			return Change{}, false
		}
		ch := Change{Name: name, Base: median(b), Candidate: median(k)}
		ch.Delta = ch.Candidate - ch.Base
		ch.Noise = max(spread(b), spread(k))
		ch.Moved = repeated && math.Abs(ch.Delta) > ch.Noise
		return ch, true
	}
	if d, ok := quantity("duration", evidenceValue("duration", false)); ok {
		c.Duration = d
		if d.Candidate > 0 {
			c.Speedup = round(d.Base / d.Candidate)
		}
	} else {
		c.Notes = append(c.Notes, "duration missing from a set")
	}
	c.BaseLimiter, _ = quantity("score."+string(c.Base), scoreOf(c.Base))

	names := map[string]bool{}
	for _, v := range slices.Concat(base, cand) {
		for _, s := range v.Scores {
			names["score."+string(s.Limiter)] = true
		}
		for _, e := range v.Evidence {
			if e.Name != "duration" {
				names[e.Name] = true
			}
		}
	}
	for _, n := range slices.Sorted(maps.Keys(names)) {
		var get func(*Verdict) (float64, bool)
		if l, ok := strings.CutPrefix(n, "score."); ok {
			get = scoreOf(Limiter(l))
		} else {
			get = evidenceValue(n, true)
		}
		if ch, ok := quantity(n, get); ok {
			c.Changes = append(c.Changes, ch)
		}
	}
	sort.SliceStable(c.Changes, func(i, j int) bool {
		a, b := c.Changes[i], c.Changes[j]
		if a.Moved != b.Moved {
			return a.Moved
		}
		return math.Abs(a.Delta)-a.Noise > math.Abs(b.Delta)-b.Noise
	})
	if c.BaseAgreement < 1 || c.CandidateAgreement < 1 {
		c.Notes = append(c.Notes, fmt.Sprintf("verdicts disagree within a set (base %.0f%%, candidate %.0f%%): the limiter is near a threshold",
			100*c.BaseAgreement, 100*c.CandidateAgreement))
	}
	return c, nil
}

// modal returns the limiter most verdicts name and the fraction naming it.
func modal(vs []*Verdict) (Limiter, float64) {
	n := map[Limiter]int{}
	for _, v := range vs {
		n[v.Limiter]++
	}
	best, count := Unknown, 0
	for _, l := range slices.Sorted(maps.Keys(n)) {
		if n[l] > count {
			best, count = l, n[l]
		}
	}
	return best, float64(count) / float64(len(vs))
}

func values(vs []*Verdict, get func(*Verdict) (float64, bool)) ([]float64, bool) {
	out := make([]float64, 0, len(vs))
	for _, v := range vs {
		x, ok := get(v)
		if !ok {
			return nil, false
		}
		out = append(out, x)
	}
	return out, true
}

// evidenceValue reads the named evidence: its fraction when it has one and
// fraction is true, else its value.
func evidenceValue(name string, fraction bool) func(*Verdict) (float64, bool) {
	return func(v *Verdict) (float64, bool) {
		for _, e := range v.Evidence {
			if e.Name == name {
				if fraction && e.Fraction != 0 {
					return e.Fraction, true
				}
				return e.Value, true
			}
		}
		return 0, false
	}
}

func scoreOf(l Limiter) func(*Verdict) (float64, bool) {
	return func(v *Verdict) (float64, bool) {
		for _, s := range v.Scores {
			if s.Limiter == l {
				return s.Score, true
			}
		}
		return 0, false
	}
}

func spread(x []float64) float64 {
	if len(x) < 2 {
		return 0
	}
	return slices.Max(x) - slices.Min(x)
}
