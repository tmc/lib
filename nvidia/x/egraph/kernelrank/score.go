package kernelrank

import (
	"fmt"
	"strings"
)

// A Ranker calls one pair of a decision. The candidates it receives carry
// no samples.
type Ranker func(d Decision, a, b Candidate) Verdict

// A Tally counts a ranker's calls against the measured order. Pairs is the
// denominator: every count below it sums to Pairs.
type Tally struct {
	Pairs int

	// Measured order exists.
	Correct   int // called the measured order
	Backwards int // called the opposite order
	Tied      int // estimates identical: no preference
	TooClose  int // declined as inside the band: "benchmark these"

	// Measured tie.
	TieAgreed int // tied or declined as too close
	Overclaim int // called an order the measurement does not show

	Unknown    int // declined: a needed record is missing
	Illegal    int // a candidate failed the legality or memory check
	Unresolved int // the decision has no noise floor, so no truth
}

func (t Tally) String() string {
	return fmt.Sprintf("pairs %d: correct %d, backwards %d, tied %d, too close %d | tie agreed %d, overclaim %d | unknown %d, illegal %d, unresolved %d",
		t.Pairs, t.Correct, t.Backwards, t.Tied, t.TooClose, t.TieAgreed, t.Overclaim, t.Unknown, t.Illegal, t.Unresolved)
}

// A PairResult is one scored pair.
type PairResult struct {
	Decision      string
	First, Second string
	Truth         Order
	Gap           float64 // measured relative difference
	Floor         float64 // the decision's noise floor the gap was judged against
	Verdict       Verdict
}

func (p PairResult) String() string {
	s := fmt.Sprintf("%s: %s vs %s: measured %s (%.1f%% apart, floor %.1f%%), model %s", p.Decision, p.First, p.Second, p.Truth, 100*p.Gap, 100*p.Floor, p.Verdict.Call)
	if p.Verdict.Reason != "" {
		s += " (" + p.Verdict.Reason + ")"
	}
	if len(p.Verdict.Reported) > 0 {
		s += "; rests on reported " + strings.Join(p.Verdict.Reported, "; ")
	}
	return s
}

// HeldOutPairs selects the pairs with at least one held-out candidate.
func HeldOutPairs(_ Decision, a, b Candidate) bool { return a.Split == HeldOut || b.Split == HeldOut }

// Score runs rank over every pair of ds that use selects (all pairs when
// use is nil) and tallies its calls against the measured order. Which
// candidate of a pair is first alternates, independent of the measurement.
func Score(ds []Decision, rank Ranker, use func(d Decision, a, b Candidate) bool) (Tally, []PairResult) {
	var t Tally
	var out []PairResult
	blind := func(c Candidate) Candidate { c.Samples = nil; return c }
	for _, d := range ds {
		for i := range d.Candidates {
			for j := i + 1; j < len(d.Candidates); j++ {
				// Corpora list candidates in the order of the knob
				// that was swept, which is often the order of their
				// times. Alternate which one is presented first so
				// position carries no information.
				a, b := d.Candidates[i], d.Candidates[j]
				if (i+j)%2 == 0 {
					a, b = b, a
				}
				if use != nil && !use(d, a, b) {
					continue
				}
				truth, gap := d.Truth(a, b)
				bd := d
				bd.Candidates, bd.Control = nil, nil
				v := rank(bd, blind(a), blind(b))
				t.Pairs++
				ordered := truth == FirstFaster || truth == SecondFaster
				switch {
				case truth == Unresolved:
					t.Unresolved++
				case v.Call == Unknown:
					t.Unknown++
				case v.Call == Illegal:
					t.Illegal++
				case !ordered && (v.Call == Benchmark || v.Call == Equal):
					t.TieAgreed++
				case !ordered:
					t.Overclaim++
				case v.Call == Benchmark:
					t.TooClose++
				case v.Call == Equal:
					t.Tied++
				case (v.Call == PickFirst) == (truth == FirstFaster):
					t.Correct++
				default:
					t.Backwards++
				}
				out = append(out, PairResult{Decision: d.ID, First: a.Name, Second: b.Name, Truth: truth, Gap: gap, Floor: d.Floor(), Verdict: v})
			}
		}
	}
	return t, out
}

// LeaveOneOut scores, for each experiment in ds, a ranker built by fit
// from every other experiment, on all pairs of the one left out. The
// tallies are summed.
func LeaveOneOut(ds []Decision, fit func(train []Decision) Ranker) (Tally, []PairResult) {
	var total Tally
	var out []PairResult
	seen := make(map[string]bool)
	for _, d := range ds {
		if seen[d.Experiment] {
			continue
		}
		seen[d.Experiment] = true
		var train, test []Decision
		for _, e := range ds {
			if e.Experiment == d.Experiment {
				test = append(test, e)
			} else {
				train = append(train, e)
			}
		}
		t, rs := Score(test, fit(train), nil)
		total = total.add(t)
		out = append(out, rs...)
	}
	return total, out
}

func (t Tally) add(u Tally) Tally {
	t.Pairs += u.Pairs
	t.Correct += u.Correct
	t.Backwards += u.Backwards
	t.Tied += u.Tied
	t.TooClose += u.TooClose
	t.TieAgreed += u.TieAgreed
	t.Overclaim += u.Overclaim
	t.Unknown += u.Unknown
	t.Illegal += u.Illegal
	t.Unresolved += u.Unresolved
	return t
}

// BenchmarkQueue lists the pairs a ranker declined as too close: the
// measurements to make next.
func BenchmarkQueue(rs []PairResult) string {
	var b strings.Builder
	for _, r := range rs {
		if r.Verdict.Call == Benchmark {
			fmt.Fprintf(&b, "%s: %s vs %s\n", r.Decision, r.First, r.Second)
		}
	}
	return b.String()
}

// Separators counts what the records say differs between the candidates
// of each pair in rs that has a measured order the ranker did not call:
// pairs it priced the same, declined as too close, or could not price.
// The counts say which missing feature would separate the most pairs. It
// returns the counts by [Differences] name, the number of such pairs,
// and how many of them record no difference at all.
func Separators(ds []Decision, rs []PairResult) (counts map[string]int, pairs, none int) {
	find := func(id, name string) (Decision, Candidate) {
		for _, d := range ds {
			if d.ID != id {
				continue
			}
			for _, c := range d.Candidates {
				if c.Name == name {
					return d, c
				}
			}
		}
		return Decision{}, Candidate{}
	}
	counts = make(map[string]int)
	for _, r := range rs {
		ordered := r.Truth == FirstFaster || r.Truth == SecondFaster
		if !ordered || r.Verdict.Call == PickFirst || r.Verdict.Call == PickSecond {
			continue
		}
		d, a := find(r.Decision, r.First)
		_, b := find(r.Decision, r.Second)
		diffs := Differences(LookupDeviceFacts(d.Device), a, b)
		pairs++
		if len(diffs) == 0 {
			none++
		}
		for _, name := range diffs {
			counts[name]++
		}
	}
	return counts, pairs, none
}
