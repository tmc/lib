package servestrategy

import (
	"crypto/sha256"
	"fmt"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/model"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// shortWorkload is the first n requests of the GB10 workload.
func shortWorkload(t testing.TB, n int) Workload {
	t.Helper()
	w, err := LongSessionGB10()
	if err != nil {
		t.Fatal(err)
	}
	w.Requests = w.Requests[:n]
	return w
}

// alternatives returns, without the e-graph, every (op, arg) rules can
// put at the position of BaselineTerm's operator op: the closure of the
// baseline argument under the rules' rewrites, with replacements by
// another operator (layers to wavepp) included and not rewritten
// further, and approx replacements unwrapped.
func alternatives(rules []Rule, op, arg string) []Rewrite {
	out := []Rewrite{{Op: op, Arg: arg}}
	seen := map[Rewrite]bool{out[0]: true}
	for i := 0; i < len(out); i++ {
		if out[i].Op != op {
			continue
		}
		for _, r := range rules {
			if r.Op != op || r.Swap != "" {
				continue
			}
			for _, rw := range r.Rewrite(out[i].Arg) {
				alt := Rewrite{Op: rw.Op, Arg: rw.Arg}
				if !seen[alt] {
					seen[alt] = true
					out = append(out, alt)
				}
			}
		}
	}
	return out
}

// bruteForce returns every strategy the rules reach from BaselineTerm,
// enumerated as the product of each position's alternatives, keyed by
// strategy, with alternatives Options.Prune would exclude left out.
func bruteForce(t testing.TB, rules []Rule, hw Hardware) map[string]Strategy {
	t.Helper()
	var positions [][]Rewrite
	for u := BaselineTerm(); u.Op != "serve"; u = u.Kid {
		var alts []Rewrite
		for _, a := range alternatives(rules, u.Op, u.Arg) {
			if !staticIllegal(a.Op, a.Arg, hw) {
				alts = append(alts, a)
			}
		}
		positions = append(positions, alts)
	}
	out := map[string]Strategy{}
	var walk func(i int, s Strategy)
	walk = func(i int, s Strategy) {
		if i == len(positions) {
			out[s.Key()] = s
			return
		}
		for _, a := range positions[i] {
			next := s
			if err := ops[a.Op](&next, a.Arg); err != nil {
				t.Fatal(err)
			}
			walk(i+1, next)
		}
	}
	walk(0, Baseline())
	return out
}

// graphStrategies returns the least-tolerance derivation of each
// strategy in the saturated graph of rules, keyed by strategy.
func graphStrategies(t testing.TB, rules []Rule, hw Hardware) map[string]Derivation {
	t.Helper()
	g, err := NewGraph(BaselineTerm())
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Saturate(rules, 8); err != nil {
		t.Fatal(err)
	}
	ds, err := g.derivations(1<<20, func(_ egraph.Id, n egraph.ENode) bool {
		arg, _ := n.Data.(string)
		return !staticIllegal(n.Op, arg, hw)
	})
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]Derivation{}
	for _, d := range ds {
		s, err := Flatten(d.Term)
		if err != nil {
			continue
		}
		if _, ok := out[s.Key()]; !ok {
			out[s.Key()] = d
		}
	}
	return out
}

// candidates is what the e-graph and the brute force must agree on:
// each reachable strategy and its tolerance.
func candidateList(m map[string]Tol) []string {
	var out []string
	for k, tol := range m {
		out = append(out, k+" "+tol.String())
	}
	sort.Strings(out)
	return out
}

// A ruleSet is a subset of the standard rules. The graph side and the
// brute-force side of the differential each hold one.
type ruleSet struct{ on []bool }

func (r *ruleSet) rules() []Rule {
	var out []Rule
	for i, x := range Rules() {
		if r.on[i] {
			out = append(out, x)
		}
	}
	return out
}

// TestGraphMatchesBruteForce is a fuzztape/model differential test: for
// random subsets of the standard rules, the strategies the e-graph
// derives, each with its least propagated tolerance, equal those a plain
// product enumeration reaches, each with the tolerance the numerics
// table requires of it.
func TestGraphMatchesBruteForce(t *testing.T) {
	hw := GB10()
	n := len(Rules())
	type pair = model.Pair[*ruleSet, *ruleSet]
	m := fuzztape.Machine[pair]{
		Init: func(ft *fuzztape.T) pair {
			on := make([]bool, n)
			for i := range on {
				on[i] = ft.Bool()
			}
			return pair{SUT: &ruleSet{slices.Clone(on)}, Model: &ruleSet{on}}
		},
		Ops: []fuzztape.Op[pair]{
			model.Do("toggle", fuzztape.IntRange(0, n-1),
				func(s *ruleSet, i int) { s.on[i] = !s.on[i] },
				func(s *ruleSet, i int) { s.on[i] = !s.on[i] }),
		},
		Check: model.EqualFunc(
			func(s *ruleSet) []string {
				got := map[string]Tol{}
				for k, d := range graphStrategies(t, s.rules(), hw) {
					got[k] = d.Tol
				}
				return candidateList(got)
			},
			func(s *ruleSet) []string {
				want := map[string]Tol{}
				base := Baseline()
				for k, st := range bruteForce(t, s.rules(), hw) {
					want[k] = Required(base, st)
				}
				return candidateList(want)
			},
			slices.Equal[[]string],
		),
		MaxOps: 2,
	}
	m.Run(t, 12)
}

func ruleNames(rs []Rule) []string {
	n := make([]string, len(rs))
	for i, r := range rs {
		n[i] = r.Name
	}
	return n
}

func listDiff(got, want []string) string {
	var b strings.Builder
	g := map[string]bool{}
	for _, x := range got {
		g[x] = true
	}
	w := map[string]bool{}
	for _, x := range want {
		w[x] = true
		if !g[x] {
			fmt.Fprintf(&b, "  missing from graph: %s\n", x)
		}
	}
	for _, x := range got {
		if !w[x] {
			fmt.Fprintf(&b, "  extra in graph:     %s\n", x)
		}
	}
	return b.String()
}

// TestSearchMatchesBruteForce checks the full search, legality and
// pricing included, against ranking the brute-force strategies with the
// same pipeline: the extracted best is the argmin over every legal,
// priced strategy the rules reach.
func TestSearchMatchesBruteForce(t *testing.T) {
	hw := GB10()
	w := shortWorkload(t, 48)
	res, err := Search(BaselineTerm(), Rules(), hw, w, Options{Prune: true})
	if err != nil {
		t.Fatal(err)
	}
	var want []Choice
	base := Baseline()
	for _, s := range bruteForce(t, Rules(), hw) {
		tol := Required(base, s)
		if len(tol.Lossy) > MaxLossy || len(Check(s, hw)) > 0 {
			continue
		}
		c, err := Price(s, w, hw)
		if isUnpriced(err) {
			continue
		}
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, Choice{Strategy: s, Tol: tol, Cost: c, diff: Diff(base, s)})
	}
	sortChoices(want)
	if len(res.Ranked) != len(want) {
		t.Fatalf("search ranked %d strategies, brute force %d", len(res.Ranked), len(want))
	}
	for i := range want {
		if res.Ranked[i].Strategy.Key() != want[i].Strategy.Key() {
			t.Fatalf("rank %d: search %s, brute force %s", i, res.Ranked[i].Strategy, want[i].Strategy)
		}
	}
	for _, r := range Rules() {
		if res.Applied[r.Name] == 0 {
			t.Errorf("rule %s never applied", r.Name)
		}
	}
	t.Logf("%d ranked, best %s goodput %.0f %s", len(want), res.Best.Strategy, res.Best.Cost.Goodput, res.Best.Cost.GoodputBasis)
}

// TestGraphDeterministic builds, saturates and enumerates the standard
// graph (pruned for GB10, as Search does) 100 times and requires the
// same derivations, tolerances and rewrite counts each time.
func TestGraphDeterministic(t *testing.T) {
	hw := GB10()
	var first [32]byte
	for i := range 100 {
		g, err := NewGraph(BaselineTerm())
		if err != nil {
			t.Fatal(err)
		}
		if err := g.Saturate(Rules(), 8); err != nil {
			t.Fatal(err)
		}
		ds, err := g.derivations(1<<20, func(_ egraph.Id, n egraph.ENode) bool {
			arg, _ := n.Data.(string)
			return !staticIllegal(n.Op, arg, hw)
		})
		if err != nil {
			t.Fatal(err)
		}
		h := sha256.New()
		for _, d := range ds {
			fmt.Fprintln(h, d.Term, d.Tol)
		}
		names := make([]string, 0, len(g.Applied))
		for k := range g.Applied {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, k := range names {
			fmt.Fprintln(h, k, g.Applied[k])
		}
		var sum [32]byte
		copy(sum[:], h.Sum(nil))
		if i == 0 {
			first = sum
		} else if sum != first {
			t.Fatalf("run %d: derivations differ from run 0", i)
		}
	}
}

// TestPriceDeterministic prices one strategy 100 times.
func TestPriceDeterministic(t *testing.T) {
	w := shortWorkload(t, 48)
	s := Baseline()
	s.Prefix = "block"
	want, err := Price(s, w, GB10())
	if err != nil {
		t.Fatal(err)
	}
	for i := range 100 {
		got, err := Price(s, w, GB10())
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("run %d: %v, want %v", i, got, want)
		}
	}
}
