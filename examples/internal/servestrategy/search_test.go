package servestrategy

import (
	"crypto/sha256"
	"flag"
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

// An alt is one argument rules can put at a position, with the join
// of the rule tolerances on the path that reached it.
type alt struct {
	Rewrite
	tol Tol
}

// alternatives returns, without the e-graph, every (op, arg) rules can
// put at the position of BaselineTerm's operator op: the closure of the
// baseline argument under the rules' rewrites, with replacements by
// another operator (layers to wavepp) included and not rewritten
// further, and approx replacements unwrapped. Each carries the least
// (by Rank, first found on ties) tolerance of a path to it.
func alternatives(rules []Rule, op, arg string) []alt {
	out := []alt{{Rewrite: Rewrite{Op: op, Arg: arg}}}
	index := map[Rewrite]int{out[0].Rewrite: 0}
	for i := 0; i < len(out); i++ {
		if out[i].Op != op {
			continue
		}
		for _, r := range rules {
			if r.Op != op || r.Swap != "" {
				continue
			}
			for _, rw := range r.Rewrite(out[i].Arg) {
				next := alt{Rewrite{Op: rw.Op, Arg: rw.Arg}, out[i].tol.Join(r.Tol)}
				j, ok := index[next.Rewrite]
				switch {
				case !ok:
					index[next.Rewrite] = len(out)
					out = append(out, next)
				case next.tol.Rank() < out[j].tol.Rank():
					out[j].tol = next.tol
				}
			}
		}
	}
	return out
}

// A bruteStrategy is a strategy reached by the product enumeration,
// with the join of its positions' tolerances.
type bruteStrategy struct {
	s   Strategy
	tol Tol
}

// bruteForce returns every strategy the rules reach from BaselineTerm,
// enumerated as the product of each position's alternatives, keyed by
// strategy, with alternatives Options.Prune would exclude left out.
func bruteForce(t testing.TB, rules []Rule, hw Hardware) map[string]bruteStrategy {
	t.Helper()
	var positions [][]alt
	for u := BaselineTerm(); u.Op != "serve"; u = u.Kid {
		var alts []alt
		for _, a := range alternatives(rules, u.Op, u.Arg) {
			if !staticIllegal(a.Op, a.Arg, hw) {
				alts = append(alts, a)
			}
		}
		positions = append(positions, alts)
	}
	out := map[string]bruteStrategy{}
	var walk func(i int, b bruteStrategy)
	walk = func(i int, b bruteStrategy) {
		if i == len(positions) {
			if old, ok := out[b.s.Key()]; !ok || b.tol.Rank() < old.tol.Rank() {
				out[b.s.Key()] = b
			}
			return
		}
		for _, a := range positions[i] {
			next := b
			if err := ops[a.Op](&next.s, a.Arg); err != nil {
				t.Fatal(err)
			}
			next.tol = b.tol.Join(a.tol)
			walk(i+1, next)
		}
	}
	walk(0, bruteStrategy{s: Baseline()})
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
// product enumeration reaches, each with the join of its positions'
// rule tolerances; and every such tolerance covers what the numerics
// table and the kernel plan require (Required).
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
				for k, b := range bruteForce(t, s.rules(), hw) {
					if need := Required(base, b.s); !b.tol.Covers(need) {
						return []string{fmt.Sprintf("%s: claimed %s does not cover required %s", b.s, b.tol, need)}
					}
					want[k] = b.tol
				}
				return candidateList(want)
			},
			slices.Equal[[]string],
		),
		MaxOps: 2,
	}
	runAllOps(t, m, 12)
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
	if raceEnabled {
		t.Skip("prices every reachable strategy in one goroutine; run without -race")
	}
	hw := GB10()
	w := shortWorkload(t, 48)
	res, err := Search(BaselineTerm(), Rules(), hw, w, Options{Prune: true})
	if err != nil {
		t.Fatal(err)
	}
	var want []Choice
	base := Baseline()
	for _, b := range bruteForce(t, Rules(), hw) {
		s := b.s
		tol := b.tol.Resolve(base.BatchInvariant && s.BatchInvariant)
		if tol.Approx() > MaxApprox || len(Check(s, hw)) > 0 {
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

var determinismRuns = flag.Int("servestrategy.determinism", 3, "runs of TestGraphDeterministic; 100 for the soak")

// TestGraphDeterministic builds, saturates and enumerates the standard
// graph (pruned for GB10, as Search does) -servestrategy.determinism
// times and requires the same derivations, tolerances and rewrite
// counts each time.
func TestGraphDeterministic(t *testing.T) {
	hw := GB10()
	var first [32]byte
	for i := range max(2, *determinismRuns) {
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

// TestPriceDeterministic prices one strategy 100 times (10 under -race).
func TestPriceDeterministic(t *testing.T) {
	runs := 100
	if raceEnabled {
		runs = 10
	}
	w := shortWorkload(t, 48)
	s := Baseline()
	s.Prefix = "block"
	want, err := Price(s, w, GB10())
	if err != nil {
		t.Fatal(err)
	}
	for i := range runs {
		got, err := Price(s, w, GB10())
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Fatalf("run %d: %v, want %v", i, got, want)
		}
	}
}
