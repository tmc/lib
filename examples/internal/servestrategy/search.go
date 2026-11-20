package servestrategy

import (
	"fmt"
	"sort"
	"strconv"

	"github.com/tmc/lib/egraphcore"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// A Choice is a priced, legal strategy: the term that derives it, its
// tolerance and gates, its flags, and its cost with the basis of every
// term.
type Choice struct {
	Strategy Strategy
	Term     *Term
	Tol      Tol
	Gates    []string
	Flags    string
	Cost     Cost
	diff     []FieldDiff // from the searched term's strategy
}

// A Rejected is a strategy search did not rank, and why.
type Rejected struct {
	Strategy Strategy
	Term     *Term
	Why      string
	Reasons  []Reason // for illegal strategies
}

// A Result is the outcome of a search.
type Result struct {
	// Ranked holds the legal, priced strategies, best first: strongest
	// goodput basis (a strategy priced by extrapolation never outranks
	// one priced inside the model's envelope), then highest goodput,
	// then lowest TTFT p99, then lowest tolerance, then fewest
	// changed fields, then strategy key. Best is Ranked[0], or nil.
	Ranked []Choice
	Best   *Choice
	// Illegal, OverTolerance and Unpriced hold the strategies that are
	// refused, that carry more than MaxApprox form and lossy changes, and that
	// change a setting the cost model cannot price.
	Illegal, OverTolerance, Unpriced []Rejected
	// Derivations is the number of root-class terms enumerated, and
	// Strategies the distinct strategies they flatten to.
	Derivations, Strategies int
	// Applied counts each rule's rewrites.
	Applied map[string]int
}

// Options bound a search.
type Options struct {
	Rounds int // saturation rounds; 0 means 8
	Limit  int // derivations enumerated; 0 means 1<<20
	// Prune excludes, before enumerating children, nodes that are
	// illegal on the hardware whatever the rest of the term: TP>1, P/D
	// roles on one GPU, PP stages and WavePP in strict mode, and the fp8
	// KV cache. Every pruned node has a Check reason of its own.
	Prune bool
}

// Search saturates the term t under rules, enumerates the root class,
// and returns the strategies ranked by their cost on w and hw. It
// returns an error if a rule understates its tolerance
// (ErrRuleTolerance) or a derivation's propagated tolerance does not
// cover its change from t.
func Search(t *Term, rules []Rule, hw Hardware, w Workload, opt Options) (*Result, error) {
	if opt.Rounds == 0 {
		opt.Rounds = 8
	}
	if opt.Limit == 0 {
		opt.Limit = 1 << 20
	}
	base, err := Flatten(t)
	if err != nil {
		return nil, err
	}
	g, err := NewGraph(t)
	if err != nil {
		return nil, err
	}
	if err := g.Saturate(rules, opt.Rounds); err != nil {
		return nil, err
	}
	var eligible egraphcore.TopKNodeEligible[egraph.Id, egraph.ENode]
	if opt.Prune {
		eligible = func(_ egraph.Id, n egraph.ENode) bool {
			arg, _ := n.Data.(string)
			return !staticIllegal(n.Op, arg, hw)
		}
	}
	ds, err := g.derivations(opt.Limit, eligible)
	if err != nil {
		return nil, err
	}
	res := &Result{Derivations: len(ds), Applied: g.Applied}
	seen := map[string]bool{}
	for _, d := range ds {
		s, err := Flatten(d.Term)
		if err != nil {
			// A derivation that applies an operator twice is not a
			// strategy.
			continue
		}
		if seen[s.Key()] {
			continue // ds is ordered by tolerance: the first is the least
		}
		seen[s.Key()] = true
		if err := checkCovers("derivation "+d.Term.String(), d.Tol, base, s); err != nil {
			return nil, fmt.Errorf("servestrategy: tolerance propagation: %w", err)
		}
		// The derivation's tolerance is what its rules claim; resolved,
		// a batch-shape change is exact only between batch-invariant
		// strategies.
		tol := d.Tol.Resolve(base.BatchInvariant && s.BatchInvariant)
		switch v := Check(s, hw); {
		case tol.Approx() > MaxApprox:
			res.OverTolerance = append(res.OverTolerance, Rejected{Strategy: s, Term: d.Term, Why: "form and lossy changes " + tol.String() + ": no joint bound"})
		case len(v) > 0:
			res.Illegal = append(res.Illegal, Rejected{Strategy: s, Term: d.Term, Why: violationsString(v), Reasons: Reasons(v)})
		default:
			c, err := Price(s, w, hw)
			if err != nil {
				if !isUnpriced(err) {
					return nil, err
				}
				res.Unpriced = append(res.Unpriced, Rejected{Strategy: s, Term: d.Term, Why: err.Error()})
				continue
			}
			flags, err := s.Flags()
			if err != nil {
				return nil, err
			}
			res.Ranked = append(res.Ranked, Choice{Strategy: s, Term: d.Term, Tol: tol, Gates: tol.Gates(), Flags: flags, Cost: c, diff: Diff(base, s)})
		}
	}
	res.Strategies = len(seen)
	sortChoices(res.Ranked)
	if len(res.Ranked) > 0 {
		res.Best = &res.Ranked[0]
	}
	return res, nil
}

// sortChoices orders c best first.
func sortChoices(c []Choice) {
	sort.SliceStable(c, func(i, j int) bool {
		a, b := c[i], c[j]
		switch {
		case basisRank(a.Cost.GoodputBasis) != basisRank(b.Cost.GoodputBasis):
			return basisRank(a.Cost.GoodputBasis) < basisRank(b.Cost.GoodputBasis)
		case a.Cost.Goodput != b.Cost.Goodput:
			return a.Cost.Goodput > b.Cost.Goodput
		case a.Cost.TTFTP99MS != b.Cost.TTFTP99MS:
			return a.Cost.TTFTP99MS < b.Cost.TTFTP99MS
		case a.Tol.Rank() != b.Tol.Rank():
			return a.Tol.Rank() < b.Tol.Rank()
		case len(a.diff) != len(b.diff):
			return len(a.diff) < len(b.diff)
		}
		return a.Strategy.Key() < b.Strategy.Key()
	})
}

// staticIllegal reports whether a node is illegal on hw whatever term it
// is in: each case is a Check reason that depends on this operator
// alone.
func staticIllegal(op, arg string, hw Hardware) bool {
	switch op {
	case "tp":
		n, err := strconv.Atoi(arg)
		return err == nil && n > 1 && (hw.Strict || hw.GPUs < n)
	case "pd":
		return arg != "off" && hw.GPUs < 2
	case "layers":
		n, err := strconv.Atoi(arg)
		return err == nil && n > 1 && hw.Strict
	case "wavepp":
		return hw.Strict
	case "kv":
		return arg == "fp8"
	case "invariant":
		return arg == "on" && hw.Strict
	}
	return false
}
