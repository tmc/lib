package servestrategy

import (
	"errors"
	"fmt"
	"sort"

	"github.com/tmc/lib/egraphcore"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

// A Graph is an e-graph of serving-strategy terms: every class holds
// terms whose strategies serve the same requests to the same outputs
// within the tolerance of the rules that joined them. Each node records
// its tolerance relative to the term the class started from; a
// derivation's tolerance is the join of its nodes' (Tol).
type Graph struct {
	g    *egraph.EGraph
	root egraph.Id
	tol  map[string]nodeTol // by canonical node key
	// Applied counts rewrites made by each rule.
	Applied map[string]int
}

type nodeTol struct {
	node egraph.ENode
	tol  Tol
	rule string // the rule that made the node, "" for the input term
}

// NewGraph returns a graph holding t.
func NewGraph(t *Term) (*Graph, error) {
	if _, err := Flatten(t); err != nil {
		return nil, err
	}
	gr := &Graph{g: egraph.New(), tol: map[string]nodeTol{}, Applied: map[string]int{}}
	var add func(t *Term) egraph.Id
	add = func(t *Term) egraph.Id {
		n := egraph.ENode{Op: t.Op, Data: t.Arg}
		if t.Kid != nil {
			n.Children = []egraph.Id{add(t.Kid)}
		}
		return gr.add(n, Exact, "")
	}
	gr.root = add(t)
	return gr, nil
}

// add adds n with tolerance tol, keeping the smaller tolerance if n is
// already present.
func (gr *Graph) add(n egraph.ENode, tol Tol, rule string) egraph.Id {
	id := gr.g.Add(n)
	key := gr.g.Canonicalize(n).Key()
	if old, ok := gr.tol[key]; !ok || tol.Rank() < old.tol.Rank() {
		gr.tol[key] = nodeTol{node: n, tol: tol, rule: rule}
	}
	return id
}

// rekey recomputes the tolerance keys after unions change class IDs.
func (gr *Graph) rekey() {
	next := map[string]nodeTol{}
	keys := make([]string, 0, len(gr.tol))
	for k := range gr.tol {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		e := gr.tol[k]
		e.node = gr.g.Canonicalize(e.node)
		nk := e.node.Key()
		if old, ok := next[nk]; !ok || e.tol.Rank() < old.tol.Rank() {
			next[nk] = e
		}
	}
	gr.tol = next
}

// nodeTolOf returns the recorded tolerance of n.
func (gr *Graph) nodeTolOf(n egraph.ENode) (Tol, error) {
	e, ok := gr.tol[gr.g.Canonicalize(n).Key()]
	if !ok {
		return Tol{}, fmt.Errorf("servestrategy: no tolerance recorded for node %s", n.Key())
	}
	return e.tol, nil
}

// ErrRuleTolerance reports a rule whose stated tolerance does not cover
// a rewrite it makes.
var ErrRuleTolerance = errors.New("servestrategy: rule understates its tolerance")

// Saturate applies rules until no rule adds a node or rounds rounds
// have run. Before each rewrite it checks the rule's stated tolerance
// against the numerics table and returns an error wrapping
// ErrRuleTolerance, applying nothing more, if the rule understates it.
func (gr *Graph) Saturate(rules []Rule, rounds int) error {
	for range rounds {
		changed := false
		classes := gr.g.Classes()
		sort.Slice(classes, func(i, j int) bool { return classes[i].ID < classes[j].ID })
		for _, c := range classes {
			cid := gr.g.Find(c.ID)
			nodes := append([]egraph.ENode(nil), gr.g.Class(cid).Nodes...)
			for _, n := range nodes {
				arg, _ := n.Data.(string)
				src, err := gr.nodeTolOf(n)
				if err != nil {
					return err
				}
				for _, r := range rules {
					if r.Op != n.Op {
						continue
					}
					if r.Swap != "" {
						ok, err := gr.commute(cid, n, r, src)
						if err != nil {
							return err
						}
						changed = changed || ok
						continue
					}
					for _, rw := range r.Rewrite(arg) {
						if err := checkRule(r, arg, rw); err != nil {
							return fmt.Errorf("%w: %v", ErrRuleTolerance, err)
						}
						tol := src.Join(r.Tol)
						inner := egraph.ENode{Op: rw.Op, Data: rw.Arg, Children: n.Children}
						var id egraph.Id
						if rw.Approx == "" {
							id = gr.add(inner, tol, r.Name)
						} else {
							in := gr.add(inner, src, r.Name)
							id = gr.add(egraph.ENode{Op: "approx", Data: rw.Approx, Children: []egraph.Id{in}}, tol, r.Name)
						}
						if _, merged := gr.g.Union(cid, id); merged {
							changed = true
							gr.Applied[r.Name]++
						}
						cid = gr.g.Find(cid)
					}
				}
			}
		}
		gr.g.Rebuild()
		gr.rekey()
		if !changed {
			return nil
		}
	}
	return nil
}

// commute applies a commutation rule to n, an r.Op node in class cid:
// for each r.Swap node s in n's child class, it adds
// swap(s.arg, op(n.arg, s.child)) to cid.
func (gr *Graph) commute(cid egraph.Id, n egraph.ENode, r Rule, src Tol) (bool, error) {
	if len(n.Children) != 1 {
		return false, nil
	}
	changed := false
	kid := gr.g.Class(gr.g.Find(n.Children[0]))
	for _, s := range append([]egraph.ENode(nil), kid.Nodes...) {
		if s.Op != r.Swap || len(s.Children) != 1 {
			continue
		}
		st, err := gr.nodeTolOf(s)
		if err != nil {
			return false, err
		}
		lower := gr.add(egraph.ENode{Op: n.Op, Data: n.Data, Children: s.Children}, src, r.Name)
		upper := gr.add(egraph.ENode{Op: s.Op, Data: s.Data, Children: []egraph.Id{lower}}, st.Join(r.Tol), r.Name)
		if _, merged := gr.g.Union(cid, upper); merged {
			changed = true
			gr.Applied[r.Name]++
		}
		cid = gr.g.Find(cid)
	}
	return changed, nil
}

// A Derivation is one term of the root class and its tolerance.
type Derivation struct {
	Term *Term
	Tol  Tol
	key  string
}

// Derivations returns every acyclic term of the root class, at most
// limit of them, in a deterministic order: by tolerance rank, then by
// term text. It enumerates with egraphcore.ExtractTopK.
func (gr *Graph) Derivations(limit int) ([]Derivation, error) {
	return gr.derivations(limit, nil)
}

// derivations is Derivations with eligible excluding nodes before their
// children are enumerated.
func (gr *Graph) derivations(limit int, eligible egraphcore.TopKNodeEligible[egraph.Id, egraph.ENode]) ([]Derivation, error) {
	g := gr.g
	nodes := func(id egraph.Id) []egraph.ENode {
		c := g.Class(g.Find(id))
		if c == nil {
			return nil
		}
		out := append([]egraph.ENode(nil), c.Nodes...)
		sort.Slice(out, func(i, j int) bool { return out[i].Key() < out[j].Key() })
		return out
	}
	children := func(n egraph.ENode) []egraph.Id { return n.Children }
	var buildErr error
	build := func(class egraph.Id, n egraph.ENode, kids []egraphcore.TopKCandidate[Derivation]) (egraphcore.TopKCandidate[Derivation], error) {
		tol, err := gr.nodeTolOf(n)
		if err != nil {
			buildErr = err
			return egraphcore.TopKCandidate[Derivation]{}, err
		}
		arg, _ := n.Data.(string)
		t := &Term{Op: n.Op, Arg: arg}
		for _, k := range kids {
			t.Kid = k.Value.Term
			tol = tol.Join(k.Value.Tol)
		}
		d := Derivation{Term: t, Tol: tol, key: t.String()}
		return egraphcore.TopKCandidate[Derivation]{Value: d, Cost: float64(tol.Rank())}, nil
	}
	less := func(a, b egraphcore.TopKCandidate[Derivation]) bool {
		if a.Cost != b.Cost {
			return a.Cost < b.Cost
		}
		return a.Value.key < b.Value.key
	}
	equal := func(a, b Derivation) bool { return a.key == b.key }
	hash := func(d Derivation) string { return d.key }
	out, err := egraphcore.ExtractTopKWithHash(gr.root, limit, nodes, g.Find, children, build, eligible, less, less, equal, hash, egraphcore.NewWorkBudget(1<<30))
	if buildErr != nil {
		return nil, buildErr
	}
	if err != nil {
		return nil, err
	}
	ds := make([]Derivation, len(out))
	for i, c := range out {
		ds[i] = c.Value
	}
	return ds, nil
}

// Size returns the graph's class and node counts.
func (gr *Graph) Size() (classes, nodes int) { return gr.g.Size() }
