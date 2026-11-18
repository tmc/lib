package sass

import (
	"fmt"
	"slices"
	"sort"
)

// A WitnessPair is one root in the value-graph bisimulation between two
// compilations of a function.
type WitnessPair struct {
	Root       string
	BeforePC   uint64
	AfterPC    uint64
	BeforeExpr string
	AfterExpr  string
	Class      int
	Equal      bool
}

func (w WitnessPair) String() string {
	status := "=="
	if !w.Equal {
		status = "!="
	}
	return fmt.Sprintf("%s: before(%#04x) %s %s after(%#04x) %s [class=%d]",
		w.Root, w.BeforePC, w.BeforeExpr, status, w.AfterPC, w.AfterExpr, w.Class)
}

// CompareWithWitness compares two compilations of one function and returns the
// matched (or mismatched) value-graph root pairs as a witness.
func CompareWithWitness(before, after *Function) (Result, []WitnessPair) {
	r := Result{Function: before.Name}
	g := newGraph()
	a, b := build(g, 0, before), build(g, 1, after)
	switch {
	case a.why != "":
		r.Reason = "before: " + a.why
		return r, nil
	case b.why != "":
		r.Reason = "after: " + b.why
		return r, nil
	case len(a.blocks) != len(b.blocks) || !slices.Equal(a.edges, b.edges):
		r.Reason = fmt.Sprintf("control flow differs: %d blocks, %d edges before; %d blocks, %d edges after",
			len(a.blocks), len(a.edges), len(b.blocks), len(b.edges))
		return r, nil
	}

	keys := map[string]bool{}
	for k := range a.roots {
		keys[k] = true
	}
	for k := range b.roots {
		keys[k] = true
	}
	sorted := make([]string, 0, len(keys))
	for k := range keys {
		sorted = append(sorted, k)
	}
	sort.Strings(sorted)

	class := g.classes()
	pairs := make([]WitnessPair, 0, len(sorted))
	for _, k := range sorted {
		x, okx := a.roots[k]
		y, oky := b.roots[k]
		if !okx || !oky {
			r.Verdict = Different
			r.Reason = fmt.Sprintf("%s is only %s", k, map[bool]string{true: "before", false: "after"}[okx])
			return r, pairs
		}
		eq := class[x] == class[y]
		pairs = append(pairs, WitnessPair{
			Root:       k,
			BeforePC:   g.nodes[x].pc[0],
			AfterPC:    g.nodes[y].pc[1],
			BeforeExpr: g.expr(x, 3),
			AfterExpr:  g.expr(y, 3),
			Class:      class[x],
			Equal:      eq,
		})
		if !eq {
			d, ok := explain(g, class, x, y)
			if !ok {
				r.Reason = k + ": differs, but no single operation differs (values move between loop iterations or blocks)"
				return r, pairs
			}
			dx, dy := d.x(), d.y()
			r.Before, r.After = g.nodes[dx].pc[0], g.nodes[dy].pc[1]
			r.Reason = fmt.Sprintf("%s: before %#x %s; after %#x %s", k, r.Before, g.expr(dx, 2), r.After, g.expr(dy, 2))
			var why string
			r.Verdict, why = classify(g, class, d)
			if why != "" {
				r.Reason = why + ": " + r.Reason
			}
			if r.Verdict == Unknown {
				r.Before, r.After = 0, 0
			}
			return r, pairs
		}
	}
	r.Verdict = Equal
	r.Assumes = g.sharedUndefined(a.roots, b.roots)
	return r, pairs
}
