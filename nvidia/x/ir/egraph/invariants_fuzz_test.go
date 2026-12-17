package egraph

import (
	"errors"
	"testing"
)

// FuzzRebuild compares incremental congruence closure with repeated exhaustive
// scans. The model keeps a separate entry for every Add, even duplicates.
func FuzzRebuild(f *testing.F) {
	f.Add([]byte{0, 0, 1, 0, 1, 0, 2, 0, 1})          // x=y implies pair(x,y)=pair(y,x)
	f.Add([]byte{0, 0, 0, 2, 0, 3, 3, 0, 0, 1, 3, 0}) // cycle
	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 96 {
			return
		}
		g := New()
		ids := []Id{g.Add(NewLeaf("x")), g.Add(NewLeaf("y")), g.Add(NewLeaf("z"))}
		type term struct {
			op   string
			a, b int
		}
		terms := []term{{op: "x"}, {op: "y"}, {op: "z"}}
		class := []int{0, 1, 2}
		merge := func(a, b int) bool {
			from, to := class[a], class[b]
			if from == to {
				return false
			}
			for i, c := range class {
				if c == from {
					class[i] = to
				}
			}
			return true
		}
		check := func(step int) {
			g.Rebuild()
			for changed := true; changed; {
				changed = false
				for i, x := range terms {
					for j, y := range terms[:i] {
						if x.op == y.op && class[x.a] == class[y.a] && class[x.b] == class[y.b] && merge(i, j) {
							changed = true
						}
					}
				}
			}
			for i, x := range ids {
				for j, y := range ids[:i] {
					if got, want := g.Find(x) == g.Find(y), class[i] == class[j]; got != want {
						t.Fatalf("after %d bytes: terms %d and %d equal = %t, want %t", step, i, j, got, want)
					}
				}
			}
		}
		for i := 0; i+2 < len(data); i += 3 {
			a, b := int(data[i+1])%len(ids), int(data[i+2])%len(ids)
			switch data[i] % 4 {
			case 0, 1:
				op := []string{"pair", "add"}[data[i]%4]
				terms = append(terms, term{op, a, b})
				class = append(class, len(ids))
				ids = append(ids, g.Add(NewNode(op, ids[a], ids[b])))
			case 2:
				g.Union(ids[a], ids[b])
				merge(a, b)
			case 3:
				check(i + 3)
			}
		}
		check(len(data))
	})
}

// Each node reaches its predecessor and one earlier node. This guarantees
// that all nodes are reachable and gives an independent tree-size recurrence.
func FuzzSharedExtraction(f *testing.F) {
	f.Add([]byte{0})
	f.Add([]byte{0, 1, 0, 2, 4, 3})
	f.Fuzz(func(t *testing.T, edges []byte) {
		if len(edges) > 32 {
			return
		}
		g := New()
		ids := []Id{g.Add(NewLeaf("x"))}
		size := []float64{1}
		for i, v := range edges {
			j := int(v) % (i + 1)
			ids = append(ids, g.Add(NewNode("pair", ids[i], ids[j])))
			size = append(size, 1+size[i]+size[j])
		}
		limits := DefaultExtractionLimits()
		limits.MaxNodes = len(ids)
		root := ids[len(edges)]
		e, cost, stats, err := ExtractDAG(t.Context(), g, root, nil, limits)
		if err != nil || stats.Nodes != len(ids) || cost != size[len(edges)] {
			t.Fatalf("nodes %d, cost %g, error %v; want %d, %g, nil", stats.Nodes, cost, err, len(ids), size[len(edges)])
		}
		nodes := make([]*Expr, len(ids))
		for i := len(edges); i >= 0; i-- {
			nodes[i] = e
			if i > 0 {
				e = e.Children[0]
			}
		}
		for i, v := range edges {
			if nodes[i+1].Children[1] != nodes[int(v)%(i+1)] {
				t.Fatalf("unshared child at %d", i+1)
			}
		}
		if len(edges) > 0 {
			limits.MaxNodes--
			if got, _, _, err := ExtractDAG(t.Context(), g, root, nil, limits); got != nil || !errors.Is(err, ErrExtractionLimit) {
				t.Fatalf("under budget: expr present=%t, error %v", got != nil, err)
			}
		}
	})
}
