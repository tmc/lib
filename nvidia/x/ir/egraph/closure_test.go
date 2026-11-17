package egraph

import (
	"math/rand/v2"
	"strings"
	"testing"
)

func TestCheckClosed(t *testing.T) {
	// fab builds f(a), f(b) and unions a with b.
	fab := func() *EGraph {
		g := New()
		a, b := g.Add(NewLeaf("a")), g.Add(NewLeaf("b"))
		g.Add(NewNode("f", a))
		g.Add(NewNode("f", b))
		g.Union(a, b)
		return g
	}
	for _, tt := range []struct {
		name  string
		graph func() *EGraph
		want  string // substring of the error; "" for none
	}{
		{"empty", New, ""},
		{"rebuilt", func() *EGraph {
			g := fab()
			g.Rebuild()
			return g
		}, ""},
		{"pending", func() *EGraph {
			g := fab()
			return g
		}, "rebuild pending: 1 worklist entries"},
		{"rebuild skipped", func() *EGraph {
			g := fab()
			g.worklist = nil
			return g
		}, "are congruent: both hold f("},
		{"data differs", func() *EGraph {
			g := New()
			a, b := g.Add(NewLeaf("a")), g.Add(NewLeaf("b"))
			g.Add(ENode{Op: "f", Data: 1, Children: []Id{a}})
			g.Add(ENode{Op: "f", Data: 2, Children: []Id{b}})
			g.Union(a, b)
			g.Rebuild()
			return g
		}, ""},
		{"data differs, rebuild skipped", func() *EGraph {
			g := New()
			a, b := g.Add(NewLeaf("a")), g.Add(NewLeaf("b"))
			g.Add(ENode{Op: "f", Data: 1, Children: []Id{a}})
			g.Add(ENode{Op: "f", Data: 1, Children: []Id{b}})
			g.Union(a, b)
			g.worklist = nil
			return g
		}, "are congruent: both hold f{1}("},
		{"memo lost", func() *EGraph {
			g := fab()
			g.Rebuild()
			g.storage().ResetMemo()
			return g
		}, "hash-cons does not find class"},
		{"memo stale", func() *EGraph {
			// f(a) and f(b) stay apart when a and b do; the memo entry for
			// f(b) is then pointed at f(a)'s class.
			g := New()
			a, b := g.Add(NewLeaf("a")), g.Add(NewLeaf("b"))
			fa := g.Add(NewNode("f", a))
			g.Add(NewNode("f", b))
			g.storage().ResetMemo()
			g.storage().AddMemoCandidate(NewLeaf("a").Key(), a)
			g.storage().AddMemoCandidate(NewLeaf("b").Key(), b)
			g.storage().AddMemoCandidate(NewNode("f", a).Key(), fa)
			g.storage().AddMemoCandidate(NewNode("f", b).Key(), fa)
			return g
		}, "hash-cons does not find class"},
		{"subsumed ignored", func() *EGraph {
			g := New()
			a, b := g.Add(NewLeaf("a")), g.Add(NewLeaf("b"))
			g.Add(ENode{Op: "f", Children: []Id{a}, Subsumed: true})
			g.Add(NewNode("f", b))
			g.Union(a, b)
			g.worklist = nil
			return g
		}, "are congruent"},
		{"nil", func() *EGraph { return nil }, "nil graph"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			err := CheckClosed(tt.graph())
			switch {
			case tt.want == "" && err != nil:
				t.Fatalf("CheckClosed: %v", err)
			case tt.want != "" && (err == nil || !strings.Contains(err.Error(), tt.want)):
				t.Fatalf("CheckClosed = %v, want an error containing %q", err, tt.want)
			}
		})
	}
}

// TestRebuildClosesRandomUnions builds random terms over a few leaves,
// unions random pairs of classes in batches, and requires each Rebuild to
// leave the graph closed. Batches put several unions on the worklist at
// once, so one rebuild must repair parents of many classes.
func TestRebuildClosesRandomUnions(t *testing.T) {
	ops := []string{"f", "g", "h"}
	for seed := range uint64(200) {
		r := rand.New(rand.NewPCG(seed, 1))
		g := New()
		var ids []Id
		for _, leaf := range []string{"a", "b", "c", "d"} {
			ids = append(ids, g.Add(NewLeaf(leaf)))
		}
		for range 40 {
			op := ops[r.IntN(len(ops))]
			if r.IntN(2) == 0 {
				ids = append(ids, g.Add(NewNode(op, ids[r.IntN(len(ids))])))
			} else {
				ids = append(ids, g.Add(NewNode(op, ids[r.IntN(len(ids))], ids[r.IntN(len(ids))])))
			}
		}
		merges := 0
		for range 4 {
			for range 1 + r.IntN(4) {
				g.Union(ids[r.IntN(len(ids))], ids[r.IntN(len(ids))])
			}
			merges += g.Rebuild()
			if err := CheckClosed(g); err != nil {
				t.Fatalf("seed %d: %v", seed, err)
			}
		}
		if seed == 0 && merges == 0 {
			t.Fatal("seed 0 made no congruence merges; the test exercises nothing")
		}
	}
}

// TestSaturationChecksClosure checks that the afterRun hook runs on a
// saturation whose rewrite needs the rebuild to merge congruent parents:
// rewriting h(a) to a must merge f(h(a)) with f(a), and then g(f(h(a)))
// with g(f(a)).
func TestSaturationChecksClosure(t *testing.T) {
	prev := afterRun
	defer func() { afterRun = prev }()
	calls := 0
	afterRun = func(g *EGraph) {
		calls++
		prev(g)
	}
	g := New()
	a := g.Add(NewLeaf("a"))
	top1 := g.Add(NewNode("g", g.Add(NewNode("f", g.Add(NewNode("h", a))))))
	top2 := g.Add(NewNode("g", g.Add(NewNode("f", a))))
	rule, err := NewRewrite("drop-h", "(h ?x)", "?x")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SaturateChecked(g, []*Rewrite{rule}, SaturationOptions{}); err != nil {
		t.Fatal(err)
	}
	if calls == 0 {
		t.Fatal("saturation committed a run without calling afterRun")
	}
	if g.Find(top1) != g.Find(top2) {
		t.Fatal("g(f(h(a))) and g(f(a)) are apart after h(a) = a")
	}
}
