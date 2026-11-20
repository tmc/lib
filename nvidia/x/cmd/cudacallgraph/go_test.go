package main

import (
	"strings"
	"testing"
)

func TestReadGoPackages(t *testing.T) {
	g, err := readGoPackages([]string{"./testdata/golaunch"})
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Launches) != 5 || len(g.Kernels) != 3 || len(g.Edges) != 3 || len(g.Unknowns) != 2 {
		t.Fatalf("got %d launches, %d kernels, %d edges, %d unknowns", len(g.Launches), len(g.Kernels), len(g.Edges), len(g.Unknowns))
	}
	a, b := g.Launches[0], g.Launches[1]
	if a.KernelName != "same" || b.KernelName != "same" || a.KernelID == "" || b.KernelID == "" || a.KernelID == b.KernelID {
		t.Fatalf("same-name kernels lost artifact identity: %+v, %+v", a, b)
	}
	if !strings.Contains(g.Unknowns[0].Reason, "module artifact") || !strings.Contains(g.Unknowns[1].Reason, "not a constant") {
		t.Fatalf("unresolved reasons = %+v", g.Unknowns)
	}
}
