package policysearch

import (
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/pdsim"
)

// plantedStructs builds structures from a planted table: candidate names
// are "<structure> | <theta>", grouped by structure in table order.
func plantedStructs(names ...string) []Structure {
	var structs []Structure
	for _, n := range names {
		s, _, _ := strings.Cut(n, " | ")
		if len(structs) == 0 || structs[len(structs)-1].Name != s {
			structs = append(structs, Structure{Name: s})
		}
		last := &structs[len(structs)-1]
		last.Inner = append(last.Inner, Candidate{Name: n})
	}
	return structs
}

func TestTwoLevelSearchFindsPlantedBest(t *testing.T) {
	// The best deployment sits in a non-default structure at a
	// non-default theta: only a search over both levels finds it.
	table := planted{
		"a | default": {5, 5},
		"a | tuned":   {6, 6},
		"b | default": {4, 4},
		"b | tuned":   {9, 8},
	}
	structs := plantedStructs("a | default", "a | tuned", "b | default", "b | tuned")
	cells := []Cell{{Name: "cell0"}, {Name: "cell1"}}

	two, err := TwoLevelSearch(table, structs, cells)
	if err != nil {
		t.Fatal(err)
	}
	if got := two.Best().Name; got != "b | tuned" {
		t.Errorf("two-level extracted %s, want b | tuned", got)
	}
	if two.Evaluations != 8 {
		t.Errorf("evaluations = %d, want 8", two.Evaluations)
	}
	for _, tt := range []struct {
		arm   string
		cands []Candidate
		want  string
	}{
		{"inner only", structs[0].Inner, "a | tuned"},
		{"outer only", OuterOnly(structs), "a | default"},
		{"flat", Flat(structs), "b | tuned"},
	} {
		res, err := Search(table, tt.cands, cells)
		if err != nil {
			t.Fatal(err)
		}
		if got := res.Candidates[res.Best].Name; got != tt.want {
			t.Errorf("%s extracted %s, want %s", tt.arm, got, tt.want)
		}
	}
}

// TestTwoLevelSearchOneStructureIsInnerOnly is the null control: with the
// outer level holding one structure, two-level search is the inner search.
func TestTwoLevelSearchOneStructureIsInnerOnly(t *testing.T) {
	table := planted{"a | x": {3, 7}, "a | y": {5, 5}, "a | z": {7, 2}}
	structs := plantedStructs("a | x", "a | y", "a | z")
	cells := []Cell{{Name: "cell0"}, {Name: "cell1"}}
	two, err := TwoLevelSearch(table, structs, cells)
	if err != nil {
		t.Fatal(err)
	}
	in, err := Search(table, structs[0].Inner, cells)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := two.Best().Name, in.Candidates[in.Best].Name; got != want {
		t.Errorf("two-level extracted %s, inner-only %s: want equal", got, want)
	}
}

// TestTwoLevelSearchRanksInnerChoices checks that the outer level compares
// each structure's inner choice, not its default: b's default is worst,
// but its tuned theta is best.
func TestTwoLevelSearchRanksInnerChoices(t *testing.T) {
	table := planted{"a | d": {6, 6}, "b | d": {1, 1}, "b | t": {8, 8}}
	two, err := TwoLevelSearch(table, plantedStructs("a | d", "b | d", "b | t"), []Cell{{Name: "cell0"}, {Name: "cell1"}})
	if err != nil {
		t.Fatal(err)
	}
	if got := two.Best().Name; got != "b | t" {
		t.Errorf("extracted %s, want b | t", got)
	}
	if two.Outer.Candidates[1].Name != "b | t" {
		t.Errorf("outer candidate for b = %s, want its inner choice b | t", two.Outer.Candidates[1].Name)
	}
}

func TestTwoLevelSearchErrors(t *testing.T) {
	if _, err := TwoLevelSearch(planted{}, nil, []Cell{{Name: "cell0"}}); err == nil {
		t.Error("no structures: want error")
	}
	if _, err := TwoLevelSearch(planted{}, []Structure{{Name: "empty"}}, []Cell{{Name: "cell0"}}); err == nil {
		t.Error("structure with no inner candidates: want error")
	}
}

func TestGPUStructures(t *testing.T) {
	m := pdsim.DefaultL4Llama1BCostModel()
	structs, err := GPUStructures(m, 15*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if len(structs) != 7 || structs[0].Name != "mixed" {
		t.Fatalf("got %d structures starting %q, want 7 starting mixed", len(structs), structs[0].Name)
	}
	mixed := structs[0].Inner
	if len(mixed) != 16 {
		t.Errorf("mixed has %d inner candidates, want 16", len(mixed))
	}
	if mixed[0].Name != "mixed | chunk=512" || mixed[0].Planner != nil || mixed[0].BurstCoalesce != 0 {
		t.Errorf("mixed default = %+v, want chunk=512 without planner or coalescing", mixed[0])
	}
	var planners int
	for _, c := range mixed {
		if c.Planner != nil {
			planners++
		}
	}
	if planners != 6 {
		t.Errorf("%d planner candidates, want 6", planners)
	}
	if g := structs[1]; g.Name != "green decode_sms=8" || len(g.Inner) != 3 || g.Inner[0].MaxStepRows != 0 || g.Inner[1].MaxStepRows != 128 {
		t.Errorf("first green structure = %s with %d inner, want green decode_sms=8 with waves 512, 128, 256", g.Name, len(g.Inner))
	}
	if _, err := GPUStructures(m, 0); err == nil {
		t.Error("zero itl slo: want error")
	}
}

func TestNodeStructures(t *testing.T) {
	structs, err := NodeStructures(pdsim.DefaultL4Llama1BCostModel(), 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{
		"roles=0P/0D/2M router=round-robin",
		"roles=0P/0D/2M router=least-loaded",
		"roles=1P/0D/1M",
		"roles=1P/1D/0M",
		"dynamic router=least-loaded",
	}
	if len(structs) != len(want) {
		t.Fatalf("got %d structures, want %d", len(structs), len(want))
	}
	for i, s := range structs {
		if s.Name != want[i] {
			t.Errorf("structure %d = %s, want %s", i, s.Name, want[i])
		}
	}
	if d := structs[4].Inner; len(d) != 32 || d[0].Name != "dynamic router=least-loaded | split>=4 merge<=0 rows=512" {
		t.Errorf("dynamic has %d inner, default %q; want 32, split>=4 merge<=0 rows=512", len(d), d[0].Name)
	}
	if s := structs[3].Inner; len(s) != 4 || s[0].Name != "roles=1P/1D/0M | rows=512" || s[1].MaxStepRows != 128 {
		t.Errorf("1P/1D inner = %d, default %q", len(s), s[0].Name)
	}
}
