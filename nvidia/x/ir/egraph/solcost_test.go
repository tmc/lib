package egraph

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"

	cudatensor "github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestSOLCostRanksByFusedNotPrefetched(t *testing.T) {
	makeGraph := func(nodes []cudatensor.EinsumNode) *cudatensor.CanonicalGraph {
		g, err := cudatensor.CanonicalizeRanks(&cudatensor.EinsumGraph{Nodes: nodes})
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	phaseSeparated := makeGraph([]cudatensor.EinsumNode{
		{ID: "input", OutputRank: 1, OutputTensors: []cudatensor.TensorInfo{{Name: "x", Elements: 0}}},
		{ID: "compute", Equation: "A->A", Inputs: []string{"input"}, MACs: 100,
			InputTensors: []cudatensor.TensorInfo{{Name: "x", Elements: 0}}, OutputTensors: []cudatensor.TensorInfo{{Name: "y", Elements: 0}}},
		{ID: "memory", Equation: "A->A", Inputs: []string{"compute"},
			InputTensors: []cudatensor.TensorInfo{{Name: "y", Elements: 0}}, OutputTensors: []cudatensor.TensorInfo{{Name: "z", Elements: 100}}},
	})
	balanced := makeGraph([]cudatensor.EinsumNode{
		{ID: "input", OutputRank: 1, OutputTensors: []cudatensor.TensorInfo{{Name: "x", Elements: 60}}},
		{ID: "balanced", Equation: "A->A", Inputs: []string{"input"}, MACs: 120,
			InputTensors: []cudatensor.TensorInfo{{Name: "x", Elements: 60}}, OutputTensors: []cudatensor.TensorInfo{{Name: "y", Elements: 60}}},
	})
	ceiling := cudatensor.Ceiling{MACsPerCycle: 1, BytesPerCycle: 1, FrequencyGHz: 1, BytesPerElement: 1}
	a, err := cudatensor.ComputeSOLBounds(phaseSeparated, ceiling)
	if err != nil {
		t.Fatal(err)
	}
	b, err := cudatensor.ComputeSOLBounds(balanced, ceiling)
	if err != nil {
		t.Fatal(err)
	}
	if !(a.FusedPrefetched < b.FusedPrefetched && b.Fused < a.Fused) {
		t.Fatalf("fixture does not separate ranking objectives: A=%+v B=%+v", a, b)
	}
	ranked, err := RankSOLCandidates([]SOLCandidate{{Name: "phase-separated", Graph: phaseSeparated}, {Name: "balanced", Graph: balanced}}, SOLCost(ceiling))
	if err != nil {
		t.Fatal(err)
	}
	if len(ranked) != 2 || ranked[0].Candidate.Name != "balanced" {
		t.Fatalf("Fused ranking = %+v", ranked)
	}
}

func TestSOLCostRequiresCanonicalGraphForExpression(t *testing.T) {
	_, err := SOLCost(cudatensor.Ceiling{MACsPerCycle: 1, BytesPerCycle: 1, FrequencyGHz: 1, BytesPerElement: 1})(SOLCandidate{Name: "rewrite", Expr: &Expr{Op: "add"}})
	if !errors.Is(err, ErrMissingSOLGraph) || !strings.Contains(err.Error(), "rewrite") || !strings.Contains(err.Error(), "tensor metrics") {
		t.Fatalf("error = %v", err)
	}
}

func TestRankSOLCandidatesRejectInvalidCosts(t *testing.T) {
	for _, bad := range []struct {
		name string
		cost float64
	}{{"nan", math.NaN()}, {"positive_inf", math.Inf(1)}, {"negative_inf", math.Inf(-1)}, {"negative", -1}, {"negative_tiny", -math.SmallestNonzeroFloat64}} {
		for position := 0; position < 3; position++ {
			t.Run(fmt.Sprintf("%s/position%d", bad.name, position), func(t *testing.T) {
				candidates := []SOLCandidate{{Name: "first"}, {Name: "middle"}, {Name: "last"}}
				calls := 0
				ranked, err := RankSOLCandidates(candidates, func(c SOLCandidate) (float64, error) {
					i := calls
					calls++
					if i == position {
						return bad.cost, nil
					}
					return float64(i), nil
				})
				if err == nil || ranked != nil {
					t.Fatalf("invalid callback duration accepted: ranking=%+v error=%v", ranked, err)
				}
				if !strings.Contains(err.Error(), fmt.Sprintf("candidate %d %q", position, candidates[position].Name)) {
					t.Fatalf("missing candidate context: %v", err)
				}
				if calls != position+1 {
					t.Fatalf("scored later candidate after rejection: %d", calls)
				}
			})
		}
	}
	ranked, err := RankSOLCandidates([]SOLCandidate{{}}, func(SOLCandidate) (float64, error) { return math.NaN(), nil })
	if err == nil || ranked != nil || !strings.Contains(err.Error(), `candidate 0 ""`) {
		t.Fatalf("unnamed invalid candidate lost context: %+v %v", ranked, err)
	}
}

func TestRankSOLCandidatesPreservesValidCostsAndStableTies(t *testing.T) {
	candidates := []SOLCandidate{{Name: "one_first"}, {Name: "negative_zero"}, {Name: "max"}, {Name: "one_second"}, {Name: "zero"}}
	original := append([]SOLCandidate(nil), candidates...)
	costs := map[string]float64{"one_first": 1, "negative_zero": math.Copysign(0, -1), "max": math.MaxFloat64, "one_second": 1, "zero": 0}
	calls := map[string]int{}
	ranked, err := RankSOLCandidates(candidates, func(c SOLCandidate) (float64, error) { calls[c.Name]++; return costs[c.Name], nil })
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, r := range ranked {
		names = append(names, r.Candidate.Name)
		if r.Cost != costs[r.Candidate.Name] || math.Signbit(r.Cost) != math.Signbit(costs[r.Candidate.Name]) {
			t.Fatal("cost altered")
		}
	}
	if !reflect.DeepEqual(names, []string{"negative_zero", "zero", "one_first", "one_second", "max"}) {
		t.Fatalf("stable valid order=%v", names)
	}
	if !reflect.DeepEqual(candidates, original) {
		t.Fatal("caller order mutated")
	}
	for _, c := range candidates {
		if calls[c.Name] != 1 {
			t.Fatalf("callback count %s=%d", c.Name, calls[c.Name])
		}
	}
}

func TestRankSOLCandidatesPreservesCallbackError(t *testing.T) {
	sentinel := errors.New("caller failure")
	calls := 0
	ranked, err := RankSOLCandidates([]SOLCandidate{{Name: "failed"}, {Name: "later"}}, func(SOLCandidate) (float64, error) { calls++; return math.NaN(), sentinel })
	if err != sentinel || ranked != nil || calls != 1 {
		t.Fatalf("callback error changed: ranking=%v err=%v calls=%d", ranked, err, calls)
	}
}

func TestRankSOLCandidatesEmptyAndNilScorer(t *testing.T) {
	if ranked, err := RankSOLCandidates(nil, nil); err == nil || ranked != nil {
		t.Fatalf("nil scorer accepted: %v %v", ranked, err)
	}
	calls := 0
	ranked, err := RankSOLCandidates(nil, func(SOLCandidate) (float64, error) { calls++; return 0, nil })
	if err != nil || len(ranked) != 0 || calls != 0 {
		t.Fatalf("empty input changed: %v %v %d", ranked, err, calls)
	}
}

func ExampleRankSOLCandidates() {
	candidates := []SOLCandidate{{Name: "second"}, {Name: "first"}, {Name: "tied"}}
	costs := map[string]float64{"second": 2, "first": 1, "tied": 1}
	ranked, err := RankSOLCandidates(candidates, func(c SOLCandidate) (float64, error) { return costs[c.Name], nil })
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, r := range ranked {
		fmt.Println(r.Candidate.Name, r.Cost)
	}
	// Output:
	// first 1
	// tied 1
	// second 2
}
