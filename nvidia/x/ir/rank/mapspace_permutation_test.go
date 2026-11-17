package rank

import (
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func TestLinearPrunedSearchPermutationOrders(t *testing.T) {
	for _, tt := range []struct {
		name  string
		level layout.StorageLevel
		order []string
		batch int
		valid bool
	}{
		{"active loops", layout.LevelShared, []string{"M", "N", "K"}, 1, true},
		{"reordered loops", layout.LevelShared, []string{"K", "N", "M"}, 1, true},
		{"explicit unit loop", layout.LevelShared, []string{"B", "M", "N", "K"}, 1, true},
		{"empty unit-factor level", layout.LevelRegister, nil, 1, true},
		{"explicit unit-factor level", layout.LevelRegister, []string{"B", "M", "N", "K"}, 1, true},
		{"missing active loop", layout.LevelShared, []string{"M", "N"}, 1, false},
		{"duplicate active loop", layout.LevelShared, []string{"M", "M", "N", "K"}, 1, false},
		{"duplicate unit loop", layout.LevelShared, []string{"B", "B", "M", "N", "K"}, 1, false},
		{"unknown loop", layout.LevelShared, []string{"M", "N", "K", "Q"}, 1, false},
		{"absent level", layout.LevelL2, []string{"M", "N", "K"}, 1, false},
		{"unknown level", layout.StorageLevel(99), []string{"M", "N", "K"}, 1, false},
		{"non-unit batch required", layout.LevelShared, []string{"M", "N", "K"}, 2, false},
		{"non-unit batch included", layout.LevelShared, []string{"B", "M", "N", "K"}, 2, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			search, bypasses := bypassFitSearch()
			search.Bypasses = bypasses[1:2]
			search.Problem["B"] = tt.batch
			search.Factorizations[0].Factors[layout.LevelShared]["B"] = tt.batch
			search.Constraints.MaxSharedMemoryPerBlock = 128 << 10
			orders := map[layout.StorageLevel][]string{layout.LevelShared: {"B", "M", "N", "K"}}
			orders[tt.level] = tt.order
			search.Permutations = []layout.LoopPermutation{{Orders: orders}}
			stats, err := search.Search(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			wantEvaluated, wantSkipped := 0, 1
			if tt.valid {
				wantEvaluated, wantSkipped = 1, 0
			}
			if stats.FactorizationsTested != 1 || stats.FactorizationsPruned != 0 || stats.EvaluatedCandidates != wantEvaluated || stats.DownstreamSkipped != wantSkipped {
				t.Fatalf("stats = %+v, want one valid factorization, %d evaluations, %d skipped", stats, wantEvaluated, wantSkipped)
			}
		})
	}
}

func TestLinearPrunedSearchPermutationSkipCounts(t *testing.T) {
	search, bypasses := bypassFitSearch()
	search.Bypasses = bypasses
	search.Permutations = []layout.LoopPermutation{
		{Orders: map[layout.StorageLevel][]string{layout.LevelShared: {"M", "N"}}},
		{Orders: map[layout.StorageLevel][]string{layout.LevelShared: {"K", "M", "N"}}},
	}
	stats, err := search.Search(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if stats.FactorizationsPruned != 0 || stats.DownstreamSkipped != 5 || stats.EvaluatedCandidates != 1 || stats.BestIntensity <= 0 {
		t.Fatalf("stats = %+v, want three invalid-order combinations and two capacity combinations skipped", stats)
	}
}

func TestLinearPrunedSearchPermutationRejectsUnmodeledLevel(t *testing.T) {
	search, bypasses := bypassFitSearch()
	search.Bypasses = bypasses[1:2]
	level := layout.StorageLevel(99)
	search.Factorizations[0].Levels = append(search.Factorizations[0].Levels, level)
	search.Factorizations[0].Factors[level] = map[string]int{"B": 1, "M": 1, "N": 1, "K": 1}
	search.Permutations = []layout.LoopPermutation{{Orders: map[layout.StorageLevel][]string{level: nil}}}
	stats, err := search.Search(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if stats.EvaluatedCandidates != 0 || stats.DownstreamSkipped != 1 {
		t.Fatalf("stats = %+v, want the unmodeled storage level skipped", stats)
	}
}

func TestLinearPrunedSearchPermutationChecksEveryLevel(t *testing.T) {
	for _, tt := range []struct {
		name     string
		register []string
		shared   []string
		valid    bool
	}{
		{"different active factors", nil, []string{"M", "N", "K"}, true},
		{"invalid register order", []string{"B", "B"}, []string{"M", "N", "K"}, false},
		{"invalid shared order", nil, []string{"M", "N"}, false},
	} {
		t.Run(tt.name, func(t *testing.T) {
			search, bypasses := bypassFitSearch()
			search.Bypasses = bypasses[1:2]
			search.Permutations = []layout.LoopPermutation{{Orders: map[layout.StorageLevel][]string{
				layout.LevelRegister: tt.register,
				layout.LevelShared:   tt.shared,
			}}}
			stats, err := search.Search(context.Background())
			if err != nil {
				t.Fatal(err)
			}
			want := 0
			if tt.valid {
				want = 1
			}
			if stats.EvaluatedCandidates != want || stats.DownstreamSkipped != 1-want {
				t.Fatalf("stats = %+v, want %d evaluations", stats, want)
			}
		})
	}
}
