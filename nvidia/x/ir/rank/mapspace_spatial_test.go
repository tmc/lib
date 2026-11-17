package rank

import (
	"context"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func spatialAxisSearch() *LinearPrunedSearch {
	fact := layout.NewIndexFactorization(
		[]layout.StorageLevel{layout.LevelRegister, layout.LevelShared, layout.LevelDRAM},
		map[layout.StorageLevel]map[string]int{
			layout.LevelRegister: {"B": 1, "M": 1, "N": 1, "K": 1},
			layout.LevelShared:   {"B": 1, "M": 4, "N": 4, "K": 4},
			layout.LevelDRAM:     {"B": 1, "M": 2, "N": 2, "K": 2},
		})
	return NewLinearPrunedSearch([]layout.IndexFactorization{fact},
		[]layout.LoopPermutation{
			{Orders: map[layout.StorageLevel][]string{layout.LevelShared: {"M", "N", "K"}, layout.LevelDRAM: {"M", "N", "K"}}},
			{Orders: map[layout.StorageLevel][]string{layout.LevelShared: {"K", "N", "M"}, layout.LevelDRAM: {"K", "N", "M"}}},
		},
		[]layout.DatatypeBypass{{}, {}},
		layout.HardwareConstraints{MaxThreadsPerBlock: 128, MaxRegistersPerBlock: 1024, MaxSharedMemoryPerBlock: 1024},
		map[layout.TensorRole]int{layout.TensorA: 4, layout.TensorB: 4, layout.TensorC: 4},
		map[string]int{"B": 1, "M": 8, "N": 8, "K": 8})
}

func TestMapspaceSpatialAxis(t *testing.T) {
	s := spatialAxisSearch()
	s.SpatialTilings = []layout.SpatialTiling{
		{},
		layout.NewSpatialTiling(map[string]int{"M": 2}, map[string]int{"M": 2}),
		layout.NewSpatialTiling(map[string]int{"N": 2}, map[string]int{"N": 4}),
		layout.NewSpatialTiling(map[string]int{"M": 3}, nil),
		layout.NewSpatialTiling(nil, map[string]int{"M": 4, "N": 4}),
	}
	stats, err := s.Search(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if stats.FactorizationsPruned != 0 || stats.EvaluatedCandidates != 4 || stats.DownstreamSkipped != 16 || stats.UnsupportedCandidates != 8 {
		t.Fatalf("stats=%+v, want four temporal evaluations, eight unsupported spatial candidates and eight invalid geometries skipped", stats)
	}
	parts, err := s.Split(1)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(parts[0].SpatialTilings, s.SpatialTilings) {
		t.Fatal("Split lost spatial candidates")
	}
	pstats, err := parts[0].Search(context.Background())
	if err != nil || !reflect.DeepEqual(pstats, stats) {
		t.Fatalf("split stats=%+v, error=%v, want %+v", pstats, err, stats)
	}
}

func TestMapspaceSpatialAllInvalidPrunes(t *testing.T) {
	s := spatialAxisSearch()
	s.SpatialTilings = []layout.SpatialTiling{
		layout.NewSpatialTiling(map[string]int{"M": 3}, nil),
		layout.NewSpatialTiling(nil, map[string]int{"N": 0}),
	}
	stats, err := s.Search(context.Background())
	if err != nil || stats.FactorizationsPruned != 1 || stats.DownstreamSkipped != 8 || stats.EvaluatedCandidates != 0 {
		t.Fatalf("stats=%+v error=%v, want all eight downstream candidates pruned", stats, err)
	}
}

func TestMapspaceSpatialNeedsThreadBound(t *testing.T) {
	for _, threads := range []int{0, 63, 64, 127, 128} {
		s := spatialAxisSearch()
		s.Constraints.MaxThreadsPerBlock = threads
		s.Constraints.MaxRegistersPerBlock = 0
		s.SpatialTilings = []layout.SpatialTiling{layout.NewSpatialTiling(nil, map[string]int{"M": 2})}
		stats, err := s.Search(context.Background())
		if err != nil {
			t.Fatal(err)
		}
		want := 0
		if threads >= 64 {
			want = 4
		}
		if stats.EvaluatedCandidates != 0 || stats.UnsupportedCandidates != want || stats.DownstreamSkipped != 4 {
			t.Fatalf("threads=%d stats=%+v, want %d unsupported spatial candidates and no evaluations", threads, stats, want)
		}
	}
}
