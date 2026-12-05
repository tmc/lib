package tilesync_test

import (
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/tilesync"
)

func TestNewOneToOne(t *testing.T) {
	t.Run("valid", func(t *testing.T) {
		m, err := tilesync.NewOneToOne(8)
		if err != nil {
			t.Fatalf("NewOneToOne(8): %v", err)
		}
		if len(m.ProducerWrites) != 8 || len(m.ConsumerReads) != 8 {
			t.Fatalf("got %d producers and %d consumers, want 8 each", len(m.ProducerWrites), len(m.ConsumerReads))
		}
		got, err := m.TargetCounts()
		if err != nil {
			t.Fatalf("TargetCounts: %v", err)
		}
		want := []uint32{1, 1, 1, 1, 1, 1, 1, 1}
		if !slices.Equal(got, want) {
			t.Fatalf("TargetCounts = %v, want %v", got, want)
		}
	})

	t.Run("zero tiles", func(t *testing.T) {
		_, err := tilesync.NewOneToOne(0)
		if !errors.Is(err, tilesync.ErrInvalidTileMap) {
			t.Fatalf("NewOneToOne(0) err = %v, want ErrInvalidTileMap", err)
		}
	})
}

func TestNewStreamK(t *testing.T) {
	tests := []struct {
		name          string
		numTiles      uint32
		splitsPerTile uint32
		wantErr       bool
		wantProducers int
		wantCounts    []uint32
	}{
		{
			name:          "4 tiles x 3 splits",
			numTiles:      4,
			splitsPerTile: 3,
			wantProducers: 12,
			wantCounts:    []uint32{3, 3, 3, 3},
		},
		{
			name:          "16 tiles x 2 splits",
			numTiles:      16,
			splitsPerTile: 2,
			wantProducers: 32,
			wantCounts:    slices.Repeat([]uint32{2}, 16),
		},
		{
			name:          "zero tiles",
			numTiles:      0,
			splitsPerTile: 2,
			wantErr:       true,
		},
		{
			name:          "zero splits",
			numTiles:      4,
			splitsPerTile: 0,
			wantErr:       true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m, err := tilesync.NewStreamK(tc.numTiles, tc.splitsPerTile)
			if tc.wantErr {
				if !errors.Is(err, tilesync.ErrInvalidTileMap) {
					t.Fatalf("err = %v, want ErrInvalidTileMap", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if len(m.ProducerWrites) != tc.wantProducers {
				t.Fatalf("len(ProducerWrites) = %d, want %d", len(m.ProducerWrites), tc.wantProducers)
			}
			got, err := m.TargetCounts()
			if err != nil {
				t.Fatalf("TargetCounts: %v", err)
			}
			if !slices.Equal(got, tc.wantCounts) {
				t.Fatalf("TargetCounts = %v, want %v", got, tc.wantCounts)
			}
		})
	}
}

func TestTileMapValidateAndTargetCounts(t *testing.T) {
	tests := []struct {
		name       string
		m          tilesync.TileMap
		wantErr    bool
		wantCounts []uint32
	}{
		{
			name: "multi-tile producer and overlapping stream-k",
			m: tilesync.TileMap{
				NumTiles: 4,
				ProducerWrites: []tilesync.TileRange{
					{First: 0, Count: 2},
					{First: 1, Count: 2},
					{First: 2, Count: 2},
				},
				ConsumerReads: []tilesync.TileRange{
					{First: 0, Count: 2},
					{First: 2, Count: 2},
				},
			},
			wantCounts: []uint32{1, 2, 2, 1},
		},
		{
			name: "unwaited producer tile is allowed",
			m: tilesync.TileMap{
				NumTiles:       3,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 3}},
				ConsumerReads:  []tilesync.TileRange{{First: 0, Count: 2}},
			},
			wantCounts: []uint32{1, 1, 1},
		},
		{
			name:    "empty map",
			m:       tilesync.TileMap{},
			wantErr: true,
		},
		{
			name: "no producers",
			m: tilesync.TileMap{
				NumTiles:      2,
				ConsumerReads: []tilesync.TileRange{{First: 0, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "no consumers",
			m: tilesync.TileMap{
				NumTiles:       2,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "empty producer range",
			m: tilesync.TileMap{
				NumTiles:       2,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 0}},
				ConsumerReads:  []tilesync.TileRange{{First: 0, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "empty consumer range",
			m: tilesync.TileMap{
				NumTiles:       2,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 2}},
				ConsumerReads:  []tilesync.TileRange{{First: 0, Count: 0}},
			},
			wantErr: true,
		},
		{
			name: "producer out of range",
			m: tilesync.TileMap{
				NumTiles:       2,
				ProducerWrites: []tilesync.TileRange{{First: 1, Count: 2}},
				ConsumerReads:  []tilesync.TileRange{{First: 0, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "consumer out of range",
			m: tilesync.TileMap{
				NumTiles:       2,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 2}},
				ConsumerReads:  []tilesync.TileRange{{First: 2, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "uint32 range overflow",
			m: tilesync.TileMap{
				NumTiles:       4,
				ProducerWrites: []tilesync.TileRange{{First: math.MaxUint32, Count: 2}},
				ConsumerReads:  []tilesync.TileRange{{First: 0, Count: 1}},
			},
			wantErr: true,
		},
		{
			name: "consumer waits on unproduced tile",
			m: tilesync.TileMap{
				NumTiles:       4,
				ProducerWrites: []tilesync.TileRange{{First: 0, Count: 2}},
				ConsumerReads:  []tilesync.TileRange{{First: 1, Count: 2}},
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.m.Validate()
			counts, countErr := tc.m.TargetCounts()
			if tc.wantErr {
				if !errors.Is(err, tilesync.ErrInvalidTileMap) {
					t.Fatalf("Validate() = %v, want ErrInvalidTileMap", err)
				}
				if !errors.Is(countErr, tilesync.ErrInvalidTileMap) {
					t.Fatalf("TargetCounts() err = %v, want ErrInvalidTileMap", countErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate() unexpected error: %v", err)
			}
			if countErr != nil {
				t.Fatalf("TargetCounts() unexpected error: %v", countErr)
			}
			if !slices.Equal(counts, tc.wantCounts) {
				t.Fatalf("TargetCounts() = %v, want %v", counts, tc.wantCounts)
			}
		})
	}
}
