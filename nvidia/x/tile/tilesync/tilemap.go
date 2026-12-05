package tilesync

import (
	"errors"
	"fmt"
)

// ErrInvalidTileMap reports a malformed [TileMap] or invalid tiling shape.
var ErrInvalidTileMap = errors.New("tilesync: invalid tile map")

// TileRange identifies a contiguous half-open range of intermediate data tiles
// [First, First+Count).
type TileRange struct {
	First uint32
	Count uint32
}

// TileMap maps producer CTAs to the intermediate data tiles they signal and
// consumer CTAs to the intermediate data tiles they wait on.
//
// Each producer CTA increments the semaphore of every tile in its [TileRange]
// by 1 upon completion. A data tile's semaphore target count is the number of
// producer CTAs that write it: 1 for 1:1 tiling, or K for a Stream-K
// many-to-1 split reduction where K producer CTAs contribute to one tile.
type TileMap struct {
	NumTiles       uint32
	ProducerWrites []TileRange
	ConsumerReads  []TileRange
}

// NewOneToOne returns a 1:1 [TileMap] over numTiles intermediate data tiles,
// where producer CTA i signals tile i and consumer CTA i waits on tile i.
func NewOneToOne(numTiles uint32) (TileMap, error) {
	if numTiles == 0 {
		return TileMap{}, fmt.Errorf("%w: numTiles must be positive", ErrInvalidTileMap)
	}
	producers := make([]TileRange, numTiles)
	consumers := make([]TileRange, numTiles)
	for i := range numTiles {
		r := TileRange{First: i, Count: 1}
		producers[i] = r
		consumers[i] = r
	}
	return TileMap{
		NumTiles:       numTiles,
		ProducerWrites: producers,
		ConsumerReads:  consumers,
	}, nil
}

// NewStreamK returns a Stream-K many-to-1 [TileMap] over numTiles data tiles
// where splitsPerTile producer CTAs each contribute to every tile (target
// semaphore count splitsPerTile) and one consumer CTA waits on each tile.
func NewStreamK(numTiles, splitsPerTile uint32) (TileMap, error) {
	if numTiles == 0 {
		return TileMap{}, fmt.Errorf("%w: numTiles must be positive", ErrInvalidTileMap)
	}
	if splitsPerTile == 0 {
		return TileMap{}, fmt.Errorf("%w: splitsPerTile must be positive", ErrInvalidTileMap)
	}
	totalProducers := uint64(numTiles) * uint64(splitsPerTile)
	if totalProducers > uint64(int(^uint(0)>>1)) {
		return TileMap{}, fmt.Errorf("%w: producer CTA count %d overflows int", ErrInvalidTileMap, totalProducers)
	}
	producers := make([]TileRange, 0, totalProducers)
	consumers := make([]TileRange, numTiles)
	for tile := range numTiles {
		r := TileRange{First: tile, Count: 1}
		consumers[tile] = r
		for range splitsPerTile {
			producers = append(producers, r)
		}
	}
	return TileMap{
		NumTiles:       numTiles,
		ProducerWrites: producers,
		ConsumerReads:  consumers,
	}, nil
}

// Validate checks that m has a non-empty shape, that every producer and
// consumer [TileRange] is non-empty and within [0, NumTiles), and that every
// tile waited on by a consumer has at least one producer arrival.
func (m TileMap) Validate() error {
	_, err := m.TargetCounts()
	return err
}

// TargetCounts validates m and returns the per-data-tile semaphore target
// counts (length NumTiles). Entry t is the number of producer CTAs that signal
// tile t.
func (m TileMap) TargetCounts() ([]uint32, error) {
	if m.NumTiles == 0 {
		return nil, fmt.Errorf("%w: NumTiles must be positive", ErrInvalidTileMap)
	}
	if len(m.ProducerWrites) == 0 {
		return nil, fmt.Errorf("%w: ProducerWrites must be non-empty", ErrInvalidTileMap)
	}
	if len(m.ConsumerReads) == 0 {
		return nil, fmt.Errorf("%w: ConsumerReads must be non-empty", ErrInvalidTileMap)
	}

	counts := make([]uint32, m.NumTiles)
	for i, r := range m.ProducerWrites {
		if err := validateRange("producer", i, r, m.NumTiles); err != nil {
			return nil, err
		}
		for t := r.First; t < r.First+r.Count; t++ {
			counts[t]++
		}
	}

	for i, r := range m.ConsumerReads {
		if err := validateRange("consumer", i, r, m.NumTiles); err != nil {
			return nil, err
		}
		for t := r.First; t < r.First+r.Count; t++ {
			if counts[t] == 0 {
				return nil, fmt.Errorf("%w: consumer CTA %d waits on tile %d with zero producers", ErrInvalidTileMap, i, t)
			}
		}
	}

	return counts, nil
}

func validateRange(role string, idx int, r TileRange, numTiles uint32) error {
	if r.Count == 0 {
		return fmt.Errorf("%w: %s CTA %d has empty tile range", ErrInvalidTileMap, role, idx)
	}
	end := uint64(r.First) + uint64(r.Count)
	if end > uint64(numTiles) {
		return fmt.Errorf("%w: %s CTA %d tile range [%d, %d) exceeds NumTiles %d", ErrInvalidTileMap, role, idx, r.First, end, numTiles)
	}
	return nil
}
