package vmmarena

import (
	"cmp"
	"math"
	"slices"
	"sort"

	"github.com/tmc/lib/nvidia/driver"
)

// SegmentBlock represents one active allocator block within a caching
// allocator segment.
type SegmentBlock struct {
	SegmentBase driver.DevicePtr
	Base        driver.DevicePtr
	Size        uint64
	Expandable  bool
}

type coalescedSpan struct {
	start      uint64
	end        uint64
	segment    driver.DevicePtr
	hasSegment bool
}

// CoalesceRegions merges adjacent or overlapping selected blocks within the
// same non-expandable allocator segment.
//
// Each input region is expanded to its containing non-expandable [SegmentBlock]
// only when the block covers the entire region. Adjacent expanded blocks that
// share the same SegmentBase are merged into a single [Range]. If an expanded
// block would overlap an unrecognized region (or a region from a different
// segment), CoalesceRegions aborts coalescing and returns the original sorted
// ranges with coalesced=false.
func CoalesceRegions(regions []Range, blocks []SegmentBlock) (merged []Range, coalesced bool) {
	if len(regions) == 0 {
		return nil, false
	}

	orig := make([]Range, len(regions))
	copy(orig, regions)
	slices.SortFunc(orig, func(a, b Range) int {
		if c := cmp.Compare(a.Base, b.Base); c != 0 {
			return c
		}
		return cmp.Compare(a.Size, b.Size)
	})

	active := make([]SegmentBlock, 0, len(blocks))
	for _, b := range blocks {
		if b.Expandable || b.Size == 0 {
			continue
		}
		if uint64(b.Base) > math.MaxUint64-b.Size {
			continue
		}
		active = append(active, b)
	}
	slices.SortFunc(active, func(a, b SegmentBlock) int {
		if c := cmp.Compare(a.Base, b.Base); c != 0 {
			return c
		}
		return cmp.Compare(a.Size, b.Size)
	})

	spans := make([]coalescedSpan, 0, len(orig))
	for _, r := range orig {
		if uint64(r.Base) > math.MaxUint64-r.Size {
			return orig, false
		}
		start := uint64(r.Base)
		end := start + r.Size
		var seg driver.DevicePtr
		hasSeg := false

		// Find the rightmost block with Base <= r.Base.
		idx := sort.Search(len(active), func(i int) bool {
			return active[i].Base > r.Base
		}) - 1
		if idx >= 0 {
			blk := active[idx]
			blkEnd := uint64(blk.Base) + blk.Size
			if end <= blkEnd {
				start = uint64(blk.Base)
				end = blkEnd
				seg = blk.SegmentBase
				hasSeg = true
			}
		}

		if len(spans) > 0 {
			prev := &spans[len(spans)-1]
			sameSeg := hasSeg && prev.hasSegment && seg == prev.segment
			if sameSeg && start <= prev.end {
				if end > prev.end {
					prev.end = end
				}
				continue
			}
			if start < prev.end {
				// An unrecognized range or different segment overlaps an expanded block.
				return orig, false
			}
		}
		spans = append(spans, coalescedSpan{
			start:      start,
			end:        end,
			segment:    seg,
			hasSegment: hasSeg,
		})
	}

	out := make([]Range, len(spans))
	for i, s := range spans {
		out[i] = Range{
			Base: driver.DevicePtr(s.start),
			Size: s.end - s.start,
		}
	}
	return out, true
}
