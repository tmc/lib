package weightipc

import "fmt"

// ByteRange is a half-open [Start, End) byte span in device or host memory.
type ByteRange struct {
	Name  string
	Start uint64
	End   uint64
}

// ValidateNoOverlap returns an error if any transfer range overlaps a preserved
// local runtime range, unless the transfer is identified as a buffer by
// isBuffer and is fully contained within a single preserved range.
//
// Zero-length ranges (Start == End) are ignored. Ranges with End < Start are
// rejected.
func ValidateNoOverlap(transfers []ByteRange, preserveLocal []ByteRange, isBuffer func(name string) bool) error {
	for _, p := range preserveLocal {
		if p.End < p.Start {
			return fmt.Errorf("weightipc: invalid preserved range %q [%d, %d)", p.Name, p.Start, p.End)
		}
	}
	for _, t := range transfers {
		if t.End < t.Start {
			return fmt.Errorf("weightipc: invalid transfer range %q [%d, %d)", t.Name, t.Start, t.End)
		}
		if t.Start == t.End {
			continue
		}
		overlaps := false
		var overlapTarget ByteRange
		for _, p := range preserveLocal {
			if p.Start == p.End {
				continue
			}
			if t.Start < p.End && p.Start < t.End {
				overlaps = true
				overlapTarget = p
				break
			}
		}
		if !overlaps {
			continue
		}
		if isBuffer != nil && isBuffer(t.Name) {
			contained := false
			for _, p := range preserveLocal {
				if p.Start == p.End {
					continue
				}
				if p.Start <= t.Start && t.End <= p.End {
					contained = true
					break
				}
			}
			if contained {
				continue
			}
		}
		return fmt.Errorf("weightipc: transfer %q [0x%x, 0x%x) overlaps preserved local range %q [0x%x, 0x%x)",
			t.Name, t.Start, t.End, overlapTarget.Name, overlapTarget.Start, overlapTarget.End)
	}
	return nil
}
