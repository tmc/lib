package qwen35

import "slices"

const packedPairWidth = 7

// packedDraftPositions tracks which physical slots have draft history aligned
// with their next ordinary target input. A zero value has no ready slots.
// Its owner serializes changes with model operations and admits slots only
// after the corresponding draft replay succeeds.
type packedDraftPositions struct {
	next [8]int32
	live [8]bool
}

func (p *packedDraftPositions) invalidate(slots []int32) {
	for _, slot := range slots {
		if 0 <= slot && int(slot) < len(p.live) {
			p.live[slot] = false
		}
	}
}

func (p *packedDraftPositions) seed(slots, positions []int32) bool {
	if !validPackedDraftSlots(slots, positions) {
		return false
	}
	for row, slot := range slots {
		p.live[slot], p.next[slot] = true, positions[row]
	}
	return true
}

func (p *packedDraftPositions) ready(slots, positions []int32) bool {
	if len(slots) != packedPairWidth || !validPackedDraftSlots(slots, positions) {
		return false
	}
	for row, slot := range slots {
		if !p.live[slot] || p.next[slot] != positions[row] {
			return false
		}
	}
	return true
}

func (p *packedDraftPositions) advance(slots, positions []int32, extra [packedPairWidth]bool) bool {
	if !p.ready(slots, positions) {
		return false
	}
	for row, slot := range slots {
		p.next[slot]++
		if extra[row] {
			p.next[slot]++
		}
	}
	return true
}

func validPackedDraftSlots(slots, positions []int32) bool {
	if len(slots) == 0 || len(slots) > 8 || len(slots) != len(positions) {
		return false
	}
	var seen [8]bool
	for row, slot := range slots {
		if slot < 0 || int(slot) >= len(seen) || seen[slot] || positions[row] <= 0 {
			return false
		}
		seen[slot] = true
	}
	return true
}

type packedPairDecision struct {
	first, tokens, positions []int32
	extra                    [packedPairWidth]bool
}

// choosePackedPair restores the second state for the whole cohort whenever
// its first output, or an accepted second output, would terminate any slot.
// The ordinary scheduler then observes the same retirement boundary.
func choosePackedPair(first, second, proposals, positions []int32, terminal func(row int, token int32) bool) (packedPairDecision, bool) {
	if len(first) != packedPairWidth || len(second) != packedPairWidth ||
		len(proposals) != packedPairWidth || len(positions) != packedPairWidth {
		return packedPairDecision{}, false
	}
	out := packedPairDecision{first: first, tokens: slices.Clone(first), positions: slices.Clone(positions)}
	terminate := false
	for row, token := range first {
		out.positions[row]++
		out.extra[row] = token == proposals[row]
		if terminal != nil && (terminal(row, token) || out.extra[row] && terminal(row, second[row])) {
			terminate = true
		}
	}
	if terminate {
		out.extra = [packedPairWidth]bool{}
		return out, true
	}
	for row, extra := range out.extra {
		if extra {
			out.tokens[row] = second[row]
			out.positions[row]++
		}
	}
	return out, true
}
