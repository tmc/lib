package qwen35

import (
	"slices"
	"testing"
)

func TestPackedDraftSlotLifecycle(t *testing.T) {
	var ready packedDraftPositions
	slots := []int32{5, 3, 0, 7, 6, 1, 2}
	pos := []int32{2, 9, 5, 4, 1, 3, 8}
	if ready.ready(slots, pos) {
		t.Fatal("empty physical slots are ready")
	}
	if !ready.seed(slots, pos) || !ready.ready(slots, pos) {
		t.Fatal("prefill replay did not bind physical slots")
	}
	accept := [7]bool{true, false, false, true, false, false, true}
	next := []int32{4, 10, 6, 6, 2, 4, 10}
	if !ready.advance(slots, pos, accept) || !ready.ready(slots, next) || ready.ready(slots, pos) {
		t.Fatal("mixed commit misaligned draft slot positions")
	}
	ready.invalidate([]int32{slots[2], -1, 8})
	if ready.ready(slots, next) || ready.advance(slots, next, accept) {
		t.Fatal("ordinary fallback allowed reuse of stale draft history")
	}
	if !ready.seed([]int32{slots[2]}, []int32{123}) {
		t.Fatal("replacement slot could not rebuild")
	}
	next[2] = 123
	if !ready.ready(slots, next) {
		t.Fatal("rebuild disturbed the other physical slots")
	}
	dupe := slices.Clone(slots)
	dupe[1] = dupe[0]
	if ready.seed(dupe, next) || ready.ready(dupe, next) || !ready.ready(slots, next) {
		t.Fatal("duplicate slot mutation or admission")
	}
	if ready.ready(slots[:1], next[:1]) {
		t.Fatal("C1 admitted to width-seven path")
	}
}

func TestPackedPairTerminationRestoresWholeCohort(t *testing.T) {
	first := []int32{1, 2, 3, 4, 5, 6, 7}
	second := []int32{20, 21, 22, 23, 24, 25, 26}
	proposal := []int32{1, 30, 3, 4, 31, 6, 7}
	pos := []int32{2, 1, 5, 9, 3, 8, 8}
	for _, tc := range []struct {
		name  string
		token int32
		want  [7]bool
	}{
		{"ordinary mixed", -1, [7]bool{true, false, true, true, false, true, true}},
		{"accepted second EOS", 23, [7]bool{}},
		{"first EOS", 2, [7]bool{}},
		{"rejected second never emitted", 21, [7]bool{true, false, true, true, false, true, true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, ok := choosePackedPair(first, second, proposal, pos, func(_ int, token int32) bool { return token == tc.token })
			if !ok || out.extra != tc.want {
				t.Fatalf("decision = %v, want %v", out.extra, tc.want)
			}
			for row, extra := range tc.want {
				token, next := first[row], pos[row]+1
				if extra {
					token, next = second[row], next+1
				}
				if out.tokens[row] != token || out.positions[row] != next {
					t.Fatalf("row %d: got token=%d pos=%d, want %d %d", row, out.tokens[row], out.positions[row], token, next)
				}
			}
		})
	}
	if _, ok := choosePackedPair(first[:1], second, proposal, pos, nil); ok {
		t.Fatal("accepted short first wave")
	}
}
