package cudakv

import "testing"

// TestRadixTreeMatchStopsInsideSegment checks that a query leaving a stored
// segment partway does not continue into that segment's children: their
// blocks hold positions past the segment, not the query's.
func TestRadixTreeMatchStopsInsideSegment(t *testing.T) {
	tree := NewRadixTree(16, 1)
	insert(t, tree, []int32{1, 2, 3}, []int{10, 11, 12})
	insert(t, tree, []int32{1, 2, 3, 4}, []int{10, 11, 12, 13})
	checkMatch(t, tree, []int32{1, 2, 4}, 2, []int{10, 11})
}

// TestRadixTreeSplitKeepsPinOnPrefix checks that splitting a pinned
// segment leaves its new prefix pinned too, so a later holder of only the
// prefix is not undone by the first holder's release.
func TestRadixTreeSplitKeepsPinOnPrefix(t *testing.T) {
	tree := NewRadixTree(16, 1)
	insert(t, tree, []int32{1, 2, 3, 4}, []int{10, 11, 12, 13})
	_, _, a := tree.Acquire([]int32{1, 2, 3, 4})
	insert(t, tree, []int32{1, 2, 9}, []int{10, 11, 19}) // splits after 1, 2
	_, _, b := tree.Acquire([]int32{1, 2})
	tree.Release(a)
	tree.Evict(16)
	checkMatch(t, tree, []int32{1, 2}, 2, []int{10, 11})
	tree.Release(b)
}

// TestRadixTreeInsertAtCapacityKeepsParent checks that making room for a
// new segment never evicts the segment it is attached below.
func TestRadixTreeInsertAtCapacityKeepsParent(t *testing.T) {
	tree := NewRadixTree(1, 1)
	insert(t, tree, []int32{1}, []int{10})
	insert(t, tree, []int32{1, 2}, []int{10, 11})
	checkMatch(t, tree, []int32{1, 2}, 2, []int{10, 11})
}
