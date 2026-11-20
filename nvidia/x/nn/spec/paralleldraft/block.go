// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import "fmt"

// A Mode selects which block keys a block query attends to.
type Mode int

const (
	// PrefixOnly lets each block query see only the anchor (block key 0)
	// among the block keys: DNeo's prefix-only attention.
	PrefixOnly Mode = iota
	// Causal lets block query i see block keys 0..i.
	Causal
	// Bidirectional lets every block query see every block key: DFlash.
	Bidirectional
)

func (m Mode) String() string {
	switch m {
	case PrefixOnly:
		return "prefix-only"
	case Causal:
		return "causal"
	case Bidirectional:
		return "bidirectional"
	}
	return fmt.Sprintf("Mode(%d)", int(m))
}

// visible reports whether block query q sees block key k under m.
func (m Mode) visible(q, k int) bool {
	switch m {
	case PrefixOnly:
		return k == 0
	case Causal:
		return k <= q
	}
	return true
}

// BlockTokens returns the drafter's input block: the anchor, the last
// emitted token, followed by size-1 copies of the mask token.
func BlockTokens(anchor, mask int32, size int) []int32 {
	b := make([]int32, size)
	for i := range b {
		b[i] = mask
	}
	if size > 0 {
		b[0] = anchor
	}
	return b
}

// BlockPositions returns the positions of a block of size rows whose anchor
// follows a prefix of prefix rows: prefix, prefix+1, ..., prefix+size-1.
// Prefix rows sit at 0..prefix-1; memory rows keep the positions
// [Journal.Commit] gave them.
func BlockPositions(prefix, size int) []int {
	p := make([]int, size)
	for i := range p {
		p[i] = prefix + i
	}
	return p
}

// Mask returns the attention mask of a block of block queries. Row i is
// query i; the columns are the keys in the order [prefix | memory | block].
// Every query sees every prefix and memory key; among the block keys it
// sees those mode admits.
func Mask(prefix, memory, block int, mode Mode) [][]bool {
	keys := prefix + memory + block
	m := make([][]bool, block)
	for q := range m {
		row := make([]bool, keys)
		for k := range prefix + memory {
			row[k] = true
		}
		for k := range block {
			row[prefix+memory+k] = mode.visible(q, k)
		}
		m[q] = row
	}
	return m
}
