// SPDX-License-Identifier: Apache-2.0

package paralleldraft

import (
	"errors"
	"fmt"
	"slices"
)

// errShape reports arguments whose lengths or ranges do not agree.
var errShape = errors.New("invalid shape")

// A Capture collects target features for a run of rows during one target
// forward: one vector of width values per (row, chosen layer). The target
// calls [Capture.Store] at each layer it computes; layers it was not asked
// for are ignored, so the target can offer every layer.
type Capture struct {
	layers []int
	width  int
	rows   int
	values []float32
	have   []bool
}

// NewCapture returns a capture for rows rows at the given target layer ids,
// which must be strictly increasing and non-negative.
func NewCapture(layers []int, width, rows int) (*Capture, error) {
	if len(layers) == 0 || width < 1 || rows < 1 {
		return nil, fmt.Errorf("new capture: %w", errShape)
	}
	for i, l := range layers {
		if l < 0 || i > 0 && l <= layers[i-1] {
			return nil, fmt.Errorf("new capture: layer ids must be increasing and non-negative")
		}
	}
	return &Capture{
		layers: slices.Clone(layers),
		width:  width,
		rows:   rows,
		values: make([]float32, rows*len(layers)*width),
		have:   make([]bool, rows*len(layers)),
	}, nil
}

// Store records x, the feature of target layer at row. For DNeo the feature
// is the target's normalized input to that layer (its input RMSNorm output);
// for DSpark and DFlash it is the layer's output hidden state.
func (c *Capture) Store(layer, row int, x []float32) error {
	if row < 0 || row >= c.rows || len(x) != c.width {
		return fmt.Errorf("capture store: %w", errShape)
	}
	slot, ok := slices.BinarySearch(c.layers, layer)
	if !ok {
		return nil
	}
	i := row*len(c.layers) + slot
	copy(c.values[i*c.width:(i+1)*c.width], x)
	c.have[i] = true
	return nil
}

// Rows returns the captured features in [row][layer][width] order, the
// layout [Journal.Append] takes. It fails if any row lacks a chosen layer.
func (c *Capture) Rows() ([]float32, error) {
	for i, ok := range c.have {
		if !ok {
			return nil, fmt.Errorf("capture: row %d missing layer %d", i/len(c.layers), c.layers[i%len(c.layers)])
		}
	}
	return slices.Clone(c.values), nil
}

// A Journal holds one sequence's captured target features: a prefix of
// committed rows at positions 0..Len()-1, and the rejection memory left by
// the last verification. Each row is [layer][width] float32 values.
type Journal struct {
	layers, width int
	prefix        []float32
	memory        []float32
	memoryPos     []int
}

// NewJournal returns an empty journal for rows of layers×width values.
func NewJournal(layers, width int) (*Journal, error) {
	if layers < 1 || width < 1 {
		return nil, fmt.Errorf("new journal: %w", errShape)
	}
	return &Journal{layers: layers, width: width}, nil
}

// RowSize returns the number of values in one row.
func (j *Journal) RowSize() int { return j.layers * j.width }

// Len returns the number of committed prefix rows.
func (j *Journal) Len() int { return len(j.prefix) / j.RowSize() }

// Prefix returns the committed rows. The slice aliases the journal and is
// valid until the next call that changes it.
func (j *Journal) Prefix() []float32 { return j.prefix }

// Row returns committed row i, aliasing the journal.
func (j *Journal) Row(i int) []float32 {
	n := j.RowSize()
	return j.prefix[i*n : (i+1)*n : (i+1)*n]
}

// Append adds whole rows, such as the prompt's features after prefill.
func (j *Journal) Append(rows []float32) error {
	if len(rows)%j.RowSize() != 0 {
		return fmt.Errorf("journal append: %w", errShape)
	}
	j.prefix = append(j.prefix, rows...)
	return nil
}

// Truncate drops committed rows from n on and clears the memory. It is the
// rollback for a target cache that was cropped to n positions.
func (j *Journal) Truncate(n int) error {
	if n < 0 || n > j.Len() {
		return fmt.Errorf("journal truncate: %w", errShape)
	}
	j.prefix = j.prefix[:n*j.RowSize()]
	j.ClearMemory()
	return nil
}

// Memory returns the rejection memory: the features of rows the target
// computed but rejected, and their positions. Both alias the journal.
func (j *Journal) Memory() (rows []float32, positions []int) {
	return j.memory, j.memoryPos
}

// ClearMemory discards the rejection memory.
func (j *Journal) ClearMemory() {
	j.memory, j.memoryPos = j.memory[:0], j.memoryPos[:0]
}

// Commit records one verification. verified holds the target features of
// the verified rows, the anchor followed by gamma draft tokens, at
// positions Len()..Len()+gamma; accepted is how many draft tokens the
// target accepted. The anchor and the accepted rows join the prefix. The
// rejected rows become the memory, at their own positions; the first of
// them shares its position with the next anchor (the bonus token). When
// every draft token was accepted the memory is cleared.
func (j *Journal) Commit(verified []float32, accepted int) error {
	n := j.RowSize()
	if len(verified) == 0 || len(verified)%n != 0 {
		return fmt.Errorf("journal commit: %w", errShape)
	}
	gamma := len(verified)/n - 1
	if accepted < 0 || accepted > gamma {
		return fmt.Errorf("journal commit: accepted %d outside [0,%d]", accepted, gamma)
	}
	start := j.Len()
	keep := (1 + accepted) * n
	j.prefix = append(j.prefix, verified[:keep]...)
	j.memory = append(j.memory[:0], verified[keep:]...)
	j.memoryPos = j.memoryPos[:0]
	for p := start + 1 + accepted; p <= start+gamma; p++ {
		j.memoryPos = append(j.memoryPos, p)
	}
	return nil
}
