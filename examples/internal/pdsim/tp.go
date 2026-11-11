package pdsim

import (
	"errors"
	"fmt"
	"math"
)

// ErrOwed reports a cost term that no recorded measurement supplies.
var ErrOwed = errors.New("pdsim: cost term owed: no recorded measurement")

// A TensorParallelCost prices a step on a tensor-parallel replica of Ranks
// GPUs joined by Link. Each rank runs ShardFraction of the single-GPU
// step's time, then the replica runs AllReducesPerStep all-reduces of
// AllReduceBytesPerRow bytes for each decode and prompt row.
//
// ShardFraction and AllReduce are measurements: the ratio of a rank's
// step time to the single-GPU step at the same composition, from paired
// captures, and an all-reduce fit from collective spans on Link. Source
// names the recorded measurements. AllReducesPerStep and
// AllReduceBytesPerRow follow from the model shape (two all-reduces per
// layer of hidden-size activations for a Llama block).
//
// No measurement for any layout is recorded yet, so every
// TensorParallelCost is owed; see Validate.
type TensorParallelCost struct {
	Ranks                int            `json:"ranks"`
	Link                 string         `json:"link"`
	ShardFraction        float64        `json:"shard_fraction"`
	AllReduce            CollectiveCost `json:"all_reduce"`
	AllReducesPerStep    int            `json:"all_reduces_per_step"`
	AllReduceBytesPerRow int            `json:"all_reduce_bytes_per_row"`
	Source               string         `json:"source"`
}

// A CollectiveCost is the time of one collective of b bytes:
// LatencyMS + b/BytesPerMS.
type CollectiveCost struct {
	LatencyMS  float64 `json:"latency_ms"`
	BytesPerMS float64 `json:"bytes_per_ms"`
}

// Validate reports whether c is a complete measured term. A term with no
// Source, or with an unmeasured shard fraction or all-reduce, is owed and
// Validate returns an error wrapping ErrOwed.
func (c TensorParallelCost) Validate() error {
	if c.Ranks < 2 || c.Link == "" || c.AllReducesPerStep < 1 || c.AllReduceBytesPerRow < 1 {
		return fmt.Errorf("pdsim: tensor parallel %d over %q: invalid layout", c.Ranks, c.Link)
	}
	if c.Source == "" || !(c.ShardFraction > 0) || !(c.AllReduce.BytesPerMS > 0) || !(c.AllReduce.LatencyMS >= 0) ||
		math.IsInf(c.ShardFraction, 0) || math.IsInf(c.AllReduce.LatencyMS, 0) || math.IsInf(c.AllReduce.BytesPerMS, 0) {
		return fmt.Errorf("pdsim: tensor parallel %d over %s: %w", c.Ranks, c.Link, ErrOwed)
	}
	return nil
}

// stepMS returns the replica's time for a step whose single-GPU time is
// singleMS.
func (c *TensorParallelCost) stepMS(singleMS float64, rows int) float64 {
	collective := c.AllReduce.LatencyMS + float64(rows*c.AllReduceBytesPerRow)/c.AllReduce.BytesPerMS
	return singleMS*c.ShardFraction + float64(c.AllReducesPerStep)*collective
}

// WithTensorParallel returns a copy of m that prices every step on the
// replica c describes. It returns an error wrapping ErrOwed unless c is a
// complete measured term. The copy has no Envelope: m's was measured on a
// single GPU, so a run on the copy reports its envelope owed.
func (m *CostModel) WithTensorParallel(c TensorParallelCost) (*CostModel, error) {
	if err := c.Validate(); err != nil {
		return nil, err
	}
	if m.TensorParallel != nil {
		return nil, fmt.Errorf("pdsim: cost model is already tensor parallel")
	}
	cp := m.Clone()
	cp.TensorParallel = &c
	cp.Envelope = nil
	return cp, nil
}
