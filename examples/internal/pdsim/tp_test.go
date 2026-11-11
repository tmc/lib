package pdsim

import (
	"errors"
	"math"
	"testing"
)

// syntheticTP is a constructed term for testing the arithmetic; its
// numbers are not measurements.
func syntheticTP() TensorParallelCost {
	return TensorParallelCost{
		Ranks:                2,
		Link:                 "synthetic",
		ShardFraction:        0.6,
		AllReduce:            CollectiveCost{LatencyMS: 0.01, BytesPerMS: 1e6},
		AllReducesPerStep:    32,
		AllReduceBytesPerRow: 4096,
		Source:               "synthetic test constants",
	}
}

func TestTensorParallelOwed(t *testing.T) {
	m := DefaultL4Llama1BCostModel()
	if m.TensorParallel != nil {
		t.Fatal("default model claims a tensor-parallel term")
	}
	tests := []struct {
		name   string
		edit   func(*TensorParallelCost)
		owed   bool
		reject bool
	}{
		{"complete", func(*TensorParallelCost) {}, false, false},
		{"no source", func(c *TensorParallelCost) { c.Source = "" }, true, true},
		{"no shard fraction", func(c *TensorParallelCost) { c.ShardFraction = 0 }, true, true},
		{"no all-reduce", func(c *TensorParallelCost) { c.AllReduce = CollectiveCost{} }, true, true},
		{"infinite fraction", func(c *TensorParallelCost) { c.ShardFraction = math.Inf(1) }, true, true},
		{"one rank", func(c *TensorParallelCost) { c.Ranks = 1 }, false, true},
		{"no all-reduces", func(c *TensorParallelCost) { c.AllReducesPerStep = 0 }, false, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := syntheticTP()
			tt.edit(&c)
			_, err := m.WithTensorParallel(c)
			if (err != nil) != tt.reject || errors.Is(err, ErrOwed) != tt.owed {
				t.Fatalf("WithTensorParallel = %v, want reject %v owed %v", err, tt.reject, tt.owed)
			}
		})
	}
}

func TestTensorParallelStep(t *testing.T) {
	m := DefaultL4Llama1BCostModel()
	tp, err := m.WithTensorParallel(syntheticTP())
	if err != nil {
		t.Fatal(err)
	}
	if tp.Envelope != nil || m.TensorParallel != nil || m.Envelope == nil {
		t.Fatalf("envelope %+v on the copy, term %+v left on the original", tp.Envelope, m.TensorParallel)
	}
	for _, c := range [][2]int{{16, 0}, {16, 256}, {0, 512}} {
		d, p := c[0], c[1]
		want := m.StepDurationMS(d, p)*0.6 + 32*(0.01+float64((d+p)*4096)/1e6)
		if got := tp.StepDurationMS(d, p); math.Abs(got-want) > 1e-9 {
			t.Errorf("step(%d, %d) = %g, want %g", d, p, got, want)
		}
	}
	dec, pre := m.GreenContextStepDurationMS(16, 256, 24)
	tdec, tpre := tp.GreenContextStepDurationMS(16, 256, 24)
	if want := dec*0.6 + 32*(0.01+16*4096/1e6); math.Abs(tdec-want) > 1e-9 {
		t.Errorf("green decode %g, want %g", tdec, want)
	}
	if want := pre*0.6 + 32*(0.01+256*4096/1e6); math.Abs(tpre-want) > 1e-9 {
		t.Errorf("green prefill %g, want %g", tpre, want)
	}
	if _, err := tp.WithTensorParallel(syntheticTP()); err == nil {
		t.Error("tensor-parallel term applied twice")
	}
	if tp.ScaleModel("estimate", 2, 2).TensorParallel != nil {
		t.Error("scaled model kept the tensor-parallel term")
	}
	cfg := DefaultSimConfig(tp, LevelGPU, 1)
	if m := RunClosedLoop(cfg, NewStaticMixedPolicy(), GenerateServebenchSet("tp", 1, 1, 8, FixedDist(64), FixedDist(8)), 4); !m.EnvelopeOwed {
		t.Error("tensor-parallel run did not report its envelope owed")
	}
}
