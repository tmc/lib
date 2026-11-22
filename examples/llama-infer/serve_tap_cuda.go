//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// A serveFeatureTap keeps, for every row of the last step, the normalized
// input of chosen layers: what a parallel drafter such as DNeo conditions
// on. buf is [len(layers)][maxRows][hidden] bfloat16.
type serveFeatureTap struct {
	layers []int
	buf    cuda.Slice[uint16]
}

// slot returns layer's index in the tap, or -1.
func (t *serveFeatureTap) slot(layer int) int {
	if t == nil {
		return -1
	}
	if i, ok := slices.BinarySearch(t.layers, layer); ok {
		return i
	}
	return -1
}

// setFeatureTap makes every following step copy the input RMSNorm output
// of the given layers (absolute ids, strictly increasing) for all its rows.
// A nil or empty layers removes the tap. Steps with a tap run the layered
// path, not the megakernel, and only for bfloat16 weights and kv cache on
// one device. Changing the tap invalidates captured graphs. The caller
// holds the device context.
func (s *serveStep) setFeatureTap(layers []int) error {
	if s.tap != nil {
		err := s.tap.buf.Close()
		s.tap = nil
		if err != nil {
			return fmt.Errorf("feature tap: %w", err)
		}
	}
	var err error
	for sh, e := range s.graphs {
		err = errors.Join(err, e.Close())
		delete(s.graphs, sh)
	}
	if err != nil || len(layers) == 0 {
		return err
	}
	if s.fp8 || s.nvfp4KV || s.tp != nil || s.isPartialLayers() {
		return errors.New("feature tap: needs bfloat16 weights, the bfloat16 kv cache and every layer on one device")
	}
	for i, l := range layers {
		if l < 0 || l >= len(s.layers) || i > 0 && l <= layers[i-1] {
			return fmt.Errorf("feature tap: layer ids %v not increasing within %d layers", layers, len(s.layers))
		}
	}
	buf, err := cuda.Alloc[uint16](s.dev, len(layers)*s.maxRows*s.cfg.HiddenSize)
	if err != nil {
		return fmt.Errorf("feature tap: %w", err)
	}
	s.tap = &serveFeatureTap{layers: slices.Clone(layers), buf: buf}
	return nil
}

// tapOp returns the op copying layer i's normalized input of m rows into
// the tap, if the tap holds layer i.
func (s *serveStep) tapOp(i, m int) (serveOp, bool) {
	slot := s.tap.slot(i)
	if slot < 0 {
		return serveOp{}, false
	}
	h := s.cfg.HiddenSize
	return serveOp{"feature-tap", func() error {
		dst := s.tap.buf.Slice(slot*s.maxRows*h, (slot*s.maxRows+m)*h)
		return dst.CopyDeviceToDeviceAsync(s.normX.Slice(0, m*h), s.stream)
	}}, true
}

// tapFeatures returns the tapped features of the last step's first rows
// rows, as float32 in [row][layer][hidden] order (the layout of
// paralleldraft.Journal). The caller holds the device context.
func (s *serveStep) tapFeatures(rows int) ([]float32, error) {
	if s.tap == nil || rows < 1 || rows > s.maxRows {
		return nil, errors.New("feature tap: not set or rows out of range")
	}
	if err := s.stream.Synchronize(context.Background()); err != nil {
		return nil, fmt.Errorf("feature tap: %w", err)
	}
	h, n := s.cfg.HiddenSize, len(s.tap.layers)
	out := make([]float32, rows*n*h)
	part := make([]uint16, rows*h)
	for slot := range n {
		src := s.tap.buf.Slice(slot*s.maxRows*h, (slot*s.maxRows+rows)*h)
		if err := src.CopyToHost(part); err != nil {
			return nil, fmt.Errorf("feature tap: %w", err)
		}
		for r := range rows {
			dst := out[(r*n+slot)*h : (r*n+slot+1)*h]
			for c, b := range part[r*h : (r+1)*h] {
				dst[c] = bfloat16ToFloat32(b)
			}
		}
	}
	return out, nil
}
