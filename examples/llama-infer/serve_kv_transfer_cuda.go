//go:build linux && !tpu

package main

import (
	"errors"
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// serveKVCopier copies finished prefills' KV caches from src's slots to
// dst's. The steps may share a device or not; cuMemcpyPeerAsync stages
// through host memory when the devices have no peer access. The copy runs
// on a stream of dst's device, apart from dst's step stream, and only into
// a slot no running step reads.
type serveKVCopier struct {
	src, dst       *serveStep
	srcCtx, dstCtx driver.Context
	stream         *cuda.Stream
}

func newServeKVCopier(src, dst *serveStep) (*serveKVCopier, error) {
	if src.tp != nil || dst.tp != nil {
		return nil, errors.New("kv copier: tensor-parallel steps are not supported")
	}
	a, b := src.cfg, dst.cfg
	if a.NumHiddenLayers != b.NumHiddenLayers || a.NumKeyValueHeads != b.NumKeyValueHeads || a.HeadDim() != b.HeadDim() || a.MaxSeqLen != b.MaxSeqLen {
		return nil, errors.New("kv copier: steps have different KV layouts")
	}
	c := &serveKVCopier{src: src, dst: dst}
	var err error
	if c.srcCtx, err = currentContext(src.dev); err != nil {
		return nil, fmt.Errorf("kv copier: source context: %w", err)
	}
	if c.dstCtx, err = currentContext(dst.dev); err != nil {
		return nil, fmt.Errorf("kv copier: destination context: %w", err)
	}
	if c.stream, err = dst.dev.NewStream(); err != nil {
		return nil, fmt.Errorf("kv copier: stream: %w", err)
	}
	return c, nil
}

func currentContext(dev *cuda.Device) (driver.Context, error) {
	var ctx driver.Context
	err := dev.WithContext(func() error {
		var err error
		ctx, err = driver.CtxGetCurrent()
		return err
	})
	return ctx, err
}

// copy copies the first positions positions of srcSlot to dstSlot, K and V
// of every layer, and returns once they are on dst's device. start and end
// bound the copy on the host wall clock.
func (c *serveKVCopier) copy(srcSlot, dstSlot, positions int) (start, end time.Time, err error) {
	from, err := serveKVRanges(c.src.cfg, c.src.slots, srcSlot, positions)
	if err != nil {
		return start, end, fmt.Errorf("kv copy source: %w", err)
	}
	to, err := serveKVRanges(c.dst.cfg, c.dst.slots, dstSlot, positions)
	if err != nil {
		return start, end, fmt.Errorf("kv copy destination: %w", err)
	}
	err = c.dst.dev.WithContext(func() error {
		return c.stream.WithHandle(func(h driver.Stream) error {
			start = time.Now()
			for l := range from {
				for _, cache := range [][2]cudamem.Slice[uint16]{{c.dst.kCache, c.src.kCache}, {c.dst.vCache, c.src.vCache}} {
					d := cache[0].Slice(to[l].off, to[l].off+to[l].n)
					s := cache[1].Slice(from[l].off, from[l].off+from[l].n)
					if err := d.Ptr().CopyFromPeerAsync(c.dstCtx, s.Ptr(), c.srcCtx, uint(d.SizeBytes()), h); err != nil {
						return fmt.Errorf("kv copy layer %d: %w", l, err)
					}
				}
			}
			if err := h.Synchronize(); err != nil {
				return fmt.Errorf("kv copy synchronize: %w", err)
			}
			end = time.Now()
			return nil
		})
	})
	return start, end, err
}

func (c *serveKVCopier) close() error {
	if c == nil || c.stream == nil {
		return nil
	}
	return c.stream.Close()
}

// exportKV reads the first positions positions of slot's K and V caches to
// host memory, each layer's run after the previous one's.
func (s *serveStep) exportKV(slot, positions int) (k, v []uint16, err error) {
	ranges, err := serveKVRanges(s.cfg, s.slots, slot, positions)
	if err != nil {
		return nil, nil, err
	}
	n := ranges[0].n
	k, v = make([]uint16, len(ranges)*n), make([]uint16, len(ranges)*n)
	err = s.dev.WithContext(func() error {
		for l, r := range ranges {
			if err := s.kCache.Slice(r.off, r.off+r.n).CopyToHost(k[l*n : (l+1)*n]); err != nil {
				return err
			}
			if err := s.vCache.Slice(r.off, r.off+r.n).CopyToHost(v[l*n : (l+1)*n]); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, fmt.Errorf("export kv: %w", err)
	}
	return k, v, nil
}

// importKV writes k and v, as exportKV returns them, to the first
// positions positions of slot.
func (s *serveStep) importKV(slot, positions int, k, v []uint16) error {
	ranges, err := serveKVRanges(s.cfg, s.slots, slot, positions)
	if err != nil {
		return err
	}
	n := ranges[0].n
	if len(k) != len(ranges)*n || len(v) != len(k) {
		return fmt.Errorf("import kv: %d and %d elements for %d positions, want %d", len(k), len(v), positions, len(ranges)*n)
	}
	err = s.dev.WithContext(func() error {
		for l, r := range ranges {
			if err := s.kCache.Slice(r.off, r.off+r.n).CopyFromHost(k[l*n : (l+1)*n]); err != nil {
				return err
			}
			if err := s.vCache.Slice(r.off, r.off+r.n).CopyFromHost(v[l*n : (l+1)*n]); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("import kv: %w", err)
	}
	return nil
}

// admitPrefilled makes state, whose prefill finished on src, a sequence of
// b: it takes a slot of b, has copyKV move the KV cache into it, and
// releases src's slot. On error state still holds its slot on src.
func (b *serveBackend) admitPrefilled(src *serveBackend, state *continuousbatch.State, copyKV func(srcSlot, dstSlot, positions int) error) error {
	from, ok := state.KV.(serveSequence)
	if !ok || !src.holds(from) {
		return errors.New("state holds no prefilled slot")
	}
	if state.Position <= 0 {
		return fmt.Errorf("prefill of %d positions", state.Position)
	}
	to, err := b.acquire()
	if err != nil {
		return err
	}
	if err := copyKV(from.slot, to.slot, state.Position); err != nil {
		b.release(to)
		return err
	}
	b.mu.Lock()
	b.live++
	b.mu.Unlock()
	src.Release(state)
	state.KV = to
	return nil
}
