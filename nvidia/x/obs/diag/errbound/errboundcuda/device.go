package errboundcuda

import (
	"context"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

// Device compiles l with NVRTC for dev and returns a kernel that runs it
// on the GPU for graph g, and a function that frees its device memory.
// The device buffers live across calls, as a caching allocator's do, and
// each call uploads the output buffers as the caller passes them, so a
// kernel that does not write its output returns that.
func (l *Launch) Device(dev *cuda.Device, g *errbound.Graph) (errbound.Kernel, func() error, error) {
	ins, outs := g.Inputs(), g.Outputs()
	if err := l.check(len(ins), len(outs)); err != nil {
		return nil, nil, err
	}
	cm, err := nvrtc.Compile(l.Source, nvrtc.WithName(l.Entry+".cu"), nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		return nil, nil, fmt.Errorf("compile %s: %w", l.Entry, err)
	}
	mod, err := cm.Load(dev)
	if err != nil {
		return nil, nil, fmt.Errorf("load %s: %w", l.Entry, err)
	}
	var fn driver.Function
	if err := dev.WithContext(func() error {
		var err error
		fn, err = mod.Function(l.Entry)
		return err
	}); err != nil {
		return nil, nil, fmt.Errorf("%s: %w", l.Entry, err)
	}
	f32 := make([]cuda.Slice[float32], len(l.Args))
	u16 := make([]cuda.Slice[uint16], len(l.Args))
	free := func() error {
		var first error
		keep := func(err error) {
			if err != nil && first == nil {
				first = err
			}
		}
		for k := range l.Args {
			if f32[k].Len() > 0 {
				keep(f32[k].Close())
			}
			if u16[k].Len() > 0 {
				keep(u16[k].Close())
			}
		}
		keep(dev.WithContext(mod.Close))
		return first
	}
	for k, a := range l.Args {
		var err error
		switch a.kind {
		case argInput:
			f32[k], err = cuda.Alloc[float32](dev, size(ins[a.index].Shape()))
		case argInputBF16:
			u16[k], err = cuda.Alloc[uint16](dev, size(ins[a.index].Shape()))
		case argOutput:
			f32[k], err = cuda.Alloc[float32](dev, size(outs[a.index].Shape()))
		case argOutputBF16:
			u16[k], err = cuda.Alloc[uint16](dev, size(outs[a.index].Shape()))
		}
		if err != nil {
			free()
			return nil, nil, err
		}
	}
	gr, bl := dim(l.Grid), dim(l.Block)
	k := func(ctx context.Context, in, out [][]float64) error {
		args := make([]any, len(l.Args))
		for k, a := range l.Args {
			var err error
			switch a.kind {
			case argInput, argOutput:
				src := in
				if a.kind == argOutput {
					src = out
				}
				h := make([]float32, len(src[a.index]))
				for i, x := range src[a.index] {
					h[i] = float32(x)
				}
				err = f32[k].CopyFromHost(h)
				args[k] = f32[k]
			case argInputBF16:
				h := make([]uint16, len(in[a.index]))
				for i, x := range in[a.index] {
					if h[i], err = bf16(x); err != nil {
						return err
					}
				}
				err = u16[k].CopyFromHost(h)
				args[k] = u16[k]
			case argOutputBF16:
				h := make([]uint16, len(out[a.index]))
				for i, x := range out[a.index] {
					h[i] = bf16Fill(x)
				}
				err = u16[k].CopyFromHost(h)
				args[k] = u16[k]
			case argInt:
				args[k] = a.i
			case argFloat:
				args[k] = a.f
			case argNull:
				args[k] = cuda.Slice[float32]{}
			}
			if err != nil {
				return err
			}
		}
		err := dev.WithContext(func() error {
			ln := cuda.RawKernel(fn).Grid(uint32(gr[0]), uint32(gr[1]), uint32(gr[2])).Block(uint32(bl[0]), uint32(bl[1]), uint32(bl[2])).SharedMem(uint32(l.Shared))
			if err := ln.Launch(args...); err != nil {
				return err
			}
			return driver.CtxSynchronize()
		})
		if err != nil {
			return fmt.Errorf("launch %s: %w", l.Entry, err)
		}
		for k, a := range l.Args {
			if a.kind == argOutputBF16 {
				h := make([]uint16, len(out[a.index]))
				if err := u16[k].CopyToHost(h); err != nil {
					return err
				}
				for i, v := range h {
					out[a.index][i] = float64(math.Float32frombits(uint32(v) << 16))
				}
				continue
			}
			if a.kind != argOutput {
				continue
			}
			h := make([]float32, len(out[a.index]))
			if err := f32[k].CopyToHost(h); err != nil {
				return err
			}
			for i, v := range h {
				out[a.index][i] = float64(v)
			}
		}
		return nil
	}
	return k, free, nil
}
