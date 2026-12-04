package racedet

import (
	"context"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A GlobalLaunch describes the kernel launch RunGlobal traces.
type GlobalLaunch struct {
	Launch
	// Cooperative launches the grid cooperatively, as a kernel that
	// calls grid.sync() requires.
	Cooperative bool
}

// A GlobalResult is a traced launch and the races CheckGlobal found in it.
type GlobalResult struct {
	Trace *GTrace
	Races []GlobalRace
}

// RunGlobal instruments the PTX module src with [GlobalInstrument] and the
// trace runtime, links it, launches it in the current CUDA context, reads
// the trace back and checks it with [CheckGlobal].
//
// Every global access is logged, so RunGlobal is for small launches. If
// the buffer fills, it returns the trace with [ErrVoid].
func RunGlobal(ctx context.Context, src string, l GlobalLaunch) (*GlobalResult, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m, err := ptxast.ParseString(src)
	if err != nil {
		return nil, fmt.Errorf("racedet run global: parse: %w", err)
	}
	if _, err := (&GlobalInstrument{Runtime: RuntimeTrace}).Run(m); err != nil {
		return nil, fmt.Errorf("racedet run global: instrument: %w", err)
	}
	tr, err := traceGlobal(m.String(), l)
	if err != nil {
		return &GlobalResult{Trace: tr}, err
	}
	return &GlobalResult{Trace: tr, Races: CheckGlobal(tr)}, nil
}

// traceGlobal launches the instrumented module src and returns its trace.
func traceGlobal(src string, l GlobalLaunch) (*GTrace, error) {
	capacity := l.Capacity
	if capacity <= 0 {
		capacity = 1 << 20
	}
	mod, err := load(src, l.Arch)
	if err != nil {
		return nil, err
	}
	defer mod.Close()
	buf, err := driver.MemAllocBytes(uint(capacity * GEventSize))
	if err != nil {
		return nil, fmt.Errorf("racedet run global: allocate trace buffer: %w", err)
	}
	defer buf.Free()
	bufAddr, capU, zero := uint64(buf), uint32(capacity), uint32(0)
	for _, s := range []struct {
		name string
		v    unsafe.Pointer
		n    uint
	}{
		{symGBuf, unsafe.Pointer(&bufAddr), 8},
		{symGCap, unsafe.Pointer(&capU), 4},
		{symGCursor, unsafe.Pointer(&zero), 4},
		{symGDropped, unsafe.Pointer(&zero), 4},
	} {
		g, size, err := mod.Global(s.name)
		if err != nil {
			return nil, fmt.Errorf("racedet run global: %s: %w", s.name, err)
		}
		if size != s.n {
			return nil, fmt.Errorf("racedet run global: %s is %d bytes, want %d", s.name, size, s.n)
		}
		if err := g.CopyFromHostPtr(s.v, s.n); err != nil {
			return nil, fmt.Errorf("racedet run global: %s: %w", s.name, err)
		}
	}
	if err := launchGlobal(mod, l); err != nil {
		return nil, err
	}
	get := func(name string) (uint32, error) {
		g, _, err := mod.Global(name)
		if err != nil {
			return 0, fmt.Errorf("racedet run global: %s: %w", name, err)
		}
		var v uint32
		return v, g.CopyToHostPtr(unsafe.Pointer(&v), 4)
	}
	cursor, err := get(symGCursor)
	if err != nil {
		return nil, err
	}
	dropped, err := get(symGDropped)
	if err != nil {
		return nil, err
	}
	tr := &GTrace{Grid: l.Grid, Block: l.Block, Dropped: uint64(dropped)}
	if dropped > 0 {
		return tr, fmt.Errorf("racedet run global: %w (%d of %d events)", ErrVoid, dropped, cursor)
	}
	n := min(int(cursor), capacity)
	if n == 0 {
		return tr, nil
	}
	body := make([]byte, n*GEventSize)
	if err := buf.CopyToHostPtr(unsafe.Pointer(&body[0]), uint(len(body))); err != nil {
		return tr, fmt.Errorf("racedet run global: read trace: %w", err)
	}
	if tr.Events, err = decodeGEvents(body); err != nil {
		return tr, fmt.Errorf("racedet run global: %w", err)
	}
	return tr, nil
}

// launchGlobal runs l's kernel from mod and waits for it.
func launchGlobal(mod *driver.Module, l GlobalLaunch) error {
	if !l.Cooperative {
		return launch(mod, l.Launch)
	}
	fn, err := mod.Function(l.Kernel)
	if err != nil {
		return fmt.Errorf("racedet run global: kernel %s: %w", l.Kernel, err)
	}
	d := func(x Dim3) driver.Dim3 { return driver.Dim3{X: uint32(x.X), Y: uint32(x.Y), Z: uint32(x.Z)} }
	cfg := &driver.LaunchConfig{
		GridDim:        d(l.Grid),
		BlockDim:       d(l.Block),
		SharedMemBytes: uint32(l.SharedBytes),
		Attrs:          make([]driver.LaunchAttribute, 1),
	}
	cfg.Attrs[0].Id = driver.LaunchAttributeCooperative
	*cfg.Attrs[0].Value.Cooperative() = 1
	if err := fn.LaunchKernelEx(cfg, l.Args); err != nil {
		return fmt.Errorf("racedet run global: launch %s: %w", l.Kernel, err)
	}
	if err := driver.CtxSynchronize(); err != nil {
		return fmt.Errorf("racedet run global: %s: %w", l.Kernel, err)
	}
	return nil
}
