package racedet

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	rawnvjitlink "github.com/tmc/lib/nvidia/nvjitlink"
	"github.com/tmc/lib/nvidia/x/compile/nvjitlink"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/ptx/ptxast"
)

// A Launch describes the kernel launch Run traces.
type Launch struct {
	Kernel      string // the .entry to launch
	Grid        Dim3
	Block       Dim3
	SharedBytes int              // dynamic shared memory bytes
	Args        []unsafe.Pointer // kernel arguments, as for driver.Function.LaunchKernel
	Arch        string           // nvJitLink target; "" probes the current CUDA device
	Capacity    int              // events the trace buffer holds; 0 means 1<<16
}

// A Result is a traced launch and the races Replay found in it.
type Result struct {
	Trace *Trace
	Races []Race
}

// ErrVoid is returned by Run when the trace buffer overflowed: the
// dropped events may hold races, so the launch's race set is void.
var ErrVoid = errors.New("trace dropped events: race comparison is void")

// Run instruments the PTX module src with the trace runtime, links it
// with nvJitLink, launches it in the current CUDA context, reads the
// trace back and replays it (see [Replay]). Races carry Engine
// [EngineDevice] and the original module's PTX lines.
//
// Trace mode records every shared memory access, so it is for small
// launches. If the buffer fills, Run returns the trace with [ErrVoid].
// The instrumentation is checked against the PTX only: no census maps
// the SASS memory instructions back to hooked PTX sites yet, so an access
// ptxas introduces or a hook it moves is not detected.
//
// Run needs a CUDA device and a host C++ compiler for the replay.
func Run(ctx context.Context, src string, l Launch) (*Result, error) {
	tr, err := traceLaunch(ctx, src, l)
	if err != nil {
		return &Result{Trace: tr}, err
	}
	races, err := Replay(ctx, tr)
	return &Result{Trace: tr, Races: races}, err
}

// traceLaunch runs src instrumented with the trace runtime and returns
// its trace.
func traceLaunch(ctx context.Context, src string, l Launch) (*Trace, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m, err := ptxast.ParseString(src)
	if err != nil {
		return nil, fmt.Errorf("racedet run: parse: %w", err)
	}
	if _, err := (&Instrument{Runtime: RuntimeTrace}).Run(m); err != nil {
		return nil, fmt.Errorf("racedet run: instrument: %w", err)
	}
	return traceModule(m.String(), l)
}

// traceModule launches the instrumented module src and returns its
// trace.
func traceModule(src string, l Launch) (*Trace, error) {
	capacity := l.Capacity
	if capacity <= 0 {
		capacity = 1 << 16
	}
	mod, err := load(src, l.Arch)
	if err != nil {
		return nil, err
	}
	defer mod.Close()

	buf, err := driver.MemAllocBytes(uint(capacity * EventSize))
	if err != nil {
		return nil, fmt.Errorf("racedet run: allocate trace buffer: %w", err)
	}
	defer buf.Free()
	set := func(name string, v unsafe.Pointer, n uint) error {
		g, size, err := mod.Global(name)
		if err != nil {
			return fmt.Errorf("racedet run: %s: %w", name, err)
		}
		if size != n {
			return fmt.Errorf("racedet run: %s is %d bytes, want %d", name, size, n)
		}
		return g.CopyFromHostPtr(v, n)
	}
	get := func(name string) (uint32, error) {
		g, _, err := mod.Global(name)
		if err != nil {
			return 0, fmt.Errorf("racedet run: %s: %w", name, err)
		}
		var v uint32
		return v, g.CopyToHostPtr(unsafe.Pointer(&v), 4)
	}
	bufAddr, capU, zero := uint64(buf), uint32(capacity), uint32(0)
	for _, s := range []struct {
		name string
		v    unsafe.Pointer
		n    uint
	}{
		{symBuf, unsafe.Pointer(&bufAddr), 8},
		{symCap, unsafe.Pointer(&capU), 4},
		{symCursor, unsafe.Pointer(&zero), 4},
		{symDropped, unsafe.Pointer(&zero), 4},
	} {
		if err := set(s.name, s.v, s.n); err != nil {
			return nil, err
		}
	}

	if err := launch(mod, l); err != nil {
		return nil, err
	}
	cursor, err := get(symCursor)
	if err != nil {
		return nil, err
	}
	dropped, err := get(symDropped)
	if err != nil {
		return nil, err
	}
	n := min(int(cursor), capacity)
	body := make([]byte, headerSize+n*EventSize)
	if n > 0 {
		if err := buf.CopyToHostPtr(unsafe.Pointer(&body[headerSize]), uint(n*EventSize)); err != nil {
			return nil, fmt.Errorf("racedet run: read trace: %w", err)
		}
	}
	tr := &Trace{Grid: l.Grid, Block: l.Block, Dropped: uint64(dropped)}
	hdr, err := (&Trace{Grid: l.Grid, Block: l.Block}).Encode()
	if err != nil {
		return nil, fmt.Errorf("racedet run: %w", err)
	}
	copy(body, hdr)
	binary.LittleEndian.PutUint64(body[32:], uint64(n))
	if dropped > 0 {
		return tr, fmt.Errorf("racedet run: %w (%d of %d events)", ErrVoid, dropped, cursor)
	}
	dec, err := Decode(body)
	if err != nil {
		return tr, fmt.Errorf("racedet run: %w", err)
	}
	return dec, nil
}

// resolveArch returns the nvJitLink target architecture. If arch is non-empty,
// it is validated via [cuda.ParseSM]; otherwise the current CUDA context's
// device is probed.
func resolveArch(arch string) (string, error) {
	if arch != "" {
		sm, err := cuda.ParseSM(arch)
		if err != nil {
			return "", fmt.Errorf("racedet run: %w", err)
		}
		return sm.Target(), nil
	}
	dev, err := driver.CtxGetDevice()
	if err != nil {
		return "", fmt.Errorf("racedet run: query current CUDA device: %w", err)
	}
	major, err := dev.Attribute(driver.DevAttrComputeCapabilityMajor)
	if err != nil {
		return "", fmt.Errorf("racedet run: query compute capability major: %w", err)
	}
	minor, err := dev.Attribute(driver.DevAttrComputeCapabilityMinor)
	if err != nil {
		return "", fmt.Errorf("racedet run: query compute capability minor: %w", err)
	}
	return cuda.SM{Major: int(major), Minor: int(minor)}.ArchAccelerated().Target(), nil
}

// load links a PTX module for arch and loads it into the current context.
func load(src, arch string) (*driver.Module, error) {
	target, err := resolveArch(arch)
	if err != nil {
		return nil, err
	}
	res, err := nvjitlink.LinkWithOptions([]nvjitlink.Input{{Name: "racedet.ptx", Kind: rawnvjitlink.InputPtx, Data: []byte(src)}},
		nvjitlink.WithArch(target))
	if err != nil {
		if res != nil && res.ErrorLog != "" {
			return nil, fmt.Errorf("racedet run: link: %w\n%s", err, res.ErrorLog)
		}
		return nil, fmt.Errorf("racedet run: link: %w", err)
	}
	m, err := driver.ModuleLoadData(res.CUBIN)
	if err != nil {
		return nil, fmt.Errorf("racedet run: load module: %w", err)
	}
	return &m, nil
}

// launch runs l's kernel from mod and waits for it.
func launch(mod *driver.Module, l Launch) error {
	fn, err := mod.Function(l.Kernel)
	if err != nil {
		return fmt.Errorf("racedet run: kernel %s: %w", l.Kernel, err)
	}
	d := func(x Dim3) driver.Dim3 { return driver.Dim3{X: uint32(x.X), Y: uint32(x.Y), Z: uint32(x.Z)} }
	if err := fn.LaunchKernel(d(l.Grid), d(l.Block), uint32(l.SharedBytes), 0, l.Args); err != nil {
		return fmt.Errorf("racedet run: launch %s: %w", l.Kernel, err)
	}
	if err := driver.CtxSynchronize(); err != nil {
		return fmt.Errorf("racedet run: %s: %w", l.Kernel, err)
	}
	return nil
}
