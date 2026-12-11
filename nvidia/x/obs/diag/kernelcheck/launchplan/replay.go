package launchplan

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"math/rand/v2"
	"runtime"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

// ReplayOptions configure one replay.
type ReplayOptions struct {
	// Modules maps a module digest to its image. Every module a launch
	// names must be present, and its bytes must have that digest.
	Modules map[string][]byte
	// Inputs maps an input tensor's name to its bytes.
	Inputs map[string][]byte
	// Seed chooses the poison written to every byte of the buffers that
	// no input fills, and the sizes of the pad allocations made between
	// buffers, so two seeds give two layouts and two poisons.
	Seed uint64
}

// ErrNotReplayable reports a plan whose capture did not show it replayable.
var ErrNotReplayable = errors.New("plan is not replayable")

// Replay runs a plan on device 0 and returns each output tensor's bytes. It
// runs no producer code: it loads the plan's modules, allocates its buffers,
// and runs its steps in order on one stream. The caller must hold an
// inherited gpu-lock lease.
func Replay(ctx context.Context, p *Plan, opt ReplayOptions) (map[string][]byte, error) {
	if err := p.Validate(); err != nil {
		return nil, err
	}
	if !p.Replayable {
		return nil, fmt.Errorf("%w: %v", ErrNotReplayable, p.Unreplayable)
	}
	for _, b := range p.Buffers {
		if b.Role == RoleInput {
			in, ok := opt.Inputs[b.Tensor]
			if !ok || int64(len(in)) != b.TensorBytes {
				return nil, fmt.Errorf("input %s: have %d bytes, want %d", b.Tensor, len(in), b.TensorBytes)
			}
		}
	}
	lease, err := cudalock.Ensure(ctx, cudalock.WithLabel("launchplan-replay"))
	if err != nil {
		return nil, fmt.Errorf("acquire gpu-lock lease: %w", err)
	}
	defer func() { _ = lease.Close() }()
	if err := driver.Load(""); err != nil {
		return nil, fmt.Errorf("load CUDA driver: %w", err)
	}
	if err := driver.Init(0); err != nil {
		return nil, fmt.Errorf("cuInit: %w", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		return nil, err
	}
	defer dev.Close()
	r := &replayer{dev: dev, opt: opt, rng: rand.New(rand.NewPCG(opt.Seed, 0x6c61756e6368706c)), mods: map[string]*cuda.Module{}, layouts: map[string]map[string][]ParamSpan{}, bufs: map[string]cuda.Slice[uint8]{}}
	defer r.close()
	return r.run(ctx, p)
}

type replayer struct {
	dev     *cuda.Device
	opt     ReplayOptions
	rng     *rand.Rand
	mods    map[string]*cuda.Module
	layouts map[string]map[string][]ParamSpan
	bufs    map[string]cuda.Slice[uint8]
	pads    []cuda.Slice[uint8]
}

func (r *replayer) close() {
	for _, b := range r.bufs {
		_ = b.Close()
	}
	for _, b := range r.pads {
		_ = b.Close()
	}
	for _, m := range r.mods {
		_ = m.Close()
	}
}

func (r *replayer) run(ctx context.Context, p *Plan) (map[string][]byte, error) {
	for _, s := range p.Steps {
		if s.Op != OpLaunch {
			continue
		}
		if err := r.module(s.Module); err != nil {
			return nil, err
		}
		layout, ok := r.layouts[s.Module][s.Entry]
		if !ok {
			return nil, fmt.Errorf("module %s declares no entry %s", s.Module, s.Entry)
		}
		if err := s.Params.CheckABI(layout); err != nil {
			return nil, fmt.Errorf("%s: %w", s.Entry, err)
		}
	}
	for _, b := range p.Buffers {
		if err := r.alloc(b); err != nil {
			return nil, err
		}
	}
	stream, err := r.dev.NewStream()
	if err != nil {
		return nil, err
	}
	defer stream.Close()
	for i, s := range p.Steps {
		if err := r.step(ctx, stream, s); err != nil {
			return nil, fmt.Errorf("step %d (%s %s): %w", i, s.Op, s.Entry, err)
		}
	}
	if err := stream.Synchronize(ctx); err != nil {
		return nil, err
	}
	out := map[string][]byte{}
	for _, b := range p.Buffers {
		if b.Role != RoleOutput {
			continue
		}
		host := make([]byte, b.TensorBytes)
		if err := r.bufs[b.Name].Slice(0, int(b.TensorBytes)).CopyToHost(host); err != nil {
			return nil, fmt.Errorf("read output %s: %w", b.Tensor, err)
		}
		out[b.Tensor] = host
	}
	return out, nil
}

func (r *replayer) module(digest string) error {
	if _, ok := r.mods[digest]; ok {
		return nil
	}
	img, ok := r.opt.Modules[digest]
	if !ok {
		return fmt.Errorf("module %s: not supplied", digest)
	}
	if got := sha256hex(img); got != digest {
		return fmt.Errorf("module %s: image digest is %s", digest, got)
	}
	layout, err := ModuleLayout(img)
	if err != nil {
		return fmt.Errorf("module %s: %w", digest, err)
	}
	// A cubin runs only on its own SM, so a replay elsewhere is refused
	// here rather than reported as a load failure.
	sm, err := elfinspect.Arch(bytes.NewReader(img))
	if err != nil {
		return fmt.Errorf("module %s: %w", digest, err)
	}
	major, minor, err := r.dev.ComputeCapability()
	if err != nil {
		return err
	}
	if dev := major*10 + minor; sm != dev {
		return fmt.Errorf("module %s is sm_%d code; device 0 is sm_%d", digest, sm, dev)
	}
	m, err := cuda.LoadModule(r.dev, img)
	if err != nil {
		return fmt.Errorf("load module %s: %w", digest, err)
	}
	r.mods[digest] = m
	r.layouts[digest] = layout
	return nil
}

// alloc allocates a buffer after a pad of 0 to 7 MiB-pairs, so the
// distance between buffers depends on the seed, and fills it with seeded
// poison and then its input.
func (r *replayer) alloc(b Buffer) error {
	if n := r.rng.IntN(8); n > 0 {
		pad, err := cuda.Alloc[uint8](r.dev, n<<21)
		if err != nil {
			return fmt.Errorf("pad before %s: %w", b.Name, err)
		}
		r.pads = append(r.pads, pad)
	}
	s, err := cuda.Alloc[uint8](r.dev, int(b.Bytes))
	if err != nil {
		return fmt.Errorf("allocate %s: %w", b.Name, err)
	}
	r.bufs[b.Name] = s
	if uint64(s.Ptr())%uint64(b.AlignBytes) != 0 {
		return fmt.Errorf("buffer %s at %#x is not %d-byte aligned", b.Name, uint64(s.Ptr()), b.AlignBytes)
	}
	host := make([]byte, b.Bytes)
	for i := 0; i < len(host); i += 8 {
		v := r.rng.Uint64()
		for j := 0; j < 8 && i+j < len(host); j++ {
			host[i+j] = byte(v >> (8 * j))
		}
	}
	if b.Role == RoleInput {
		copy(host, r.opt.Inputs[b.Tensor])
	}
	return s.CopyFromHost(host)
}

func (r *replayer) addr(name string, off int64) (uint64, error) {
	b, ok := r.bufs[name]
	if !ok {
		return 0, fmt.Errorf("unknown buffer %s", name)
	}
	return uint64(b.Ptr()) + uint64(off), nil
}

func (r *replayer) step(ctx context.Context, stream *cuda.Stream, s Step) error {
	switch s.Op {
	case OpFill:
		pat, _ := hex.DecodeString(s.Pattern)
		base, _ := r.addr(s.Buffer, s.Offset)
		d := driver.DevicePtr(base)
		return r.dev.WithContext(func() error {
			switch len(pat) {
			case 1:
				return d.MemsetD8Async(pat[0], uint(s.Bytes), stream.Raw())
			case 2:
				return d.MemsetD16Async(uint16(pat[0])|uint16(pat[1])<<8, uint(s.Bytes/2), stream.Raw())
			case 4:
				return d.MemsetD32Async(uint32(pat[0])|uint32(pat[1])<<8|uint32(pat[2])<<16|uint32(pat[3])<<24, uint(s.Bytes/4), stream.Raw())
			}
			return fmt.Errorf("fill pattern of %d bytes", len(pat))
		})
	case OpWrite:
		b, _ := hex.DecodeString(s.Hex)
		if err := stream.Synchronize(ctx); err != nil {
			return err
		}
		return r.bufs[s.Buffer].Slice(int(s.Offset), int(s.Offset)+len(b)).CopyFromHost(b)
	case OpCopy:
		dst, _ := r.addr(s.Dst, s.DstOffset)
		src, _ := r.addr(s.Src, s.SrcOffset)
		return r.dev.WithContext(func() error {
			return driver.DevicePtr(dst).CopyFromDeviceAsync(driver.DevicePtr(src), uint(s.Bytes), stream.Raw())
		})
	case OpLaunch:
		return r.launch(stream, s)
	}
	return fmt.Errorf("unknown op %q", s.Op)
}

func (r *replayer) launch(stream *cuda.Stream, s Step) error {
	k, err := r.mods[s.Module].Function(s.Entry)
	if err != nil {
		return err
	}
	fn := k.Raw()
	img, err := s.Params.Image(r.addr)
	if err != nil {
		return err
	}
	layout := r.layouts[s.Module][s.Entry]
	params := make([]unsafe.Pointer, len(layout))
	var pin runtime.Pinner
	defer pin.Unpin()
	if len(img) > 0 {
		pin.Pin(&img[0])
	}
	for i, p := range layout {
		params[i] = unsafe.Pointer(&img[p.Offset])
	}
	var attrs []driver.LaunchAttribute
	if s.Cooperative {
		var a driver.LaunchAttribute
		a.Id = driver.LaunchAttributeCooperative
		*a.Value.Cooperative() = 1
		attrs = append(attrs, a)
	}
	if s.Cluster != nil {
		var a driver.LaunchAttribute
		a.Id = driver.LaunchAttributeClusterDimension
		*a.Value.ClusterDim() = driver.Dims(s.Cluster[0], s.Cluster[1], s.Cluster[2])
		attrs = append(attrs, a)
	}
	if len(attrs) > 0 {
		pin.Pin(&attrs[0])
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return r.dev.WithContext(func() error {
		if s.SharedMemBytes > 48<<10 {
			if err := fn.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, int32(s.SharedMemBytes)); err != nil {
				return fmt.Errorf("max dynamic shared memory %d: %w", s.SharedMemBytes, err)
			}
		}
		if s.Cluster != nil && s.Cluster[0]*s.Cluster[1]*s.Cluster[2] > 8 {
			if err := fn.SetAttribute(driver.FuncAttributeNonPortableClusterSizeAllowed, 1); err != nil {
				return err
			}
		}
		cfg := driver.LaunchConfig{
			GridDim:        driver.Dims(s.Grid[0], s.Grid[1], s.Grid[2]),
			BlockDim:       driver.Dims(s.Block[0], s.Block[1], s.Block[2]),
			SharedMemBytes: s.SharedMemBytes,
			HStream:        stream.Raw(),
			Attrs:          attrs,
		}
		return fn.LaunchKernelEx(&cfg, params)
	})
}
