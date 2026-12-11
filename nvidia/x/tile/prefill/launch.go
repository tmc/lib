package prefill

import (
	"bytes"
	"context"
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/elf"
	"github.com/tmc/lib/nvidia/x/host/shape"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

const blockFP8Entry = "block_fp8_prefill"

// Program is an offline-assembled projection and its compiler-required launch
// geometry. A Program may be loaded independently on multiple devices.
type Program struct {
	cubin   []byte
	config  cuda.Config
	facts   elf.Kernel
	shape   BlockFP8
	sm      cuda.SM
	dynamic bool
	panel   bool
}

// Compile assembles the projection for the target architecture configured in
// opts (pass [tileir.WithArch] or [tileir.WithGPUName] with [cuda.SM.Base] to
// select a specific device architecture). Compile never opens a GPU.
func (p BlockFP8) Compile(ctx context.Context, opts ...tileir.Option) (*Program, error) {
	return p.compile(ctx, false, false, opts...)
}

// CompileDynamic assembles DynamicModule. The resulting kernel can launch any
// admitted token count from 64 up to Tokens with the same cubin.
func (p BlockFP8) CompileDynamic(ctx context.Context, opts ...tileir.Option) (*Program, error) {
	return p.compile(ctx, true, false, opts...)
}

// CompilePanel assembles PanelModule and checks the packed, aligned launch
// contract. Its runtime-token ABI is the same as CompileDynamic.
func (p BlockFP8) CompilePanel(ctx context.Context, opts ...tileir.Option) (*Program, error) {
	return p.compile(ctx, true, true, opts...)
}

// CompileOverlap assembles the K128 panel with a loop-carried successor
// load. It uses the same launch and buffer requirements as CompilePanel.
func (p BlockFP8) CompileOverlap(ctx context.Context, opts ...tileir.Option) (*Program, error) {
	return p.compileWithOverlap(ctx, true, true, true, opts...)
}

// CompileWideOverlap assembles the staged K128 panel with 64 output
// columns per CTA. Buffers follow the CompileOverlap contract.
func (p BlockFP8) CompileWideOverlap(ctx context.Context, opts ...tileir.Option) (*Program, error) {
	return p.compileWithPanelWidth(ctx, true, true, true, 64, opts...)
}

func (p BlockFP8) compile(ctx context.Context, dynamic, panel bool, opts ...tileir.Option) (*Program, error) {
	return p.compileWithOverlap(ctx, dynamic, panel, false, opts...)
}

func (p BlockFP8) compileWithOverlap(ctx context.Context, dynamic, panel, overlap bool, opts ...tileir.Option) (*Program, error) {
	return p.compileWithPanelWidth(ctx, dynamic, panel, overlap, panelOutputs, opts...)
}

func (p BlockFP8) compileWithPanelWidth(ctx context.Context, dynamic, panel, overlap bool, width int, opts ...tileir.Option) (*Program, error) {
	outputs := weightTile
	if panel {
		outputs = width
	}
	grid, err := p.grid(outputs)
	if err != nil {
		return nil, err
	}
	mod, err := p.moduleWithPanelWidth(dynamic, panel, overlap, width)
	if err != nil {
		return nil, err
	}
	code, err := mod.EncodeBytecode()
	if err != nil {
		return nil, fmt.Errorf("prefill: encode block FP8: %w", err)
	}
	result, err := tileir.Assemble(ctx, code, opts...)
	if err != nil {
		return nil, fmt.Errorf("prefill: assemble block FP8: %w", err)
	}
	image := bytes.NewReader(result.CUBIN)
	arch, err := elf.Arch(image)
	if err != nil {
		return nil, fmt.Errorf("prefill: read block FP8 cubin architecture: %w", err)
	}
	sm, err := parseBlockFP8Arch(arch)
	if err != nil {
		return nil, err
	}
	f, err := elf.OpenCubin(image)
	if err != nil {
		return nil, fmt.Errorf("prefill: open block FP8 cubin: %w", err)
	}
	defer f.Close()
	kernels, err := elf.Kernels(f)
	if err != nil {
		return nil, fmt.Errorf("prefill: inspect block FP8 cubin: %w", err)
	}
	for _, k := range kernels {
		if k.Name != blockFP8Entry {
			continue
		}
		cfg, err := cuda.ConfigFor(k, shape.Grid3D{X: uint32(grid[0]), Y: uint32(grid[1]), Z: uint32(grid[2])})
		if err != nil {
			return nil, err
		}
		return &Program{cubin: result.CUBIN, config: cfg, facts: k, shape: p, sm: sm, dynamic: dynamic, panel: panel}, nil
	}
	return nil, fmt.Errorf("prefill: cubin has no kernel %s", blockFP8Entry)
}

// Kernel is a loaded projection. Its zero value is closed.
type Kernel struct {
	module  *cuda.Module
	entry   *cuda.Kernel
	program *Program
	dev     *cuda.Device
}

func parseBlockFP8Arch(arch int) (cuda.SM, error) {
	sm, err := cuda.ParseSM(fmt.Sprintf("sm_%d", arch))
	if err != nil || !sm.AtLeast(9, 0) {
		return cuda.SM{}, fmt.Errorf("prefill: block FP8 cubin records unsupported architecture sm_%d: %w", arch, cuda.ErrUnsupported)
	}
	return sm, nil
}

func checkBlockFP8DeviceSM(progSM, devSM cuda.SM) error {
	if !devSM.AtLeast(9, 0) {
		return fmt.Errorf("prefill: block FP8 requires sm_90 or newer, got %s: %w", devSM.Base(), cuda.ErrUnsupported)
	}
	if progSM.Major != 0 && (devSM.Major != progSM.Major || devSM.Minor != progSM.Minor) {
		return fmt.Errorf("prefill: block FP8 program compiled for %s cannot load on %s", progSM.Base(), devSM.Base())
	}
	return nil
}

// Load loads a compiled projection on a device matching the compiled program's
// compute capability (sm_90 or newer).
func (p *Program) Load(dev *cuda.Device) (*Kernel, error) {
	if p == nil || len(p.cubin) == 0 || dev == nil {
		return nil, errors.New("prefill: load requires a compiled program and device")
	}
	devSM, err := dev.SM()
	if err != nil {
		return nil, err
	}
	if err := checkBlockFP8DeviceSM(p.sm, devSM); err != nil {
		return nil, err
	}
	module, err := cuda.LoadModule(dev, p.cubin)
	if err != nil {
		return nil, fmt.Errorf("prefill: load block FP8: %w", err)
	}
	entry, err := module.Function(blockFP8Entry)
	if err != nil {
		return nil, errors.Join(err, module.Close())
	}
	return &Kernel{module: module, entry: entry, program: p, dev: dev}, nil
}

// Close unloads the device program. The caller must finish all launches,
// including graph replays, before closing it.
func (k *Kernel) Close() error {
	if k == nil || k.module == nil {
		return nil
	}
	return k.module.Close()
}

// Buffers supplies the device slices in a [BlockFP8] projection. Each slice
// must have room for its documented shape. Extra elements are ignored.
type Buffers struct {
	Activations, Weights           cuda.Slice[uint8]
	ActivationScales, WeightScales cuda.Slice[float32]
	Output                         cuda.Slice[float32]
}

// Launch enqueues the projection on stream. Buffers must remain live until
// the stream has finished all uses, including replays if this launch was
// captured in a graph.
func (k *Kernel) Launch(stream *cuda.Stream, b Buffers) error {
	if k == nil || k.program == nil {
		return errors.New("prefill: launch requires a loaded kernel")
	}
	return k.LaunchTokens(stream, k.program.shape.Tokens, b)
}

// LaunchTokens sets the actual token count for a dynamic kernel. Static
// kernels accept only their compiled token count. The buffer lifetime
// requirement is the same as for Launch.
func (k *Kernel) LaunchTokens(stream *cuda.Stream, tokens int, b Buffers) error {
	if k == nil || k.entry == nil || stream == nil || stream.Device() != k.dev {
		return errors.New("prefill: launch requires a loaded kernel and a stream on its device")
	}
	p := k.program.shape
	if tokens < tokenTile || tokens > p.Tokens || !k.program.dynamic && tokens != p.Tokens {
		return fmt.Errorf("prefill: token count %d outside compiled projection", tokens)
	}
	p.Tokens = tokens
	bounds := p.elements()
	var ranges [5]deviceRange
	var err error
	if ranges[0], err = bufferRange("activations", b.Activations, k.dev, bounds[0], 1); err != nil {
		return err
	}
	if ranges[1], err = bufferRange("weights", b.Weights, k.dev, bounds[1], 1); err != nil {
		return err
	}
	if ranges[2], err = bufferRange("activation scales", b.ActivationScales, k.dev, bounds[2], 4); err != nil {
		return err
	}
	if ranges[3], err = bufferRange("weight scales", b.WeightScales, k.dev, bounds[3], 4); err != nil {
		return err
	}
	if ranges[4], err = bufferRange("output", b.Output, k.dev, bounds[4], 4); err != nil {
		return err
	}
	if k.program.panel && (ranges[0].start%panelAlignment != 0 || ranges[1].start%panelAlignment != 0) {
		return fmt.Errorf("prefill: panel activations and weights must be %d-byte aligned", panelAlignment)
	}
	for i, a := range ranges {
		for _, other := range ranges[:i] {
			if a.start < other.end && other.start < a.end {
				return fmt.Errorf("prefill: buffers %s and %s overlap", a.name, other.name)
			}
		}
	}
	cfg := k.program.config
	args := []any{b.Activations, b.Weights, b.ActivationScales, b.WeightScales, b.Output}
	if k.program.dynamic {
		cfg.Grid.X = uint32(1 + (tokens-1)/tokenTile)
		args = append(args, int32(tokens))
	}
	return k.entry.Config(cfg).On(stream).Launch(args...)
}

func (p BlockFP8) elements() [5]uint64 {
	m, n, k := uint64(p.Tokens), uint64(p.Outputs), uint64(p.Depth)
	groups := k / scaleGroup
	return [5]uint64{m * k, n * k, groups * m, (1 + (n-1)/scaleGroup) * groups, m * n}
}

type deviceRange struct {
	name       string
	start, end uint64
}

func bufferRange[T uint8 | float32](name string, s cuda.Slice[T], dev *cuda.Device, n, size uint64) (deviceRange, error) {
	start := uint64(s.Ptr())
	if start == 0 || s.Device() != dev || start%size != 0 || uint64(s.Len()) < n {
		return deviceRange{}, fmt.Errorf("prefill: %s must have %d aligned elements on the launch device", name, n)
	}
	end := start + n*size
	if end < start {
		return deviceRange{}, fmt.Errorf("prefill: %s address range overflows", name)
	}
	return deviceRange{name, start, end}, nil
}
