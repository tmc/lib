package afmoe

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
)

//go:embed afmoe_mma.cu
var afmoeMMACUDA string

// afmoeMMAModule holds the tensor-core prefill kernels of afmoe_mma.cu. They
// compute what the prompt-batched CUDA-core kernels compute, with the same
// BF16 rounding points but FP32 sums in tensor-core order, so outputs may
// differ from them by BF16 rounding.
type afmoeMMAModule struct {
	mod                      driver.Module
	dev                      *cuda.Device
	linear64, linear128      driver.Function
	linear4                  driver.Function
	gateUp                   driver.Function
	routedGateUp, routedDown driver.Function
}

// The kernels stream K-slices of afmoeMMABK columns through afmoeMMAStages
// shared memory stages, for up to afmoeMMATok tokens at a time. They are
// afmoe_mma.cu's AFMOE_MMA_BK, AFMOE_MMA_STAGES and AFMOE_MMA_TOK.
const (
	afmoeMMABK     = 64
	afmoeMMAStages = 3
	afmoeMMATok    = 32
)

// Shared memory per block of 64 (linear64) or 128 weight rows: per stage,
// the rows' BF16 K-slices and afmoeMMATok float32 activation K-slices, at
// afmoe_mma.cu's padded strides.
const (
	afmoeMMASmem64  = afmoeMMAStages * (64*(afmoeMMABK+8)*2 + afmoeMMATok*(afmoeMMABK+8)*4)
	afmoeMMASmem128 = afmoeMMAStages * (128*(afmoeMMABK+8)*2 + afmoeMMATok*(afmoeMMABK+8)*4)
)

func compileAFMoEMMAModule(dev *cuda.Device) (*afmoeMMAModule, error) {
	compiled, err := nvrtc.Compile(afmoeMMACUDA, nvrtc.WithName("afmoe_mma.cu"), nvrtc.WithDeviceArch(dev),
		nvrtc.WithDefines(fmt.Sprintf("AFMOE_MMA_BK=%d", afmoeMMABK), fmt.Sprintf("AFMOE_MMA_STAGES=%d", afmoeMMAStages), fmt.Sprintf("AFMOE_MMA_TOK=%d", afmoeMMATok)))
	if err != nil {
		return nil, fmt.Errorf("compile afmoe mma: %w", releaseErrorOwner(err))
	}
	loaded, err := compiled.Load(dev)
	if err != nil {
		return nil, fmt.Errorf("load afmoe mma: %w", releaseErrorOwner(err))
	}
	m := &afmoeMMAModule{mod: loaded, dev: dev}
	err = dev.WithContext(func() error {
		for _, entry := range []struct {
			name string
			dst  *driver.Function
			smem int32
		}{
			{"AFMoEMMALinear64", &m.linear64, afmoeMMASmem64},
			{"AFMoEMMALinear128", &m.linear128, afmoeMMASmem128},
			{"AFMoEMMALinear4", &m.linear4, afmoeMMASmem128},
			{"AFMoEMMAGateUp", &m.gateUp, afmoeMMASmem128},
			{"AFMoEMMARoutedGateUp", &m.routedGateUp, afmoeMMASmem128},
			{"AFMoEMMARoutedDown", &m.routedDown, afmoeMMASmem128},
		} {
			fn, err := loaded.Function(entry.name)
			if err == nil && fn == 0 {
				err = fmt.Errorf("zero function")
			}
			if err == nil {
				err = fn.SetAttribute(driver.FuncAttributeMaxDynamicSharedSizeBytes, entry.smem)
			}
			if err != nil {
				return fmt.Errorf("afmoe mma kernel %s: %w", entry.name, err)
			}
			*entry.dst = fn
		}
		return nil
	})
	if err != nil {
		if cerr := m.Close(); cerr != nil {
			return m, errors.Join(err, cerr)
		}
		return nil, err
	}
	return m, nil
}

// Close releases the module. A failed close retains it so the caller can
// retry; closing a nil or closed module does nothing.
func (m *afmoeMMAModule) Close() error {
	if m == nil || m.mod == 0 {
		return nil
	}
	return m.dev.WithContext(func() error {
		if err := m.mod.Close(); err != nil {
			return fmt.Errorf("close afmoe mma module: %w", err)
		}
		*m = afmoeMMAModule{}
		return nil
	})
}

// afmoeMMAFits reports whether the mma kernels can read rows of cols
// elements starting at each pointer: cols must be a multiple of 8 and each
// pointer 16-byte aligned, so every 16-byte copy of BF16 or float32 data is
// aligned.
func afmoeMMAFits(cols int, ptrs ...driver.DevicePtr) bool {
	if cols < 8 || cols%8 != 0 {
		return false
	}
	for _, p := range ptrs {
		if p == 0 || p%16 != 0 {
			return false
		}
	}
	return true
}

// errAFMoEMMANoColumns reports a launch of afmoe_mma_tile with K <= 0.
// The kernels require K > 0.
var errAFMoEMMANoColumns = errors.New("no K columns")

// emitLinearTokens is afmoeCoreModule.emitLinearTokens on tensor cores. The
// caller checks afmoeMMAFits(cols, weights, in).
func (m *afmoeMMAModule) emitLinearTokens(weights deviceWeight, in, out cuda.Slice[float32], rows, cols, tokens int, roundOutput bool, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || emit == nil {
		return fmt.Errorf("afmoe mma linear: module or emitter unavailable")
	}
	if cols <= 0 {
		return fmt.Errorf("afmoe mma linear: %w", errAFMoEMMANoColumns)
	}
	if rows <= 0 || tokens <= 0 || rows > math.MaxInt32/cols || tokens > math.MaxInt32/cols || rows > math.MaxInt32/tokens ||
		in.Len() != tokens*cols || out.Len() != tokens*rows || !afmoeMMAFits(cols, weights.Ptr(), in.Ptr()) || out.Ptr() == 0 {
		return fmt.Errorf("afmoe mma linear: invalid dimensions or buffers")
	}
	if !afmoeCoreWeight(weights, rows*cols) || afmoeCoreOverlap(in.Ptr(), in.Len()*4, out.Ptr(), out.Len()*4) || afmoeCoreOverlap(weights.Ptr(), rows*cols*2, out.Ptr(), out.Len()*4) {
		return fmt.Errorf("afmoe mma linear: invalid weight storage or overlapping output")
	}
	round := int32(0)
	if roundOutput {
		round = 1
	}
	fn, perBlock, smem := m.linear128, 128, afmoeMMASmem128
	if afmoeTiles(rows, 128)*afmoeTiles(tokens, afmoeMMATok) < afmoeMMABlocksPerWave {
		fn, perBlock, smem = m.linear64, 64, afmoeMMASmem64
	}
	return emit(cuda.RawKernel(fn).Grid(afmoeTiles(tokens, afmoeMMATok), afmoeTiles(rows, perBlock), 1).Block(128, 1, 1).SharedMem(uint32(smem)),
		weights, in, out, int32(rows), int32(cols), int32(tokens), round)
}

// emitLinear4Tokens is emitLinearTokens with rounded outputs for the four
// weights w, which read the same input, into out, in one launch. The
// caller checks afmoeMMAFits(cols, w[i], in) for each.
func (m *afmoeMMAModule) emitLinear4Tokens(w [4]deviceWeight, in cuda.Slice[float32], out [4]cuda.Slice[float32], rows [4]int, cols, tokens int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.linear4 == 0 || emit == nil {
		return fmt.Errorf("afmoe mma linear4: module or emitter unavailable")
	}
	if cols <= 0 {
		return fmt.Errorf("afmoe mma linear4: %w", errAFMoEMMANoColumns)
	}
	tiles := 0
	for i := range w {
		r := rows[i]
		if r <= 0 || tokens <= 0 || r > math.MaxInt32/cols || tokens > math.MaxInt32/cols || r > math.MaxInt32/tokens ||
			in.Len() != tokens*cols || out[i].Len() != tokens*r || !afmoeMMAFits(cols, w[i].Ptr(), in.Ptr()) || out[i].Ptr() == 0 {
			return fmt.Errorf("afmoe mma linear4: invalid dimensions or buffers")
		}
		if !afmoeCoreWeight(w[i], r*cols) || afmoeCoreOverlap(in.Ptr(), in.Len()*4, out[i].Ptr(), out[i].Len()*4) || afmoeCoreOverlap(w[i].Ptr(), r*cols*2, out[i].Ptr(), out[i].Len()*4) {
			return fmt.Errorf("afmoe mma linear4: invalid weight storage or overlapping output")
		}
		for j := range i {
			if afmoeCoreOverlap(out[j].Ptr(), out[j].Len()*4, out[i].Ptr(), out[i].Len()*4) {
				return fmt.Errorf("afmoe mma linear4: overlapping outputs")
			}
		}
		tiles += int(afmoeTiles(r, 128))
	}
	return emit(cuda.RawKernel(m.linear4).Grid(afmoeTiles(tokens, afmoeMMATok), uint32(tiles), 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
		w[0], w[1], w[2], w[3], out[0], out[1], out[2], out[3], int32(rows[0]), int32(rows[1]), int32(rows[2]), int32(rows[3]), in, int32(cols), int32(tokens))
}

// afmoeMMABlocksPerWave is GB10's streaming multiprocessor count. Linear
// projections with less than one wave of 128-row blocks use 64-row blocks;
// at 128 tokens, Mini's o projection takes 113 us in 128-row blocks and 130
// us in 64-row ones.
const afmoeMMABlocksPerWave = 48

// emitGateUpTokens is the gate/up launch of emitDenseMLPTokens on tensor
// cores. The caller checks afmoeMMAFits(hidden, gate, up, input).
func (m *afmoeMMAModule) emitGateUpTokens(gate, up cuda.Slice[uint16], input, activation cuda.Slice[float32], hidden, intermediate, tokens int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || emit == nil {
		return fmt.Errorf("afmoe mma gate/up: module or emitter unavailable")
	}
	if hidden <= 0 {
		return fmt.Errorf("afmoe mma gate/up: %w", errAFMoEMMANoColumns)
	}
	if !afmoeMMAFits(hidden, gate.Ptr(), up.Ptr(), input.Ptr()) {
		return fmt.Errorf("afmoe mma gate/up: unaligned rows")
	}
	return emit(cuda.RawKernel(m.gateUp).Grid(afmoeTiles(tokens, afmoeMMATok), afmoeTiles(intermediate, 64), 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
		input, gate, up, activation, int32(hidden), int32(intermediate), int32(tokens))
}

// afmoeMMALaunch is one kernel launch and its arguments.
type afmoeMMALaunch = struct {
	l    *cuda.Launcher
	args []any
}

// sharedLaunches are the shared expert launches of emitMoETokens on tensor
// cores. Gate/up reads hidden columns and down reads inter.
func (m *afmoeMMAModule) sharedLaunches(gate, up, down cuda.Slice[uint16], b *afmoeMoETokenBuffers, hidden, inter, tokens int) ([]afmoeMMALaunch, error) {
	if hidden <= 0 || inter <= 0 {
		return nil, fmt.Errorf("afmoe mma shared: %w", errAFMoEMMANoColumns)
	}
	passes := afmoeTiles(tokens, afmoeMMATok)
	return []afmoeMMALaunch{
		{cuda.RawKernel(m.gateUp).Grid(passes, afmoeTiles(inter, 64), 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
			[]any{b.Input, gate, up, b.SharedAct, int32(hidden), int32(inter), int32(tokens)}},
		{cuda.RawKernel(m.linear128).Grid(passes, afmoeTiles(hidden, 128), 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
			[]any{down, b.SharedAct, b.SharedOut, int32(hidden), int32(inter), int32(tokens), int32(1)}},
	}, nil
}

// routedLaunches are the routed expert launches of emitMoETokens on tensor
// cores for tokens tokens. A block reads rows of one expert's weights for
// up to afmoeMMATok of its routes; the blocks of the same rows are adjacent,
// so each weight is read from memory about once. Blocks without routes exit
// at once. Gate/up reads hidden columns and down reads inter.
func (m *afmoeMMAModule) routedLaunches(t *afmoeExpertTables, b *afmoeMoETokenBuffers, hidden, inter, topK, tokens int) ([]afmoeMMALaunch, error) {
	if hidden <= 0 || inter <= 0 {
		return nil, fmt.Errorf("afmoe mma routed: %w", errAFMoEMMANoColumns)
	}
	// An expert has at most one route per token.
	passes := afmoeTiles(tokens, afmoeMMATok)
	return []afmoeMMALaunch{
		{cuda.RawKernel(m.routedGateUp).Grid(passes*afmoeTiles(inter, 64), 128, 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
			[]any{b.Input, t.gate, t.up, b.Offsets, b.Pairs, b.RoutedAct, int32(hidden), int32(inter), int32(topK), int32(passes)}},
		{cuda.RawKernel(m.routedDown).Grid(passes*afmoeTiles(hidden, 128), 128, 1).Block(128, 1, 1).SharedMem(afmoeMMASmem128),
			[]any{b.RoutedAct, t.down, b.Offsets, b.Pairs, b.RoutedOut, int32(inter), int32(hidden), int32(passes)}},
	}, nil
}

// afmoeMMATablesFit reports whether every expert matrix of t can be read
// by the routed mma kernels.
func afmoeMMATablesFit(t *afmoeExpertTables) bool {
	if t == nil || t.hidden%8 != 0 || t.intermediate%8 != 0 || len(t.matrices) == 0 {
		return false
	}
	for _, r := range t.matrices {
		if r.start%16 != 0 {
			return false
		}
	}
	return true
}
