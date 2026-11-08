package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

//go:embed afmoe_attention.cu
var afmoeAttentionCUDA string

// afmoeAttentionModule is separate from the dense decoder's modules. It owns
// its module until Close succeeds. Its presence does not enable AFMoE execution.
type afmoeAttentionModule struct {
	mod        driver.Module
	dev        *cuda.Device
	headNorm   driver.Function
	headNormAt driver.Function
	rope       driver.Function
	ropeAt     driver.Function
	decode     driver.Function
	decodeAt   driver.Function
	gate       driver.Function
	// ropeTokens is rope over several tokens; see emitRoPETokens.
	ropeTokens driver.Function
	// decodeTokens is decode over several positions; see emitDecodeTokens.
	decodeTokens driver.Function
	// prefill is decodeTokens and gate on tensor cores; see emitPrefill.
	prefill driver.Function
}

func compileAfmoeAttentionModule(dev *cuda.Device) (*afmoeAttentionModule, error) {
	compiled, err := nvrtcx.Compile(afmoeAttentionCUDA,
		nvrtcx.WithName("afmoe_attention.cu"), nvrtcx.WithDeviceArch(dev))
	if err != nil {
		return nil, fmt.Errorf("compile afmoe attention: %w", releaseErrorOwner(err))
	}
	loaded, err := compiled.Load(dev)
	if err != nil {
		return nil, fmt.Errorf("load afmoe attention: %w", releaseErrorOwner(err))
	}
	lookup := func(name string) (fn driver.Function, err error) {
		err = dev.WithContext(func() error {
			fn, err = loaded.Function(name)
			return err
		})
		return fn, err
	}
	unload := func(mod *driver.Module) error {
		return dev.WithContext(func() error { return mod.Close() })
	}
	m, err := lookupAfmoeAttentionModule(loaded, lookup, unload)
	if m != nil {
		m.dev = dev
	}
	return m, err
}

func lookupAfmoeAttentionModule(loaded driver.Module, lookup func(string) (driver.Function, error), unload func(*driver.Module) error) (*afmoeAttentionModule, error) {
	m := &afmoeAttentionModule{mod: loaded}
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"AfmoeHeadNorm", &m.headNorm},
		{"AfmoeHeadNormAt", &m.headNormAt},
		{"AfmoeRoPE", &m.rope},
		{"AfmoeRoPEAt", &m.ropeAt},
		{"AfmoeAttentionDecode", &m.decode},
		{"AfmoeAttentionDecodeAt", &m.decodeAt},
		{"AfmoeAttentionGate", &m.gate},
		{"AfmoeRoPETokens", &m.ropeTokens},
		{"AfmoeAttentionTokens", &m.decodeTokens},
		{"AfmoeAttentionPrefill", &m.prefill},
	} {
		var err error
		if *entry.dst, err = lookup(entry.name); err != nil {
			err = fmt.Errorf("lookup afmoe kernel %s: %w", entry.name, err)
			if cerr := m.close(unload); cerr != nil {
				return m, errors.Join(err, fmt.Errorf("unload afmoe attention: %w", cerr))
			}
			return nil, err
		}
	}
	return m, nil
}

func (m *afmoeAttentionModule) Close() error {
	if m != nil && m.dev != nil {
		return m.close(func(mod *driver.Module) error {
			return m.dev.WithContext(func() error { return mod.Close() })
		})
	}
	return m.close((*driver.Module).Close)
}

func (m *afmoeAttentionModule) close(unload func(*driver.Module) error) error {
	if m == nil || m.mod == 0 {
		return nil
	}
	if err := unload(&m.mod); err != nil {
		return err
	}
	*m = afmoeAttentionModule{}
	return nil
}

type afmoeKernelEmitter func(*cudalaunch.Launcher, ...any) error

// emitHeadNorm normalizes in into out, which must be the same buffer or
// disjoint from it. It requires BF16-rounded input and BF16-valued norm
// weights in float32 buffers. It rounds normalized values before multiplying
// the weights.
func (m *afmoeAttentionModule) emitHeadNorm(in, out, weight cudamem.Slice[float32], heads, headDim int, eps float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.headNorm == 0 || emit == nil {
		return fmt.Errorf("afmoe head norm: module or emitter unavailable")
	}
	if heads <= 0 || headDim <= 0 || heads > math.MaxInt32/headDim || in.Len() != heads*headDim || out.Len() != heads*headDim || weight.Len() != headDim || eps <= 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return fmt.Errorf("afmoe head norm: invalid dimensions or epsilon")
	}
	if in.Ptr() != out.Ptr() && afmoeCoreOverlap(in.Ptr(), in.Len()*4, out.Ptr(), out.Len()*4) {
		return fmt.Errorf("afmoe head norm: partially overlapping input and output")
	}
	return emit(cudalaunch.Kernel(m.headNorm).Grid(uint32(heads), 1, 1).Block(256, 1, 1),
		in, out, weight, int32(heads), int32(headDim), eps)
}

func (m *afmoeAttentionModule) emitHeadNormAt(cache, weight cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos, heads, headDim int, eps float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.headNormAt == 0 || emit == nil {
		return fmt.Errorf("afmoe head norm: module or emitter unavailable")
	}
	if maxPos <= 0 || maxPos > math.MaxInt32 || heads <= 0 || headDim <= 0 || heads > math.MaxInt32/headDim || eps <= 0 || math.IsNaN(float64(eps)) || math.IsInf(float64(eps), 0) {
		return fmt.Errorf("afmoe head norm: invalid dimensions or epsilon")
	}
	stride := heads * headDim
	if maxPos > math.MaxInt/stride || cache.Len() != maxPos*stride || cache.Len() > math.MaxInt/4 || weight.Len() != headDim || pos.Len() != 1 || cache.Ptr() == 0 || weight.Ptr() == 0 || pos.Ptr() == 0 {
		return fmt.Errorf("afmoe head norm: invalid dimensions or buffers")
	}
	if afmoeCoreOverlap(cache.Ptr(), cache.Len()*4, weight.Ptr(), weight.Len()*4) || afmoeCoreOverlap(cache.Ptr(), cache.Len()*4, pos.Ptr(), 4) {
		return fmt.Errorf("afmoe head norm: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.headNormAt).Grid(uint32(heads), 1, 1).Block(256, 1, 1),
		cache, weight, pos, int32(maxPos), int32(heads), int32(headDim), eps)
}

func (m *afmoeAttentionModule) emitRoPE(x cudamem.Slice[float32], heads, headDim, pos int, theta float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.rope == 0 || emit == nil {
		return fmt.Errorf("afmoe rope: module or emitter unavailable")
	}
	if heads <= 0 || headDim <= 0 || headDim%2 != 0 || heads > math.MaxInt32/headDim || x.Len() != heads*headDim || pos < 0 || pos > math.MaxInt32 || theta <= 0 || math.IsNaN(float64(theta)) || math.IsInf(float64(theta), 0) {
		return fmt.Errorf("afmoe rope: invalid dimensions, position or theta")
	}
	return emit(cudalaunch.Kernel(m.rope).Grid(uint32((heads*(headDim/2)+255)/256), 1, 1).Block(256, 1, 1),
		x, int32(heads), int32(headDim), int32(pos), theta)
}

func (m *afmoeAttentionModule) emitRoPEAt(x cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos int, rowIndexed bool, heads, headDim int, theta float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.ropeAt == 0 || emit == nil {
		return fmt.Errorf("afmoe rope: module or emitter unavailable")
	}
	if maxPos <= 0 || maxPos > math.MaxInt32 || heads <= 0 || headDim <= 0 || headDim%2 != 0 || heads > math.MaxInt32/headDim || pos.Len() != 1 || x.Ptr() == 0 || pos.Ptr() == 0 || theta <= 0 || math.IsNaN(float64(theta)) || math.IsInf(float64(theta), 0) {
		return fmt.Errorf("afmoe rope: invalid dimensions, position or theta")
	}
	stride := heads * headDim
	wantLen, row := stride, int32(0)
	if rowIndexed {
		if maxPos > math.MaxInt/stride {
			return fmt.Errorf("afmoe rope: invalid cache dimensions")
		}
		wantLen, row = maxPos*stride, 1
	}
	if x.Len() != wantLen || x.Len() > math.MaxInt/4 || afmoeCoreOverlap(x.Ptr(), x.Len()*4, pos.Ptr(), 4) {
		return fmt.Errorf("afmoe rope: invalid or overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.ropeAt).Grid(uint32((heads*(headDim/2)+255)/256), 1, 1).Block(256, 1, 1),
		x, pos, int32(maxPos), row, int32(heads), int32(headDim), theta)
}

// emitDecode reads a cache containing the current token at pos. The local
// window includes that token. It uses at most 48 KiB shared memory, so longer
// contexts need a different attention implementation rather than an oversized
// launch. Q/K/V and gate projections must already have rounded to BF16.
func (m *afmoeAttentionModule) emitDecode(q, keys, values, out cudamem.Slice[float32], s afmoeAttentionShape, pos, window int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.decode == 0 || emit == nil {
		return fmt.Errorf("afmoe attention: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if s.Heads > math.MaxInt32/s.HeadDim || s.KVHeads > math.MaxInt32/s.HeadDim || pos < 0 || pos >= math.MaxInt32 || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe attention: dimensions exceed kernel limits")
	}
	stride := s.KVHeads * s.HeadDim
	if q.Len() != s.Heads*s.HeadDim || out.Len() != q.Len() || keys.Len() != values.Len() || keys.Len()%stride != 0 || pos >= keys.Len()/stride || keys.Len() > math.MaxInt32 {
		return fmt.Errorf("afmoe attention: invalid query, output or cache dimensions")
	}
	count := pos - afmoeAttentionStart(pos, window) + 1
	shared := (count + 256) * 4
	if shared > 48*1024 {
		return fmt.Errorf("afmoe attention: %d shared bytes exceed baseline limit", shared)
	}
	return emit(cudalaunch.Kernel(m.decode).Grid(uint32(s.Heads), 1, 1).Block(256, 1, 1).SharedMem(uint32(shared)),
		q, keys, values, out, int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(pos), int32(window))
}

// emitDecodeTokens is emitDecode for tokens token-major rows of q and out:
// row t is the query at position pos+t. It must run after the cache rows
// through pos+tokens-1 are written; row t reads rows at most pos+t.
func (m *afmoeAttentionModule) emitDecodeTokens(q, keys, values, out cudamem.Slice[float32], s afmoeAttentionShape, pos, tokens, window int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.decodeTokens == 0 || emit == nil {
		return fmt.Errorf("afmoe attention tokens: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if s.Heads > math.MaxInt32/s.HeadDim || s.KVHeads > math.MaxInt32/s.HeadDim || tokens < 1 || tokens > 65535 ||
		pos < 0 || pos > math.MaxInt32-tokens || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe attention tokens: dimensions exceed kernel limits")
	}
	width, stride := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
	last := pos + tokens - 1
	if width > math.MaxInt/tokens || q.Len() != tokens*width || out.Len() != q.Len() || keys.Len() != values.Len() || keys.Len()%stride != 0 ||
		last >= keys.Len()/stride || keys.Len() > math.MaxInt32 || q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe attention tokens: invalid query, output or cache dimensions")
	}
	if afmoeCoreOverlap(out.Ptr(), out.Len()*4, q.Ptr(), q.Len()*4) || afmoeCoreOverlap(out.Ptr(), out.Len()*4, keys.Ptr(), keys.Len()*4) || afmoeCoreOverlap(out.Ptr(), out.Len()*4, values.Ptr(), values.Len()*4) {
		return fmt.Errorf("afmoe attention tokens: overlapping attention buffers")
	}
	// Window counts never decrease with position, so the last row's is the largest.
	count := last - afmoeAttentionStart(last, window) + 1
	shared := (count + 256) * 4
	if shared > 48*1024 {
		return fmt.Errorf("afmoe attention tokens: %d shared bytes exceed baseline limit", shared)
	}
	return emit(cudalaunch.Kernel(m.decodeTokens).Grid(uint32(s.Heads), uint32(tokens), 1).Block(256, 1, 1).SharedMem(uint32(shared)),
		q, keys, values, out, int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(pos), int32(window))
}

// afmoePrefillFits reports whether emitPrefill supports shape s: heads of
// 128 dimensions, and a GQA group that divides 16.
func afmoePrefillFits(s afmoeAttentionShape) bool {
	return s.validate() == nil && s.HeadDim == 128 && 16%(s.Heads/s.KVHeads) == 0
}

// emitPrefill is emitDecodeTokens on tensor cores, followed by emitGate on
// out when gate is not the zero slice. Its outputs keep the BF16 rounding
// points of those kernels but sum in a different order, so they may differ
// from them by BF16 rounding. The caller checks afmoePrefillFits(s).
func (m *afmoeAttentionModule) emitPrefill(q, keys, values, gate, out cudamem.Slice[float32], s afmoeAttentionShape, pos, tokens, window int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.prefill == 0 || emit == nil {
		return fmt.Errorf("afmoe attention prefill: module or emitter unavailable")
	}
	if !afmoePrefillFits(s) {
		return fmt.Errorf("afmoe attention prefill: unsupported shape")
	}
	if s.Heads > math.MaxInt32/s.HeadDim || tokens < 1 || tokens > 65535 ||
		pos < 0 || pos > math.MaxInt32-tokens || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe attention prefill: dimensions exceed kernel limits")
	}
	width, stride := s.Heads*s.HeadDim, s.KVHeads*s.HeadDim
	last := pos + tokens - 1
	if width > math.MaxInt/tokens || q.Len() != tokens*width || out.Len() != q.Len() || keys.Len() != values.Len() || keys.Len()%stride != 0 ||
		last >= keys.Len()/stride || keys.Len() > math.MaxInt32 || q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe attention prefill: invalid query, output or cache dimensions")
	}
	for _, p := range []driver.DevicePtr{q.Ptr(), keys.Ptr(), values.Ptr(), out.Ptr()} {
		if p%16 != 0 {
			return fmt.Errorf("afmoe attention prefill: unaligned buffer")
		}
	}
	for _, in := range []cudamem.Slice[float32]{q, keys, values} {
		if afmoeCoreOverlap(out.Ptr(), out.Len()*4, in.Ptr(), in.Len()*4) {
			return fmt.Errorf("afmoe attention prefill: overlapping attention buffers")
		}
	}
	gatePtr := driver.DevicePtr(0)
	if gate.Ptr() != 0 {
		if gate.Len() != out.Len() || gate.Ptr()%8 != 0 || afmoeCoreOverlap(out.Ptr(), out.Len()*4, gate.Ptr(), gate.Len()*4) {
			return fmt.Errorf("afmoe attention prefill: invalid or overlapping gate")
		}
		gatePtr = gate.Ptr()
	}
	perBlock := 64 / (s.Heads / s.KVHeads)
	return emit(cudalaunch.Kernel(m.prefill).Grid(uint32(s.KVHeads), afmoeTiles(tokens, perBlock), 1).Block(128, 1, 1),
		q, keys, values, gatePtr, out, int32(s.Heads), int32(s.KVHeads), int32(pos), int32(tokens), int32(window))
}

func (m *afmoeAttentionModule) emitDecodeAt(q, keys, values, out cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos int, s afmoeAttentionShape, window int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.decodeAt == 0 || emit == nil {
		return fmt.Errorf("afmoe attention: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if s.Heads > math.MaxInt32/s.HeadDim || s.KVHeads > math.MaxInt32/s.HeadDim || maxPos <= 0 || maxPos > math.MaxInt32 || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe attention: dimensions exceed kernel limits")
	}
	stride := s.KVHeads * s.HeadDim
	if maxPos > math.MaxInt/stride || q.Len() != s.Heads*s.HeadDim || out.Len() != q.Len() || keys.Len() != maxPos*stride || values.Len() != keys.Len() || keys.Len() > math.MaxInt32 || pos.Len() != 1 || q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 || pos.Ptr() == 0 {
		return fmt.Errorf("afmoe attention: invalid query, output or cache dimensions")
	}
	if afmoeCoreOverlap(out.Ptr(), out.Len()*4, q.Ptr(), q.Len()*4) || afmoeCoreOverlap(out.Ptr(), out.Len()*4, keys.Ptr(), keys.Len()*4) || afmoeCoreOverlap(out.Ptr(), out.Len()*4, values.Ptr(), values.Len()*4) || afmoeCoreOverlap(out.Ptr(), out.Len()*4, pos.Ptr(), 4) || afmoeCoreOverlap(q.Ptr(), q.Len()*4, pos.Ptr(), 4) || afmoeCoreOverlap(keys.Ptr(), keys.Len()*4, pos.Ptr(), 4) || afmoeCoreOverlap(values.Ptr(), values.Len()*4, pos.Ptr(), 4) {
		return fmt.Errorf("afmoe attention: overlapping attention buffers")
	}
	maxCount := maxPos
	if window > 0 && window < maxCount {
		maxCount = window
	}
	shared := (maxCount + 256) * 4
	if shared > 48*1024 {
		return fmt.Errorf("afmoe attention: %d shared bytes exceed baseline limit", shared)
	}
	return emit(cudalaunch.Kernel(m.decodeAt).Grid(uint32(s.Heads), 1, 1).Block(256, 1, 1).SharedMem(uint32(shared)),
		q, keys, values, out, pos, int32(maxPos), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window))
}

func (m *afmoeAttentionModule) emitGate(out, gate cudamem.Slice[float32], emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.gate == 0 || emit == nil {
		return fmt.Errorf("afmoe attention gate: module or emitter unavailable")
	}
	if out.Len() <= 0 || out.Len() != gate.Len() || out.Len() > math.MaxInt32-255 {
		return fmt.Errorf("afmoe attention gate: invalid dimensions")
	}
	return emit(cudalaunch.Kernel(m.gate).Grid(uint32((out.Len()+255)/256), 1, 1).Block(256, 1, 1),
		out, gate, int32(out.Len()))
}
