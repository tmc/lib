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

//go:embed afmoe_decode.cu
var afmoeDecodeCUDA string

const (
	// afmoeArgmaxBlocks is AfmoeArgmaxBlocks' grid size.
	afmoeArgmaxBlocks = 96
	// afmoeAttentionSplits is AfmoeAttentionScoresAt's number of blocks per
	// KV head: 4 KV heads x 12 fills GB10's 48 SMs.
	afmoeAttentionSplits   = 12
	afmoeAttentionMaxGroup = 8
	afmoeAttentionMaxDim   = 128
	afmoeMaxPagedBatch     = 32
)

// afmoeDecodeModule owns the fused decode-step kernels of afmoe_decode.cu.
type afmoeDecodeModule struct {
	mod          driver.Module
	dev          *cuda.Device
	embedNormAt  driver.Function
	addNorm      driver.Function
	qkvgAt       driver.Function
	qkNormRoPEAt driver.Function
	// qkNormRoPETokens is qkNormRoPEAt for prefill; see
	// emitQKNormRoPETokens.
	qkNormRoPETokens      driver.Function
	argmax                driver.Function
	scoresAt              driver.Function
	outputAt              driver.Function
	pagedQKNormRoPEAppend driver.Function
	pagedScoresAt         driver.Function
	pagedOutputAt         driver.Function
	batchedArgmax         driver.Function
}

func compileAfmoeDecodeModule(dev *cuda.Device) (*afmoeDecodeModule, error) {
	compiled, err := nvrtcx.Compile(afmoeAttentionCUDA+"\n"+afmoeDecodeCUDA,
		nvrtcx.WithName("afmoe_decode.cu"), nvrtcx.WithDeviceArch(dev))
	if err != nil {
		return nil, fmt.Errorf("compile afmoe decode: %w", releaseErrorOwner(err))
	}
	loaded, err := compiled.Load(dev)
	if err != nil {
		return nil, fmt.Errorf("load afmoe decode: %w", releaseErrorOwner(err))
	}
	m := &afmoeDecodeModule{mod: loaded, dev: dev}
	err = dev.WithContext(func() error {
		for _, entry := range []struct {
			name string
			dst  *driver.Function
		}{
			{"AfmoeEmbedNormAt", &m.embedNormAt},
			{"AfmoeAddNorm", &m.addNorm},
			{"AfmoeQKVGAt", &m.qkvgAt},
			{"AfmoeQKNormRoPEAt", &m.qkNormRoPEAt},
			{"AfmoeQKNormRoPETokens", &m.qkNormRoPETokens},
			{"AfmoeArgmaxBlocks", &m.argmax},
			{"AfmoeAttentionScoresAt", &m.scoresAt},
			{"AfmoeAttentionOutputAt", &m.outputAt},
			{"AfmoePagedQKNormRoPEAppend", &m.pagedQKNormRoPEAppend},
			{"AfmoePagedAttentionScoresAt", &m.pagedScoresAt},
			{"AfmoePagedAttentionOutputAt", &m.pagedOutputAt},
			{"AfmoeBatchedArgmaxBlocks", &m.batchedArgmax},
		} {
			fn, err := loaded.Function(entry.name)
			if err == nil && fn == 0 {
				err = fmt.Errorf("zero function")
			}
			if err != nil {
				return fmt.Errorf("lookup afmoe kernel %s: %w", entry.name, err)
			}
			*entry.dst = fn
		}
		return nil
	})
	if err != nil {
		if cerr := m.Close(); cerr != nil {
			return m, errors.Join(err, fmt.Errorf("unload afmoe decode: %w", cerr))
		}
		return nil, err
	}
	return m, nil
}

func (m *afmoeDecodeModule) Close() error {
	if m == nil || m.mod == 0 {
		return nil
	}
	unload := func() error { return m.mod.Close() }
	if m.dev != nil {
		if err := m.dev.WithContext(unload); err != nil {
			return err
		}
	} else if err := unload(); err != nil {
		return err
	}
	*m = afmoeDecodeModule{}
	return nil
}

func (m *afmoeDecodeModule) ready(fn driver.Function, emit afmoeKernelEmitter) bool {
	return m != nil && m.mod != 0 && fn != 0 && emit != nil
}

// afmoeDecodeScratch is device scratch for the split attention and argmax
// kernels: attention scores, heads x context, and the argmax partials (3 per
// block) followed by the argmax counter, which starts at zero and which the
// kernel returns to zero.
type afmoeDecodeScratch struct {
	scores cudamem.Slice[float32]
	ints   cudamem.Slice[int32]
}

func afmoeDecodeScratchInts(context int) int {
	maxBlocks := max(context, 1024)
	return (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*(3*afmoeArgmaxBlocks+1) + afmoeMaxPagedBatch*(3+maxBlocks)
}

func newAfmoeDecodeScratch(dev *cuda.Device, s afmoeAttentionShape, context int) (sc afmoeDecodeScratch, err error) {
	defer func() {
		if err != nil {
			err = errors.Join(err, sc.Close())
		}
	}()
	if sc.scores, err = cudamem.Alloc[float32](dev, afmoeMaxPagedBatch*s.Heads*context); err != nil {
		return sc, err
	}
	if sc.ints, err = cudamem.Alloc[int32](dev, afmoeDecodeScratchInts(context)); err != nil {
		return sc, err
	}
	err = dev.WithContext(func() error {
		if err := sc.ints.Ptr().MemsetD32(0, uint(sc.ints.Len())); err != nil {
			return err
		}
		return driver.CtxSynchronize()
	})
	return sc, err
}

func (sc *afmoeDecodeScratch) argmaxPartial() cudamem.Slice[int32] {
	return sc.ints.Slice(0, 3*afmoeArgmaxBlocks)
}

func (sc *afmoeDecodeScratch) argmaxCounter() cudamem.Slice[int32] {
	return sc.ints.Slice(3*afmoeArgmaxBlocks, 3*afmoeArgmaxBlocks+1)
}

func (sc *afmoeDecodeScratch) batchedArgmaxPartial(batch int) cudamem.Slice[int32] {
	base := 3*afmoeArgmaxBlocks + 1
	return sc.ints.Slice(base, base+batch*3*afmoeArgmaxBlocks)
}

func (sc *afmoeDecodeScratch) batchedArgmaxCounter(batch int) cudamem.Slice[int32] {
	base := (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*3*afmoeArgmaxBlocks
	return sc.ints.Slice(base, base+batch)
}

func (sc *afmoeDecodeScratch) pagedTokensIn(batch int) cudamem.Slice[int32] {
	base := (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*(3*afmoeArgmaxBlocks+1)
	return sc.ints.Slice(base, base+batch)
}

func (sc *afmoeDecodeScratch) pagedTokensOut(batch int) cudamem.Slice[int32] {
	base := (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*(3*afmoeArgmaxBlocks+1) + afmoeMaxPagedBatch
	return sc.ints.Slice(base, base+batch)
}

func (sc *afmoeDecodeScratch) pagedSeqLens(batch int) cudamem.Slice[int32] {
	base := (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*(3*afmoeArgmaxBlocks+1) + 2*afmoeMaxPagedBatch
	return sc.ints.Slice(base, base+batch)
}

func (sc *afmoeDecodeScratch) pagedBlockTable(n int) cudamem.Slice[int32] {
	base := (3*afmoeArgmaxBlocks + 1) + afmoeMaxPagedBatch*(3*afmoeArgmaxBlocks+1) + 3*afmoeMaxPagedBatch
	return sc.ints.Slice(base, base+n)
}

func (sc *afmoeDecodeScratch) Close() error {
	return errors.Join(freeOwned(&sc.scores), freeOwned(&sc.ints))
}

func afmoeValidEps(eps float32) bool {
	return eps > 0 && afmoeFinite(eps)
}

// emitEmbedNormAt writes the scaled embedding row of *token into x and its
// RMS norm with weight into out, bit-identical to emitEmbeddingAt followed
// by emitHeadNorm with one head.
func (m *afmoeDecodeModule) emitEmbedNormAt(table deviceWeight, x, out, weight cudamem.Slice[float32], token cudamem.Slice[int32], vocab, hidden int, scale, eps float32, emit afmoeKernelEmitter) error {
	if !m.ready(m.embedNormAt, emit) {
		return fmt.Errorf("afmoe embed norm: module or emitter unavailable")
	}
	if vocab <= 0 || vocab > math.MaxInt32 || hidden <= 0 || hidden > math.MaxInt32 || vocab > math.MaxInt/2/hidden || !afmoeFinite(scale) || scale <= 0 || !afmoeValidEps(eps) {
		return fmt.Errorf("afmoe embed norm: invalid dimensions, scale or epsilon")
	}
	if !afmoeCoreWeight(table, vocab*hidden) || x.Len() != hidden || out.Len() != hidden || weight.Len() != hidden || token.Len() != 1 || x.Ptr() == 0 || out.Ptr() == 0 || weight.Ptr() == 0 || token.Ptr() == 0 {
		return fmt.Errorf("afmoe embed norm: invalid buffers")
	}
	if afmoeCoreOverlap(x.Ptr(), hidden*4, out.Ptr(), hidden*4) || afmoeCoreOverlap(token.Ptr(), 4, x.Ptr(), hidden*4) || afmoeCoreOverlap(table.Ptr(), vocab*hidden*2, x.Ptr(), hidden*4) {
		return fmt.Errorf("afmoe embed norm: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.embedNormAt).Grid(1, 1, 1).Block(256, 1, 1),
		table, x, out, weight, token, int32(vocab), int32(hidden), scale, eps)
}

// emitAddNorm computes x = Residual(x, HeadNorm(y, wy)) and out =
// HeadNorm(x, wx) for one row, bit-identical to the three launches.
func (m *afmoeDecodeModule) emitAddNorm(y, wy, x, wx, out cudamem.Slice[float32], eps float32, emit afmoeKernelEmitter) error {
	if !m.ready(m.addNorm, emit) {
		return fmt.Errorf("afmoe add norm: module or emitter unavailable")
	}
	n := x.Len()
	if n <= 0 || n > math.MaxInt32/4 || y.Len() != n || wy.Len() != n || wx.Len() != n || out.Len() != n || !afmoeValidEps(eps) ||
		y.Ptr() == 0 || wy.Ptr() == 0 || x.Ptr() == 0 || wx.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe add norm: invalid dimensions, buffers or epsilon")
	}
	if afmoeCoreOverlap(y.Ptr(), n*4, x.Ptr(), n*4) || afmoeCoreOverlap(y.Ptr(), n*4, out.Ptr(), n*4) || afmoeCoreOverlap(x.Ptr(), n*4, out.Ptr(), n*4) {
		return fmt.Errorf("afmoe add norm: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.addNorm).Grid(1, 1, 1).Block(256, 1, 1), y, wy, x, wx, out, int32(n), eps)
}

// emitAddNormTokens is emitAddNorm for tokens token-major rows of y, x and
// out, n values each, with weights wy and wx of n values. Each row is
// bit-identical to emitAddNorm on it.
func (m *afmoeDecodeModule) emitAddNormTokens(y, wy, x, wx, out cudamem.Slice[float32], n, tokens int, eps float32, emit afmoeKernelEmitter) error {
	if !m.ready(m.addNorm, emit) {
		return fmt.Errorf("afmoe add norm tokens: module or emitter unavailable")
	}
	if n <= 0 || tokens <= 0 || tokens > math.MaxInt32 || n > math.MaxInt32/4/tokens || x.Len() != n*tokens || y.Len() != x.Len() || out.Len() != x.Len() ||
		wy.Len() != n || wx.Len() != n || !afmoeValidEps(eps) || y.Ptr() == 0 || wy.Ptr() == 0 || x.Ptr() == 0 || wx.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe add norm tokens: invalid dimensions, buffers or epsilon")
	}
	size := x.Len() * 4
	if afmoeCoreOverlap(y.Ptr(), size, x.Ptr(), size) || afmoeCoreOverlap(y.Ptr(), size, out.Ptr(), size) || afmoeCoreOverlap(x.Ptr(), size, out.Ptr(), size) {
		return fmt.Errorf("afmoe add norm tokens: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.addNorm).Grid(uint32(tokens), 1, 1).Block(256, 1, 1), y, wy, x, wx, out, int32(n), eps)
}

// emitQKNormRoPETokens normalizes tokens token-major rows of query heads in
// q and key heads in keys and, if rope, rotates both with row t at position
// pos+t, bit-identical to emitHeadNorm of each and emitRoPETokens of each.
func (m *afmoeDecodeModule) emitQKNormRoPETokens(q, keys, qWeight, kWeight cudamem.Slice[float32], pos, tokens int, s afmoeAttentionShape, eps, theta float32, rope bool, emit afmoeKernelEmitter) error {
	if !m.ready(m.qkNormRoPETokens, emit) {
		return fmt.Errorf("afmoe qk norm tokens: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if tokens < 1 || tokens > 65535 || pos < 0 || pos > math.MaxInt32-tokens || !afmoeValidEps(eps) || theta <= 0 || !afmoeFinite(theta) ||
		s.Heads > math.MaxInt32/s.HeadDim/tokens || s.Heads+s.KVHeads > 65535 {
		return fmt.Errorf("afmoe qk norm tokens: invalid dimensions, position, epsilon or theta")
	}
	if q.Len() != tokens*s.Heads*s.HeadDim || keys.Len() != tokens*s.KVHeads*s.HeadDim || qWeight.Len() != s.HeadDim || kWeight.Len() != s.HeadDim ||
		q.Ptr() == 0 || keys.Ptr() == 0 || qWeight.Ptr() == 0 || kWeight.Ptr() == 0 {
		return fmt.Errorf("afmoe qk norm tokens: invalid buffers")
	}
	if afmoeCoreOverlap(q.Ptr(), q.Len()*4, keys.Ptr(), keys.Len()*4) {
		return fmt.Errorf("afmoe qk norm tokens: overlapping buffers")
	}
	r := int32(0)
	if rope {
		r = 1
	}
	return emit(cudalaunch.Kernel(m.qkNormRoPETokens).Grid(uint32(s.Heads+s.KVHeads), uint32(tokens), 1).Block(256, 1, 1),
		q, keys, qWeight, kWeight, int32(pos), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), eps, theta, r)
}

// emitQKVGAt projects in through wq, wk, wv and wg into q, row *pos of keys
// and values, and gate, bit-identical to emitLinear, emitLinearAt,
// emitLinearAt and emitLinear with rounded output.
func (m *afmoeDecodeModule) emitQKVGAt(wq, wk, wv, wg deviceWeight, in, q, keys, values, gate cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos, qRows, kvRows, cols int, emit afmoeKernelEmitter) error {
	if !m.ready(m.qkvgAt, emit) {
		return fmt.Errorf("afmoe qkvg: module or emitter unavailable")
	}
	if maxPos <= 0 || qRows <= 0 || kvRows <= 0 || cols <= 0 || cols > math.MaxInt32 || qRows > math.MaxInt32/4 || kvRows > math.MaxInt32/4 || maxPos > math.MaxInt32/kvRows ||
		qRows > math.MaxInt/2/cols || kvRows > math.MaxInt/2/cols {
		return fmt.Errorf("afmoe qkvg: invalid dimensions")
	}
	if !afmoeCoreWeight(wq, qRows*cols) || !afmoeCoreWeight(wg, qRows*cols) || !afmoeCoreWeight(wk, kvRows*cols) || !afmoeCoreWeight(wv, kvRows*cols) {
		return fmt.Errorf("afmoe qkvg: invalid weight storage")
	}
	cache := maxPos * kvRows
	if in.Len() != cols || q.Len() != qRows || gate.Len() != qRows || keys.Len() != cache || values.Len() != cache || pos.Len() != 1 ||
		in.Ptr() == 0 || q.Ptr() == 0 || gate.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || pos.Ptr() == 0 {
		return fmt.Errorf("afmoe qkvg: invalid buffers")
	}
	outs := []struct {
		p driver.DevicePtr
		n int
	}{{q.Ptr(), qRows * 4}, {gate.Ptr(), qRows * 4}, {keys.Ptr(), cache * 4}, {values.Ptr(), cache * 4}}
	for i, o := range outs {
		if afmoeCoreOverlap(o.p, o.n, in.Ptr(), cols*4) || afmoeCoreOverlap(o.p, o.n, pos.Ptr(), 4) {
			return fmt.Errorf("afmoe qkvg: overlapping buffers")
		}
		for _, other := range outs[i+1:] {
			if afmoeCoreOverlap(o.p, o.n, other.p, other.n) {
				return fmt.Errorf("afmoe qkvg: overlapping buffers")
			}
		}
	}
	return emit(cudalaunch.Kernel(m.qkvgAt).Grid(uint32(2*qRows+2*kvRows), 1, 1).Block(256, 1, 1),
		wq, wk, wv, wg, in, q, keys, values, gate, pos, int32(maxPos), int32(qRows), int32(kvRows), int32(cols))
}

// emitQKNormRoPEAt normalizes the query heads in q and the key heads at row
// *pos of keys and, if rope, rotates both, bit-identical to emitHeadNorm,
// emitHeadNormAt and two emitRoPEAt launches.
func (m *afmoeDecodeModule) emitQKNormRoPEAt(q, keys, qWeight, kWeight cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos int, s afmoeAttentionShape, eps, theta float32, rope bool, emit afmoeKernelEmitter) error {
	if !m.ready(m.qkNormRoPEAt, emit) {
		return fmt.Errorf("afmoe qk norm: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	stride := s.KVHeads * s.HeadDim
	if maxPos <= 0 || maxPos > math.MaxInt32/stride || !afmoeValidEps(eps) || theta <= 0 || !afmoeFinite(theta) {
		return fmt.Errorf("afmoe qk norm: invalid dimensions, epsilon or theta")
	}
	if q.Len() != s.Heads*s.HeadDim || keys.Len() != maxPos*stride || qWeight.Len() != s.HeadDim || kWeight.Len() != s.HeadDim || pos.Len() != 1 ||
		q.Ptr() == 0 || keys.Ptr() == 0 || qWeight.Ptr() == 0 || kWeight.Ptr() == 0 || pos.Ptr() == 0 {
		return fmt.Errorf("afmoe qk norm: invalid buffers")
	}
	if afmoeCoreOverlap(q.Ptr(), q.Len()*4, keys.Ptr(), keys.Len()*4) || afmoeCoreOverlap(pos.Ptr(), 4, q.Ptr(), q.Len()*4) || afmoeCoreOverlap(pos.Ptr(), 4, keys.Ptr(), keys.Len()*4) {
		return fmt.Errorf("afmoe qk norm: overlapping buffers")
	}
	r := int32(0)
	if rope {
		r = 1
	}
	return emit(cudalaunch.Kernel(m.qkNormRoPEAt).Grid(uint32(s.Heads+s.KVHeads), 1, 1).Block(256, 1, 1),
		q, keys, qWeight, kWeight, pos, int32(maxPos), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), eps, theta, r)
}

// emitArgmax writes to token the index emitArgmax of the core module would:
// -1 if any logit is nonfinite, otherwise the lowest index of the maximum.
func (m *afmoeDecodeModule) emitArgmax(logits cudamem.Slice[float32], sc *afmoeDecodeScratch, token cudamem.Slice[int32], emit afmoeKernelEmitter) error {
	if !m.ready(m.argmax, emit) || sc == nil {
		return fmt.Errorf("afmoe argmax: module, scratch or emitter unavailable")
	}
	n := logits.Len()
	partial, counter := sc.argmaxPartial(), sc.argmaxCounter()
	if n <= 0 || n > math.MaxInt32-afmoeArgmaxBlocks*256 || token.Len() != 1 || logits.Ptr() == 0 || token.Ptr() == 0 || partial.Ptr() == 0 {
		return fmt.Errorf("afmoe argmax: invalid dimensions or buffers")
	}
	if afmoeCoreOverlap(logits.Ptr(), n*4, token.Ptr(), 4) || afmoeCoreOverlap(sc.ints.Ptr(), sc.ints.Len()*4, token.Ptr(), 4) || afmoeCoreOverlap(sc.ints.Ptr(), sc.ints.Len()*4, logits.Ptr(), n*4) {
		return fmt.Errorf("afmoe argmax: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.argmax).Grid(afmoeArgmaxBlocks, 1, 1).Block(256, 1, 1), logits, int32(n), partial, counter, token)
}

// afmoeSplitAttention reports whether emitAttentionAt supports s.
func afmoeSplitAttention(s afmoeAttentionShape) bool {
	return s.validate() == nil && s.Heads/s.KVHeads <= afmoeAttentionMaxGroup && s.HeadDim%8 == 0 && s.HeadDim <= afmoeAttentionMaxDim
}

// emitAttentionAt is emitDecodeAt followed, if gate is nonzero, by emitGate,
// in two launches that spread each KV head over several blocks: scores, then
// softmax and values. It reproduces the exact kernel's softmax but sums in a
// different order; see AfmoeAttentionOutputAt.
func (m *afmoeDecodeModule) emitAttentionAt(q, keys, values, out, gate cudamem.Slice[float32], pos cudamem.Slice[int32], maxPos int, s afmoeAttentionShape, window int, sc *afmoeDecodeScratch, emit afmoeKernelEmitter) error {
	if !m.ready(m.scoresAt, emit) || m.outputAt == 0 || sc == nil {
		return fmt.Errorf("afmoe split attention: module, scratch or emitter unavailable")
	}
	if !afmoeSplitAttention(s) {
		return fmt.Errorf("afmoe split attention: unsupported shape %+v", s)
	}
	stride := s.KVHeads * s.HeadDim
	if maxPos <= 0 || maxPos > math.MaxInt32/stride || maxPos > math.MaxInt32/s.Heads || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe split attention: invalid dimensions")
	}
	width := s.Heads * s.HeadDim
	if q.Len() != width || out.Len() != width || keys.Len() != maxPos*stride || values.Len() != keys.Len() || pos.Len() != 1 ||
		sc.scores.Len() < s.Heads*maxPos ||
		q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 || pos.Ptr() == 0 {
		return fmt.Errorf("afmoe split attention: invalid buffers")
	}
	gatePtr := driver.DevicePtr(0)
	if gate.Ptr() != 0 {
		if gate.Len() != width {
			return fmt.Errorf("afmoe split attention: invalid gate")
		}
		gatePtr = gate.Ptr()
	}
	for _, p := range []driver.DevicePtr{q.Ptr(), keys.Ptr(), values.Ptr()} {
		if p%16 != 0 {
			return fmt.Errorf("afmoe split attention: unaligned query or cache")
		}
	}
	if afmoeCoreOverlap(out.Ptr(), width*4, q.Ptr(), width*4) || afmoeCoreOverlap(out.Ptr(), width*4, keys.Ptr(), keys.Len()*4) || afmoeCoreOverlap(out.Ptr(), width*4, values.Ptr(), values.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), width*4, pos.Ptr(), 4) || (gatePtr != 0 && afmoeCoreOverlap(out.Ptr(), width*4, gatePtr, width*4)) {
		return fmt.Errorf("afmoe split attention: overlapping buffers")
	}
	grid := cudalaunch.Kernel(m.scoresAt).Grid(uint32(s.KVHeads), afmoeAttentionSplits, 1).Block(256, 1, 1)
	if err := emit(grid, q, keys, sc.scores, pos, int32(maxPos), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window), int32(maxPos)); err != nil {
		return err
	}
	return emit(cudalaunch.Kernel(m.outputAt).Grid(uint32(s.KVHeads), uint32(s.HeadDim/8), 1).Block(256, 1, 1),
		sc.scores, values, out, gatePtr, pos, int32(maxPos), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window), int32(maxPos))
}

// emitPagedQKNormRoPEAppend normalizes batch rows of query heads in q, appends
// kNew and vNew into physical page blocks of keys and values at pos = seqLens[seq]-1
// via blockTable[seq*blockTableStride + pos/blockSize], normalizes the written key
// heads, and if rope is true rotates both Q and K at pos.
func (m *afmoeDecodeModule) emitPagedQKNormRoPEAppend(q, kNew, vNew, keys, values, qWeight, kWeight cudamem.Slice[float32], blockTable, seqLens cudamem.Slice[int32], batch, blockTableStride, blockSize, numBlocks int, s afmoeAttentionShape, eps, theta float32, rope bool, emit afmoeKernelEmitter) error {
	if !m.ready(m.pagedQKNormRoPEAppend, emit) {
		return fmt.Errorf("afmoe paged qk norm append: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	kvStride := s.KVHeads * s.HeadDim
	maxPos := numBlocks * blockSize
	if batch < 1 || batch > afmoeMaxPagedBatch || blockTableStride < 1 || blockSize < 1 || numBlocks < 1 ||
		maxPos > math.MaxInt32/kvStride || !afmoeValidEps(eps) || theta <= 0 || !afmoeFinite(theta) ||
		s.Heads+s.KVHeads > 65535 {
		return fmt.Errorf("afmoe paged qk norm append: invalid dimensions, epsilon or theta")
	}
	if q.Len() != batch*s.Heads*s.HeadDim || kNew.Len() != batch*kvStride || vNew.Len() != batch*kvStride ||
		keys.Len() < maxPos*kvStride || values.Len() < maxPos*kvStride ||
		qWeight.Len() != s.HeadDim || kWeight.Len() != s.HeadDim ||
		blockTable.Len() != batch*blockTableStride || seqLens.Len() != batch ||
		q.Ptr() == 0 || kNew.Ptr() == 0 || vNew.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 ||
		qWeight.Ptr() == 0 || kWeight.Ptr() == 0 || blockTable.Ptr() == 0 || seqLens.Ptr() == 0 {
		return fmt.Errorf("afmoe paged qk norm append: invalid buffers")
	}
	r := int32(0)
	if rope {
		r = 1
	}
	return emit(cudalaunch.Kernel(m.pagedQKNormRoPEAppend).Grid(uint32(s.Heads+s.KVHeads), uint32(batch), 1).Block(256, 1, 1),
		q, kNew, vNew, keys, values, qWeight, kWeight, blockTable, seqLens,
		int32(blockTableStride), int32(blockSize), int32(numBlocks), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), eps, theta, r)
}

// emitPagedAttentionAt computes split paged decode attention + optional gate
// for batch sequences reading keys and values from physical blocks via blockTable.
func (m *afmoeDecodeModule) emitPagedAttentionAt(q, keys, values, out, gate cudamem.Slice[float32], blockTable, seqLens cudamem.Slice[int32], batch, blockTableStride, blockSize, numBlocks int, s afmoeAttentionShape, window int, sc *afmoeDecodeScratch, emit afmoeKernelEmitter) error {
	if !m.ready(m.pagedScoresAt, emit) || m.pagedOutputAt == 0 || sc == nil {
		return fmt.Errorf("afmoe paged split attention: module, scratch or emitter unavailable")
	}
	if !afmoeSplitAttention(s) {
		return fmt.Errorf("afmoe paged split attention: unsupported shape %+v", s)
	}
	kvStride := s.KVHeads * s.HeadDim
	maxPos := numBlocks * blockSize
	if batch < 1 || batch > afmoeMaxPagedBatch || blockTableStride < 1 || blockSize < 1 || numBlocks < 1 ||
		maxPos > math.MaxInt32/kvStride || maxPos > math.MaxInt32/s.Heads || window < 0 || window > math.MaxInt32 {
		return fmt.Errorf("afmoe paged split attention: invalid dimensions")
	}
	width := s.Heads * s.HeadDim
	if q.Len() != batch*width || out.Len() != batch*width || keys.Len() < maxPos*kvStride || values.Len() < maxPos*kvStride ||
		blockTable.Len() != batch*blockTableStride || seqLens.Len() != batch ||
		sc.scores.Len() < batch*s.Heads*maxPos ||
		q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 || blockTable.Ptr() == 0 || seqLens.Ptr() == 0 {
		return fmt.Errorf("afmoe paged split attention: invalid buffers")
	}
	gatePtr := driver.DevicePtr(0)
	if gate.Ptr() != 0 {
		if gate.Len() != batch*width {
			return fmt.Errorf("afmoe paged split attention: invalid gate")
		}
		gatePtr = gate.Ptr()
	}
	for _, p := range []driver.DevicePtr{q.Ptr(), keys.Ptr(), values.Ptr()} {
		if p%16 != 0 {
			return fmt.Errorf("afmoe paged split attention: unaligned query or cache")
		}
	}
	scores := sc.scores.Slice(0, batch*s.Heads*maxPos)
	gridScores := cudalaunch.Kernel(m.pagedScoresAt).Grid(uint32(s.KVHeads), afmoeAttentionSplits, uint32(batch)).Block(256, 1, 1)
	if err := emit(gridScores, q, keys, scores, blockTable, seqLens, int32(blockTableStride), int32(blockSize), int32(numBlocks), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window), int32(maxPos)); err != nil {
		return err
	}
	gridOut := cudalaunch.Kernel(m.pagedOutputAt).Grid(uint32(s.KVHeads), uint32(s.HeadDim/8), uint32(batch)).Block(256, 1, 1)
	return emit(gridOut, scores, values, out, gatePtr, blockTable, seqLens, int32(blockTableStride), int32(blockSize), int32(numBlocks), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window), int32(maxPos))
}

// emitBatchedArgmax writes to tokens[0..batch-1] the greedy argmax token IDs
// across batch rows of vocab logits.
func (m *afmoeDecodeModule) emitBatchedArgmax(logits cudamem.Slice[float32], sc *afmoeDecodeScratch, tokens cudamem.Slice[int32], batch, vocab int, emit afmoeKernelEmitter) error {
	if !m.ready(m.batchedArgmax, emit) || sc == nil {
		return fmt.Errorf("afmoe batched argmax: module, scratch or emitter unavailable")
	}
	if batch < 1 || batch > afmoeMaxPagedBatch || vocab <= 0 || vocab > math.MaxInt32-afmoeArgmaxBlocks*256 ||
		logits.Len() != batch*vocab || tokens.Len() != batch || logits.Ptr() == 0 || tokens.Ptr() == 0 {
		return fmt.Errorf("afmoe batched argmax: invalid dimensions or buffers")
	}
	partial, counter := sc.batchedArgmaxPartial(batch), sc.batchedArgmaxCounter(batch)
	if partial.Ptr() == 0 || counter.Ptr() == 0 {
		return fmt.Errorf("afmoe batched argmax: invalid scratch")
	}
	if afmoeCoreOverlap(logits.Ptr(), logits.Len()*4, tokens.Ptr(), tokens.Len()*4) ||
		afmoeCoreOverlap(partial.Ptr(), partial.Len()*4, tokens.Ptr(), tokens.Len()*4) ||
		afmoeCoreOverlap(counter.Ptr(), counter.Len()*4, tokens.Ptr(), tokens.Len()*4) {
		return fmt.Errorf("afmoe batched argmax: overlapping buffers")
	}
	return emit(cudalaunch.Kernel(m.batchedArgmax).Grid(afmoeArgmaxBlocks, uint32(batch), 1).Block(256, 1, 1),
		logits, int32(vocab), partial, counter, tokens)
}
