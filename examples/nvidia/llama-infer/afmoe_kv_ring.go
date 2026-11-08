package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

//go:embed afmoe_kv_ring.cu
var afmoeKVRingCUDA string

// Root cause of the ~12K AFMoE context ceiling and how AfmoeLongContextPlan +
// AfmoeRingKVCache resolve it:
//
//  1. 48 KiB Dynamic Shared Memory Ceiling at count = 12,032 (~12K):
//     In afmoe_attention.cu (afmoe_attention_decode) and afmoe_attention_gpu.go
//     (emitDecode / emitDecodeAt), each CTA allocates extern __shared__ float shared[]
//     of size (count + 256) * 4 bytes: float* scores = shared[0..count-1] plus
//     float* reduction = shared[count..count+255]. Because the default CUDA max
//     dynamic shared memory per block is 48 KiB (49,152 bytes = 12,288 float32s),
//     any count > 12,288 - 256 = 12,032 (or 12,288 for scores[] alone) overflows
//     48 KiB and fails with CUDA_ERROR_INVALID_VALUE.
//     Fix: afmoe_attention_decode_ring_at replaces extern __shared__ float scores[count]
//     with register/warp-tiled online softmax over 256-key tiles using a fixed
//     1 KiB (256 * sizeof(float) = 1,024 bytes) shared-memory tile for all
//     positions up to 131,072 (128K), with zero dynamic shared-memory growth.
//
//  2. Flat [maxSeq, kvWidth] KV Allocation Across All 32/40 Layers:
//     afmoe_runtime.go allocates [context, kvWidth] for every layer, even though
//     75% of AFMoE layers (3 out of every 4, where (layer+1)%4 != 0) are
//     sliding_attention layers with SlidingWindow = 2048, and only 25% of layers
//     (1 in 4: layers 3, 7, 11, ...) are full_attention layers.
//     Fix: sliding_attention layers allocate a fixed ring buffer of capacity
//     capRows = min(context, SlidingWindow) = 2048 rows indexed by
//     phys_slot = logical_pos % capRows, while only full_attention layers scale
//     to context (up to 131,072), reducing total KV cache memory by ~68%-74%.
//
//  3. Speculative Draft Rollback Overwrites in Sliding-Window Ring Buffers:
//     When drafting K = 8 speculative tokens at pos >= SlidingWindow (2048),
//     writing slot = (pos + t) % 2048 overwrites valid KV entries from
//     pos + t - 2048. If draft tokens [accepted, K) are rejected, a tiny K-row
//     (8-row) undo staging buffer (undo_k, undo_v) restores the overwritten ring
//     slots so speculative rollback across the ring boundary is 100% lossless.
const (
	AfmoeMaxLongContext          = 131072
	AfmoeDefaultSlidingWindow    = 2048
	AfmoeDefaultGlobalEveryN     = 4
	AfmoeDefaultSpeculativeDraft = 8
	AfmoeBaselineSharedLimit     = 48 * 1024
	AfmoeBaselineMaxContext      = 12032
	AfmoeRingOnlineSharedBytes   = 256 * 4 // 1 KiB fixed shared memory
)

// AfmoeLayerKVPlan describes the KV cache geometry and byte footprint of a
// single AFMoE layer under ring-buffered sliding attention + long-context full attention.
type AfmoeLayerKVPlan struct {
	Layer      int
	LayerType  string
	Sliding    bool
	Window     int
	CapRows    int
	UndoRows   int
	KVWidth    int
	KeyBytes   int64
	ValueBytes int64
	UndoBytes  int64
}

// AfmoeLongContextPlan captures the per-layer and aggregate KV memory plan and
// shared-memory launch bounds for contexts up to 131,072 (128K).
type AfmoeLongContextPlan struct {
	NumLayers              int
	SlidingLayers          int
	FullLayers             int
	Context                int
	SlidingWindow          int
	GlobalEveryN           int
	DraftCap               int
	Heads                  int
	KVHeads                int
	HeadDim                int
	KVWidth                int
	SharedMemBytes         int
	BaselineSharedMemBytes int
	FlatTotalBytes         int64
	RingTotalBytes         int64
	SavedBytes             int64
	SavingsFraction        float64
	Layers                 []AfmoeLayerKVPlan
}

// NewAfmoeLongContextPlan builds a long-context KV and online-softmax plan from
// an afmoeConfig for context lengths up to 131,072 (128K).
func NewAfmoeLongContextPlan(cfg *afmoeConfig, context, draftCap int) (*AfmoeLongContextPlan, error) {
	if cfg == nil {
		return nil, fmt.Errorf("afmoe long context plan: nil config")
	}
	return NewAfmoeLongContextPlanForLayout(
		cfg.NumHiddenLayers,
		cfg.SlidingWindow,
		cfg.GlobalAttnEveryNLayers,
		cfg.NumAttentionHeads,
		cfg.NumKeyValueHeads,
		cfg.HeadDim(),
		context,
		draftCap,
	)
}

// NewAfmoeLongContextPlanForLayout builds an AfmoeLongContextPlan for an
// N-layer AFMoE layout up to 131,072 tokens.
func NewAfmoeLongContextPlanForLayout(numLayers, slidingWindow, globalEveryN, heads, kvHeads, headDim, context, draftCap int) (*AfmoeLongContextPlan, error) {
	s := afmoeAttentionShape{Heads: heads, KVHeads: kvHeads, HeadDim: headDim}
	if err := s.validate(); err != nil {
		return nil, err
	}
	if numLayers <= 0 || slidingWindow <= 0 || globalEveryN <= 1 || context < 1 || context > AfmoeMaxLongContext {
		return nil, fmt.Errorf("afmoe long context plan: invalid layers=%d window=%d globalEvery=%d context=%d", numLayers, slidingWindow, globalEveryN, context)
	}
	if draftCap < 0 || draftCap > slidingWindow {
		return nil, fmt.Errorf("afmoe long context plan: invalid speculative draft capacity %d (window %d)", draftCap, slidingWindow)
	}
	if draftCap == 0 {
		draftCap = AfmoeDefaultSpeculativeDraft
		if draftCap > slidingWindow {
			draftCap = slidingWindow
		}
	}

	kvWidth := kvHeads * headDim
	rowBytes := int64(kvWidth) * 4
	layers := make([]AfmoeLayerKVPlan, numLayers)
	var flatTotal, ringTotal int64
	slidingCount, fullCount := 0, 0

	for i := 0; i < numLayers; i++ {
		sliding := (i+1)%globalEveryN != 0
		layerType := "sliding_attention"
		window := slidingWindow
		capRows := min(context, slidingWindow)
		undoRows := draftCap
		if !sliding {
			layerType = "full_attention"
			window = 0
			capRows = context
			undoRows = 0
			fullCount++
		} else {
			slidingCount++
		}
		keyBytes := int64(capRows) * rowBytes
		valBytes := int64(capRows) * rowBytes
		undoBytes := int64(undoRows) * rowBytes * 2
		layers[i] = AfmoeLayerKVPlan{
			Layer:      i,
			LayerType:  layerType,
			Sliding:    sliding,
			Window:     window,
			CapRows:    capRows,
			UndoRows:   undoRows,
			KVWidth:    kvWidth,
			KeyBytes:   keyBytes,
			ValueBytes: valBytes,
			UndoBytes:  undoBytes,
		}
		flatTotal += int64(context) * rowBytes * 2
		ringTotal += keyBytes + valBytes + undoBytes
	}

	saved := flatTotal - ringTotal
	var savings float64
	if flatTotal > 0 {
		savings = float64(saved) / float64(flatTotal)
	}

	return &AfmoeLongContextPlan{
		NumLayers:              numLayers,
		SlidingLayers:          slidingCount,
		FullLayers:             fullCount,
		Context:                context,
		SlidingWindow:          slidingWindow,
		GlobalEveryN:           globalEveryN,
		DraftCap:               draftCap,
		Heads:                  heads,
		KVHeads:                kvHeads,
		HeadDim:                headDim,
		KVWidth:                kvWidth,
		SharedMemBytes:         AfmoeRingOnlineSharedBytes,
		BaselineSharedMemBytes: (context + 256) * 4,
		FlatTotalBytes:         flatTotal,
		RingTotalBytes:         ringTotal,
		SavedBytes:             saved,
		SavingsFraction:        savings,
		Layers:                 layers,
	}, nil
}

// BaselineOverflowsSharedMem reports whether the baseline extern __shared__
// float scores[count] kernel would overflow the 48 KiB dynamic shared-memory limit.
func (p *AfmoeLongContextPlan) BaselineOverflowsSharedMem() bool {
	return p != nil && p.BaselineSharedMemBytes > AfmoeBaselineSharedLimit
}

// PhysicalSlot maps logical position pos in layer to its physical ring row index.
func (p *AfmoeLongContextPlan) PhysicalSlot(layer, pos int) (int, error) {
	if p == nil || layer < 0 || layer >= len(p.Layers) || pos < 0 || pos >= p.Context {
		return 0, fmt.Errorf("afmoe long context plan: invalid layer %d or pos %d", layer, pos)
	}
	return pos % p.Layers[layer].CapRows, nil
}

// WindowSpan returns the inclusive start logical token and active token count
// for layer at decode position pos.
func (p *AfmoeLongContextPlan) WindowSpan(layer, pos int) (start, count int, err error) {
	if p == nil || layer < 0 || layer >= len(p.Layers) || pos < 0 || pos >= p.Context {
		return 0, 0, fmt.Errorf("afmoe long context plan: invalid layer %d or pos %d", layer, pos)
	}
	l := p.Layers[layer]
	start = afmoeAttentionStart(pos, l.Window)
	return start, pos - start + 1, nil
}

// AfmoeRingKVCache is a ring-buffered KV cache with a K-row speculative undo
// staging log and fixed-shared-memory online-softmax attention reference.
type AfmoeRingKVCache struct {
	Shape       afmoeAttentionShape
	MaxPos      int
	Window      int
	CapRows     int
	DraftCap    int
	KVWidth     int
	Keys        []float32
	Values      []float32
	UndoKeys    []float32
	UndoValues  []float32
	UndoBasePos int
	UndoCount   int
}

// NewAfmoeRingKVCache constructs a ring KV cache for sliding_attention
// (window > 0, capRows = window) or full_attention (window == 0, capRows = maxPos).
func NewAfmoeRingKVCache(s afmoeAttentionShape, maxPos, window, draftCap int) (*AfmoeRingKVCache, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	if maxPos <= 0 || maxPos > AfmoeMaxLongContext || window < 0 {
		return nil, fmt.Errorf("afmoe ring kv: invalid maxPos %d or window %d", maxPos, window)
	}
	capRows := maxPos
	if window > 0 && window < capRows {
		capRows = window
	}
	if draftCap < 0 || draftCap > capRows {
		return nil, fmt.Errorf("afmoe ring kv: invalid draftCap %d for capRows %d", draftCap, capRows)
	}
	if draftCap == 0 {
		draftCap = min(AfmoeDefaultSpeculativeDraft, capRows)
	}
	kvWidth := s.KVHeads * s.HeadDim
	return &AfmoeRingKVCache{
		Shape:       s,
		MaxPos:      maxPos,
		Window:      window,
		CapRows:     capRows,
		DraftCap:    draftCap,
		KVWidth:     kvWidth,
		Keys:        make([]float32, capRows*kvWidth),
		Values:      make([]float32, capRows*kvWidth),
		UndoKeys:    make([]float32, draftCap*kvWidth),
		UndoValues:  make([]float32, draftCap*kvWidth),
		UndoBasePos: -1,
	}, nil
}

// Slot returns the physical ring slot for logical position pos.
func (c *AfmoeRingKVCache) Slot(pos int) int {
	return pos % c.CapRows
}

// WindowRange returns the logical start index and count of active tokens at pos.
func (c *AfmoeRingKVCache) WindowRange(pos int) (start, count int) {
	start = afmoeAttentionStart(pos, c.Window)
	return start, pos - start + 1
}

// Write stores one token's K and V row at slot = pos % CapRows with BF16 rounding.
func (c *AfmoeRingKVCache) Write(pos int, k, v []float32) error {
	if c == nil || pos < 0 || pos >= c.MaxPos || len(k) != c.KVWidth || len(v) != c.KVWidth {
		return fmt.Errorf("afmoe ring kv write: invalid position or row width")
	}
	slot := pos % c.CapRows
	base := slot * c.KVWidth
	for d := 0; d < c.KVWidth; d++ {
		c.Keys[base+d] = afmoeBF16(k[d])
		c.Values[base+d] = afmoeBF16(v[d])
	}
	return nil
}

// WriteWithUndo writes draftTokens speculative K/V rows starting at basePos into
// slot = (basePos + t) % CapRows, first saving the overwritten K/V rows into
// UndoKeys[t] and UndoValues[t] when basePos + t >= CapRows.
func (c *AfmoeRingKVCache) WriteWithUndo(basePos int, newK, newV []float32, draftTokens int) error {
	if c == nil || basePos < 0 || draftTokens <= 0 || draftTokens > c.DraftCap || draftTokens > c.CapRows || basePos+draftTokens > c.MaxPos {
		return fmt.Errorf("afmoe ring kv write with undo: invalid basePos=%d draftTokens=%d", basePos, draftTokens)
	}
	need := draftTokens * c.KVWidth
	if len(newK) != need || len(newV) != need {
		return fmt.Errorf("afmoe ring kv write with undo: got %d/%d floats, want %d", len(newK), len(newV), need)
	}
	for t := 0; t < draftTokens; t++ {
		logicalPos := basePos + t
		slot := logicalPos % c.CapRows
		ringOff := slot * c.KVWidth
		stepOff := t * c.KVWidth
		if logicalPos >= c.CapRows {
			copy(c.UndoKeys[stepOff:stepOff+c.KVWidth], c.Keys[ringOff:ringOff+c.KVWidth])
			copy(c.UndoValues[stepOff:stepOff+c.KVWidth], c.Values[ringOff:ringOff+c.KVWidth])
		} else {
			clear(c.UndoKeys[stepOff : stepOff+c.KVWidth])
			clear(c.UndoValues[stepOff : stepOff+c.KVWidth])
		}
		for d := 0; d < c.KVWidth; d++ {
			c.Keys[ringOff+d] = afmoeBF16(newK[stepOff+d])
			c.Values[ringOff+d] = afmoeBF16(newV[stepOff+d])
		}
	}
	c.UndoBasePos = basePos
	c.UndoCount = draftTokens
	return nil
}

// RollbackUndo restores UndoKeys[t], UndoValues[t] back into
// slot = (basePos + t) % CapRows for rejected draft tokens t in [accepted, draftTokens).
func (c *AfmoeRingKVCache) RollbackUndo(basePos, accepted, draftTokens int) error {
	if c == nil || basePos < 0 || accepted < 0 || draftTokens <= 0 || accepted > draftTokens || draftTokens > c.DraftCap || draftTokens > c.CapRows {
		return fmt.Errorf("afmoe ring kv rollback undo: invalid basePos=%d accepted=%d draftTokens=%d", basePos, accepted, draftTokens)
	}
	if c.UndoBasePos != basePos || c.UndoCount != draftTokens {
		return fmt.Errorf("afmoe ring kv rollback undo: undo state mismatch (have basePos=%d count=%d)", c.UndoBasePos, c.UndoCount)
	}
	for t := accepted; t < draftTokens; t++ {
		logicalPos := basePos + t
		slot := logicalPos % c.CapRows
		ringOff := slot * c.KVWidth
		stepOff := t * c.KVWidth
		if logicalPos >= c.CapRows {
			copy(c.Keys[ringOff:ringOff+c.KVWidth], c.UndoKeys[stepOff:stepOff+c.KVWidth])
			copy(c.Values[ringOff:ringOff+c.KVWidth], c.UndoValues[stepOff:stepOff+c.KVWidth])
		} else {
			clear(c.Keys[ringOff : ringOff+c.KVWidth])
			clear(c.Values[ringOff : ringOff+c.KVWidth])
		}
	}
	return nil
}

// DecodeAttentionOnline computes GQA decode attention at pos over the ring
// buffer using the fixed 1 KiB (256-float tile) online-softmax recurrence from
// afmoe_attention_decode_ring_at. It requires zero dynamic shared memory growth
// across contexts up to 131,072 (128K).
func (c *AfmoeRingKVCache) DecodeAttentionOnline(q []float32, pos int) ([]float32, error) {
	if c == nil {
		return nil, fmt.Errorf("afmoe ring attention: nil cache")
	}
	return AfmoeAttentionDecodeOnlineRing(q, c.Keys, c.Values, c.Shape, pos, c.Window, c.CapRows)
}

// DecodeAttentionTwoPass computes GQA decode attention at pos over the ring
// buffer using the two-pass BF16-rounded probability accumulation matching
// afmoeAttentionDecode. For sliding_attention layers with CapRows == Window,
// it is 100% bit-exact with an unbounded flat [pos+1, KVWidth] cache.
func (c *AfmoeRingKVCache) DecodeAttentionTwoPass(q []float32, pos int) ([]float32, error) {
	if c == nil {
		return nil, fmt.Errorf("afmoe ring attention: nil cache")
	}
	return AfmoeAttentionDecodeTwoPassRing(q, c.Keys, c.Values, c.Shape, pos, c.Window, c.CapRows)
}

// AfmoeAttentionDecodeOnlineRing computes GQA decode attention over a ring KV
// cache of capacity capRows using fixed 1 KiB (256-score tile) online softmax.
func AfmoeAttentionDecodeOnlineRing(q, keys, values []float32, s afmoeAttentionShape, pos, window, capRows int) ([]float32, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	stride := s.KVHeads * s.HeadDim
	if pos < 0 || pos >= AfmoeMaxLongContext || window < 0 || capRows <= 0 || len(q) != s.Heads*s.HeadDim || len(keys) != capRows*stride || len(values) != len(keys) {
		return nil, fmt.Errorf("afmoe online ring attention: invalid query, position, window or ring dimensions")
	}
	start := afmoeAttentionStart(pos, window)
	count := pos - start + 1
	if count > capRows {
		return nil, fmt.Errorf("afmoe online ring attention: active window count %d exceeds ring capacity %d", count, capRows)
	}

	out := make([]float32, len(q))
	scale := float32(1 / math.Sqrt(float64(s.HeadDim)))
	var tileScores [256]float32

	for h := 0; h < s.Heads; h++ {
		kvh := h / (s.Heads / s.KVHeads)
		for d := 0; d < s.HeadDim; d++ {
			m := float32(math.Inf(-1))
			var l, acc float32

			for base := 0; base < count; base += 256 {
				tileLen := min(256, count-base)
				if d == 0 {
					for t := 0; t < tileLen; t++ {
						logicalTok := start + base + t
						physSlot := logicalTok % capRows
						kOff := physSlot*stride + kvh*s.HeadDim
						var dot float32
						for j := 0; j < s.HeadDim; j++ {
							dot += q[h*s.HeadDim+j] * keys[kOff+j]
						}
						tileScores[t] = afmoeBF16(afmoeBF16(dot) * scale)
					}
				}
				for t := 0; t < tileLen; t++ {
					logicalTok := start + base + t
					physSlot := logicalTok % capRows
					score := tileScores[t]
					v := values[physSlot*stride+kvh*s.HeadDim+d]
					mNew := score
					if m > mNew {
						mNew = m
					}
					alpha := float32(math.Exp(float64(m - mNew)))
					beta := float32(math.Exp(float64(score - mNew)))
					l = l*alpha + beta
					acc = acc*alpha + beta*v
					m = mNew
				}
			}
			out[h*s.HeadDim+d] = afmoeBF16(acc / l)
		}
	}
	return out, nil
}

// AfmoeAttentionDecodeTwoPassRing computes GQA decode attention over a ring KV
// cache of capacity capRows using the two-pass BF16 probability rounding rule
// of afmoeAttentionDecode, mapping each logical token tok in [start, pos] to
// phys_slot = tok % capRows.
func AfmoeAttentionDecodeTwoPassRing(q, keys, values []float32, s afmoeAttentionShape, pos, window, capRows int) ([]float32, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	stride := s.KVHeads * s.HeadDim
	if pos < 0 || pos >= AfmoeMaxLongContext || window < 0 || capRows <= 0 || len(q) != s.Heads*s.HeadDim || len(keys) != capRows*stride || len(values) != len(keys) {
		return nil, fmt.Errorf("afmoe two-pass ring attention: invalid query, position, window or ring dimensions")
	}
	start := afmoeAttentionStart(pos, window)
	count := pos - start + 1
	if count > capRows {
		return nil, fmt.Errorf("afmoe two-pass ring attention: active window count %d exceeds ring capacity %d", count, capRows)
	}

	scores := make([]float32, count)
	probs := make([]float32, count)
	out := make([]float32, len(q))
	scale := float32(1 / math.Sqrt(float64(s.HeadDim)))

	for h := 0; h < s.Heads; h++ {
		kvh := h / (s.Heads / s.KVHeads)
		maxScore := float32(math.Inf(-1))
		for t := 0; t < count; t++ {
			physSlot := (start + t) % capRows
			kOff := physSlot*stride + kvh*s.HeadDim
			var dot float32
			for d := 0; d < s.HeadDim; d++ {
				dot += q[h*s.HeadDim+d] * keys[kOff+d]
			}
			score := afmoeBF16(afmoeBF16(dot) * scale)
			scores[t] = score
			if score > maxScore {
				maxScore = score
			}
		}
		var sum float32
		for t, score := range scores {
			probs[t] = float32(math.Exp(float64(score - maxScore)))
			sum += probs[t]
		}
		for t := range probs {
			probs[t] = afmoeBF16(probs[t] / sum)
		}
		for d := 0; d < s.HeadDim; d++ {
			var acc float32
			for t := 0; t < count; t++ {
				physSlot := (start + t) % capRows
				acc += probs[t] * values[physSlot*stride+kvh*s.HeadDim+d]
			}
			out[h*s.HeadDim+d] = afmoeBF16(acc)
		}
	}
	return out, nil
}

// afmoeKVRingModule owns the ring-buffer KV write/undo/rollback and long-context
// online-softmax attention kernels from afmoe_kv_ring.cu.
type afmoeKVRingModule struct {
	mod           driver.Module
	run           func(func() error) error
	writeWithUndo driver.Function
	rollbackUndo  driver.Function
	decodeRingAt  driver.Function
}

func lookupAfmoeKVRingModule(loaded driver.Module, lookup func(string) (driver.Function, error), unload func(*driver.Module) error) (*afmoeKVRingModule, error) {
	m := &afmoeKVRingModule{mod: loaded}
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"afmoe_kv_ring_write_with_undo", &m.writeWithUndo},
		{"afmoe_kv_ring_rollback_undo", &m.rollbackUndo},
		{"afmoe_attention_decode_ring_at", &m.decodeRingAt},
	} {
		var err error
		if *entry.dst, err = lookup(entry.name); err == nil && *entry.dst == 0 {
			err = fmt.Errorf("zero function")
		}
		if err != nil {
			err = fmt.Errorf("lookup afmoe kv ring kernel %s: %w", entry.name, err)
			if cerr := m.close(unload); cerr != nil {
				return m, errors.Join(err, fmt.Errorf("unload afmoe kv ring: %w", cerr))
			}
			return nil, err
		}
	}
	return m, nil
}

func (m *afmoeKVRingModule) Close() error { return m.close((*driver.Module).Close) }

func (m *afmoeKVRingModule) close(unload func(*driver.Module) error) error {
	if m == nil || m.mod == 0 {
		return nil
	}
	release := func() error {
		if err := unload(&m.mod); err != nil {
			return err
		}
		*m = afmoeKVRingModule{}
		return nil
	}
	if m.run != nil {
		return m.run(release)
	}
	return release()
}

func (m *afmoeKVRingModule) emitWriteWithUndo(ringK, ringV, undoK, undoV, newK, newV cudamem.Slice[float32], pos, draftTokens, windowCap, kvWidth int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.writeWithUndo == 0 || emit == nil {
		return fmt.Errorf("afmoe kv ring write: module or emitter unavailable")
	}
	if pos < 0 || pos >= AfmoeMaxLongContext || draftTokens <= 0 || windowCap <= 0 || kvWidth <= 0 || draftTokens > windowCap || pos+draftTokens > AfmoeMaxLongContext {
		return fmt.Errorf("afmoe kv ring write: invalid dimensions")
	}
	ringLen := windowCap * kvWidth
	stepLen := draftTokens * kvWidth
	if ringK.Len() != ringLen || ringV.Len() != ringLen || undoK.Len() < stepLen || undoV.Len() < stepLen || newK.Len() != stepLen || newV.Len() != stepLen {
		return fmt.Errorf("afmoe kv ring write: invalid buffer lengths")
	}
	if ringK.Ptr() == 0 || ringV.Ptr() == 0 || undoK.Ptr() == 0 || undoV.Ptr() == 0 || newK.Ptr() == 0 || newV.Ptr() == 0 {
		return fmt.Errorf("afmoe kv ring write: zero device pointer")
	}
	if afmoeCoreOverlap(ringK.Ptr(), ringLen*4, ringV.Ptr(), ringLen*4) ||
		afmoeCoreOverlap(ringK.Ptr(), ringLen*4, undoK.Ptr(), undoK.Len()*4) ||
		afmoeCoreOverlap(ringV.Ptr(), ringLen*4, undoV.Ptr(), undoV.Len()*4) ||
		afmoeCoreOverlap(ringK.Ptr(), ringLen*4, newK.Ptr(), stepLen*4) ||
		afmoeCoreOverlap(ringV.Ptr(), ringLen*4, newV.Ptr(), stepLen*4) {
		return fmt.Errorf("afmoe kv ring write: overlapping buffers")
	}
	gridX := uint32((kvWidth + 255) / 256)
	return emit(
		cudalaunch.Kernel(m.writeWithUndo).Grid(gridX, uint32(draftTokens), 1).Block(256, 1, 1),
		ringK, ringV, undoK, undoV, newK, newV,
		int32(pos), int32(draftTokens), int32(windowCap), int32(kvWidth),
	)
}

func (m *afmoeKVRingModule) emitRollbackUndo(ringK, ringV, undoK, undoV cudamem.Slice[float32], pos, accepted, draftTokens, windowCap, kvWidth int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.rollbackUndo == 0 || emit == nil {
		return fmt.Errorf("afmoe kv ring rollback: module or emitter unavailable")
	}
	if pos < 0 || accepted < 0 || draftTokens <= 0 || accepted >= draftTokens || windowCap <= 0 || kvWidth <= 0 || draftTokens > windowCap || pos+draftTokens > AfmoeMaxLongContext {
		return fmt.Errorf("afmoe kv ring rollback: invalid dimensions")
	}
	ringLen := windowCap * kvWidth
	stepLen := draftTokens * kvWidth
	if ringK.Len() != ringLen || ringV.Len() != ringLen || undoK.Len() < stepLen || undoV.Len() < stepLen {
		return fmt.Errorf("afmoe kv ring rollback: invalid buffer lengths")
	}
	if ringK.Ptr() == 0 || ringV.Ptr() == 0 || undoK.Ptr() == 0 || undoV.Ptr() == 0 {
		return fmt.Errorf("afmoe kv ring rollback: zero device pointer")
	}
	if afmoeCoreOverlap(ringK.Ptr(), ringLen*4, ringV.Ptr(), ringLen*4) ||
		afmoeCoreOverlap(ringK.Ptr(), ringLen*4, undoK.Ptr(), undoK.Len()*4) ||
		afmoeCoreOverlap(ringV.Ptr(), ringLen*4, undoV.Ptr(), undoV.Len()*4) {
		return fmt.Errorf("afmoe kv ring rollback: overlapping buffers")
	}
	rejected := draftTokens - accepted
	gridX := uint32((kvWidth + 255) / 256)
	return emit(
		cudalaunch.Kernel(m.rollbackUndo).Grid(gridX, uint32(rejected), 1).Block(256, 1, 1),
		ringK, ringV, undoK, undoV,
		int32(pos), int32(accepted), int32(draftTokens), int32(windowCap), int32(kvWidth),
	)
}

// emitDecodeRingAt launches afmoe_attention_decode_ring_at with fixed 1 KiB
// (1024-byte) shared memory, supporting maxPos up to 131,072 (128K) without
// overflowing the 48 KiB dynamic shared-memory ceiling. stepState may be either
// a 1-element [step_pos] slice or a 2-element [step_token, step_pos] slice.
func (m *afmoeKVRingModule) emitDecodeRingAt(q, keys, values, out cudamem.Slice[float32], stepState cudamem.Slice[int32], maxPos, capRows int, s afmoeAttentionShape, window int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.decodeRingAt == 0 || emit == nil {
		return fmt.Errorf("afmoe ring attention: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if maxPos <= 0 || maxPos > AfmoeMaxLongContext || capRows <= 0 || capRows > maxPos || window < 0 || window > AfmoeMaxLongContext {
		return fmt.Errorf("afmoe ring attention: invalid maxPos=%d capRows=%d window=%d", maxPos, capRows, window)
	}
	if window > 0 && capRows < min(maxPos, window) {
		return fmt.Errorf("afmoe ring attention: capRows %d smaller than sliding window %d", capRows, min(maxPos, window))
	}
	if window == 0 && capRows < maxPos {
		return fmt.Errorf("afmoe ring attention: full attention requires capRows=%d >= maxPos=%d", capRows, maxPos)
	}
	posOffset := int32(0)
	switch stepState.Len() {
	case 1:
		posOffset = 0
	case 2:
		posOffset = 1
	default:
		return fmt.Errorf("afmoe ring attention: stepState length %d, want 1 ([step_pos]) or 2 ([step_token, step_pos])", stepState.Len())
	}
	stride := s.KVHeads * s.HeadDim
	if q.Len() != s.Heads*s.HeadDim || out.Len() != q.Len() || keys.Len() != capRows*stride || values.Len() != keys.Len() {
		return fmt.Errorf("afmoe ring attention: invalid query, output or ring cache dimensions")
	}
	if q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 || stepState.Ptr() == 0 {
		return fmt.Errorf("afmoe ring attention: zero device pointer")
	}
	stateBytes := stepState.Len() * 4
	if afmoeCoreOverlap(out.Ptr(), out.Len()*4, q.Ptr(), q.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), out.Len()*4, keys.Ptr(), keys.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), out.Len()*4, values.Ptr(), values.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), out.Len()*4, stepState.Ptr(), stateBytes) ||
		afmoeCoreOverlap(q.Ptr(), q.Len()*4, stepState.Ptr(), stateBytes) ||
		afmoeCoreOverlap(keys.Ptr(), keys.Len()*4, stepState.Ptr(), stateBytes) ||
		afmoeCoreOverlap(values.Ptr(), values.Len()*4, stepState.Ptr(), stateBytes) {
		return fmt.Errorf("afmoe ring attention: overlapping buffers")
	}
	return emit(
		cudalaunch.Kernel(m.decodeRingAt).Grid(uint32(s.Heads), 1, 1).Block(256, 1, 1).SharedMem(AfmoeRingOnlineSharedBytes),
		q, keys, values, out, stepState, posOffset,
		int32(maxPos), int32(capRows), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim), int32(window),
	)
}
