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

//go:embed afmoe_verify.cu
var afmoeVerifyCUDA string

// afmoeVerifyTapSlots is the fixed number of pre-final-norm hidden-state taps
// concatenated per token for the D-Spark drafter ([h_tap0, h_tap1, h_tap2]).
const afmoeVerifyTapSlots = 3

// DefaultAfmoeTapLayers returns the 3 pre-final-norm tap layer indices
// ([numHiddenLayers-3, numHiddenLayers-2, numHiddenLayers-1]) for an AFMoE
// model with numHiddenLayers layers.
func DefaultAfmoeTapLayers(numHiddenLayers int) [3]int {
	if numHiddenLayers >= 3 {
		return [3]int{numHiddenLayers - 3, numHiddenLayers - 2, numHiddenLayers - 1}
	}
	return [3]int{0, 1, 2}
}

// ValidateAfmoeTapLayers checks that taps are strictly ascending layer indices
// in [0, numHiddenLayers) and that they are captured before the final RMSNorm
// (model.norm).
func ValidateAfmoeTapLayers(numHiddenLayers int, taps [3]int, beforeFinalNorm bool) error {
	if !beforeFinalNorm {
		return fmt.Errorf("afmoe verify taps: hidden state taps must be captured before final RMSNorm (model.norm)")
	}
	if numHiddenLayers < afmoeVerifyTapSlots {
		return fmt.Errorf("afmoe verify taps: model has %d layers, need at least %d", numHiddenLayers, afmoeVerifyTapSlots)
	}
	for i, l := range taps {
		if l < 0 || l >= numHiddenLayers {
			return fmt.Errorf("afmoe verify taps: tap[%d]=%d out of range [0, %d)", i, l, numHiddenLayers)
		}
		if i > 0 && l <= taps[i-1] {
			return fmt.Errorf("afmoe verify taps: tap indices must be strictly ascending, got %v", taps)
		}
	}
	return nil
}

// AfmoeHiddenStateTap captures pre-final-norm hidden states at 3 tap layers
// ([N-3, N-2, N-1], e.g. [29, 30, 31] on 32-layer Trinity-Mini) before
// model.norm and concatenates them per token as [h_tap0, h_tap1, h_tap2] of
// width 3*HiddenSize for the D-Spark drafter.
type AfmoeHiddenStateTap struct {
	numHiddenLayers int
	hiddenSize      int
	maxTokens       int
	taps            [3]int
	captured        [3]bool
	lastTokens      int
	concat          []float32
}

// NewAfmoeHiddenStateTap creates a pre-final-norm hidden-state tap accumulator.
// If customTaps is nil, DefaultAfmoeTapLayers(numHiddenLayers) is used.
func NewAfmoeHiddenStateTap(numHiddenLayers, hiddenSize, maxTokens int, customTaps *[3]int) (*AfmoeHiddenStateTap, error) {
	if hiddenSize <= 0 || maxTokens <= 0 || hiddenSize > math.MaxInt32/(afmoeVerifyTapSlots*maxTokens) {
		return nil, fmt.Errorf("afmoe verify taps: invalid hiddenSize %d or maxTokens %d", hiddenSize, maxTokens)
	}
	taps := DefaultAfmoeTapLayers(numHiddenLayers)
	if customTaps != nil {
		taps = *customTaps
	}
	if err := ValidateAfmoeTapLayers(numHiddenLayers, taps, true); err != nil {
		return nil, err
	}
	return &AfmoeHiddenStateTap{
		numHiddenLayers: numHiddenLayers,
		hiddenSize:      hiddenSize,
		maxTokens:       maxTokens,
		taps:            taps,
		concat:          make([]float32, maxTokens*afmoeVerifyTapSlots*hiddenSize),
	}, nil
}

// TapLayers returns the configured 3 layer indices.
func (t *AfmoeHiddenStateTap) TapLayers() [3]int {
	if t == nil {
		return [3]int{}
	}
	return t.taps
}

// IsTapLayer reports whether layer is one of the 3 tap layers and returns its
// slot in {0, 1, 2}.
func (t *AfmoeHiddenStateTap) IsTapLayer(layer int) (int, bool) {
	if t == nil {
		return -1, false
	}
	for slot, idx := range t.taps {
		if idx == layer {
			return slot, true
		}
	}
	return -1, false
}

// Reset clears the captured state before a new verify or prefill step.
func (t *AfmoeHiddenStateTap) Reset() error {
	if t == nil {
		return nil
	}
	t.captured = [3]bool{}
	t.lastTokens = 0
	clear(t.concat)
	return nil
}

// CaptureLayerBeforeFinalNorm copies x[tokens, hiddenSize] into the tap slot's
// column range [slot*H .. (slot+1)*H) of concat[tokens, 3*H]. It rejects any
// capture where finalNormApplied is true.
func (t *AfmoeHiddenStateTap) CaptureLayerBeforeFinalNorm(layer int, x []float32, tokens int, finalNormApplied bool) error {
	if t == nil {
		return fmt.Errorf("afmoe verify taps: nil tap buffer")
	}
	if err := ValidateAfmoeTapLayers(t.numHiddenLayers, t.taps, !finalNormApplied); err != nil {
		return err
	}
	if tokens <= 0 || tokens > t.maxTokens || len(x) != tokens*t.hiddenSize {
		return fmt.Errorf("afmoe verify taps: invalid token count %d or hidden buffer length %d", tokens, len(x))
	}
	slot, ok := t.IsTapLayer(layer)
	if !ok {
		return nil
	}
	if t.lastTokens != 0 && t.lastTokens != tokens {
		return fmt.Errorf("afmoe verify taps: token count mismatch %d vs %d across tap layers", tokens, t.lastTokens)
	}
	h := t.hiddenSize
	rowStride := afmoeVerifyTapSlots * h
	for tok := 0; tok < tokens; tok++ {
		src := x[tok*h : (tok+1)*h]
		dst := t.concat[tok*rowStride+slot*h : tok*rowStride+(slot+1)*h]
		for d, v := range src {
			if !afmoeFinite(v) {
				return fmt.Errorf("afmoe verify taps: nonfinite activation at layer %d token %d dim %d", layer, tok, d)
			}
			dst[d] = afmoeBF16(v)
		}
	}
	t.captured[slot] = true
	t.lastTokens = tokens
	return nil
}

// ConcatTokens returns the concatenated [tokens, 3*HiddenSize] tap tensor once
// all 3 tap layers have been captured prior to model.norm.
func (t *AfmoeHiddenStateTap) ConcatTokens(tokens int) ([]float32, error) {
	if t == nil {
		return nil, fmt.Errorf("afmoe verify taps: nil tap buffer")
	}
	if tokens <= 0 || tokens != t.lastTokens {
		return nil, fmt.Errorf("afmoe verify taps: requested %d tokens, captured %d", tokens, t.lastTokens)
	}
	for slot, ok := range t.captured {
		if !ok {
			return nil, fmt.Errorf("afmoe verify taps: tap slot %d (layer %d) was not captured before model.norm", slot, t.taps[slot])
		}
	}
	n := tokens * afmoeVerifyTapSlots * t.hiddenSize
	out := make([]float32, n)
	copy(out, t.concat[:n])
	return out, nil
}

// SliceAcceptedTapRows slices the concatenated tap buffer cleanly to the first
// accepted tokens [0 .. accepted) when accepted in [1, draftCount] tokens are
// accepted on verify.
func (t *AfmoeHiddenStateTap) SliceAcceptedTapRows(accepted, draftCount int) ([]float32, error) {
	if t == nil {
		return nil, fmt.Errorf("afmoe verify taps: nil tap buffer")
	}
	if draftCount <= 0 || accepted < 1 || accepted > draftCount {
		return nil, fmt.Errorf("afmoe verify taps: invalid accepted %d for draftCount %d", accepted, draftCount)
	}
	all, err := t.ConcatTokens(draftCount)
	if err != nil {
		return nil, err
	}
	rowStride := afmoeVerifyTapSlots * t.hiddenSize
	return all[:accepted*rowStride], nil
}

// SliceAcceptedTokenTap returns the [3 * HiddenSize] concatenated tap vector
// [h_tap0, h_tap1, h_tap2] of the last accepted token (index accepted-1) for
// the next D-Spark draft step.
func (t *AfmoeHiddenStateTap) SliceAcceptedTokenTap(accepted, draftCount int) ([]float32, error) {
	rows, err := t.SliceAcceptedTapRows(accepted, draftCount)
	if err != nil {
		return nil, err
	}
	rowStride := afmoeVerifyTapSlots * t.hiddenSize
	last := make([]float32, rowStride)
	copy(last, rows[(accepted-1)*rowStride:accepted*rowStride])
	return last, nil
}

// AfmoeKVVerifyBuffer manages speculative KV cache staging, atomic commit, and
// rollback of rejected draft positions [pos+accepted, pos+draftCount).
type AfmoeKVVerifyBuffer struct {
	NumLayers        int
	MaxSeqLen        int
	KVHeads          int
	HeadDim          int
	CommittedPos     int
	StagedDraftCount int
	Keys             [][]float32
	Values           [][]float32
	DeviceKeys       []cudamem.Slice[float32]
	DeviceValues     []cudamem.Slice[float32]
	DevicePos        cudamem.Slice[int32]
}

// NewAfmoeKVVerifyBuffer allocates a multi-layer KV verify buffer with host
// backing for CPU verification and optional device slices for GPU rollback.
func NewAfmoeKVVerifyBuffer(numLayers, maxSeqLen, kvHeads, headDim int) (*AfmoeKVVerifyBuffer, error) {
	if numLayers <= 0 || maxSeqLen <= 0 || kvHeads <= 0 || headDim <= 0 || headDim%2 != 0 ||
		kvHeads > math.MaxInt32/headDim || maxSeqLen > math.MaxInt32/(kvHeads*headDim) {
		return nil, fmt.Errorf("afmoe kv verify buffer: invalid dimensions layers=%d seq=%d kvHeads=%d headDim=%d",
			numLayers, maxSeqLen, kvHeads, headDim)
	}
	stride := kvHeads * headDim
	keys := make([][]float32, numLayers)
	values := make([][]float32, numLayers)
	for l := 0; l < numLayers; l++ {
		keys[l] = make([]float32, maxSeqLen*stride)
		values[l] = make([]float32, maxSeqLen*stride)
	}
	return &AfmoeKVVerifyBuffer{
		NumLayers: numLayers,
		MaxSeqLen: maxSeqLen,
		KVHeads:   kvHeads,
		HeadDim:   headDim,
		Keys:      keys,
		Values:    values,
	}, nil
}

// KVStride returns KVHeads * HeadDim.
func (b *AfmoeKVVerifyBuffer) KVStride() int {
	if b == nil {
		return 0
	}
	return b.KVHeads * b.HeadDim
}

// StageKV writes tokens speculative or prefill KV rows into layer at
// [startPos, startPos+tokens).
func (b *AfmoeKVVerifyBuffer) StageKV(layer, startPos, tokens int, kRows, vRows []float32) error {
	if b == nil || layer < 0 || layer >= b.NumLayers {
		return fmt.Errorf("afmoe kv verify buffer: invalid layer %d", layer)
	}
	stride := b.KVStride()
	if startPos < 0 || tokens <= 0 || startPos != b.CommittedPos || startPos+tokens > b.MaxSeqLen {
		return fmt.Errorf("afmoe kv verify buffer: invalid stage range [%d, %d) with committed=%d max=%d",
			startPos, startPos+tokens, b.CommittedPos, b.MaxSeqLen)
	}
	if len(kRows) != tokens*stride || len(vRows) != tokens*stride {
		return fmt.Errorf("afmoe kv verify buffer: invalid K/V slice lengths %d/%d, want %d",
			len(kRows), len(vRows), tokens*stride)
	}
	if b.StagedDraftCount != 0 && b.StagedDraftCount != tokens {
		return fmt.Errorf("afmoe kv verify buffer: inconsistent staged token count %d vs %d", tokens, b.StagedDraftCount)
	}
	dstK := b.Keys[layer][startPos*stride : (startPos+tokens)*stride]
	dstV := b.Values[layer][startPos*stride : (startPos+tokens)*stride]
	for i := 0; i < len(kRows); i++ {
		dstK[i] = afmoeBF16(kRows[i])
		dstV[i] = afmoeBF16(vRows[i])
	}
	b.StagedDraftCount = tokens
	return nil
}

// CommitKV atomically advances CommittedPos by accepted tokens when all staged
// tokens (or a prefix with no remaining uncleaned tail) are accepted.
func (b *AfmoeKVVerifyBuffer) CommitKV(accepted int) (int, error) {
	if b == nil {
		return 0, fmt.Errorf("afmoe kv verify buffer: nil buffer")
	}
	if accepted < 1 || (b.StagedDraftCount > 0 && accepted > b.StagedDraftCount) || b.CommittedPos+accepted > b.MaxSeqLen {
		return b.CommittedPos, fmt.Errorf("afmoe kv verify buffer: invalid commit count %d (staged=%d committed=%d max=%d)",
			accepted, b.StagedDraftCount, b.CommittedPos, b.MaxSeqLen)
	}
	if b.StagedDraftCount > accepted {
		return b.RollbackKV(accepted, b.StagedDraftCount)
	}
	b.CommittedPos += accepted
	b.StagedDraftCount = 0
	return b.CommittedPos, nil
}

// RollbackKV zeroes rejected KV positions [CommittedPos+accepted, CommittedPos+draftCount)
// across all layers and advances CommittedPos atomically to CommittedPos+accepted.
func (b *AfmoeKVVerifyBuffer) RollbackKV(accepted, draftCount int) (int, error) {
	if b == nil {
		return 0, fmt.Errorf("afmoe kv verify buffer: nil buffer")
	}
	if draftCount < 1 || accepted < 1 || accepted > draftCount || b.CommittedPos+draftCount > b.MaxSeqLen {
		return b.CommittedPos, fmt.Errorf("afmoe kv verify buffer: invalid rollback accepted=%d draftCount=%d committed=%d max=%d",
			accepted, draftCount, b.CommittedPos, b.MaxSeqLen)
	}
	if b.StagedDraftCount != 0 && b.StagedDraftCount != draftCount {
		return b.CommittedPos, fmt.Errorf("afmoe kv verify buffer: draftCount %d does not match staged %d",
			draftCount, b.StagedDraftCount)
	}
	commitPos := b.CommittedPos + accepted
	draftEndPos := b.CommittedPos + draftCount
	stride := b.KVStride()
	for l := 0; l < b.NumLayers; l++ {
		clear(b.Keys[l][commitPos*stride : draftEndPos*stride])
		clear(b.Values[l][commitPos*stride : draftEndPos*stride])
	}
	b.CommittedPos = commitPos
	b.StagedDraftCount = 0
	return b.CommittedPos, nil
}

// afmoeWarpDotF32 computes the 32-lane butterfly-reduced dot product matching
// afmoe_attention_verify_mqa in afmoe_verify.cu.
func afmoeWarpDotF32(qRow, kRow []float32, headDim int) float32 {
	var lanePartial [32]float32
	for lane := 0; lane < 32; lane++ {
		var partial float32
		for idx := 0; idx < 8; idx++ {
			d := lane + idx*32
			if d < headDim {
				partial = float32(partial + float32(qRow[d]*kRow[d]))
			}
		}
		lanePartial[lane] = partial
	}
	for offset := 16; offset > 0; offset >>= 1 {
		var next [32]float32
		for lane := 0; lane < 32; lane++ {
			next[lane] = float32(lanePartial[lane] + lanePartial[lane^offset])
		}
		lanePartial = next
	}
	return lanePartial[0]
}

// afmoeAttentionDecodeFullF32 computes single-token GQA attention at position
// pos using the warp-parallel FP32 online-softmax reduction order and BF16
// activation boundaries of afmoe_attention_verify_mqa. When gate is non-nil,
// sigmoid(gate) is applied to the attention output before returning.
func afmoeAttentionDecodeFullF32(q, keys, values, gate []float32, s afmoeAttentionShape, pos, window int) ([]float32, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	if s.HeadDim > 256 || pos < 0 || window < 0 || len(q) != s.Heads*s.HeadDim {
		return nil, fmt.Errorf("afmoe verify attention: invalid query, position, window or head_dim")
	}
	if gate != nil && len(gate) != len(q) {
		return nil, fmt.Errorf("afmoe verify attention: gate length %d, want %d", len(gate), len(q))
	}
	kvStride := s.KVHeads * s.HeadDim
	if len(keys) != len(values) || len(keys)%kvStride != 0 || pos >= len(keys)/kvStride {
		return nil, fmt.Errorf("afmoe verify attention: cache does not contain position %d", pos)
	}
	start := afmoeAttentionStart(pos, window)
	scale := float32(1 / math.Sqrt(float64(s.HeadDim)))
	groupSize := s.Heads / s.KVHeads
	out := make([]float32, len(q))
	acc := make([]float32, s.HeadDim)
	negInf := float32(math.Inf(-1))

	for h := 0; h < s.Heads; h++ {
		kvh := h / groupSize
		qRow := q[h*s.HeadDim : (h+1)*s.HeadDim]
		clear(acc)
		mI := negInf
		var lI float32
		for t := start; t <= pos; t++ {
			kRow := keys[t*kvStride+kvh*s.HeadDim : t*kvStride+(kvh+1)*s.HeadDim]
			vRow := values[t*kvStride+kvh*s.HeadDim : t*kvStride+(kvh+1)*s.HeadDim]
			dot := afmoeWarpDotF32(qRow, kRow, s.HeadDim)
			score := afmoeBF16(float32(afmoeBF16(dot) * scale))

			mPrev := mI
			if score > mI {
				mI = score
			}
			var alpha float32
			if mPrev != negInf {
				alpha = float32(math.Exp(float64(float32(mPrev - mI))))
			}
			p := float32(math.Exp(float64(float32(score - mI))))
			lI = float32(float32(lI*alpha) + p)
			for d := 0; d < s.HeadDim; d++ {
				acc[d] = float32(float32(acc[d]*alpha) + float32(p*vRow[d]))
			}
		}
		var invL float32
		if lI > 0 {
			invL = float32(1.0) / lI
		}
		for d := 0; d < s.HeadDim; d++ {
			val := afmoeBF16(float32(acc[d] * invL))
			if gate != nil {
				g := gate[h*s.HeadDim+d]
				sig := afmoeBF16(float32(1.0 / (1.0 + math.Exp(-float64(g)))))
				val = afmoeBF16(float32(val * sig))
			}
			out[h*s.HeadDim+d] = val
		}
	}
	return out, nil
}

// AfmoeAttentionVerifyMQACPU computes multi-token / multi-query GQA attention
// for tokens queries at positions [startPos .. startPos+tokens-1] in a single
// pass. Each query tokIdx attends causally over [0 .. startPos+tokIdx] (or
// [max(0, startPos+tokIdx-window+1) .. startPos+tokIdx] on sliding layers),
// producing bit-for-bit identical outputs to calling afmoeAttentionDecodeFullF32
// sequentially for m = 0..tokens-1.
func AfmoeAttentionVerifyMQACPU(q, keys, values, gate []float32, s afmoeAttentionShape, tokens, startPos, window int) ([]float32, error) {
	if err := s.validate(); err != nil {
		return nil, err
	}
	if s.HeadDim > 256 || tokens <= 0 || startPos < 0 || window < 0 {
		return nil, fmt.Errorf("afmoe verify mqa: invalid tokens=%d startPos=%d window=%d headDim=%d",
			tokens, startPos, window, s.HeadDim)
	}
	qWidth := s.Heads * s.HeadDim
	kvStride := s.KVHeads * s.HeadDim
	if len(q) != tokens*qWidth {
		return nil, fmt.Errorf("afmoe verify mqa: query length %d, want %d", len(q), tokens*qWidth)
	}
	if gate != nil && len(gate) != tokens*qWidth {
		return nil, fmt.Errorf("afmoe verify mqa: gate length %d, want %d", len(gate), tokens*qWidth)
	}
	if len(keys) != len(values) || len(keys)%kvStride != 0 || startPos+tokens > len(keys)/kvStride {
		return nil, fmt.Errorf("afmoe verify mqa: cache capacity %d does not cover [%d, %d)",
			len(keys)/kvStride, startPos, startPos+tokens)
	}
	out := make([]float32, tokens*qWidth)
	for m := 0; m < tokens; m++ {
		qTok := q[m*qWidth : (m+1)*qWidth]
		var gateTok []float32
		if gate != nil {
			gateTok = gate[m*qWidth : (m+1)*qWidth]
		}
		tokOut, err := afmoeAttentionDecodeFullF32(qTok, keys, values, gateTok, s, startPos+m, window)
		if err != nil {
			return nil, err
		}
		copy(out[m*qWidth:(m+1)*qWidth], tokOut)
	}
	return out, nil
}

// afmoeVerifyModule owns the loaded CUDA module for afmoe_verify.cu.
type afmoeVerifyModule struct {
	mod             driver.Module
	run             func(func() error) error
	verifyMQA       driver.Function
	kvRollbackClear driver.Function
	tapHiddenConcat driver.Function
}

// prepareAfmoeVerifyModule resolves kernel symbols from loaded while retaining
// module ownership on lookup or context failure so Close can retry unloading.
func prepareAfmoeVerifyModule(loaded driver.Module, run func(func() error) error, lookup func(string) (driver.Function, error), unload func(*driver.Module) error) (*afmoeVerifyModule, error) {
	m := &afmoeVerifyModule{mod: loaded, run: run}
	err := run(func() error {
		var err error
		m, err = lookupAfmoeVerifyModule(loaded, lookup, unload)
		return err
	})
	if m != nil {
		m.run = run
	}
	if err != nil {
		return m, fmt.Errorf("initialize afmoe verify functions: %w", err)
	}
	return m, nil
}

func lookupAfmoeVerifyModule(loaded driver.Module, lookup func(string) (driver.Function, error), unload func(*driver.Module) error) (*afmoeVerifyModule, error) {
	m := &afmoeVerifyModule{mod: loaded}
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"afmoe_attention_verify_mqa", &m.verifyMQA},
		{"afmoe_kv_rollback_clear", &m.kvRollbackClear},
		{"afmoe_tap_hidden_concat", &m.tapHiddenConcat},
	} {
		var err error
		if *entry.dst, err = lookup(entry.name); err == nil && *entry.dst == 0 {
			err = fmt.Errorf("zero function")
		}
		if err != nil {
			err = fmt.Errorf("lookup afmoe verify kernel %s: %w", entry.name, err)
			if cerr := m.close(unload); cerr != nil {
				return m, errors.Join(err, fmt.Errorf("unload afmoe verify: %w", cerr))
			}
			return nil, err
		}
	}
	return m, nil
}

func (m *afmoeVerifyModule) Close() error { return m.close((*driver.Module).Close) }

func (m *afmoeVerifyModule) close(unload func(*driver.Module) error) error {
	if m == nil || m.mod == 0 {
		return nil
	}
	release := func() error {
		if err := unload(&m.mod); err != nil {
			return err
		}
		*m = afmoeVerifyModule{}
		return nil
	}
	if m.run != nil {
		return m.run(release)
	}
	return release()
}

// emitVerifyMQA launches afmoe_attention_verify_mqa over (s.Heads, tokens, 1)
// with one 32-thread warp per (tok_idx, q_head).
func (m *afmoeVerifyModule) emitVerifyMQA(q, keys, values, gate, out cudamem.Slice[float32], s afmoeAttentionShape, tokens, startPos, maxPos, window int, scale float32, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.verifyMQA == 0 || emit == nil {
		return fmt.Errorf("afmoe verify mqa: module or emitter unavailable")
	}
	if err := s.validate(); err != nil {
		return err
	}
	if s.HeadDim > 256 || tokens <= 0 || tokens > 65535 || startPos < 0 || maxPos <= 0 ||
		startPos > maxPos-tokens || window < 0 || window > math.MaxInt32 || !afmoeFinite(scale) || scale < 0 {
		return fmt.Errorf("afmoe verify mqa: invalid dimensions, positions or scale")
	}
	qWidth := s.Heads * s.HeadDim
	kvStride := s.KVHeads * s.HeadDim
	if q.Len() != tokens*qWidth || out.Len() != tokens*qWidth || keys.Len() != maxPos*kvStride || values.Len() != maxPos*kvStride ||
		q.Ptr() == 0 || keys.Ptr() == 0 || values.Ptr() == 0 || out.Ptr() == 0 {
		return fmt.Errorf("afmoe verify mqa: invalid query, cache or output buffer")
	}
	if gate.Ptr() != 0 && gate.Len() != tokens*qWidth {
		return fmt.Errorf("afmoe verify mqa: invalid gate buffer length %d, want %d", gate.Len(), tokens*qWidth)
	}
	if afmoeCoreOverlap(out.Ptr(), out.Len()*4, q.Ptr(), q.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), out.Len()*4, keys.Ptr(), keys.Len()*4) ||
		afmoeCoreOverlap(out.Ptr(), out.Len()*4, values.Ptr(), values.Len()*4) ||
		(gate.Ptr() != 0 && afmoeCoreOverlap(out.Ptr(), out.Len()*4, gate.Ptr(), gate.Len()*4)) {
		return fmt.Errorf("afmoe verify mqa: output overlaps input buffers")
	}
	if scale == 0 {
		scale = float32(1 / math.Sqrt(float64(s.HeadDim)))
	}
	return emit(cudalaunch.Kernel(m.verifyMQA).Grid(uint32(s.Heads), uint32(tokens), 1).Block(32, 1, 1),
		q, keys, values, gate, out,
		int32(tokens), int32(s.Heads), int32(s.KVHeads), int32(s.HeadDim),
		int32(startPos), int32(maxPos), int32(window), scale)
}

// emitKVRollbackClear launches afmoe_kv_rollback_clear to zero rejected KV rows
// [commitPos, draftEndPos) on device and update dPos[0] = commitPos.
func (m *afmoeVerifyModule) emitKVRollbackClear(keys, values cudamem.Slice[float32], dPos cudamem.Slice[int32], commitPos, draftEndPos, maxPos, kvStride int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.kvRollbackClear == 0 || emit == nil {
		return fmt.Errorf("afmoe kv rollback: module or emitter unavailable")
	}
	if commitPos < 0 || draftEndPos < commitPos || maxPos <= 0 || draftEndPos > maxPos || kvStride <= 0 || maxPos > math.MaxInt32/kvStride {
		return fmt.Errorf("afmoe kv rollback: invalid positions [%d, %d) or maxPos=%d kvStride=%d", commitPos, draftEndPos, maxPos, kvStride)
	}
	wantLen := maxPos * kvStride
	if keys.Ptr() == 0 || values.Ptr() == 0 || keys.Len() != wantLen || values.Len() != wantLen ||
		afmoeCoreOverlap(keys.Ptr(), wantLen*4, values.Ptr(), wantLen*4) {
		return fmt.Errorf("afmoe kv rollback: invalid or overlapping K/V cache buffers")
	}
	if dPos.Ptr() != 0 {
		if dPos.Len() != 1 || afmoeCoreOverlap(keys.Ptr(), wantLen*4, dPos.Ptr(), 4) || afmoeCoreOverlap(values.Ptr(), wantLen*4, dPos.Ptr(), 4) {
			return fmt.Errorf("afmoe kv rollback: invalid or overlapping d_pos buffer")
		}
	}
	total := (draftEndPos - commitPos) * kvStride
	blocks := uint32(1)
	if total > 0 {
		blocks = uint32(min((total+255)/256, 1024))
	}
	return emit(cudalaunch.Kernel(m.kvRollbackClear).Grid(blocks, 1, 1).Block(256, 1, 1),
		keys, values, dPos, int32(commitPos), int32(draftEndPos), int32(maxPos), int32(kvStride))
}

// emitTapHiddenConcat launches afmoe_tap_hidden_concat to copy x[tokens, hiddenSize]
// into tapOut[tokens, numTaps*hiddenSize] at column offset tapSlot*hiddenSize.
func (m *afmoeVerifyModule) emitTapHiddenConcat(x, tapOut cudamem.Slice[float32], tokens, hiddenSize, tapSlot, numTaps int, emit afmoeKernelEmitter) error {
	if m == nil || m.mod == 0 || m.tapHiddenConcat == 0 || emit == nil {
		return fmt.Errorf("afmoe tap hidden concat: module or emitter unavailable")
	}
	if tokens <= 0 || hiddenSize <= 0 || numTaps <= 0 || tapSlot < 0 || tapSlot >= numTaps ||
		tokens > math.MaxInt32/(numTaps*hiddenSize) {
		return fmt.Errorf("afmoe tap hidden concat: invalid dimensions tokens=%d hidden=%d slot=%d/%d",
			tokens, hiddenSize, tapSlot, numTaps)
	}
	inLen := tokens * hiddenSize
	outLen := tokens * numTaps * hiddenSize
	if x.Ptr() == 0 || tapOut.Ptr() == 0 || x.Len() != inLen || tapOut.Len() != outLen ||
		afmoeCoreOverlap(x.Ptr(), inLen*4, tapOut.Ptr(), outLen*4) {
		return fmt.Errorf("afmoe tap hidden concat: invalid or overlapping buffers")
	}
	blocks := uint32(min((inLen+255)/256, 1024))
	return emit(cudalaunch.Kernel(m.tapHiddenConcat).Grid(blocks, 1, 1).Block(256, 1, 1),
		x, tapOut, int32(tokens), int32(hiddenSize), int32(tapSlot), int32(numTaps))
}

// AfmoeVerifyLayerInput holds one layer's M-token verify activations on CPU.
type AfmoeVerifyLayerInput struct {
	Q                  []float32
	K                  []float32
	V                  []float32
	Gate               []float32
	PreFinalNormHidden []float32
	FinalNormApplied   bool
}

// AfmoeVerifySession coordinates multi-query verify attention, speculative KV
// cache staging/commit/rollback, and pre-final-norm hidden-state taps at layers
// 37-39 (or [L-3, L-2, L-1]) for D-Spark speculative decoding.
type AfmoeVerifySession struct {
	NumHiddenLayers  int
	HiddenSize       int
	Shape            afmoeAttentionShape
	SlidingWindow    int
	LayerTypes       []string
	MaxSeqLen        int
	KV               *AfmoeKVVerifyBuffer
	Taps             *AfmoeHiddenStateTap
	Mod              *afmoeVerifyModule
	LastVerifyTokens int
}

// NewAfmoeVerifySession constructs an AfmoeVerifySession for a model with
// numHiddenLayers layers. If customTaps is nil, DefaultAfmoeTapLayers is used.
func NewAfmoeVerifySession(numHiddenLayers, hiddenSize int, shape afmoeAttentionShape, slidingWindow, maxSeqLen, maxVerifyTokens int, layerTypes []string, customTaps *[3]int) (*AfmoeVerifySession, error) {
	if err := shape.validate(); err != nil {
		return nil, err
	}
	if slidingWindow <= 0 || len(layerTypes) != numHiddenLayers {
		return nil, fmt.Errorf("afmoe verify session: invalid slidingWindow=%d or layerTypes len=%d (want %d)",
			slidingWindow, len(layerTypes), numHiddenLayers)
	}
	for i, kind := range layerTypes {
		if kind != "sliding_attention" && kind != "full_attention" {
			return nil, fmt.Errorf("afmoe verify session: unsupported layer %d type %q", i, kind)
		}
	}
	kv, err := NewAfmoeKVVerifyBuffer(numHiddenLayers, maxSeqLen, shape.KVHeads, shape.HeadDim)
	if err != nil {
		return nil, err
	}
	taps, err := NewAfmoeHiddenStateTap(numHiddenLayers, hiddenSize, maxVerifyTokens, customTaps)
	if err != nil {
		return nil, err
	}
	return &AfmoeVerifySession{
		NumHiddenLayers: numHiddenLayers,
		HiddenSize:      hiddenSize,
		Shape:           shape,
		SlidingWindow:   slidingWindow,
		LayerTypes:      append([]string(nil), layerTypes...),
		MaxSeqLen:       maxSeqLen,
		KV:              kv,
		Taps:            taps,
	}, nil
}

// LayerWindow returns SlidingWindow for sliding_attention layers and 0 for
// full_attention layers.
func (s *AfmoeVerifySession) LayerWindow(layer int) (int, error) {
	if s == nil || layer < 0 || layer >= len(s.LayerTypes) {
		return 0, fmt.Errorf("afmoe verify session: invalid layer %d", layer)
	}
	if s.LayerTypes[layer] == "sliding_attention" {
		return s.SlidingWindow, nil
	}
	return 0, nil
}

// VerifyStepCPU stages K/V for tokens draft tokens at [CommittedPos, CommittedPos+tokens),
// computes multi-query gated attention across all layers in parallel, and
// captures the pre-final-norm hidden states at the 3 configured tap layers.
func (s *AfmoeVerifySession) VerifyStepCPU(tokens int, layers []AfmoeVerifyLayerInput) ([][]float32, error) {
	if s == nil || s.KV == nil || s.Taps == nil {
		return nil, fmt.Errorf("afmoe verify session: session unavailable")
	}
	if tokens <= 0 || len(layers) != s.NumHiddenLayers {
		return nil, fmt.Errorf("afmoe verify session: invalid tokens=%d or layers=%d (want %d)",
			tokens, len(layers), s.NumHiddenLayers)
	}
	if err := s.Taps.Reset(); err != nil {
		return nil, err
	}
	startPos := s.KV.CommittedPos
	outputs := make([][]float32, s.NumHiddenLayers)
	for l := 0; l < s.NumHiddenLayers; l++ {
		in := layers[l]
		if err := s.KV.StageKV(l, startPos, tokens, in.K, in.V); err != nil {
			return nil, fmt.Errorf("layer %d stage kv: %w", l, err)
		}
		window, err := s.LayerWindow(l)
		if err != nil {
			return nil, err
		}
		attnOut, err := AfmoeAttentionVerifyMQACPU(
			in.Q, s.KV.Keys[l], s.KV.Values[l], in.Gate,
			s.Shape, tokens, startPos, window,
		)
		if err != nil {
			return nil, fmt.Errorf("layer %d verify mqa: %w", l, err)
		}
		outputs[l] = attnOut
		if _, isTap := s.Taps.IsTapLayer(l); isTap {
			if err := s.Taps.CaptureLayerBeforeFinalNorm(l, in.PreFinalNormHidden, tokens, in.FinalNormApplied); err != nil {
				return nil, fmt.Errorf("layer %d capture tap: %w", l, err)
			}
		}
	}
	s.LastVerifyTokens = tokens
	return outputs, nil
}

// VerifyStepGPU emits the single-launch multi-token GQA kernel for layer over
// tokens starting at CommittedPos and, if layer is one of the 3 tap layers,
// emits afmoe_tap_hidden_concat into tapOut before model.norm.
func (s *AfmoeVerifySession) VerifyStepGPU(tokens, layer int, q, keys, values, gate, out, layerHidden, tapOut cudamem.Slice[float32], finalNormApplied bool, emit afmoeKernelEmitter) error {
	if s == nil || s.Mod == nil || s.KV == nil || s.Taps == nil {
		return fmt.Errorf("afmoe verify session gpu: session or module unavailable")
	}
	window, err := s.LayerWindow(layer)
	if err != nil {
		return err
	}
	startPos := s.KV.CommittedPos
	if err := s.Mod.emitVerifyMQA(q, keys, values, gate, out, s.Shape, tokens, startPos, s.MaxSeqLen, window, 0, emit); err != nil {
		return err
	}
	if slot, isTap := s.Taps.IsTapLayer(layer); isTap {
		if err := ValidateAfmoeTapLayers(s.NumHiddenLayers, s.Taps.TapLayers(), !finalNormApplied); err != nil {
			return err
		}
		if err := s.Mod.emitTapHiddenConcat(layerHidden, tapOut, tokens, s.HiddenSize, slot, afmoeVerifyTapSlots, emit); err != nil {
			return err
		}
	}
	s.LastVerifyTokens = tokens
	return nil
}

// CommitAcceptedKV commits accepted speculative tokens (rolling back any
// rejected tail when accepted < LastVerifyTokens) and returns the last accepted
// token's [3 * HiddenSize] pre-norm tap vector for the next D-Spark draft step.
func (s *AfmoeVerifySession) CommitAcceptedKV(accepted int) ([]float32, error) {
	if s == nil || s.KV == nil || s.Taps == nil {
		return nil, fmt.Errorf("afmoe verify session: session unavailable")
	}
	draftCount := s.LastVerifyTokens
	if draftCount <= 0 {
		return nil, fmt.Errorf("afmoe verify session: no verify step staged")
	}
	if accepted < 1 || accepted > draftCount {
		return nil, fmt.Errorf("afmoe verify session: invalid accepted count %d for draftCount %d", accepted, draftCount)
	}
	tapVec, err := s.Taps.SliceAcceptedTokenTap(accepted, draftCount)
	if err != nil {
		return nil, err
	}
	if accepted < draftCount {
		if _, err := s.KV.RollbackKV(accepted, draftCount); err != nil {
			return nil, err
		}
	} else {
		if _, err := s.KV.CommitKV(accepted); err != nil {
			return nil, err
		}
	}
	s.LastVerifyTokens = 0
	return tapVec, nil
}

// RollbackRejectedKV rolls back rejected KV positions [pos+accepted, pos+draftCount)
// across all layers (and on GPU if emit and DeviceKeys/DeviceValues are set),
// advances CommittedPos to pos+accepted, and returns the last accepted token's
// [3 * HiddenSize] pre-norm tap vector.
func (s *AfmoeVerifySession) RollbackRejectedKV(accepted, draftCount int) ([]float32, error) {
	if s == nil || s.KV == nil || s.Taps == nil {
		return nil, fmt.Errorf("afmoe verify session: session unavailable")
	}
	if draftCount <= 0 || accepted < 1 || accepted > draftCount {
		return nil, fmt.Errorf("afmoe verify session: invalid accepted=%d draftCount=%d", accepted, draftCount)
	}
	tapVec, err := s.Taps.SliceAcceptedTokenTap(accepted, draftCount)
	if err != nil {
		return nil, err
	}
	if _, err := s.KV.RollbackKV(accepted, draftCount); err != nil {
		return nil, err
	}
	s.LastVerifyTokens = 0
	return tapVec, nil
}

// EmitRollbackRejectedKVGPU emits afmoe_kv_rollback_clear across all layers configured
// in s.KV.DeviceKeys / s.KV.DeviceValues for [basePos+accepted, basePos+draftCount).
func (s *AfmoeVerifySession) EmitRollbackRejectedKVGPU(basePos, accepted, draftCount int, emit afmoeKernelEmitter) error {
	if s == nil || s.Mod == nil || s.KV == nil {
		return fmt.Errorf("afmoe verify session gpu rollback: session or module unavailable")
	}
	if basePos < 0 || draftCount < 1 || accepted < 1 || accepted > draftCount || basePos+draftCount > s.MaxSeqLen {
		return fmt.Errorf("afmoe verify session gpu rollback: invalid basePos=%d accepted=%d draftCount=%d", basePos, accepted, draftCount)
	}
	if len(s.KV.DeviceKeys) != s.NumHiddenLayers || len(s.KV.DeviceValues) != s.NumHiddenLayers {
		return fmt.Errorf("afmoe verify session gpu rollback: device KV slices not attached")
	}
	commitPos := basePos + accepted
	draftEndPos := basePos + draftCount
	kvStride := s.KV.KVStride()
	for l := 0; l < s.NumHiddenLayers; l++ {
		var dPos cudamem.Slice[int32]
		if l == s.NumHiddenLayers-1 {
			dPos = s.KV.DevicePos
		}
		if err := s.Mod.emitKVRollbackClear(s.KV.DeviceKeys[l], s.KV.DeviceValues[l], dPos, commitPos, draftEndPos, s.MaxSeqLen, kvStride, emit); err != nil {
			return fmt.Errorf("layer %d gpu kv rollback: %w", l, err)
		}
	}
	return nil
}
