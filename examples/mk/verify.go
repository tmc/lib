package main

import (
	_ "embed"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
)

//go:embed verify_kernels.cu
var verifyKernelsCUSource string

func init() {
	registerSubcommand("verify", runVerifyCmd)
}

const (
	// VerifyFlashTileKV is the fixed KV tile width (64 positions) used by
	// mk_flash_decode_tiled and AttendTiledOnlineSoftmax.
	VerifyFlashTileKV = 64

	// VerifyFlashSharedMemBytes is the fixed per-CTA shared memory footprint
	// (64 scores + 64 probs + 128 reduction floats = 256 * 4 = 1024 bytes).
	VerifyFlashSharedMemBytes = 1024
)

// VerifyKernelsCUSource returns the embedded CUDA C++ source for verify_kernels.cu.
func VerifyKernelsCUSource() string {
	return verifyKernelsCUSource
}

// VerifyKernelNames returns the exported CUDA C++ entrypoints in verify_kernels.cu.
func VerifyKernelNames() []string {
	return []string{
		"mk_flash_decode_tiled",
		"mk_kv_ring_write",
		"mk_kv_ring_rollback",
		"mk_attention_verify_mqa",
		"mk_tap_capture",
		"mk_drafter_fuse",
		"mk_drafter_step",
		"mk_spec_verify_accept",
		"mk_spec_fault_latch",
	}
}

// RingKVUndoEntry stores the overwritten circular ring state for a single
// speculative token write so rejected draft positions can be restored exactly.
type RingKVUndoEntry struct {
	SpecIdx    int       `json:"spec_idx"`
	LogicalPos int       `json:"logical_pos"`
	PhysSlot   int       `json:"phys_slot"`
	PrevPosTag int       `json:"prev_pos_tag"`
	PrevK      []float32 `json:"prev_k"`
	PrevV      []float32 `json:"prev_v"`
}

// SlidingRingKV is the host/reference circular sliding-window KV cache
// (`phys_slot = pos % WindowSize`) with a K-row speculative undo log and
// fixed-tile online-softmax FlashDecode attention.
type SlidingRingKV struct {
	WindowSize   int               `json:"window_size"`
	NumKVHeads   int               `json:"num_kv_heads"`
	HeadDim      int               `json:"head_dim"`
	K            []float32         `json:"-"`
	V            []float32         `json:"-"`
	SlotPosTag   []int             `json:"slot_pos_tag"`
	CommittedPos int               `json:"committed_pos"`
	UndoLog      []RingKVUndoEntry `json:"undo_log"`

	inSpecStep  bool
	specBasePos int
}

// NewSlidingRingKV allocates a circular sliding-window KV cache.
func NewSlidingRingKV(windowSize, numKVHeads, headDim int) (*SlidingRingKV, error) {
	if windowSize <= 0 {
		return nil, fmt.Errorf("sliding ring kv: windowSize (%d) must be > 0", windowSize)
	}
	if numKVHeads <= 0 || headDim <= 0 {
		return nil, fmt.Errorf("sliding ring kv: invalid heads (%d) or headDim (%d)", numKVHeads, headDim)
	}
	stride := numKVHeads * headDim
	tags := make([]int, windowSize)
	for i := range tags {
		tags[i] = -1
	}
	return &SlidingRingKV{
		WindowSize: windowSize,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		K:          make([]float32, windowSize*stride),
		V:          make([]float32, windowSize*stride),
		SlotPosTag: tags,
	}, nil
}

// WriteToken writes a single token's K and V vectors `[NumKVHeads * HeadDim]`
// at logical position `pos` into `physSlot = pos % WindowSize`. When a
// speculative step is active (`BeginSpecStep`), the previous occupant of
// `physSlot` is saved to `UndoLog` before overwriting.
func (r *SlidingRingKV) WriteToken(pos int, k, v []float32) error {
	if r == nil {
		return errors.New("sliding ring kv: nil receiver")
	}
	if pos < 0 {
		return fmt.Errorf("sliding ring kv: negative position %d", pos)
	}
	stride := r.NumKVHeads * r.HeadDim
	if len(k) != stride || len(v) != stride {
		return fmt.Errorf("sliding ring kv: k/v len (%d, %d) != expected stride %d", len(k), len(v), stride)
	}
	physSlot := pos % r.WindowSize
	offset := physSlot * stride

	if r.inSpecStep {
		prevK := make([]float32, stride)
		prevV := make([]float32, stride)
		copy(prevK, r.K[offset:offset+stride])
		copy(prevV, r.V[offset:offset+stride])
		r.UndoLog = append(r.UndoLog, RingKVUndoEntry{
			SpecIdx:    len(r.UndoLog),
			LogicalPos: pos,
			PhysSlot:   physSlot,
			PrevPosTag: r.SlotPosTag[physSlot],
			PrevK:      prevK,
			PrevV:      prevV,
		})
	}

	copy(r.K[offset:offset+stride], k)
	copy(r.V[offset:offset+stride], v)
	r.SlotPosTag[physSlot] = pos

	if !r.inSpecStep && pos+1 > r.CommittedPos {
		r.CommittedPos = pos + 1
	}
	return nil
}

// BeginSpecStep starts a transactional speculative verification step at the
// current `CommittedPos`, clearing the undo log.
func (r *SlidingRingKV) BeginSpecStep() {
	r.UndoLog = r.UndoLog[:0]
	r.inSpecStep = true
	r.specBasePos = r.CommittedPos
}

// RollbackSpecStep restores overwritten circular ring slots for all rejected
// speculative tokens beyond `acceptedCount` (keeping `0 .. acceptedCount`,
// i.e. the root verify token plus `acceptedCount` accepted draft tokens).
// Restoration proceeds in reverse order so overlapping wrap-arounds within the
// same step unwind cleanly.
func (r *SlidingRingKV) RollbackSpecStep(acceptedCount int) error {
	if r == nil {
		return errors.New("sliding ring kv: nil receiver")
	}
	if !r.inSpecStep {
		return errors.New("sliding ring kv: RollbackSpecStep called without active speculative step")
	}
	if acceptedCount < -1 {
		return fmt.Errorf("sliding ring kv: invalid acceptedCount %d", acceptedCount)
	}
	keepCount := acceptedCount + 1
	if keepCount > len(r.UndoLog) {
		return fmt.Errorf("sliding ring kv: keepCount %d exceeds speculative writes %d", keepCount, len(r.UndoLog))
	}

	stride := r.NumKVHeads * r.HeadDim
	for idx := len(r.UndoLog) - 1; idx >= keepCount; idx-- {
		entry := r.UndoLog[idx]
		offset := entry.PhysSlot * stride
		copy(r.K[offset:offset+stride], entry.PrevK)
		copy(r.V[offset:offset+stride], entry.PrevV)
		r.SlotPosTag[entry.PhysSlot] = entry.PrevPosTag
	}
	r.UndoLog = r.UndoLog[:keepCount]
	return nil
}

// CommitSpecStep finalizes a speculative verification step with `acceptedCount`
// accepted draft tokens, rolling back any un-reverted rejected tail first and
// advancing `CommittedPos` by `acceptedCount + 1`.
func (r *SlidingRingKV) CommitSpecStep(acceptedCount int) error {
	if r == nil {
		return errors.New("sliding ring kv: nil receiver")
	}
	if !r.inSpecStep {
		return errors.New("sliding ring kv: CommitSpecStep called without active speculative step")
	}
	if acceptedCount < 0 {
		return fmt.Errorf("sliding ring kv: negative acceptedCount %d", acceptedCount)
	}
	keepCount := acceptedCount + 1
	if keepCount < len(r.UndoLog) {
		if err := r.RollbackSpecStep(acceptedCount); err != nil {
			return err
		}
	}
	r.CommittedPos = r.specBasePos + keepCount
	r.UndoLog = r.UndoLog[:0]
	r.inSpecStep = false
	return nil
}

// ReadSlot returns a copy of the K and V vectors and logical position tag at `physSlot`.
func (r *SlidingRingKV) ReadSlot(physSlot int) (posTag int, k, v []float32, err error) {
	if r == nil {
		return -1, nil, nil, errors.New("sliding ring kv: nil receiver")
	}
	if physSlot < 0 || physSlot >= r.WindowSize {
		return -1, nil, nil, fmt.Errorf("sliding ring kv: physSlot %d out of range [0, %d)", physSlot, r.WindowSize)
	}
	stride := r.NumKVHeads * r.HeadDim
	offset := physSlot * stride
	kOut := make([]float32, stride)
	vOut := make([]float32, stride)
	copy(kOut, r.K[offset:offset+stride])
	copy(vOut, r.V[offset:offset+stride])
	return r.SlotPosTag[physSlot], kOut, vOut, nil
}

// AttendTiledOnlineSoftmax computes single-query GQA/MQA attention at logical
// position `queryPos` over the active sliding window
// `[max(0, queryPos - WindowSize + 1) .. queryPos]` using a fixed 64-position
// online-softmax tile (`mk_flash_decode_tiled`).
func (r *SlidingRingKV) AttendTiledOnlineSoftmax(q []float32, queryPos int, scale float32) ([]float32, error) {
	if r == nil {
		return nil, errors.New("sliding ring kv: nil receiver")
	}
	if queryPos < 0 {
		return nil, fmt.Errorf("sliding ring kv: negative queryPos %d", queryPos)
	}
	if len(q) == 0 || len(q)%r.HeadDim != 0 {
		return nil, fmt.Errorf("sliding ring kv: query length %d is not a positive multiple of headDim %d", len(q), r.HeadDim)
	}
	numQHeads := len(q) / r.HeadDim
	if numQHeads%r.NumKVHeads != 0 {
		return nil, fmt.Errorf("sliding ring kv: numQHeads %d not divisible by numKVHeads %d", numQHeads, r.NumKVHeads)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(r.HeadDim)))
	}

	gqaRatio := numQHeads / r.NumKVHeads
	seqLen := queryPos + 1
	startPos := 0
	if seqLen > r.WindowSize {
		startPos = seqLen - r.WindowSize
	}

	out := make([]float32, len(q))
	var tileScores [VerifyFlashTileKV]float32
	var tileProbs [VerifyFlashTileKV]float32

	for qh := 0; qh < numQHeads; qh++ {
		kvHead := qh / gqaRatio
		qVec := q[qh*r.HeadDim : (qh+1)*r.HeadDim]
		acc := out[qh*r.HeadDim : (qh+1)*r.HeadDim]

		runningMax := float32(-math.MaxFloat32)
		var runningSum float32

		for tileBase := startPos; tileBase < seqLen; tileBase += VerifyFlashTileKV {
			tileCount := seqLen - tileBase
			if tileCount > VerifyFlashTileKV {
				tileCount = VerifyFlashTileKV
			}

			tileMax := float32(-math.MaxFloat32)
			for t := 0; t < tileCount; t++ {
				logicalPos := tileBase + t
				physSlot := logicalPos % r.WindowSize
				kBase := (physSlot*r.NumKVHeads + kvHead) * r.HeadDim
				kVec := r.K[kBase : kBase+r.HeadDim]

				var dot float32
				for d := 0; d < r.HeadDim; d++ {
					dot += qVec[d] * kVec[d]
				}
				score := dot * scale
				tileScores[t] = score
				if score > tileMax {
					tileMax = score
				}
			}

			newMax := runningMax
			if tileMax > newMax {
				newMax = tileMax
			}
			var rescaleOld float32
			if runningMax > -math.MaxFloat32/2 {
				rescaleOld = float32(math.Exp(float64(runningMax - newMax)))
			}

			var tileSum float32
			for t := 0; t < tileCount; t++ {
				p := float32(math.Exp(float64(tileScores[t] - newMax)))
				tileProbs[t] = p
				tileSum += p
			}

			for d := 0; d < r.HeadDim; d++ {
				acc[d] *= rescaleOld
			}
			for t := 0; t < tileCount; t++ {
				prob := tileProbs[t]
				logicalPos := tileBase + t
				physSlot := logicalPos % r.WindowSize
				vBase := (physSlot*r.NumKVHeads + kvHead) * r.HeadDim
				vVec := r.V[vBase : vBase+r.HeadDim]
				for d := 0; d < r.HeadDim; d++ {
					acc[d] += prob * vVec[d]
				}
			}

			runningSum = runningSum*rescaleOld + tileSum
			runningMax = newMax
		}

		if runningSum > 0 {
			inv := 1.0 / runningSum
			for d := 0; d < r.HeadDim; d++ {
				acc[d] *= inv
			}
		}
	}

	return out, nil
}

// AttendTwoPassReference computes standard two-pass FP64/FP32 softmax attention
// over the active window `[max(0, queryPos - WindowSize + 1) .. queryPos]` as a
// numerical reference for `AttendTiledOnlineSoftmax`.
func (r *SlidingRingKV) AttendTwoPassReference(q []float32, queryPos int, scale float32) ([]float32, error) {
	if r == nil {
		return nil, errors.New("sliding ring kv: nil receiver")
	}
	if queryPos < 0 {
		return nil, fmt.Errorf("sliding ring kv: negative queryPos %d", queryPos)
	}
	if len(q) == 0 || len(q)%r.HeadDim != 0 {
		return nil, fmt.Errorf("sliding ring kv: query length %d not divisible by headDim %d", len(q), r.HeadDim)
	}
	numQHeads := len(q) / r.HeadDim
	if numQHeads%r.NumKVHeads != 0 {
		return nil, fmt.Errorf("sliding ring kv: numQHeads %d not divisible by numKVHeads %d", numQHeads, r.NumKVHeads)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(r.HeadDim)))
	}

	gqaRatio := numQHeads / r.NumKVHeads
	seqLen := queryPos + 1
	startPos := 0
	if seqLen > r.WindowSize {
		startPos = seqLen - r.WindowSize
	}
	activeLen := seqLen - startPos
	scores := make([]float64, activeLen)
	out := make([]float32, len(q))

	for qh := 0; qh < numQHeads; qh++ {
		kvHead := qh / gqaRatio
		qVec := q[qh*r.HeadDim : (qh+1)*r.HeadDim]
		acc := make([]float64, r.HeadDim)

		maxScore := -math.MaxFloat64
		for i := 0; i < activeLen; i++ {
			logicalPos := startPos + i
			physSlot := logicalPos % r.WindowSize
			kBase := (physSlot*r.NumKVHeads + kvHead) * r.HeadDim
			kVec := r.K[kBase : kBase+r.HeadDim]

			var dot float64
			for d := 0; d < r.HeadDim; d++ {
				dot += float64(qVec[d]) * float64(kVec[d])
			}
			s := dot * float64(scale)
			scores[i] = s
			if s > maxScore {
				maxScore = s
			}
		}

		var sumExp float64
		for i := 0; i < activeLen; i++ {
			w := math.Exp(scores[i] - maxScore)
			scores[i] = w
			sumExp += w
		}

		for i := 0; i < activeLen; i++ {
			w := scores[i] / sumExp
			logicalPos := startPos + i
			physSlot := logicalPos % r.WindowSize
			vBase := (physSlot*r.NumKVHeads + kvHead) * r.HeadDim
			vVec := r.V[vBase : vBase+r.HeadDim]
			for d := 0; d < r.HeadDim; d++ {
				acc[d] += w * float64(vVec[d])
			}
		}

		outSlice := out[qh*r.HeadDim : (qh+1)*r.HeadDim]
		for d := 0; d < r.HeadDim; d++ {
			outSlice[d] = float32(acc[d])
		}
	}

	return out, nil
}

// FullVerifyKV is a transactional full-attention KV cache supporting
// speculative multi-token append, commit, rollback, and M = K + 1 parallel
// Multi-Query / GQA verification attention with causal or tree-speculative masks.
type FullVerifyKV struct {
	MaxSeqLen    int       `json:"max_seq_len"`
	NumKVHeads   int       `json:"num_kv_heads"`
	HeadDim      int       `json:"head_dim"`
	K            []float32 `json:"-"`
	V            []float32 `json:"-"`
	CommittedLen int       `json:"committed_len"`
	SpecLen      int       `json:"spec_len"`
}

// NewFullVerifyKV allocates a transactional full-attention KV cache.
func NewFullVerifyKV(maxSeqLen, numKVHeads, headDim int) (*FullVerifyKV, error) {
	if maxSeqLen <= 0 || numKVHeads <= 0 || headDim <= 0 {
		return nil, fmt.Errorf("full verify kv: invalid dimensions maxSeqLen=%d heads=%d headDim=%d", maxSeqLen, numKVHeads, headDim)
	}
	stride := numKVHeads * headDim
	return &FullVerifyKV{
		MaxSeqLen:  maxSeqLen,
		NumKVHeads: numKVHeads,
		HeadDim:    headDim,
		K:          make([]float32, maxSeqLen*stride),
		V:          make([]float32, maxSeqLen*stride),
	}, nil
}

// WriteCommittedToken writes a single committed token at `pos` (`0 <= pos < MaxSeqLen`).
func (f *FullVerifyKV) WriteCommittedToken(pos int, k, v []float32) error {
	if f == nil {
		return errors.New("full verify kv: nil receiver")
	}
	if pos < 0 || pos >= f.MaxSeqLen {
		return fmt.Errorf("full verify kv: pos %d out of range [0, %d)", pos, f.MaxSeqLen)
	}
	stride := f.NumKVHeads * f.HeadDim
	if len(k) != stride || len(v) != stride {
		return fmt.Errorf("full verify kv: k/v len (%d, %d) != stride %d", len(k), len(v), stride)
	}
	offset := pos * stride
	copy(f.K[offset:offset+stride], k)
	copy(f.V[offset:offset+stride], v)
	if pos+1 > f.CommittedLen {
		f.CommittedLen = pos + 1
	}
	return nil
}

// AppendSpecTokens appends `numTokens` ($M = K+1$) speculative KV rows starting
// at `CommittedLen`.
func (f *FullVerifyKV) AppendSpecTokens(k, v []float32, numTokens int) error {
	if f == nil {
		return errors.New("full verify kv: nil receiver")
	}
	if numTokens <= 0 {
		return fmt.Errorf("full verify kv: numTokens (%d) must be > 0", numTokens)
	}
	stride := f.NumKVHeads * f.HeadDim
	want := numTokens * stride
	if len(k) != want || len(v) != want {
		return fmt.Errorf("full verify kv: k/v len (%d, %d) != expected %d", len(k), len(v), want)
	}
	if f.CommittedLen+numTokens > f.MaxSeqLen {
		return fmt.Errorf("full verify kv: CommittedLen(%d)+numTokens(%d) exceeds MaxSeqLen(%d)", f.CommittedLen, numTokens, f.MaxSeqLen)
	}
	offset := f.CommittedLen * stride
	copy(f.K[offset:offset+want], k)
	copy(f.V[offset:offset+want], v)
	f.SpecLen = numTokens
	return nil
}

// Rollback discards rejected speculative tokens beyond `acceptedCount` (keeping
// `acceptedCount + 1` tokens in the speculative region `[0 .. acceptedCount]`),
// zeroing the rejected KV tail so stale speculative values cannot leak.
func (f *FullVerifyKV) Rollback(acceptedCount int) error {
	if f == nil {
		return errors.New("full verify kv: nil receiver")
	}
	if acceptedCount < -1 {
		return fmt.Errorf("full verify kv: invalid acceptedCount %d", acceptedCount)
	}
	keepCount := acceptedCount + 1
	if keepCount > f.SpecLen {
		return fmt.Errorf("full verify kv: keepCount %d exceeds SpecLen %d", keepCount, f.SpecLen)
	}
	stride := f.NumKVHeads * f.HeadDim
	clearStart := (f.CommittedLen + keepCount) * stride
	clearEnd := (f.CommittedLen + f.SpecLen) * stride
	for i := clearStart; i < clearEnd; i++ {
		f.K[i] = 0
		f.V[i] = 0
	}
	f.SpecLen = keepCount
	return nil
}

// Commit finalizes a speculative verification step with `acceptedCount` accepted
// draft tokens, rolling back any rejected tail beyond `acceptedCount + 1` and
// advancing `CommittedLen` by `acceptedCount + 1`.
func (f *FullVerifyKV) Commit(acceptedCount int) error {
	if f == nil {
		return errors.New("full verify kv: nil receiver")
	}
	if acceptedCount < 0 {
		return fmt.Errorf("full verify kv: negative acceptedCount %d", acceptedCount)
	}
	keepCount := acceptedCount + 1
	if keepCount > f.SpecLen {
		return fmt.Errorf("full verify kv: keepCount %d exceeds SpecLen %d", keepCount, f.SpecLen)
	}
	if keepCount < f.SpecLen {
		if err := f.Rollback(acceptedCount); err != nil {
			return err
		}
	}
	f.CommittedLen += keepCount
	f.SpecLen = 0
	return nil
}

// AttendVerifyMQA evaluates M = `numVerify` query tokens in parallel against
// `[0 .. basePos + numVerify - 1]`.
// When `treeMask` is nil or empty, standard causal masking (`k_pos <= basePos + q_idx`)
// is used. When `treeMask` is provided (`len(treeMask) == numVerify`), position
// `k_pos >= basePos` (`k_tree_idx = k_pos - basePos`) is attended iff
// `((treeMask[q_idx] >> k_tree_idx) & 1) != 0`.
func (f *FullVerifyKV) AttendVerifyMQA(q []float32, basePos, numVerify int, treeMask []uint16, scale float32) ([]float32, error) {
	if f == nil {
		return nil, errors.New("full verify kv: nil receiver")
	}
	if basePos < 0 || numVerify <= 0 || basePos+numVerify > f.MaxSeqLen {
		return nil, fmt.Errorf("full verify kv: invalid basePos=%d numVerify=%d (maxSeqLen=%d)", basePos, numVerify, f.MaxSeqLen)
	}
	if len(q) == 0 || len(q)%(numVerify*f.HeadDim) != 0 {
		return nil, fmt.Errorf("full verify kv: query length %d not divisible by numVerify(%d)*headDim(%d)", len(q), numVerify, f.HeadDim)
	}
	numQHeads := len(q) / (numVerify * f.HeadDim)
	if numQHeads%f.NumKVHeads != 0 {
		return nil, fmt.Errorf("full verify kv: numQHeads %d not divisible by numKVHeads %d", numQHeads, f.NumKVHeads)
	}
	if len(treeMask) != 0 && len(treeMask) != numVerify {
		return nil, fmt.Errorf("full verify kv: treeMask length %d != numVerify %d", len(treeMask), numVerify)
	}
	if scale <= 0 {
		scale = float32(1.0 / math.Sqrt(float64(f.HeadDim)))
	}

	gqaRatio := numQHeads / f.NumKVHeads
	totalLen := basePos + numVerify
	out := make([]float32, len(q))

	var tileScores [VerifyFlashTileKV]float32
	var tileProbs [VerifyFlashTileKV]float32

	for qIdx := 0; qIdx < numVerify; qIdx++ {
		queryLogicalPos := basePos + qIdx
		var maskBits uint16
		if len(treeMask) == numVerify {
			maskBits = treeMask[qIdx]
		}

		for qh := 0; qh < numQHeads; qh++ {
			kvHead := qh / gqaRatio
			qOffset := (qIdx*numQHeads + qh) * f.HeadDim
			qVec := q[qOffset : qOffset+f.HeadDim]
			acc := out[qOffset : qOffset+f.HeadDim]

			runningMax := float32(-math.MaxFloat32)
			var runningSum float32

			for tileBase := 0; tileBase < totalLen; tileBase += VerifyFlashTileKV {
				tileCount := totalLen - tileBase
				if tileCount > VerifyFlashTileKV {
					tileCount = VerifyFlashTileKV
				}

				tileMax := float32(-math.MaxFloat32)
				for t := 0; t < tileCount; t++ {
					kPos := tileBase + t
					allowed := false
					if kPos < basePos {
						allowed = true
					} else {
						kTreeIdx := kPos - basePos
						if len(treeMask) == numVerify {
							allowed = ((maskBits >> uint(kTreeIdx)) & 1) != 0
						} else {
							allowed = kPos <= queryLogicalPos
						}
					}
					if !allowed {
						tileScores[t] = float32(-math.MaxFloat32)
						continue
					}

					kBase := (kPos*f.NumKVHeads + kvHead) * f.HeadDim
					kVec := f.K[kBase : kBase+f.HeadDim]
					var dot float32
					for d := 0; d < f.HeadDim; d++ {
						dot += qVec[d] * kVec[d]
					}
					score := dot * scale
					tileScores[t] = score
					if score > tileMax {
						tileMax = score
					}
				}

				newMax := runningMax
				if tileMax > newMax {
					newMax = tileMax
				}
				var rescaleOld float32
				if runningMax > -math.MaxFloat32/2 && newMax > -math.MaxFloat32/2 {
					rescaleOld = float32(math.Exp(float64(runningMax - newMax)))
				}

				var tileSum float32
				for t := 0; t < tileCount; t++ {
					s := tileScores[t]
					if s <= -math.MaxFloat32/2 || newMax <= -math.MaxFloat32/2 {
						tileProbs[t] = 0
						continue
					}
					p := float32(math.Exp(float64(s - newMax)))
					tileProbs[t] = p
					tileSum += p
				}

				for d := 0; d < f.HeadDim; d++ {
					acc[d] *= rescaleOld
				}
				for t := 0; t < tileCount; t++ {
					prob := tileProbs[t]
					if prob == 0 {
						continue
					}
					kPos := tileBase + t
					vBase := (kPos*f.NumKVHeads + kvHead) * f.HeadDim
					vVec := f.V[vBase : vBase+f.HeadDim]
					for d := 0; d < f.HeadDim; d++ {
						acc[d] += prob * vVec[d]
					}
				}

				runningSum = runningSum*rescaleOld + tileSum
				runningMax = newMax
			}

			if runningSum > 0 {
				inv := 1.0 / runningSum
				for d := 0; d < f.HeadDim; d++ {
					acc[d] *= inv
				}
			}
		}
	}

	return out, nil
}

// TapCollector captures pre-final-norm hidden states at configurable tap layer
// indices (defaulting to `[N-3, N-2, N-1]`) across all M = K + 1 verification rows.
type TapCollector struct {
	NumLayers       int       `json:"num_layers"`
	TapLayers       []int     `json:"tap_layers"`
	HiddenDim       int       `json:"hidden_dim"`
	MaxVerifyTokens int       `json:"max_verify_tokens"`
	Buffer          []float32 `json:"-"` // [MaxVerifyTokens, len(TapLayers), HiddenDim]
}

// NewTapCollector constructs a multi-layer hidden-state tap buffer. When
// `tapLayers` is empty, it defaults to the last up-to-3 layers `[N-3, N-2, N-1]`.
func NewTapCollector(numLayers, hiddenDim, maxVerifyTokens int, tapLayers []int) (*TapCollector, error) {
	if numLayers <= 0 || hiddenDim <= 0 || maxVerifyTokens <= 0 {
		return nil, fmt.Errorf("tap collector: invalid numLayers=%d hiddenDim=%d maxVerifyTokens=%d", numLayers, hiddenDim, maxVerifyTokens)
	}
	resolved := make([]int, len(tapLayers))
	copy(resolved, tapLayers)
	if len(resolved) == 0 {
		start := numLayers - 3
		if start < 0 {
			start = 0
		}
		for l := start; l < numLayers; l++ {
			resolved = append(resolved, l)
		}
	}
	for _, l := range resolved {
		if l < 0 || l >= numLayers {
			return nil, fmt.Errorf("tap collector: tap layer %d out of range [0, %d)", l, numLayers)
		}
	}
	return &TapCollector{
		NumLayers:       numLayers,
		TapLayers:       resolved,
		HiddenDim:       hiddenDim,
		MaxVerifyTokens: maxVerifyTokens,
		Buffer:          make([]float32, maxVerifyTokens*len(resolved)*hiddenDim),
	}, nil
}

// CaptureLayer records `hidden` (`[numTokens * HiddenDim]`) if `layerIdx` is a
// configured tap layer (`mk_tap_capture`). Returns true if captured.
func (tc *TapCollector) CaptureLayer(layerIdx, numTokens int, hidden []float32) (bool, error) {
	if tc == nil {
		return false, errors.New("tap collector: nil receiver")
	}
	if numTokens <= 0 || numTokens > tc.MaxVerifyTokens {
		return false, fmt.Errorf("tap collector: numTokens %d out of range [1, %d]", numTokens, tc.MaxVerifyTokens)
	}
	if len(hidden) != numTokens*tc.HiddenDim {
		return false, fmt.Errorf("tap collector: hidden length %d != numTokens(%d)*hiddenDim(%d)", len(hidden), numTokens, tc.HiddenDim)
	}
	tapSlot := -1
	for i, l := range tc.TapLayers {
		if l == layerIdx {
			tapSlot = i
			break
		}
	}
	if tapSlot < 0 {
		return false, nil
	}

	numTaps := len(tc.TapLayers)
	for tok := 0; tok < numTokens; tok++ {
		src := hidden[tok*tc.HiddenDim : (tok+1)*tc.HiddenDim]
		dstOffset := (tok*numTaps + tapSlot) * tc.HiddenDim
		copy(tc.Buffer[dstOffset:dstOffset+tc.HiddenDim], src)
	}
	return true, nil
}

// SelectRow extracts the concatenated tap vector `[len(TapLayers) * HiddenDim]`
// for verification row `rowIdx` (typically `acceptedCount`).
func (tc *TapCollector) SelectRow(rowIdx int) ([]float32, error) {
	if tc == nil {
		return nil, errors.New("tap collector: nil receiver")
	}
	if rowIdx < 0 || rowIdx >= tc.MaxVerifyTokens {
		return nil, fmt.Errorf("tap collector: rowIdx %d out of range [0, %d)", rowIdx, tc.MaxVerifyTokens)
	}
	rowWidth := len(tc.TapLayers) * tc.HiddenDim
	start := rowIdx * rowWidth
	out := make([]float32, rowWidth)
	copy(out, tc.Buffer[start:start+rowWidth])
	return out, nil
}

// SpecDrafter is the model-agnostic lightweight K-token speculative drafter
// executing `mk_drafter_fuse` and `mk_drafter_step`.
type SpecDrafter struct {
	DraftK      int       `json:"draft_k"`
	NumTaps     int       `json:"num_taps"`
	HiddenDim   int       `json:"hidden_dim"`
	VocabSize   int       `json:"vocab_size"`
	FuseWeights []float32 `json:"-"` // [(NumTaps + 1) * HiddenDim]
	StepWeights []float32 `json:"-"` // [HiddenDim]
	LMHead      []float32 `json:"-"` // [VocabSize * HiddenDim]
	TokenEmbed  []float32 `json:"-"` // [VocabSize * HiddenDim]
}

// NewSpecDrafter initializes a deterministic model-agnostic speculative drafter.
func NewSpecDrafter(draftK, numTaps, hiddenDim, vocabSize int) (*SpecDrafter, error) {
	if draftK <= 0 || numTaps <= 0 || hiddenDim <= 0 || vocabSize <= 0 {
		return nil, fmt.Errorf("spec drafter: invalid parameters draftK=%d numTaps=%d hiddenDim=%d vocabSize=%d", draftK, numTaps, hiddenDim, vocabSize)
	}
	fuseW := make([]float32, (numTaps+1)*hiddenDim)
	for i := range fuseW {
		fuseW[i] = float32(0.35 + 0.15*math.Cos(float64(i)*0.19))
	}
	stepW := make([]float32, hiddenDim)
	for d := range stepW {
		stepW[d] = float32(0.85 + 0.10*math.Sin(float64(d)*0.23))
	}
	lmHead := make([]float32, vocabSize*hiddenDim)
	embed := make([]float32, vocabSize*hiddenDim)
	for v := 0; v < vocabSize; v++ {
		for d := 0; d < hiddenDim; d++ {
			idx := v*hiddenDim + d
			lmHead[idx] = float32(math.Sin(float64(v*7+d*13)*0.11)) * 0.5
			embed[idx] = float32(math.Cos(float64(v*5+d*11)*0.09)) * 0.5
		}
	}
	return &SpecDrafter{
		DraftK:      draftK,
		NumTaps:     numTaps,
		HiddenDim:   hiddenDim,
		VocabSize:   vocabSize,
		FuseWeights: fuseW,
		StepWeights: stepW,
		LMHead:      lmHead,
		TokenEmbed:  embed,
	}, nil
}

// fuse writes the drafter state for tapVector and bonusToken to dst,
// as mk_drafter_fuse does: a per-dimension weighted sum of the token
// embedding and each tap, gated by SiLU.
func (sd *SpecDrafter) fuse(dst, tapVector []float32, bonusToken int32) {
	h := sd.HiddenDim
	embedRow := sd.TokenEmbed[int(bonusToken)*h : (int(bonusToken)+1)*h]
	for d := range h {
		acc := embedRow[d] * sd.FuseWeights[sd.NumTaps*h+d]
		for t := range sd.NumTaps {
			acc += tapVector[t*h+d] * sd.FuseWeights[t*h+d]
		}
		sig := float32(1 / (1 + math.Exp(float64(-acc))))
		dst[d] = acc * sig
	}
}

// DraftTokens fuses `tapVector` (`[NumTaps * HiddenDim]`) with `bonusToken`'s
// embedding via `mk_drafter_fuse` and rolls out `DraftK` speculative draft tokens
// via `mk_drafter_step`.
func (sd *SpecDrafter) DraftTokens(tapVector []float32, bonusToken int32, halted bool) (drafts []int32, fusedState []float32, err error) {
	if sd == nil {
		return nil, nil, errors.New("spec drafter: nil receiver")
	}
	if len(tapVector) != sd.NumTaps*sd.HiddenDim {
		return nil, nil, fmt.Errorf("spec drafter: tapVector len %d != expected %d", len(tapVector), sd.NumTaps*sd.HiddenDim)
	}
	if int(bonusToken) < 0 || int(bonusToken) >= sd.VocabSize {
		return nil, nil, fmt.Errorf("spec drafter: bonusToken %d out of range [0, %d)", bonusToken, sd.VocabSize)
	}
	drafts = make([]int32, sd.DraftK)
	fusedState = make([]float32, sd.HiddenDim)
	if halted {
		return drafts, fusedState, nil
	}

	sd.fuse(fusedState, tapVector, bonusToken)

	state := make([]float32, sd.HiddenDim)
	copy(state, fusedState)

	for step := 0; step < sd.DraftK; step++ {
		for d := 0; d < sd.HiddenDim; d++ {
			state[d] *= sd.StepWeights[d]
		}
		bestVal := float32(-math.MaxFloat32)
		var bestTok int32
		for v := 0; v < sd.VocabSize; v++ {
			row := sd.LMHead[v*sd.HiddenDim : (v+1)*sd.HiddenDim]
			var dot float32
			for d := 0; d < sd.HiddenDim; d++ {
				dot += row[d] * state[d]
			}
			if dot > bestVal {
				bestVal = dot
				bestTok = int32(v)
			}
		}
		drafts[step] = bestTok
		nextEmbed := sd.TokenEmbed[int(bestTok)*sd.HiddenDim : (int(bestTok)+1)*sd.HiddenDim]
		for d := 0; d < sd.HiddenDim; d++ {
			state[d] += 0.25 * nextEmbed[d]
		}
	}

	return drafts, fusedState, nil
}

// SpecGraphNode represents a single kernel launch node inside the captured
// whole-step CUDA graph.
type SpecGraphNode struct {
	ID           string   `json:"id"`
	KernelName   string   `json:"kernel_name"`
	LayerIndex   int      `json:"layer_index"`
	Grid         [3]int   `json:"grid"`
	Block        [3]int   `json:"block"`
	SharedMemB   int      `json:"shared_mem_bytes"`
	Dependencies []string `json:"dependencies"`
}

// SpecGraphPlan describes a captured whole-step CUDA graph covering KV ring writes,
// hybrid attention verification, tap capture, sticky fault reduction, greedy verify
// accept/reject, transactional KV ring rollback, and next-step speculative drafting
// with zero host waits.
type SpecGraphPlan struct {
	DraftK         int             `json:"draft_k"`
	VerifyTokens   int             `json:"verify_tokens"`
	NumLayers      int             `json:"num_layers"`
	NumRingLayers  int             `json:"num_ring_layers"`
	NumFullLayers  int             `json:"num_full_layers"`
	TapLayers      []int           `json:"tap_layers"`
	MaxSharedMemB  int             `json:"max_shared_mem_bytes"`
	HostSyncPoints int             `json:"host_sync_points"`
	Nodes          []SpecGraphNode `json:"nodes"`
}

// SpecVerifyStepResult summarizes the device-side outputs of a whole-step
// speculative verification execution.
type SpecVerifyStepResult struct {
	DraftTokens        []int32   `json:"draft_tokens"`
	VerifyArgMax       []int32   `json:"verify_argmax"`
	AcceptedCount      int       `json:"accepted_count"`
	BonusToken         int32     `json:"bonus_token"`
	CommittedTokens    []int32   `json:"committed_tokens"`
	CommittedPosBefore int       `json:"committed_pos_before"`
	CommittedPosAfter  int       `json:"committed_pos_after"`
	SelectedTapRow     int       `json:"selected_tap_row"`
	ForwardedTap       []float32 `json:"-"`
	NextDraftTokens    []int32   `json:"next_draft_tokens"`
	Halted             bool      `json:"halted"`
	FirstFaultLayer    int       `json:"first_fault_layer"`
}

// WholeStepSpecController coordinates hybrid KV caches (`SlidingRingKV` and
// `FullVerifyKV`), multi-layer tap capture (`TapCollector`), lightweight
// drafting (`SpecDrafter`), sticky fault latching, and whole-step CUDA graph planning.
type WholeStepSpecController struct {
	DraftK          int              `json:"draft_k"`
	VocabSize       int              `json:"vocab_size"`
	HiddenDim       int              `json:"hidden_dim"`
	NumLayers       int              `json:"num_layers"`
	NumQHeads       int              `json:"num_q_heads"`
	NumKVHeads      int              `json:"num_kv_heads"`
	HeadDim         int              `json:"head_dim"`
	LayerAttnKinds  []AttentionKind  `json:"layer_attn_kinds"`
	CommittedPos    int              `json:"committed_pos"`
	RingLayers      []*SlidingRingKV `json:"-"`
	FullLayers      []*FullVerifyKV  `json:"-"`
	Tap             *TapCollector    `json:"-"`
	Drafter         *SpecDrafter     `json:"-"`
	HaltedLatch     int32            `json:"halted_latch"`
	FirstFaultLayer int              `json:"first_fault_layer"`
}

// NewWholeStepSpecControllerFromTopology constructs a WholeStepSpecController
// directly from a declarative `Topology` and its per-layer `AttentionKind` schedule.
func NewWholeStepSpecControllerFromTopology(topo *Topology, draftK, windowOverride, maxSeqOverride int) (*WholeStepSpecController, error) {
	if topo == nil {
		return nil, errors.New("spec controller: nil topology")
	}
	if draftK <= 0 {
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
			draftK = topo.Draft.NumDraftTokens
		} else {
			draftK = 8
		}
	}
	win := topo.SlidingWindow
	if windowOverride > 0 {
		win = windowOverride
	}
	if win <= 0 {
		win = 2048
	}
	maxSeq := topo.MaxSeqLen
	if maxSeqOverride > 0 {
		maxSeq = maxSeqOverride
	}
	if maxSeq <= 0 {
		maxSeq = 16384
	}
	numRing := 0
	numFull := 0
	kinds := make([]AttentionKind, len(topo.Layers))
	for i, l := range topo.Layers {
		kinds[i] = l.Attn
		if l.Attn == AttnSliding {
			numRing++
		} else {
			numFull++
		}
	}
	if numRing+numFull == 0 {
		numRing = 3
		numFull = 1
	}
	var taps []int
	if topo.Draft != nil && len(topo.Draft.TapLayers) > 0 {
		taps = topo.Draft.TapLayers
	} else {
		dt := topo.DefaultTapLayers()
		taps = dt[:]
	}
	ctrl, err := NewWholeStepSpecController(
		draftK, topo.VocabSize, topo.HiddenSize,
		numRing, numFull, win, maxSeq,
		topo.NumAttentionHeads, topo.NumKeyValueHeads, topo.HeadDim,
		taps,
	)
	if err != nil {
		return nil, err
	}
	if len(kinds) == ctrl.NumLayers {
		ctrl.LayerAttnKinds = kinds
	}
	return ctrl, nil
}

// NewWholeStepSpecController creates a model-agnostic controller managing
// `numRingLayers` sliding-window ring KV layers and `numFullLayers` full-attention
// KV layers with configurable tap indices and K-token speculative drafting.
func NewWholeStepSpecController(
	draftK, vocabSize, hiddenDim, numRingLayers, numFullLayers, windowSize, maxSeqLen, numQHeads, numKVHeads, headDim int,
	tapLayers []int,
) (*WholeStepSpecController, error) {
	if draftK <= 0 || vocabSize <= 0 || hiddenDim <= 0 {
		return nil, fmt.Errorf("spec controller: invalid draftK=%d vocabSize=%d hiddenDim=%d", draftK, vocabSize, hiddenDim)
	}
	if numRingLayers < 0 || numFullLayers < 0 || (numRingLayers+numFullLayers) <= 0 {
		return nil, fmt.Errorf("spec controller: invalid layer counts ring=%d full=%d", numRingLayers, numFullLayers)
	}
	if numQHeads <= 0 || numKVHeads <= 0 || numQHeads%numKVHeads != 0 || headDim <= 0 {
		return nil, fmt.Errorf("spec controller: invalid attention geometry qHeads=%d kvHeads=%d headDim=%d", numQHeads, numKVHeads, headDim)
	}

	numLayers := numRingLayers + numFullLayers
	kinds := make([]AttentionKind, numLayers)
	rings := make([]*SlidingRingKV, numRingLayers)
	for i := 0; i < numRingLayers; i++ {
		r, err := NewSlidingRingKV(windowSize, numKVHeads, headDim)
		if err != nil {
			return nil, err
		}
		rings[i] = r
		kinds[i] = AttnSliding
	}
	fulls := make([]*FullVerifyKV, numFullLayers)
	for i := 0; i < numFullLayers; i++ {
		f, err := NewFullVerifyKV(maxSeqLen, numKVHeads, headDim)
		if err != nil {
			return nil, err
		}
		fulls[i] = f
		kinds[numRingLayers+i] = AttnFull
	}
	tap, err := NewTapCollector(numLayers, hiddenDim, draftK+1, tapLayers)
	if err != nil {
		return nil, err
	}
	drafter, err := NewSpecDrafter(draftK, len(tap.TapLayers), hiddenDim, vocabSize)
	if err != nil {
		return nil, err
	}
	return &WholeStepSpecController{
		DraftK:          draftK,
		VocabSize:       vocabSize,
		HiddenDim:       hiddenDim,
		NumLayers:       numLayers,
		NumQHeads:       numQHeads,
		NumKVHeads:      numKVHeads,
		HeadDim:         headDim,
		LayerAttnKinds:  kinds,
		RingLayers:      rings,
		FullLayers:      fulls,
		Tap:             tap,
		Drafter:         drafter,
		FirstFaultLayer: -1,
	}, nil
}

// LatchFaults executes the sticky fault reduction (`mk_spec_fault_latch`) across
// `layerFaults` and an optional float tensor scan for NaN/Inf. Once latched,
// `HaltedLatch` remains 1 until explicitly reset.
func (c *WholeStepSpecController) LatchFaults(layerFaults []int32, checkTensor []float32) bool {
	for idx, f := range layerFaults {
		if f != 0 {
			c.HaltedLatch = 1
			if c.FirstFaultLayer < 0 {
				c.FirstFaultLayer = idx
			}
		}
	}
	for _, v := range checkTensor {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			c.HaltedLatch = 1
			if c.FirstFaultLayer < 0 {
				c.FirstFaultLayer = 0
			}
		}
	}
	return c.HaltedLatch != 0
}

// ExecuteStep runs a full speculative verification step:
//  1. Checks sticky fault latch (`mk_spec_fault_latch`); if halted, rolls back
//     any speculative KV writes and aborts without advancing `CommittedPos`.
//  2. Computes greedy ArgMax across the M = K + 1 target logit rows (`mk_spec_verify_accept`).
//  3. Finds the longest accepted draft prefix `0 <= accepted <= K` and selects
//     the bonus token `verifyArgMax[accepted]`.
//  4. Commits `[0 .. accepted]` and rolls back `[accepted + 1 .. K]` across all
//     `SlidingRingKV` and `FullVerifyKV` layers (`mk_kv_ring_rollback`).
//  5. Selects tap row `accepted` from `TapCollector` and runs `SpecDrafter`
//     (`mk_drafter_fuse` + `mk_drafter_step`) to emit the next K draft tokens.
func (c *WholeStepSpecController) ExecuteStep(
	draftTokens []int32,
	targetLogits []float32,
	layerFaults []int32,
) (*SpecVerifyStepResult, error) {
	if c == nil {
		return nil, errors.New("spec controller: nil receiver")
	}
	if len(draftTokens) != c.DraftK {
		return nil, fmt.Errorf("spec controller: draftTokens len %d != DraftK %d", len(draftTokens), c.DraftK)
	}
	numVerify := c.DraftK + 1
	if len(targetLogits) != numVerify*c.VocabSize {
		return nil, fmt.Errorf("spec controller: targetLogits len %d != (%d)*vocabSize(%d)", len(targetLogits), numVerify, c.VocabSize)
	}

	posBefore := c.CommittedPos
	halted := c.LatchFaults(layerFaults, targetLogits)
	if halted {
		for _, r := range c.RingLayers {
			if r.inSpecStep {
				if err := r.RollbackSpecStep(-1); err != nil {
					return nil, err
				}
				r.inSpecStep = false
			}
		}
		for _, f := range c.FullLayers {
			if f.SpecLen > 0 {
				if err := f.Rollback(-1); err != nil {
					return nil, err
				}
			}
		}
		return &SpecVerifyStepResult{
			DraftTokens:        append([]int32(nil), draftTokens...),
			CommittedPosBefore: posBefore,
			CommittedPosAfter:  posBefore,
			Halted:             true,
			FirstFaultLayer:    c.FirstFaultLayer,
		}, nil
	}

	verifyArgMax := make([]int32, numVerify)
	for r := 0; r < numVerify; r++ {
		row := targetLogits[r*c.VocabSize : (r+1)*c.VocabSize]
		bestVal := float32(-math.MaxFloat32)
		var bestIdx int32
		for v := 0; v < c.VocabSize; v++ {
			if row[v] > bestVal {
				bestVal = row[v]
				bestIdx = int32(v)
			}
		}
		verifyArgMax[r] = bestIdx
	}

	accepted := 0
	committedTokens := make([]int32, 0, numVerify)
	for i := 0; i < c.DraftK; i++ {
		targetTok := verifyArgMax[i]
		committedTokens = append(committedTokens, targetTok)
		if targetTok == draftTokens[i] {
			accepted++
		} else {
			break
		}
	}
	bonusToken := verifyArgMax[accepted]
	if len(committedTokens) == accepted {
		committedTokens = append(committedTokens, bonusToken)
	}

	for _, r := range c.RingLayers {
		if r.inSpecStep {
			if err := r.RollbackSpecStep(accepted); err != nil {
				return nil, err
			}
			if err := r.CommitSpecStep(accepted); err != nil {
				return nil, err
			}
		}
	}
	for _, f := range c.FullLayers {
		if f.SpecLen > 0 {
			if err := f.Rollback(accepted); err != nil {
				return nil, err
			}
			if err := f.Commit(accepted); err != nil {
				return nil, err
			}
		}
	}

	c.CommittedPos = posBefore + accepted + 1

	forwardedTap, err := c.Tap.SelectRow(accepted)
	if err != nil {
		return nil, err
	}
	nextDrafts, _, err := c.Drafter.DraftTokens(forwardedTap, bonusToken, false)
	if err != nil {
		return nil, err
	}

	return &SpecVerifyStepResult{
		DraftTokens:        append([]int32(nil), draftTokens...),
		VerifyArgMax:       verifyArgMax,
		AcceptedCount:      accepted,
		BonusToken:         bonusToken,
		CommittedTokens:    committedTokens,
		CommittedPosBefore: posBefore,
		CommittedPosAfter:  c.CommittedPos,
		SelectedTapRow:     accepted,
		ForwardedTap:       forwardedTap,
		NextDraftTokens:    nextDrafts,
		Halted:             false,
		FirstFaultLayer:    c.FirstFaultLayer,
	}, nil
}

// BuildSpecGraphPlan constructs the deterministic CUDA Graph execution DAG for
// a whole-step speculative verification pass (`M = DraftK + 1` tokens) with
// zero host synchronization points.
func (c *WholeStepSpecController) BuildSpecGraphPlan() (*SpecGraphPlan, error) {
	if c == nil {
		return nil, errors.New("spec controller: nil receiver")
	}
	numVerify := c.DraftK + 1
	tapSet := make(map[int]bool, len(c.Tap.TapLayers))
	for _, l := range c.Tap.TapLayers {
		tapSet[l] = true
	}

	var nodes []SpecGraphNode
	prevNodeID := ""

	for l := 0; l < c.NumLayers; l++ {
		isRing := l < len(c.RingLayers)
		if isRing {
			writeID := fmt.Sprintf("layer_%02d_kv_ring_write", l)
			var deps []string
			if prevNodeID != "" {
				deps = []string{prevNodeID}
			}
			nodes = append(nodes, SpecGraphNode{
				ID:           writeID,
				KernelName:   "mk_kv_ring_write",
				LayerIndex:   l,
				Grid:         [3]int{numVerify, c.NumKVHeads, 1},
				Block:        [3]int{c.HeadDim, 1, 1},
				SharedMemB:   0,
				Dependencies: deps,
			})
			prevNodeID = writeID
		}

		attnID := fmt.Sprintf("layer_%02d_verify_mqa", l)
		var attnDeps []string
		if prevNodeID != "" {
			attnDeps = []string{prevNodeID}
		}
		nodes = append(nodes, SpecGraphNode{
			ID:           attnID,
			KernelName:   "mk_attention_verify_mqa",
			LayerIndex:   l,
			Grid:         [3]int{c.NumQHeads, numVerify, 1},
			Block:        [3]int{128, 1, 1},
			SharedMemB:   VerifyFlashSharedMemBytes,
			Dependencies: attnDeps,
		})
		prevNodeID = attnID

		if tapSet[l] {
			tapID := fmt.Sprintf("layer_%02d_tap_capture", l)
			nodes = append(nodes, SpecGraphNode{
				ID:           tapID,
				KernelName:   "mk_tap_capture",
				LayerIndex:   l,
				Grid:         [3]int{numVerify, 1, 1},
				Block:        [3]int{256, 1, 1},
				SharedMemB:   0,
				Dependencies: []string{prevNodeID},
			})
			prevNodeID = tapID
		}
	}

	faultID := "step_fault_latch"
	nodes = append(nodes, SpecGraphNode{
		ID:           faultID,
		KernelName:   "mk_spec_fault_latch",
		LayerIndex:   -1,
		Grid:         [3]int{1, 1, 1},
		Block:        [3]int{256, 1, 1},
		SharedMemB:   8,
		Dependencies: []string{prevNodeID},
	})
	prevNodeID = faultID

	acceptID := "step_verify_accept"
	nodes = append(nodes, SpecGraphNode{
		ID:           acceptID,
		KernelName:   "mk_spec_verify_accept",
		LayerIndex:   -1,
		Grid:         [3]int{1, 1, 1},
		Block:        [3]int{256, 1, 1},
		SharedMemB:   256,
		Dependencies: []string{prevNodeID},
	})
	prevNodeID = acceptID

	var rollbackIDs []string
	for rIdx := range c.RingLayers {
		rbID := fmt.Sprintf("ring_%02d_kv_rollback", rIdx)
		nodes = append(nodes, SpecGraphNode{
			ID:           rbID,
			KernelName:   "mk_kv_ring_rollback",
			LayerIndex:   rIdx,
			Grid:         [3]int{1, c.NumKVHeads, 1},
			Block:        [3]int{c.HeadDim, 1, 1},
			SharedMemB:   0,
			Dependencies: []string{acceptID},
		})
		rollbackIDs = append(rollbackIDs, rbID)
	}

	fuseDeps := []string{acceptID}
	if len(rollbackIDs) > 0 {
		fuseDeps = rollbackIDs
	}
	fuseID := "drafter_fuse"
	nodes = append(nodes, SpecGraphNode{
		ID:           fuseID,
		KernelName:   "mk_drafter_fuse",
		LayerIndex:   -1,
		Grid:         [3]int{(c.HiddenDim + 255) / 256, 1, 1},
		Block:        [3]int{256, 1, 1},
		SharedMemB:   0,
		Dependencies: fuseDeps,
	})
	prevNodeID = fuseID

	for k := 0; k < c.DraftK; k++ {
		stepID := fmt.Sprintf("drafter_step_%02d", k)
		nodes = append(nodes, SpecGraphNode{
			ID:           stepID,
			KernelName:   "mk_drafter_step",
			LayerIndex:   -1,
			Grid:         [3]int{1, 1, 1},
			Block:        [3]int{256, 1, 1},
			SharedMemB:   256,
			Dependencies: []string{prevNodeID},
		})
		prevNodeID = stepID
	}

	return &SpecGraphPlan{
		DraftK:         c.DraftK,
		VerifyTokens:   numVerify,
		NumLayers:      c.NumLayers,
		NumRingLayers:  len(c.RingLayers),
		NumFullLayers:  len(c.FullLayers),
		TapLayers:      append([]int(nil), c.Tap.TapLayers...),
		MaxSharedMemB:  VerifyFlashSharedMemBytes,
		HostSyncPoints: 0,
		Nodes:          nodes,
	}, nil
}

// VerifyCLIReport holds the structured metrics produced by `mk verify`.
type VerifyCLIReport struct {
	SeqLen              int            `json:"seq_len"`
	WindowSize          int            `json:"window_size"`
	DraftK              int            `json:"draft_k"`
	TileKV              int            `json:"tile_kv"`
	FixedSharedMemBytes int            `json:"fixed_shared_mem_bytes"`
	TiledMaxAbsDiff     float64        `json:"tiled_max_abs_diff"`
	RingWrapCount       int            `json:"ring_wrap_count"`
	AcceptedDrafts      int            `json:"accepted_drafts"`
	BonusToken          int32          `json:"bonus_token"`
	CommittedPosBefore  int            `json:"committed_pos_before"`
	CommittedPosAfter   int            `json:"committed_pos_after"`
	RolledBackSlots     int            `json:"rolled_back_slots"`
	RestoredExact       bool           `json:"restored_exact"`
	GraphPlan           *SpecGraphPlan `json:"graph_plan"`
}

func runVerifyCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	fs.SetOutput(stderr)

	seqLen := fs.Int("seq-len", 16384, "context sequence length to verify (>12K long-context test)")
	window := fs.Int("window", 2048, "sliding-window ring KV capacity")
	draftK := fs.Int("draft-k", 8, "number of speculative draft tokens per verify step")
	draftTokensAlias := fs.Int("draft-tokens", 0, "alias for -draft-k")
	configPath := fs.String("config", "", "optional topology JSON or model config.json")
	preset := fs.String("preset", "", "optional structural preset name")
	jsonOut := fs.Bool("json", false, "emit verification report as JSON")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *draftTokensAlias > 0 {
		*draftK = *draftTokensAlias
	}
	if *configPath != "" || *preset != "" {
		topo, err := ResolveTopology(*configPath, *preset)
		if err != nil {
			return err
		}
		if topo.SlidingWindow > 0 && *window == 2048 {
			*window = topo.SlidingWindow
		}
		if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 && *draftTokensAlias == 0 && *draftK == 8 {
			*draftK = topo.Draft.NumDraftTokens
		}
	}
	if *seqLen <= 0 || *window <= 0 || *draftK <= 0 {
		return fmt.Errorf("verify: -seq-len (%d), -window (%d), and -draft-k (%d) must all be > 0", *seqLen, *window, *draftK)
	}

	const (
		numQHeads  = 8
		numKVHeads = 2
		headDim    = 32
		hiddenDim  = 64
		vocabSize  = 128
	)

	// 1. Verify full long-context tiled online softmax (e.g. 16384 tokens) with 64-row tile vs two-pass reference.
	longKV, err := NewSlidingRingKV(*seqLen, numKVHeads, headDim)
	if err != nil {
		return err
	}
	stride := numKVHeads * headDim
	kBuf := make([]float32, stride)
	vBuf := make([]float32, stride)
	for pos := 0; pos < *seqLen; pos++ {
		for i := 0; i < stride; i++ {
			kBuf[i] = float32(math.Sin(float64(pos*13+i*7)*0.017)) * 0.8
			vBuf[i] = float32(math.Cos(float64(pos*11+i*5)*0.019)) * 0.9
		}
		if err := longKV.WriteToken(pos, kBuf, vBuf); err != nil {
			return err
		}
	}

	qVec := make([]float32, numQHeads*headDim)
	for i := range qVec {
		qVec[i] = float32(math.Cos(float64(i)*0.13)) * 0.6
	}
	scale := float32(1.0 / math.Sqrt(float64(headDim)))
	tiledOut, err := longKV.AttendTiledOnlineSoftmax(qVec, *seqLen-1, scale)
	if err != nil {
		return err
	}
	refOut, err := longKV.AttendTwoPassReference(qVec, *seqLen-1, scale)
	if err != nil {
		return err
	}
	var maxDiff float64
	for i := range tiledOut {
		d := math.Abs(float64(tiledOut[i] - refOut[i]))
		if d > maxDiff {
			maxDiff = d
		}
	}

	// 2. Verify sliding-window ring wrap-around + partial draft acceptance + undo-log rollback.
	ctrl, err := NewWholeStepSpecController(
		*draftK, vocabSize, hiddenDim,
		3, 1, *window, *seqLen+*draftK+16,
		numQHeads, numKVHeads, headDim,
		[]int{1, 2, 3},
	)
	if err != nil {
		return err
	}

	// Populate sliding ring up to seqLen so it wraps around `seqLen / window` times.
	ring0 := ctrl.RingLayers[0]
	for pos := 0; pos < *seqLen; pos++ {
		for i := 0; i < stride; i++ {
			kBuf[i] = float32(pos+1)*0.001 + float32(i)*0.01
			vBuf[i] = float32(pos+1)*0.002 + float32(i)*0.02
		}
		for _, r := range ctrl.RingLayers {
			if err := r.WriteToken(pos, kBuf, vBuf); err != nil {
				return err
			}
		}
	}
	ctrl.FullLayers[0].CommittedLen = *seqLen
	ctrl.CommittedPos = *seqLen

	// Snapshot ring0 before speculative writes.
	savedK := append([]float32(nil), ring0.K...)
	savedV := append([]float32(nil), ring0.V...)
	savedTags := append([]int(nil), ring0.SlotPosTag...)

	numVerify := *draftK + 1
	for _, r := range ctrl.RingLayers {
		r.BeginSpecStep()
		for s := 0; s < numVerify; s++ {
			for i := 0; i < stride; i++ {
				kBuf[i] = -100.0 - float32(s*10+i)
				vBuf[i] = -200.0 - float32(s*10+i)
			}
			if err := r.WriteToken(*seqLen+s, kBuf, vBuf); err != nil {
				return err
			}
		}
	}

	specFullK := make([]float32, numVerify*stride)
	specFullV := make([]float32, numVerify*stride)
	if err := ctrl.FullLayers[0].AppendSpecTokens(specFullK, specFullV, numVerify); err != nil {
		return err
	}

	hiddenAct := make([]float32, numVerify*hiddenDim)
	for i := range hiddenAct {
		hiddenAct[i] = float32(math.Sin(float64(i)*0.07)) * 0.5
	}
	for _, tl := range ctrl.Tap.TapLayers {
		if _, err := ctrl.Tap.CaptureLayer(tl, numVerify, hiddenAct); err != nil {
			return err
		}
	}

	// Construct draft tokens and target logits where exactly half of draftK tokens match.
	wantAccepted := *draftK / 2
	if wantAccepted <= 0 && *draftK > 1 {
		wantAccepted = 1
	}
	draftTokens := make([]int32, *draftK)
	for i := 0; i < *draftK; i++ {
		draftTokens[i] = int32((i + 5) % vocabSize)
	}
	targetLogits := make([]float32, numVerify*vocabSize)
	for r := 0; r < numVerify; r++ {
		for v := 0; v < vocabSize; v++ {
			targetLogits[r*vocabSize+v] = -10.0
		}
		var targetWinner int32
		if r < wantAccepted {
			targetWinner = draftTokens[r]
		} else {
			targetWinner = (draftTokens[0] + int32(r) + 17) % vocabSize
			if r < *draftK && targetWinner == draftTokens[r] {
				targetWinner = (targetWinner + 1) % vocabSize
			}
		}
		targetLogits[r*vocabSize+int(targetWinner)] = 25.0
	}

	stepRes, err := ctrl.ExecuteStep(draftTokens, targetLogits, make([]int32, ctrl.NumLayers))
	if err != nil {
		return err
	}

	// Verify that rejected ring slots [accepted+1 .. draftK] were restored bit-exactly.
	restoredExact := true
	rolledBackSlots := *draftK - stepRes.AcceptedCount
	for s := stepRes.AcceptedCount + 1; s < numVerify; s++ {
		physSlot := (*seqLen + s) % *window
		if ring0.SlotPosTag[physSlot] != savedTags[physSlot] {
			restoredExact = false
			break
		}
		slotOff := physSlot * stride
		for i := 0; i < stride; i++ {
			if ring0.K[slotOff+i] != savedK[slotOff+i] || ring0.V[slotOff+i] != savedV[slotOff+i] {
				restoredExact = false
				break
			}
		}
	}

	plan, err := ctrl.BuildSpecGraphPlan()
	if err != nil {
		return err
	}

	report := VerifyCLIReport{
		SeqLen:              *seqLen,
		WindowSize:          *window,
		DraftK:              *draftK,
		TileKV:              VerifyFlashTileKV,
		FixedSharedMemBytes: VerifyFlashSharedMemBytes,
		TiledMaxAbsDiff:     maxDiff,
		RingWrapCount:       *seqLen / *window,
		AcceptedDrafts:      stepRes.AcceptedCount,
		BonusToken:          stepRes.BonusToken,
		CommittedPosBefore:  stepRes.CommittedPosBefore,
		CommittedPosAfter:   stepRes.CommittedPosAfter,
		RolledBackSlots:     rolledBackSlots,
		RestoredExact:       restoredExact,
		GraphPlan:           plan,
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}

	_, err = fmt.Fprintf(
		stdout,
		"=== Speculative Verification & Hybrid KV Report ===\n"+
			"  Sequence Length        : %d\n"+
			"  Sliding Ring Window    : %d (wraps=%d)\n"+
			"  FlashDecode Tile Width : %d KV positions (%d B fixed shared memory)\n"+
			"  Tiled vs 2-Pass MaxErr : %.3e\n"+
			"  Draft K / Verify M     : %d / %d\n"+
			"  Accepted Drafts        : %d (bonus_token=%d)\n"+
			"  Committed Frontier     : %d -> %d\n"+
			"  Ring Undo Rollback     : %d slots restored (bit_exact=%v)\n"+
			"  CUDA Graph Nodes       : %d (host_sync_points=%d, tap_layers=%v)\n",
		report.SeqLen,
		report.WindowSize, report.RingWrapCount,
		report.TileKV, report.FixedSharedMemBytes,
		report.TiledMaxAbsDiff,
		report.DraftK, report.DraftK+1,
		report.AcceptedDrafts, report.BonusToken,
		report.CommittedPosBefore, report.CommittedPosAfter,
		report.RolledBackSlots, report.RestoredExact,
		len(report.GraphPlan.Nodes), report.GraphPlan.HostSyncPoints, report.GraphPlan.TapLayers,
	)
	return err
}
