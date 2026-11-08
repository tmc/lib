package main

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
)

//go:embed ssm_ops.cu
var ssmOpsCUSource string

// SSMOpsCUSource returns the embedded CUDA C++ source for ssm_ops.cu.
func SSMOpsCUSource() string {
	return ssmOpsCUSource
}

// SSMOpsKernelNames returns the exported CUDA C++ kernel entrypoints in ssm_ops.cu.
func SSMOpsKernelNames() []string {
	return []string{
		"mk_causal_conv1d_silu",
		"mk_recurrent_gated_delta_step",
		"mk_recurrent_state_commit_or_rollback",
	}
}

// RecurrentOpKind identifies model-agnostic recurrent / linear-attention /
// state-space structural operators.
type RecurrentOpKind string

const (
	RecurrentGatedDelta RecurrentOpKind = "recurrent_gated_delta"
	RecurrentSSD        RecurrentOpKind = "recurrent_ssd"
	CausalConv1D        RecurrentOpKind = "causal_conv1d"
)

// RecurrentMaxConvWidth is the maximum short causal 1D convolution kernel width.
const RecurrentMaxConvWidth = 4

// DefaultRecurrentChunkSize is the default sequence chunk size used by ChunkedPrefill.
const DefaultRecurrentChunkSize = 4

// RecurrentLayerState holds the live recurrent matrix state S ([NumHeads, KeyDim, ValDim]),
// the short causal conv1d history ([Channels, ConvWidth-1]), and a (K+1)-slot speculative
// checkpoint ring (SpecStateRing, SpecConvRing) for O(1) rollback on draft rejection.
type RecurrentLayerState struct {
	NumHeads      int       `json:"num_heads"`
	KeyDim        int       `json:"key_dim"`
	ValDim        int       `json:"val_dim"`
	Channels      int       `json:"channels"`
	ConvWidth     int       `json:"conv_width"`
	MaxSpecVerify int       `json:"max_spec_verify"`
	CommittedPos  int       `json:"committed_pos"`
	S             []float32 `json:"-"` // [NumHeads, KeyDim, ValDim]
	ConvHistory   []float32 `json:"-"` // [Channels, ConvWidth - 1]
	SpecStateRing []float32 `json:"-"` // [MaxSpecVerify, NumHeads, KeyDim, ValDim]
	SpecConvRing  []float32 `json:"-"` // [MaxSpecVerify, Channels, ConvWidth - 1]
	LastConvOut   []float32 `json:"-"` // [Channels]

	inSpecStep         bool
	specBasePos        int
	activeVerifyTokens int
}

// NewRecurrentLayerState allocates a recurrent state cache and its (K+1)-slot
// speculative checkpoint ring. When channels <= 0, it defaults to numHeads * valDim.
func NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, maxSpecVerify int) (*RecurrentLayerState, error) {
	if numHeads <= 0 || keyDim <= 0 || valDim <= 0 {
		return nil, fmt.Errorf("recurrent layer state: invalid dims heads=%d keyDim=%d valDim=%d", numHeads, keyDim, valDim)
	}
	if channels <= 0 {
		channels = numHeads * valDim
	}
	if convWidth <= 0 || convWidth > RecurrentMaxConvWidth {
		return nil, fmt.Errorf("recurrent layer state: convWidth (%d) must be in [1, %d]", convWidth, RecurrentMaxConvWidth)
	}
	if maxSpecVerify <= 0 {
		return nil, fmt.Errorf("recurrent layer state: maxSpecVerify (%d) must be > 0", maxSpecVerify)
	}

	stateElems := numHeads * keyDim * valDim
	histWidth := convWidth - 1
	convElems := channels * histWidth

	return &RecurrentLayerState{
		NumHeads:      numHeads,
		KeyDim:        keyDim,
		ValDim:        valDim,
		Channels:      channels,
		ConvWidth:     convWidth,
		MaxSpecVerify: maxSpecVerify,
		S:             make([]float32, stateElems),
		ConvHistory:   make([]float32, convElems),
		SpecStateRing: make([]float32, maxSpecVerify*stateElems),
		SpecConvRing:  make([]float32, maxSpecVerify*convElems),
		LastConvOut:   make([]float32, channels),
	}, nil
}

// StateElems returns the number of float32 elements in the recurrent matrix S.
func (r *RecurrentLayerState) StateElems() int {
	if r == nil {
		return 0
	}
	return r.NumHeads * r.KeyDim * r.ValDim
}

// ConvHistoryElems returns the number of float32 elements in ConvHistory.
func (r *RecurrentLayerState) ConvHistoryElems() int {
	if r == nil || r.ConvWidth <= 1 {
		return 0
	}
	return r.Channels * (r.ConvWidth - 1)
}

// validateTokenInputs checks slice lengths and finiteness for a sequence of numTokens steps.
func (r *RecurrentLayerState) validateTokenInputs(
	q, k, v, alpha, beta, convIn, convWeight []float32,
	numTokens int,
) error {
	if r == nil {
		return errors.New("recurrent layer state: nil receiver")
	}
	if numTokens <= 0 {
		return fmt.Errorf("recurrent layer state: numTokens (%d) must be > 0", numTokens)
	}
	qkElems := numTokens * r.NumHeads * r.KeyDim
	vElems := numTokens * r.NumHeads * r.ValDim
	gateElems := numTokens * r.NumHeads
	if len(q) != qkElems {
		return fmt.Errorf("recurrent layer state: len(q)=%d, want %d", len(q), qkElems)
	}
	if len(k) != qkElems {
		return fmt.Errorf("recurrent layer state: len(k)=%d, want %d", len(k), qkElems)
	}
	if len(v) != vElems {
		return fmt.Errorf("recurrent layer state: len(v)=%d, want %d", len(v), vElems)
	}
	if len(alpha) != gateElems {
		return fmt.Errorf("recurrent layer state: len(alpha)=%d, want %d", len(alpha), gateElems)
	}
	if len(beta) != gateElems {
		return fmt.Errorf("recurrent layer state: len(beta)=%d, want %d", len(beta), gateElems)
	}
	if len(convIn) != 0 || len(convWeight) != 0 {
		if len(convIn) != numTokens*r.Channels {
			return fmt.Errorf("recurrent layer state: len(convIn)=%d, want %d", len(convIn), numTokens*r.Channels)
		}
		if len(convWeight) != r.Channels*r.ConvWidth {
			return fmt.Errorf("recurrent layer state: len(convWeight)=%d, want %d", len(convWeight), r.Channels*r.ConvWidth)
		}
	}

	for i, a := range alpha {
		if math.IsNaN(float64(a)) || math.IsInf(float64(a), 0) || a <= 0 || a >= 1 {
			return fmt.Errorf("recurrent layer state: alpha[%d]=%v must be finite in (0, 1)", i, a)
		}
	}
	for i, b := range beta {
		if math.IsNaN(float64(b)) || math.IsInf(float64(b), 0) || b <= 0 || b >= 1 {
			return fmt.Errorf("recurrent layer state: beta[%d]=%v must be finite in (0, 1)", i, b)
		}
	}
	for _, slice := range [][]float32{q, k, v, convIn, convWeight} {
		for i, x := range slice {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return fmt.Errorf("recurrent layer state: non-finite tensor element at index %d", i)
			}
		}
	}
	return nil
}

// stepSingleTokenInternal executes one token of CausalConv1D+SiLU followed by
// the Gated-DeltaNet recurrent state update on r.S and r.ConvHistory.
func (r *RecurrentLayerState) stepSingleTokenInternal(
	qTok, kTok, vTok, alphaTok, betaTok, convInTok, convWeight []float32,
	outTok []float32,
) {
	histWidth := r.ConvWidth - 1
	hasConv := len(convInTok) == r.Channels && len(convWeight) == r.Channels*r.ConvWidth

	if hasConv {
		for c := 0; c < r.Channels; c++ {
			wRow := convWeight[c*r.ConvWidth : (c+1)*r.ConvWidth]
			var acc float32
			if histWidth > 0 {
				hRow := r.ConvHistory[c*histWidth : (c+1)*histWidth]
				for m := 0; m < histWidth; m++ {
					acc += hRow[m] * wRow[m]
				}
				for m := 0; m < histWidth-1; m++ {
					hRow[m] = hRow[m+1]
				}
				hRow[histWidth-1] = convInTok[c]
			}
			acc += convInTok[c] * wRow[histWidth]
			silu := acc / float32(1.0+math.Exp(float64(-acc)))
			r.LastConvOut[c] = silu
		}
	}

	headStateElems := r.KeyDim * r.ValDim
	for h := 0; h < r.NumHeads; h++ {
		qH := qTok[h*r.KeyDim : (h+1)*r.KeyDim]
		kH := kTok[h*r.KeyDim : (h+1)*r.KeyDim]
		vH := vTok[h*r.ValDim : (h+1)*r.ValDim]
		outH := outTok[h*r.ValDim : (h+1)*r.ValDim]
		stateH := r.S[h*headStateElems : (h+1)*headStateElems]
		alphaH := alphaTok[h]
		betaH := betaTok[h]

		for dv := 0; dv < r.ValDim; dv++ {
			vVal := vH[dv]
			if hasConv {
				vVal += r.LastConvOut[(h*r.ValDim+dv)%r.Channels]
			}

			var retrieved float32
			for dk := 0; dk < r.KeyDim; dk++ {
				retrieved += stateH[dk*r.ValDim+dv] * kH[dk]
			}

			delta := betaH * (vVal - retrieved)

			var oAcc float32
			for dk := 0; dk < r.KeyDim; dk++ {
				idx := dk*r.ValDim + dv
				sNew := alphaH*stateH[idx] + kH[dk]*delta
				stateH[idx] = sNew
				oAcc += sNew * qH[dk]
			}
			outH[dv] = oAcc
		}
	}
}

// StepToken advances the recurrent state S and short causal conv1d history by 1 token,
// returning the output vector o_t of shape [NumHeads * ValDim].
func (r *RecurrentLayerState) StepToken(
	q, k, v, alpha, beta, convIn, convWeight []float32,
) ([]float32, error) {
	if err := r.validateTokenInputs(q, k, v, alpha, beta, convIn, convWeight, 1); err != nil {
		return nil, err
	}
	if r.inSpecStep {
		return nil, errors.New("recurrent layer state: cannot call StepToken while speculative verify step is uncommitted")
	}

	out := make([]float32, r.NumHeads*r.ValDim)
	r.stepSingleTokenInternal(q, k, v, alpha, beta, convIn, convWeight, out)
	r.CommittedPos++
	return out, nil
}

// ChunkedPrefill advances the causal conv1d history and Gated-Delta recurrent state
// over a prompt sequence of length seqLen using causal sequence windowing for the
// depthwise short conv1d and chunked recurrence over blocks of DefaultRecurrentChunkSize,
// matching sequential single-token StepToken within 1e-5.
func (r *RecurrentLayerState) ChunkedPrefill(
	q, k, v, alpha, beta, convIn, convWeight []float32,
	seqLen int,
) ([]float32, error) {
	if err := r.validateTokenInputs(q, k, v, alpha, beta, convIn, convWeight, seqLen); err != nil {
		return nil, err
	}
	if r.inSpecStep {
		return nil, errors.New("recurrent layer state: cannot call ChunkedPrefill while speculative verify step is uncommitted")
	}

	histWidth := r.ConvWidth - 1
	hasConv := len(convIn) == seqLen*r.Channels && len(convWeight) == r.Channels*r.ConvWidth

	// Stage 1: Chunked causal 1D convolution + SiLU over padded sequence tape.
	var convSeqOut []float32
	if hasConv {
		convSeqOut = make([]float32, seqLen*r.Channels)
		for c := 0; c < r.Channels; c++ {
			wRow := convWeight[c*r.ConvWidth : (c+1)*r.ConvWidth]
			for chunkStart := 0; chunkStart < seqLen; chunkStart += DefaultRecurrentChunkSize {
				chunkEnd := chunkStart + DefaultRecurrentChunkSize
				if chunkEnd > seqLen {
					chunkEnd = seqLen
				}
				for t := chunkStart; t < chunkEnd; t++ {
					var acc float64
					for m := 0; m < r.ConvWidth; m++ {
						rel := t - histWidth + m
						var xVal float32
						if rel < 0 {
							xVal = r.ConvHistory[c*histWidth+(histWidth+rel)]
						} else {
							xVal = convIn[rel*r.Channels+c]
						}
						acc += float64(xVal) * float64(wRow[m])
					}
					silu := float32(acc / (1.0 + math.Exp(-acc)))
					convSeqOut[t*r.Channels+c] = silu
				}
			}
			// Update final conv history for channel c from the tail of the sequence.
			if histWidth > 0 {
				hRow := r.ConvHistory[c*histWidth : (c+1)*histWidth]
				for m := 0; m < histWidth; m++ {
					rel := seqLen - histWidth + m
					if rel < 0 {
						hRow[m] = hRow[histWidth+rel]
					} else {
						hRow[m] = convIn[rel*r.Channels+c]
					}
				}
			}
		}
		copy(r.LastConvOut, convSeqOut[(seqLen-1)*r.Channels:seqLen*r.Channels])
	}

	// Stage 2: Chunked Gated-Delta state propagation across chunks of DefaultRecurrentChunkSize.
	qkStride := r.NumHeads * r.KeyDim
	vStride := r.NumHeads * r.ValDim
	headStateElems := r.KeyDim * r.ValDim
	out := make([]float32, seqLen*vStride)

	for chunkStart := 0; chunkStart < seqLen; chunkStart += DefaultRecurrentChunkSize {
		chunkEnd := chunkStart + DefaultRecurrentChunkSize
		if chunkEnd > seqLen {
			chunkEnd = seqLen
		}

		for h := 0; h < r.NumHeads; h++ {
			stateH := r.S[h*headStateElems : (h+1)*headStateElems]
			for t := chunkStart; t < chunkEnd; t++ {
				qH := q[t*qkStride+h*r.KeyDim : t*qkStride+(h+1)*r.KeyDim]
				kH := k[t*qkStride+h*r.KeyDim : t*qkStride+(h+1)*r.KeyDim]
				vH := v[t*vStride+h*r.ValDim : t*vStride+(h+1)*r.ValDim]
				outH := out[t*vStride+h*r.ValDim : t*vStride+(h+1)*r.ValDim]
				alphaH := float64(alpha[t*r.NumHeads+h])
				betaH := float64(beta[t*r.NumHeads+h])

				for dv := 0; dv < r.ValDim; dv++ {
					vVal := float64(vH[dv])
					if hasConv {
						vVal += float64(convSeqOut[t*r.Channels+(h*r.ValDim+dv)%r.Channels])
					}

					var retrieved float64
					for dk := 0; dk < r.KeyDim; dk++ {
						retrieved += float64(stateH[dk*r.ValDim+dv]) * float64(kH[dk])
					}

					delta := betaH * (vVal - retrieved)

					var oAcc float64
					for dk := 0; dk < r.KeyDim; dk++ {
						idx := dk*r.ValDim + dv
						sNew := float32(alphaH*float64(stateH[idx]) + float64(kH[dk])*delta)
						stateH[idx] = sNew
						oAcc += float64(sNew) * float64(qH[dk])
					}
					outH[dv] = float32(oAcc)
				}
			}
		}
	}

	r.CommittedPos += seqLen
	return out, nil
}

// VerifySpecTokens executes M = numVerify (K + 1) speculative candidate tokens
// ([bonus_prev, draft_0, ..., draft_{K-1}]), saving each intermediate post-token
// state (S_j, ConvHistory_j) into slot j of (SpecStateRing, SpecConvRing) so
// CommitOrRollback can restore any accepted prefix in O(1).
func (r *RecurrentLayerState) VerifySpecTokens(
	q, k, v, alpha, beta, convIn, convWeight []float32,
	numVerify int,
) ([]float32, error) {
	if err := r.validateTokenInputs(q, k, v, alpha, beta, convIn, convWeight, numVerify); err != nil {
		return nil, err
	}
	if numVerify > r.MaxSpecVerify {
		return nil, fmt.Errorf("recurrent layer state: numVerify (%d) exceeds MaxSpecVerify (%d)", numVerify, r.MaxSpecVerify)
	}

	qkStride := r.NumHeads * r.KeyDim
	vStride := r.NumHeads * r.ValDim
	stateElems := r.StateElems()
	convElems := r.ConvHistoryElems()
	hasConv := len(convIn) == numVerify*r.Channels && len(convWeight) == r.Channels*r.ConvWidth

	out := make([]float32, numVerify*vStride)
	r.inSpecStep = true
	r.specBasePos = r.CommittedPos
	r.activeVerifyTokens = numVerify

	for j := 0; j < numVerify; j++ {
		qTok := q[j*qkStride : (j+1)*qkStride]
		kTok := k[j*qkStride : (j+1)*qkStride]
		vTok := v[j*vStride : (j+1)*vStride]
		aTok := alpha[j*r.NumHeads : (j+1)*r.NumHeads]
		bTok := beta[j*r.NumHeads : (j+1)*r.NumHeads]
		var convTok []float32
		if hasConv {
			convTok = convIn[j*r.Channels : (j+1)*r.Channels]
		}
		outTok := out[j*vStride : (j+1)*vStride]

		r.stepSingleTokenInternal(qTok, kTok, vTok, aTok, bTok, convTok, convWeight, outTok)

		// Checkpoint post-step S_j and ConvHistory_j into slot j of the speculative ring.
		copy(r.SpecStateRing[j*stateElems:(j+1)*stateElems], r.S)
		if convElems > 0 {
			copy(r.SpecConvRing[j*convElems:(j+1)*convElems], r.ConvHistory)
		}
	}

	return out, nil
}

// CommitOrRollback restores the live recurrent state S and short causal conv1d
// history ConvHistory from speculative ring slot acceptedCount (0 <= acceptedCount < activeVerifyTokens),
// corresponding to the state after processing bonus_prev plus acceptedCount accepted
// draft tokens, and advances CommittedPos by acceptedCount + 1 in O(1).
func (r *RecurrentLayerState) CommitOrRollback(acceptedCount int) error {
	if r == nil {
		return errors.New("recurrent layer state: nil receiver")
	}
	if !r.inSpecStep || r.activeVerifyTokens <= 0 {
		return errors.New("recurrent layer state: CommitOrRollback called without active VerifySpecTokens step")
	}
	if acceptedCount < 0 || acceptedCount >= r.activeVerifyTokens {
		return fmt.Errorf("recurrent layer state: acceptedCount %d out of range [0, %d)", acceptedCount, r.activeVerifyTokens)
	}

	stateElems := r.StateElems()
	convElems := r.ConvHistoryElems()

	copy(r.S, r.SpecStateRing[acceptedCount*stateElems:(acceptedCount+1)*stateElems])
	if convElems > 0 {
		copy(r.ConvHistory, r.SpecConvRing[acceptedCount*convElems:(acceptedCount+1)*convElems])
	}

	// Scrub rejected speculative checkpoints beyond acceptedCount so stale draft state cannot leak.
	for j := acceptedCount + 1; j < r.activeVerifyTokens; j++ {
		stateSlice := r.SpecStateRing[j*stateElems : (j+1)*stateElems]
		for i := range stateSlice {
			stateSlice[i] = 0
		}
		if convElems > 0 {
			convSlice := r.SpecConvRing[j*convElems : (j+1)*convElems]
			for i := range convSlice {
				convSlice[i] = 0
			}
		}
	}

	r.CommittedPos = r.specBasePos + acceptedCount + 1
	r.inSpecStep = false
	r.activeVerifyTokens = 0
	return nil
}

// HybridBlockState coordinates a 3-layer hybrid decoder block combining:
//  1. RecurrentLayerState (Gated-DeltaNet / Linear Attention + CausalConv1D)
//  2. SlidingRingKV (Circular sliding-window attention with undo log)
//  3. FullVerifyKV (Full causal attention with speculative append/rollback)
type HybridBlockState struct {
	Recurrent *RecurrentLayerState
	Sliding   *SlidingRingKV
	Full      *FullVerifyKV
}

// NewHybridBlockState constructs a synchronized 3-layer hybrid block state.
func NewHybridBlockState(
	numHeads, keyDim, valDim, channels, convWidth,
	slidingWindow, maxSeqLen, numKVHeads, headDim, maxSpecVerify int,
) (*HybridBlockState, error) {
	rec, err := NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, maxSpecVerify)
	if err != nil {
		return nil, err
	}
	slid, err := NewSlidingRingKV(slidingWindow, numKVHeads, headDim)
	if err != nil {
		return nil, err
	}
	full, err := NewFullVerifyKV(maxSeqLen, numKVHeads, headDim)
	if err != nil {
		return nil, err
	}
	return &HybridBlockState{
		Recurrent: rec,
		Sliding:   slid,
		Full:      full,
	}, nil
}

// CheckInvariants verifies that all 3 layer caches in the hybrid block agree on
// the committed sequence position and have no dangling speculative state.
func (hb *HybridBlockState) CheckInvariants() error {
	if hb == nil || hb.Recurrent == nil || hb.Sliding == nil || hb.Full == nil {
		return errors.New("hybrid block state: nil component")
	}
	recPos := hb.Recurrent.CommittedPos
	slidPos := hb.Sliding.CommittedPos
	fullPos := hb.Full.CommittedLen
	if recPos != slidPos || recPos != fullPos {
		return fmt.Errorf("hybrid block state: position desync recurrent=%d sliding=%d full=%d", recPos, slidPos, fullPos)
	}
	if hb.Recurrent.inSpecStep || hb.Sliding.inSpecStep || hb.Full.SpecLen != 0 {
		return fmt.Errorf("hybrid block state: uncommitted speculative state recurrent=%v sliding=%v fullSpecLen=%d",
			hb.Recurrent.inSpecStep, hb.Sliding.inSpecStep, hb.Full.SpecLen)
	}
	return nil
}
