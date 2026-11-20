//go:build !tpu

package main

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

const (
	ppWavePPFidelityEnv     = "CUDA_PP_WAVEPP_FIDELITY"
	ppWavePPSeqOutEnv       = "CUDA_PP_WAVEPP_SEQ_OUT"
	ppWavePPRef64InEnv      = "CUDA_PP_WAVEPP_REF64_IN"
	ppFidelityPrefixLen     = 128 // 8 blocks of 16 tokens
	ppFidelitySuffixLen     = 16  // 1 block of 16 tokens
	ppFidelityPromptLen     = ppFidelityPrefixLen + ppFidelitySuffixLen
	ppFidelityDecodeTokens  = 32
	ppFidelityCalCount      = 8 // cal-0 (A/A) + 7 null replicates => FalseFailBound = 0.125
	ppFidelityEvalCount     = 3 // eval-0..eval-2 (eval-0 is exact Phase B prompts[1])
)

// ppWavePPFidelityPromptSpec names one deterministic prompt sequence used by
// the Stage 1 FP64 logits fidelity gate.
type ppWavePPFidelityPromptSpec struct {
	ID     string
	Tokens []int32
}

// bf16TruncFloat32Slice rounds each non-NaN element of dst to bfloat16
// (round-to-nearest-even) and back to float32 in place.
func bf16TruncFloat32Slice(dst []float32) {
	for i, x := range dst {
		if x != x {
			continue
		}
		b := math.Float32bits(x)
		b += 0x7fff + (b>>16)&1
		dst[i] = math.Float32frombits(b &^ 0xffff)
	}
}

// scaleFloat32Slice multiplies every element of dst by float32(factor) in place.
func scaleFloat32Slice(dst []float32, factor float64) {
	f := float32(factor)
	for i, x := range dst {
		dst[i] = x * f
	}
}

// shiftPoolBlock shifts physical pool block index blk by offset modulo total.
func shiftPoolBlock(blk, offset, total int) int {
	if total <= 0 {
		return blk
	}
	return ((blk+offset)%total + total) % total
}

// topTwoLogitMargin returns the top-1 and top-2 token IDs, their logit values,
// and the top1 - top2 margin in float64 across the first vocab entries of row.
func topTwoLogitMargin(row []float32, vocab int) (top1Tok int32, top1Val float32, top2Tok int32, top2Val float32, margin float64) {
	n := min(len(row), vocab)
	if n == 0 {
		return -1, 0, -1, 0, 0
	}
	top1Tok, top2Tok = -1, -1
	top1Val = float32(math.Inf(-1))
	top2Val = float32(math.Inf(-1))
	for i := range n {
		v := row[i]
		if top1Tok < 0 || v > top1Val {
			top2Tok, top2Val = top1Tok, top1Val
			top1Tok, top1Val = int32(i), v
		} else if top2Tok < 0 || v > top2Val {
			top2Tok, top2Val = int32(i), v
		}
	}
	if top2Tok < 0 {
		return top1Tok, top1Val, -1, 0, 0
	}
	return top1Tok, top1Val, top2Tok, top2Val, float64(top1Val) - float64(top2Val)
}

func clampTestToken(tok int32, vocab int) int32 {
	if vocab <= 1 {
		return 0
	}
	if tok >= 0 && int(tok) < vocab {
		return tok
	}
	return int32(1 + int(tok)%(vocab-1))
}

// ppWavePPFidelityPrompts constructs the deterministic prompt sets for Stage 1:
//   - warm: exact Phase B prompts[0] used to warm the shared 128-token prefix;
//   - eval: 3 held-out shared-prefix prompts (exact Phase B prompts[1..3], where
//     eval-0 is the prompt that exhibited cross-plan 144->96+48 firstDivPos=1);
//   - cal: 8 independent 144-token prompts strictly disjoint from eval and warm,
//     used solely to calibrate the logprob.Gate (A/A + 7 null replicates).
func ppWavePPFidelityPrompts(bos int32, vocab int) (warm []int32, cal []ppWavePPFidelityPromptSpec, eval []ppWavePPFidelityPromptSpec) {
	bosTok := clampTestToken(bos, vocab)

	systemPrefix := make([]int32, ppFidelityPrefixLen)
	systemPrefix[0] = bosTok
	for i := 1; i < ppFidelityPrefixLen; i++ {
		systemPrefix[i] = clampTestToken(int32(200+(i*17)%2000), vocab)
	}

	makeShared := func(p int) []int32 {
		sfx := make([]int32, ppFidelitySuffixLen)
		for j := range ppFidelitySuffixLen {
			sfx[j] = clampTestToken(int32(1000+p*31+j*7), vocab)
		}
		return append(slices.Clone(systemPrefix), sfx...)
	}

	warm = makeShared(0)

	eval = make([]ppWavePPFidelityPromptSpec, ppFidelityEvalCount)
	for k := range ppFidelityEvalCount {
		eval[k] = ppWavePPFidelityPromptSpec{
			ID:     fmt.Sprintf("eval-%d", k),
			Tokens: makeShared(k + 1),
		}
	}

	cal = make([]ppWavePPFidelityPromptSpec, ppFidelityCalCount)
	for k := range ppFidelityCalCount {
		toks := make([]int32, ppFidelityPromptLen)
		toks[0] = bosTok
		for i := 1; i < ppFidelityPromptLen; i++ {
			toks[i] = clampTestToken(int32(3000+k*997+(i*29)%1500), vocab)
		}
		cal[k] = ppWavePPFidelityPromptSpec{
			ID:     fmt.Sprintf("cal-%d", k),
			Tokens: toks,
		}
	}
	return warm, cal, eval
}

// newPPFidelityRecord constructs a validated-shape logprob.Record for one
// teacher-forced completion scored in raw greedy mode.
func newPPFidelityRecord(enginePath, modelID string, digest *logprob.WeightsDigest, seq logprob.Sequence, cfg logprob.Config, pos []logprob.Position) *logprob.Record {
	return &logprob.Record{
		Schema:   logprob.Schema,
		Engine:   logprob.Engine{Name: "llama-infer", Path: enginePath},
		Model:    logprob.Model{ID: modelID, Weights: digest},
		Sequence: seq,
		Sampling: logprob.Sampling{Method: "argmax"},
		Mode:     "raw",
		DType:    logprob.DType{Logits: "f32", LogSumExp: "f64"},
		Config:   cfg,
		Runtime:  logprobRuntime(),
		Pos:      pos,
	}
}
