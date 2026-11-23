// SPDX-License-Identifier: Apache-2.0

package grammar

import (
	"context"
	"fmt"
	"math"
	"math/rand"
	"sort"
)

const defaultDecodeMaxTokens = 1024

// LogitSource produces raw next-token logits given the tokens generated so far.
type LogitSource interface {
	NextLogits(ctx context.Context, tokens []int) ([]float32, error)
}

// LogitSourceFunc adapts a function to the [LogitSource] interface.
type LogitSourceFunc func(ctx context.Context, tokens []int) ([]float32, error)

// NextLogits calls f(ctx, tokens).
func (f LogitSourceFunc) NextLogits(ctx context.Context, tokens []int) ([]float32, error) {
	return f(ctx, tokens)
}

// DecodeOptions configures constrained decoding in [DecodeLoop].
type DecodeOptions struct {
	// MaxTokens bounds the number of sampling steps (including EOS).
	// If <= 0, defaults to 1024.
	MaxTokens int

	// Temperature scales logits before sampling. Values <= 0 select
	// deterministic greedy (argmax) decoding.
	Temperature float32

	// TopK restricts stochastic sampling to the highest-logit K admissible
	// tokens. Ignored when <= 0 or during greedy decoding.
	TopK int

	// TopP restricts stochastic sampling to the smallest prefix of admissible
	// tokens whose cumulative probability is at least TopP. Ignored when <= 0,
	// >= 1, or during greedy decoding.
	TopP float32

	// Seed initializes the PRNG used when Temperature > 0.
	Seed int64

	// Cache optionally caches bitmasks across equivalent parser states.
	Cache *MaskCache
}

// DecodeConfig bundles a compiled [CFG], [TokenTrie], and [DecodeOptions] for
// repeated calls to [DecodeConfig.Decode].
type DecodeConfig struct {
	Grammar *CFG
	Trie    *TokenTrie
	Options DecodeOptions
}

// Decode runs [DecodeLoop] with c's grammar, trie, and options.
func (c DecodeConfig) Decode(ctx context.Context, src LogitSource) (DecodeResult, error) {
	return DecodeLoop(ctx, c.Grammar, c.Trie, src, c.Options)
}

// MaskStats summarizes bitmask computation over a [DecodeLoop] run.
type MaskStats struct {
	Steps        int
	TotalAllowed int
	MinAllowed   int
	MaxAllowed   int
	CacheHits    int
	CacheMisses  int
}

// DecodeResult holds the generated tokens, decoded bytes/UTF-8 text, and
// bitmask statistics from [DecodeLoop].
type DecodeResult struct {
	Tokens     []int
	Bytes      []byte
	Text       string
	Steps      int
	StoppedEOS bool
	MaskStats  MaskStats
}

// DecodeLoop runs grammar-constrained token generation over src until
// trie.EOSTokenID() is sampled in a completable grammar state (CanFinish()) or
// an error/limit occurs.
//
// At every step DecodeLoop:
//  1. Queries src.NextLogits(ctx, generatedTokens).
//  2. Computes the token bitmask via [CFGMatcher.FillBitmask] (or
//     [CFGMatcher.FillBitmaskCached] when opts.Cache != nil), which admits
//     EOSTokenID if and only if CanFinish() is true.
//  3. Masks disallowed logits to -Inf on a private copy of the logits slice.
//  4. Samples the next token via greedy argmax (Temperature <= 0) or seeded
//     temperature / top-k / top-p sampling (Temperature > 0).
//  5. Stops cleanly when EOSTokenID is sampled (verifying CanFinish()), or
//     atomically advances the matcher via [CFGMatcher.AcceptToken].
func DecodeLoop(ctx context.Context, cfg *CFG, trie *TokenTrie, src LogitSource, opts DecodeOptions) (DecodeResult, error) {
	var res DecodeResult
	if ctx == nil {
		ctx = context.Background()
	}
	if cfg == nil {
		return res, fmt.Errorf("cudagrammar: nil cfg")
	}
	if trie == nil || trie.VocabSize() <= 0 {
		return res, fmt.Errorf("cudagrammar: nil or empty token trie")
	}
	if src == nil {
		return res, fmt.Errorf("cudagrammar: nil logit source")
	}

	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = defaultDecodeMaxTokens
	}
	if math.IsNaN(float64(opts.Temperature)) || math.IsInf(float64(opts.Temperature), 0) {
		return res, fmt.Errorf("cudagrammar: invalid temperature %v", opts.Temperature)
	}
	if math.IsNaN(float64(opts.TopP)) || math.IsInf(float64(opts.TopP), 0) {
		return res, fmt.Errorf("cudagrammar: invalid top_p %v", opts.TopP)
	}

	m := cfg.Match()
	vocabSize := trie.VocabSize()
	eosID := trie.EOSTokenID()
	vocabFn := trie.Vocab()

	maskWords := make([]uint32, trie.Words())
	maskedLogits := make([]float32, vocabSize)
	negInf := float32(math.Inf(-1))

	var rng *rand.Rand
	if opts.Temperature > 0 {
		rng = rand.New(rand.NewSource(opts.Seed))
	}

	var outBytes []byte
	for step := 0; step < maxTokens; step++ {
		if err := ctx.Err(); err != nil {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, err
		}

		rawLogits, err := src.NextLogits(ctx, res.Tokens)
		if err != nil {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, fmt.Errorf("cudagrammar: logit source at step %d: %w", step, err)
		}
		if len(rawLogits) < vocabSize {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, fmt.Errorf("cudagrammar: logit slice length %d < vocab size %d at step %d", len(rawLogits), vocabSize, step)
		}

		var allowed int
		var hit bool
		if opts.Cache != nil {
			allowed, hit, err = m.FillBitmaskCached(trie, opts.Cache, maskWords)
		} else {
			allowed, err = m.FillBitmask(trie, maskWords)
		}
		if err != nil {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, err
		}

		res.MaskStats.Steps++
		res.MaskStats.TotalAllowed += allowed
		if res.MaskStats.Steps == 1 || allowed < res.MaskStats.MinAllowed {
			res.MaskStats.MinAllowed = allowed
		}
		if allowed > res.MaskStats.MaxAllowed {
			res.MaskStats.MaxAllowed = allowed
		}
		if opts.Cache != nil {
			if hit {
				res.MaskStats.CacheHits++
			} else {
				res.MaskStats.CacheMisses++
			}
		}

		if allowed == 0 {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, fmt.Errorf("cudagrammar: no admissible tokens at step %d (pos=%d, canFinish=%v)", step, m.Pos(), m.CanFinish())
		}

		// Copy logits and mask all disallowed tokens to -Inf.
		copy(maskedLogits, rawLogits[:vocabSize])
		for id := 0; id < vocabSize; id++ {
			if (maskWords[id/32] & (uint32(1) << uint(id%32))) == 0 {
				maskedLogits[id] = negInf
			}
		}

		var tokID int
		if opts.Temperature <= 0 {
			tokID = sampleGreedyMasked(maskedLogits, maskWords)
		} else {
			tokID = sampleStochasticMasked(maskedLogits, maskWords, opts.Temperature, opts.TopK, opts.TopP, rng)
		}
		res.Steps++

		if eosID >= 0 && tokID == eosID {
			if !m.CanFinish() {
				res.Bytes = outBytes
				res.Text = string(outBytes)
				return res, fmt.Errorf("cudagrammar: eos sampled at step %d while grammar cannot finish (pos=%d)", step, m.Pos())
			}
			if err := m.Finish(); err != nil {
				res.Bytes = outBytes
				res.Text = string(outBytes)
				return res, err
			}
			res.StoppedEOS = true
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, nil
		}

		if err := m.AcceptToken(vocabFn, tokID); err != nil {
			res.Bytes = outBytes
			res.Text = string(outBytes)
			return res, fmt.Errorf("cudagrammar: step %d sampled token %d rejected: %w", step, tokID, err)
		}
		res.Tokens = append(res.Tokens, tokID)
		outBytes = append(outBytes, trie.tokens[tokID]...)
	}

	res.Bytes = outBytes
	res.Text = string(outBytes)
	return res, fmt.Errorf("cudagrammar: max tokens (%d) reached without EOS (pos=%d, canFinish=%v)", maxTokens, m.Pos(), m.CanFinish())
}

func isAllowedBit(words []uint32, id int) bool {
	return (words[id/32] & (uint32(1) << uint(id%32))) != 0
}

func sampleGreedyMasked(logits []float32, mask []uint32) int {
	bestID := -1
	bestVal := float64(math.Inf(-1))
	for id, v := range logits {
		if !isAllowedBit(mask, id) {
			continue
		}
		fv := float64(v)
		if math.IsNaN(fv) {
			fv = math.Inf(-1)
		}
		if bestID < 0 || fv > bestVal {
			bestID = id
			bestVal = fv
		}
	}
	return bestID
}

type scoredToken struct {
	id    int
	logit float64
}

func sampleStochasticMasked(logits []float32, mask []uint32, temp float32, topK int, topP float32, rng *rand.Rand) int {
	invT := 1.0 / float64(temp)
	var cands []scoredToken
	for id, v := range logits {
		if !isAllowedBit(mask, id) {
			continue
		}
		fv := float64(v)
		if math.IsNaN(fv) {
			fv = math.Inf(-1)
		} else if !math.IsInf(fv, 0) {
			fv *= invT
		}
		cands = append(cands, scoredToken{id: id, logit: fv})
	}
	if len(cands) == 1 {
		return cands[0].id
	}

	// Deterministic descending sort by scaled logit, tie-break by ascending id.
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].logit != cands[j].logit {
			return cands[i].logit > cands[j].logit
		}
		return cands[i].id < cands[j].id
	})

	if topK > 0 && topK < len(cands) {
		cands = cands[:topK]
	}

	// Handle degenerate all -Inf or +Inf logits safely.
	maxL := cands[0].logit
	if math.IsInf(maxL, -1) {
		return cands[rng.Intn(len(cands))].id
	}
	if math.IsInf(maxL, +1) {
		infCount := 0
		for _, c := range cands {
			if math.IsInf(c.logit, +1) {
				infCount++
			}
		}
		return cands[rng.Intn(infCount)].id
	}

	weights := make([]float64, len(cands))
	sum := 0.0
	for i, c := range cands {
		w := math.Exp(c.logit - maxL)
		weights[i] = w
		sum += w
	}

	// Apply nucleus (top-p) truncation while keeping at least 1 candidate.
	n := len(cands)
	if topP > 0 && topP < 1 && sum > 0 {
		cum := 0.0
		keep := 0
		for i := 0; i < n; i++ {
			cum += weights[i] / sum
			keep = i + 1
			if cum >= float64(topP) {
				break
			}
		}
		if keep < 1 {
			keep = 1
		}
		n = keep
		sum = 0.0
		for i := 0; i < n; i++ {
			sum += weights[i]
		}
	}

	if sum <= 0 || math.IsNaN(sum) {
		return cands[0].id
	}
	r := rng.Float64() * sum
	acc := 0.0
	for i := 0; i < n; i++ {
		acc += weights[i]
		if r < acc {
			return cands[i].id
		}
	}
	return cands[n-1].id
}
