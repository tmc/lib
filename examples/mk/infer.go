package main

import (
	"bytes"
	"context"
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

func init() {
	registerSubcommand("infer", runInferCmd)
}

//go:embed sampling.cu
var samplingCUSource string

// SamplingCUSource returns the embedded CUDA C++ source for sampling.cu.
func SamplingCUSource() string {
	return samplingCUSource
}

// SamplingKernelNames returns the exported CUDA C++ kernel entrypoints in sampling.cu.
func SamplingKernelNames() []string {
	return []string{
		"mk_apply_repetition_penalty_and_temp",
		"mk_sample_top_k_top_p_min_p",
		"mk_spec_rejection_sample",
	}
}

// SamplingConfig parameterizes logit penalties, temperature scaling, Top-K,
// nucleus Top-P, Min-P filtering, and counter-based PRNG seeding.
type SamplingConfig struct {
	Temperature       float32 `json:"temperature"`
	TopK              int     `json:"top_k"`
	TopP              float32 `json:"top_p"`
	MinP              float32 `json:"min_p"`
	RepetitionPenalty float32 `json:"repetition_penalty"`
	FrequencyPenalty  float32 `json:"frequency_penalty"`
	PresencePenalty   float32 `json:"presence_penalty"`
	Seed              uint64  `json:"seed"`
}

// DefaultSamplingConfig returns a deterministic greedy sampling configuration.
func DefaultSamplingConfig() SamplingConfig {
	return SamplingConfig{
		Temperature:       0.0,
		TopK:              0,
		TopP:              1.0,
		MinP:              0.0,
		RepetitionPenalty: 1.0,
		FrequencyPenalty:  0.0,
		PresencePenalty:   0.0,
		Seed:              42,
	}
}

// Validate checks structural invariants on SamplingConfig.
func (c SamplingConfig) Validate() error {
	if math.IsNaN(float64(c.Temperature)) || math.IsInf(float64(c.Temperature), 0) || c.Temperature < 0 {
		return fmt.Errorf("sampling config: temperature (%g) must be >= 0", c.Temperature)
	}
	if c.TopK < 0 {
		return fmt.Errorf("sampling config: top_k (%d) must be >= 0", c.TopK)
	}
	if math.IsNaN(float64(c.TopP)) || c.TopP < 0 || c.TopP > 1.0 {
		return fmt.Errorf("sampling config: top_p (%g) must be in [0, 1]", c.TopP)
	}
	if math.IsNaN(float64(c.MinP)) || c.MinP < 0 || c.MinP > 1.0 {
		return fmt.Errorf("sampling config: min_p (%g) must be in [0, 1]", c.MinP)
	}
	if math.IsNaN(float64(c.RepetitionPenalty)) || c.RepetitionPenalty < 0 {
		return fmt.Errorf("sampling config: repetition_penalty (%g) must be >= 0", c.RepetitionPenalty)
	}
	if math.IsNaN(float64(c.FrequencyPenalty)) || math.IsInf(float64(c.FrequencyPenalty), 0) {
		return fmt.Errorf("sampling config: invalid frequency_penalty (%g)", c.FrequencyPenalty)
	}
	if math.IsNaN(float64(c.PresencePenalty)) || math.IsInf(float64(c.PresencePenalty), 0) {
		return fmt.Errorf("sampling config: invalid presence_penalty (%g)", c.PresencePenalty)
	}
	return nil
}

// mixCounter64 implements the SplitMix64 bijection matching mk_sampling_device::mix64 in sampling.cu.
func mixCounter64(z uint64) uint64 {
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// SampleUniform01 returns a deterministic float32 in [0, 1) from (seed, step, substep)
// matching mk_sampling_device::uniform01_counter in sampling.cu.
func SampleUniform01(seed, step, substep uint64) float32 {
	z := mixCounter64(seed + 0x9e3779b97f4a7c15)
	z = mixCounter64(z ^ (step * 0xbf58476d1ce4e5b9))
	bits := mixCounter64(z + substep*0x94d049bb133111eb)
	u24 := uint32(bits >> 40)
	return float32(u24) * (1.0 / 16777216.0)
}

// ApplyPenaltiesAndTemperature applies repetition, frequency, and presence penalties
// over seenTokens and scales logits by 1 / Temperature when Temperature > 0.
// Reference host implementation of mk_apply_repetition_penalty_and_temp.
func ApplyPenaltiesAndTemperature(logits []float32, seenTokens []int32, cfg SamplingConfig) ([]float32, error) {
	if len(logits) == 0 {
		return nil, errors.New("apply penalties: empty logits slice")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}

	vocabSize := len(logits)
	out := make([]float32, vocabSize)
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("apply penalties: NaN/Inf at logit index %d", i)
		}
		out[i] = v
	}

	applyRep := cfg.RepetitionPenalty > 0 && cfg.RepetitionPenalty != 1.0
	applyFreq := cfg.FrequencyPenalty != 0
	applyPres := cfg.PresencePenalty != 0

	if len(seenTokens) > 0 && (applyRep || applyFreq || applyPres) {
		counts := make(map[int32]int, len(seenTokens))
		for _, tok := range seenTokens {
			if int(tok) >= 0 && int(tok) < vocabSize {
				counts[tok]++
			}
		}
		for tok, cnt := range counts {
			if cnt <= 0 {
				continue
			}
			val := out[tok]
			if applyRep {
				if val > 0 {
					val /= cfg.RepetitionPenalty
				} else {
					val *= cfg.RepetitionPenalty
				}
			}
			if applyFreq {
				val -= float32(cnt) * cfg.FrequencyPenalty
			}
			if applyPres {
				val -= cfg.PresencePenalty
			}
			out[tok] = val
		}
	}

	if cfg.Temperature > 0 {
		invTemp := 1.0 / cfg.Temperature
		for i := range out {
			out[i] *= invTemp
		}
	}
	return out, nil
}

// SampleTokenHost applies repetition/frequency/presence penalties, temperature scaling,
// Top-K, Min-P (p_i >= min_p * p_max), and nucleus Top-P filtering to logits, returning
// the sampled token ID, its post-filter probability, and the full normalized target
// probability distribution over [0, len(logits)).
// Reference host implementation of mk_apply_repetition_penalty_and_temp + mk_sample_top_k_top_p_min_p.
func SampleTokenHost(logits []float32, seenTokens []int32, cfg SamplingConfig, step uint64) (token int32, prob float32, dist []float32, err error) {
	scaled, err := ApplyPenaltiesAndTemperature(logits, seenTokens, cfg)
	if err != nil {
		return 0, 0, nil, err
	}
	vocabSize := len(scaled)
	dist = make([]float32, vocabSize)

	// Find max logit and deterministic ArgMax (tie-breaking on lowest token ID).
	maxLogit := float32(-math.MaxFloat32)
	bestTok := 0
	for v, val := range scaled {
		if val > maxLogit {
			maxLogit = val
			bestTok = v
		}
	}

	// Deterministic ArgMax path when Temperature == 0 or TopK == 1.
	if cfg.Temperature <= 0 || cfg.TopK == 1 {
		dist[bestTok] = 1.0
		return int32(bestTok), 1.0, dist, nil
	}

	// Compute base softmax probabilities and p_max.
	type cand struct {
		tok  int
		prob float32
	}
	cands := make([]cand, vocabSize)
	var sumExp float64
	for v, val := range scaled {
		e := math.Exp(float64(val - maxLogit))
		sumExp += e
		cands[v] = cand{tok: v, prob: float32(e)}
	}
	if sumExp <= 0 || math.IsNaN(sumExp) {
		dist[bestTok] = 1.0
		return int32(bestTok), 1.0, dist, nil
	}
	invSum := float32(1.0 / sumExp)
	var pMax float32
	for i := range cands {
		cands[i].prob *= invSum
		if cands[i].prob > pMax {
			pMax = cands[i].prob
		}
	}

	// Sort candidates in descending probability order; ties broken by smaller token ID.
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].prob != cands[j].prob {
			return cands[i].prob > cands[j].prob
		}
		return cands[i].tok < cands[j].tok
	})

	active := len(cands)

	// 1. Top-K filter.
	if cfg.TopK > 0 && cfg.TopK < active {
		active = cfg.TopK
	}

	// 2. Min-P filter: keep tokens with p_i >= min_p * p_max (always keep at least top-1).
	if cfg.MinP > 0 {
		threshold := cfg.MinP * pMax
		kept := 0
		for i := 0; i < active; i++ {
			if i == 0 || cands[i].prob >= threshold {
				kept++
			} else {
				break
			}
		}
		active = kept
	}

	// 3. Top-P (nucleus) filter: keep smallest prefix whose cumulative probability >= top_p.
	if cfg.TopP > 0 && cfg.TopP < 1.0 {
		var cum float32
		kept := 0
		for i := 0; i < active; i++ {
			cum += cands[i].prob
			kept++
			if cum >= cfg.TopP {
				break
			}
		}
		active = kept
	}

	if active <= 0 {
		active = 1
	}

	// Renormalize filtered distribution.
	var normSum float64
	for i := 0; i < active; i++ {
		normSum += float64(cands[i].prob)
	}
	if normSum <= 0 {
		dist[bestTok] = 1.0
		return int32(bestTok), 1.0, dist, nil
	}
	invNorm := float32(1.0 / normSum)
	for i := 0; i < active; i++ {
		p := cands[i].prob * invNorm
		cands[i].prob = p
		dist[cands[i].tok] = p
	}

	u := SampleUniform01(cfg.Seed, step, 0)
	chosen := SampleCategoricalFromUniform(dist, u)
	return chosen, dist[chosen], dist, nil
}

// SampleCategoricalFromUniform samples a token index from a normalized probability
// distribution dist using a uniform variate u in [0, 1).
func SampleCategoricalFromUniform(dist []float32, u float32) int32 {
	var cdf float32
	lastNonZero := int32(0)
	for i, p := range dist {
		if p > 0 {
			lastNonZero = int32(i)
			cdf += p
			if u < cdf {
				return int32(i)
			}
		}
	}
	return lastNonZero
}

// StochasticSpecResult holds the verification outcome of lossless stochastic
// speculative rejection sampling (mk_spec_rejection_sample).
type StochasticSpecResult struct {
	DraftTokens    []int32   `json:"draft_tokens"`
	AcceptedCount  int       `json:"accepted_count"`
	BonusToken     int32     `json:"bonus_token"`
	EmittedTokens  []int32   `json:"emitted_tokens"`
	SelectedTapRow int       `json:"selected_tap_row"`
	AcceptProbs    []float32 `json:"accept_probs"`
	ResampledFrom  string    `json:"resampled_from"`
	ResidualDist   []float32 `json:"-"`
}

// VerifySpeculativeStochasticHost executes lossless speculative rejection sampling
// (Leviathan et al. / Chen et al.) across K drafted tokens:
//   - For each draft position j in [0, K), accepts draftTokens[j] with probability
//     min(1, p_target_j(d_j) / p_draft_j(d_j)).
//   - On the first rejection at index j, samples a replacement bonus token from the
//     normalized residual distribution norm(max(0, p_target_j - p_draft_j)).
//   - If all K draft tokens are accepted and len(targetProbs) > K, samples the bonus
//     token from targetProbs[K].
//
// This guarantees that the marginal distribution of every emitted token is identical
// to p_target regardless of how inaccurate p_draft is.
func VerifySpeculativeStochasticHost(
	draftTokens []int32,
	draftProbs [][]float32,
	targetProbs [][]float32,
	seed uint64,
	step uint64,
) (*StochasticSpecResult, error) {
	k := len(draftTokens)
	if k == 0 {
		return nil, errors.New("stochastic speculative verify: empty draftTokens")
	}
	if len(draftProbs) != k {
		return nil, fmt.Errorf("stochastic speculative verify: draftProbs len %d != draftK %d", len(draftProbs), k)
	}
	if len(targetProbs) < k || len(targetProbs) > k+1 {
		return nil, fmt.Errorf("stochastic speculative verify: targetProbs len %d must be %d or %d", len(targetProbs), k, k+1)
	}
	vocabSize := len(draftProbs[0])
	if vocabSize == 0 {
		return nil, errors.New("stochastic speculative verify: empty vocab distribution")
	}
	for j := 0; j < k; j++ {
		if len(draftProbs[j]) != vocabSize {
			return nil, fmt.Errorf("stochastic speculative verify: draftProbs[%d] len %d != %d", j, len(draftProbs[j]), vocabSize)
		}
		if int(draftTokens[j]) < 0 || int(draftTokens[j]) >= vocabSize {
			return nil, fmt.Errorf("stochastic speculative verify: draftTokens[%d]=%d out of range [0, %d)", j, draftTokens[j], vocabSize)
		}
	}
	for j := 0; j < len(targetProbs); j++ {
		if len(targetProbs[j]) != vocabSize {
			return nil, fmt.Errorf("stochastic speculative verify: targetProbs[%d] len %d != %d", j, len(targetProbs[j]), vocabSize)
		}
	}

	emitted := make([]int32, 0, k+1)
	acceptProbs := make([]float32, 0, k)
	accepted := 0

	for j := 0; j < k; j++ {
		dTok := draftTokens[j]
		pTarget := targetProbs[j][dTok]
		pDraft := draftProbs[j][dTok]

		var alpha float32
		if pDraft <= 0 {
			if pTarget > 0 {
				alpha = 1.0
			} else {
				alpha = 0.0
			}
		} else {
			ratio := pTarget / pDraft
			if ratio >= 1.0 {
				alpha = 1.0
			} else if ratio > 0 {
				alpha = ratio
			}
		}
		acceptProbs = append(acceptProbs, alpha)

		uAccept := SampleUniform01(seed, step, uint64(j*2))
		if uAccept < alpha {
			emitted = append(emitted, dTok)
			accepted++
			continue
		}

		// Rejected at position j: construct normalized residual max(0, p_target_j - p_draft_j).
		residual := make([]float32, vocabSize)
		var mass float64
		for v := 0; v < vocabSize; v++ {
			diff := targetProbs[j][v] - draftProbs[j][v]
			if diff > 0 {
				residual[v] = diff
				mass += float64(diff)
			}
		}
		if mass > 0 {
			invMass := float32(1.0 / mass)
			for v := range residual {
				residual[v] *= invMass
			}
		} else {
			copy(residual, targetProbs[j])
		}

		uRes := SampleUniform01(seed, step, uint64(j*2+1))
		replacement := SampleCategoricalFromUniform(residual, uRes)
		emitted = append(emitted, replacement)
		return &StochasticSpecResult{
			DraftTokens:    append([]int32(nil), draftTokens...),
			AcceptedCount:  accepted,
			BonusToken:     replacement,
			EmittedTokens:  emitted,
			SelectedTapRow: accepted,
			AcceptProbs:    acceptProbs,
			ResampledFrom:  "residual",
			ResidualDist:   residual,
		}, nil
	}

	// All K draft tokens were accepted.
	if len(targetProbs) > k {
		uBonus := SampleUniform01(seed, step, uint64(k*2+1))
		bonus := SampleCategoricalFromUniform(targetProbs[k], uBonus)
		emitted = append(emitted, bonus)
		return &StochasticSpecResult{
			DraftTokens:    append([]int32(nil), draftTokens...),
			AcceptedCount:  k,
			BonusToken:     bonus,
			EmittedTokens:  emitted,
			SelectedTapRow: k,
			AcceptProbs:    acceptProbs,
			ResampledFrom:  "target_bonus",
			ResidualDist:   append([]float32(nil), targetProbs[k]...),
		}, nil
	}

	lastTok := emitted[len(emitted)-1]
	return &StochasticSpecResult{
		DraftTokens:    append([]int32(nil), draftTokens...),
		AcceptedCount:  k,
		BonusToken:     lastTok,
		EmittedTokens:  emitted,
		SelectedTapRow: k - 1,
		AcceptProbs:    acceptProbs,
		ResampledFrom:  "accepted_all",
	}, nil
}

// Tokenizer implements a pure-Go subword BPE and reversible byte-level tokenizer
// compatible with standard tokenizer.json files and synthetic checkpoints.
type Tokenizer struct {
	VocabSize   int               `json:"vocab_size"`
	TokenToID   map[string]int32  `json:"-"`
	IDToToken   map[int32]string  `json:"-"`
	MergeRanks  map[[2]string]int `json:"-"`
	AddedTokens []AddedToken      `json:"added_tokens,omitempty"`
	SpecialIDs  map[int32]bool    `json:"-"`
	BOSID       int32             `json:"bos_id"`
	EOSID       int32             `json:"eos_id"`
	UNKID       int32             `json:"unk_id"`
}

// AddedToken represents a special or user-added token entry in tokenizer.json.
type AddedToken struct {
	ID      int32  `json:"id"`
	Content string `json:"content"`
	Special bool   `json:"special"`
}

type rawTokenizerJSON struct {
	AddedTokens []AddedToken `json:"added_tokens"`
	Model       struct {
		Type   string            `json:"type"`
		Vocab  map[string]int32  `json:"vocab"`
		Merges []json.RawMessage `json:"merges"`
	} `json:"model"`
}

// LoadTokenizerJSON loads a standard tokenizer.json file from disk.
func LoadTokenizerJSON(path string) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open tokenizer %s: %w", path, err)
	}
	defer f.Close()
	return ParseTokenizerJSON(f, 0)
}

// ParseTokenizerJSON parses a tokenizer.json stream into a Tokenizer.
// Supports both string ("a b") and 2-element array (["a", "b"]) BPE merge encodings.
func ParseTokenizerJSON(r io.Reader, vocabSizeHint int) (*Tokenizer, error) {
	if r == nil {
		return nil, errors.New("parse tokenizer json: nil reader")
	}
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("read tokenizer json: %w", err)
	}
	var raw rawTokenizerJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("decode tokenizer json: %w", err)
	}
	if len(raw.Model.Vocab) == 0 && len(raw.AddedTokens) == 0 {
		return nil, errors.New("parse tokenizer json: empty model.vocab and added_tokens")
	}

	tokToID := make(map[string]int32, len(raw.Model.Vocab)+len(raw.AddedTokens))
	idToTok := make(map[int32]string, len(raw.Model.Vocab)+len(raw.AddedTokens))
	specialIDs := make(map[int32]bool)
	maxID := int32(-1)

	for k, id := range raw.Model.Vocab {
		tokToID[k] = id
		idToTok[id] = k
		if id > maxID {
			maxID = id
		}
	}
	for _, at := range raw.AddedTokens {
		tokToID[at.Content] = at.ID
		idToTok[at.ID] = at.Content
		if at.Special {
			specialIDs[at.ID] = true
		}
		if at.ID > maxID {
			maxID = at.ID
		}
	}

	mergeRanks := make(map[[2]string]int, len(raw.Model.Merges))
	for rank, rawMerge := range raw.Model.Merges {
		var pairStr string
		if err := json.Unmarshal(rawMerge, &pairStr); err == nil {
			parts := strings.SplitN(pairStr, " ", 2)
			if len(parts) == 2 {
				mergeRanks[[2]string{parts[0], parts[1]}] = rank
			}
			continue
		}
		var pairArr []string
		if err := json.Unmarshal(rawMerge, &pairArr); err == nil && len(pairArr) == 2 {
			mergeRanks[[2]string{pairArr[0], pairArr[1]}] = rank
		}
	}

	vSize := int(maxID) + 1
	if vocabSizeHint > vSize {
		vSize = vocabSizeHint
	}
	if vSize <= 0 {
		vSize = 256
	}

	t := &Tokenizer{
		VocabSize:   vSize,
		TokenToID:   tokToID,
		IDToToken:   idToTok,
		MergeRanks:  mergeRanks,
		AddedTokens: raw.AddedTokens,
		SpecialIDs:  specialIDs,
		BOSID:       1,
		EOSID:       2,
		UNKID:       3,
	}
	if id, ok := tokToID["<bos>"]; ok {
		t.BOSID = id
	} else if id, ok := tokToID["<s>"]; ok {
		t.BOSID = id
	} else if id, ok := tokToID["<|begin_of_text|>"]; ok {
		t.BOSID = id
	}
	if id, ok := tokToID["<eos>"]; ok {
		t.EOSID = id
	} else if id, ok := tokToID["</s>"]; ok {
		t.EOSID = id
	}
	if id, ok := tokToID["<unk>"]; ok {
		t.UNKID = id
	}
	return t, nil
}

// NewByteLevelTokenizer builds a deterministic reversible BPE + byte-level fallback
// tokenizer bounded to vocabSize.
func NewByteLevelTokenizer(vocabSize int) *Tokenizer {
	if vocabSize <= 0 {
		vocabSize = 512
	}
	tokToID := make(map[string]int32, vocabSize)
	idToTok := make(map[int32]string, vocabSize)
	specialIDs := make(map[int32]bool)
	var added []AddedToken

	nextID := int32(0)
	addTok := func(s string, special bool) int32 {
		if int(nextID) >= vocabSize {
			return nextID - 1
		}
		if existing, exists := tokToID[s]; exists {
			return existing
		}
		id := nextID
		nextID++
		tokToID[s] = id
		idToTok[id] = s
		if special {
			specialIDs[id] = true
			added = append(added, AddedToken{ID: id, Content: s, Special: true})
		}
		return id
	}

	addTok("<pad>", true)
	bosID := addTok("<bos>", true)
	eosID := addTok("<eos>", true)
	unkID := addTok("<unk>", true)

	// Register printable ASCII characters first so small vocabularies still cover text cleanly.
	for b := byte(32); b <= 126; b++ {
		if int(nextID) >= vocabSize {
			break
		}
		addTok(string([]byte{b}), false)
	}
	addTok("\n", false)
	addTok("\t", false)

	// Register common subword stems and words + BPE merges.
	type mergeDef struct {
		a, b string
	}
	commonMerges := []mergeDef{
		{"H", "e"},
		{"He", "l"},
		{"Hel", "l"},
		{"Hell", "o"},
		{" ", "w"},
		{" w", "o"},
		{" wo", "r"},
		{" wor", "l"},
		{" worl", "d"},
		{"t", "h"},
		{"th", "e"},
		{" ", "t"},
		{" t", "he"},
		{"i", "n"},
		{"in", "g"},
		{"e", "r"},
		{"o", "n"},
		{"a", "n"},
		{"r", "e"},
		{"s", "t"},
		{"c", "o"},
		{"m", "o"},
		{"d", "e"},
		{"l", "e"},
	}

	mergeRanks := make(map[[2]string]int, len(commonMerges))
	for rank, m := range commonMerges {
		merged := m.a + m.b
		if int(nextID) >= vocabSize {
			break
		}
		addTok(merged, false)
		mergeRanks[[2]string{m.a, m.b}] = rank
	}

	// Fill any remaining slots up to 256 byte fallback tokens `<0xXX>` and indexed subwords.
	for b := 0; b < 256 && int(nextID) < vocabSize; b++ {
		addTok(fmt.Sprintf("<0x%02X>", b), false)
	}
	for int(nextID) < vocabSize {
		addTok(fmt.Sprintf("tok_%d", nextID), false)
	}

	return &Tokenizer{
		VocabSize:   vocabSize,
		TokenToID:   tokToID,
		IDToToken:   idToTok,
		MergeRanks:  mergeRanks,
		AddedTokens: added,
		SpecialIDs:  specialIDs,
		BOSID:       bosID,
		EOSID:       eosID,
		UNKID:       unkID,
	}
}

// MarshalJSON serializes the Tokenizer in standard HuggingFace tokenizer.json format.
func (t *Tokenizer) MarshalJSON() ([]byte, error) {
	type mergeEntry struct {
		pair [2]string
		rank int
	}
	entries := make([]mergeEntry, 0, len(t.MergeRanks))
	for k, r := range t.MergeRanks {
		entries = append(entries, mergeEntry{pair: k, rank: r})
	}
	sort.Slice(entries, func(i, j int) bool {
		return entries[i].rank < entries[j].rank
	})
	merges := make([]string, len(entries))
	for i, e := range entries {
		merges[i] = e.pair[0] + " " + e.pair[1]
	}

	payload := map[string]any{
		"version":      "1.0",
		"added_tokens": t.AddedTokens,
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  t.TokenToID,
			"merges": merges,
		},
	}
	return json.MarshalIndent(payload, "", "  ")
}

// WriteTokenizerJSON writes the tokenizer to path in standard tokenizer.json format.
func (t *Tokenizer) WriteTokenizerJSON(path string) error {
	raw, err := json.Marshal(t)
	if err != nil {
		return fmt.Errorf("marshal tokenizer: %w", err)
	}
	return os.WriteFile(path, raw, 0o644)
}

// Encode converts text into a slice of token IDs using added_tokens matching,
// pre-tokenization into words (with leading space attachment), BPE merge ranking,
// and byte-level fallback.
func (t *Tokenizer) Encode(text string) []int32 {
	if t == nil || t.VocabSize <= 0 {
		return []int32{1}
	}
	if text == "" {
		return []int32{t.BOSID % int32(t.VocabSize)}
	}

	var out []int32
	remaining := text

	for len(remaining) > 0 {
		// Check if remaining starts with an added/special token.
		matchedAdded := false
		for _, at := range t.AddedTokens {
			if at.Content != "" && strings.HasPrefix(remaining, at.Content) {
				out = append(out, t.clampID(at.ID))
				remaining = remaining[len(at.Content):]
				matchedAdded = true
				break
			}
		}
		if matchedAdded {
			continue
		}

		// Find earliest occurrence of any added token so we only BPE-encode up to it.
		chunkEnd := len(remaining)
		for _, at := range t.AddedTokens {
			if at.Content == "" {
				continue
			}
			if idx := strings.Index(remaining, at.Content); idx > 0 && idx < chunkEnd {
				chunkEnd = idx
			}
		}
		segment := remaining[:chunkEnd]
		remaining = remaining[chunkEnd:]

		words := splitPreTokenizeWords(segment)
		for _, word := range words {
			out = append(out, t.encodeWordBPE(word)...)
		}
	}

	if len(out) == 0 {
		out = append(out, t.clampID(t.BOSID))
	}
	return out
}

func splitPreTokenizeWords(s string) []string {
	var words []string
	var cur strings.Builder
	for i, r := range s {
		if r == ' ' && i > 0 && cur.Len() > 0 {
			words = append(words, cur.String())
			cur.Reset()
		}
		cur.WriteRune(r)
		if unicode.IsPunct(r) && cur.Len() > 0 {
			words = append(words, cur.String())
			cur.Reset()
		}
	}
	if cur.Len() > 0 {
		words = append(words, cur.String())
	}
	return words
}

func (t *Tokenizer) encodeWordBPE(word string) []int32 {
	if id, ok := t.TokenToID[word]; ok {
		return []int32{t.clampID(id)}
	}
	// Check GPT-2 style 'Ġ' or SentencePiece '▁' space prefix.
	if strings.HasPrefix(word, " ") {
		gWord := "Ġ" + word[1:]
		if id, ok := t.TokenToID[gWord]; ok {
			return []int32{t.clampID(id)}
		}
		spWord := "▁" + word[1:]
		if id, ok := t.TokenToID[spWord]; ok {
			return []int32{t.clampID(id)}
		}
	}

	runes := []rune(word)
	symbols := make([]string, len(runes))
	for i, r := range runes {
		symbols[i] = string(r)
	}

	if len(t.MergeRanks) > 0 && len(symbols) > 1 {
		for len(symbols) > 1 {
			bestRank := int(^uint(0) >> 1)
			bestIdx := -1
			for i := 0; i < len(symbols)-1; i++ {
				pair := [2]string{symbols[i], symbols[i+1]}
				if rank, ok := t.MergeRanks[pair]; ok && rank < bestRank {
					bestRank = rank
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				break
			}
			merged := symbols[bestIdx] + symbols[bestIdx+1]
			next := make([]string, 0, len(symbols)-1)
			next = append(next, symbols[:bestIdx]...)
			next = append(next, merged)
			next = append(next, symbols[bestIdx+2:]...)
			symbols = next
		}
	}

	var ids []int32
	for _, sym := range symbols {
		if id, ok := t.TokenToID[sym]; ok {
			ids = append(ids, t.clampID(id))
			continue
		}
		// Fallback to individual UTF-8 bytes (`<0xXX>` or modulo token ID).
		rawBytes := []byte(sym)
		for _, b := range rawBytes {
			hexTok := fmt.Sprintf("<0x%02X>", b)
			if id, ok := t.TokenToID[hexTok]; ok {
				ids = append(ids, t.clampID(id))
			} else if id, ok := t.TokenToID[string([]byte{b})]; ok {
				ids = append(ids, t.clampID(id))
			} else {
				ids = append(ids, t.clampID(int32(b)))
			}
		}
	}
	return ids
}

func (t *Tokenizer) clampID(id int32) int32 {
	if t.VocabSize <= 0 {
		return 0
	}
	v := int32(t.VocabSize)
	return ((id % v) + v) % v
}

// Decode converts a slice of token IDs back into a UTF-8 string.
func (t *Tokenizer) Decode(tokens []int32) string {
	if t == nil {
		return ""
	}
	var out bytes.Buffer
	for _, id := range tokens {
		if t.SpecialIDs[id] {
			continue
		}
		piece, ok := t.IDToToken[id]
		if !ok {
			out.WriteString(fmt.Sprintf("[%d]", id))
			continue
		}
		if len(piece) == 6 && strings.HasPrefix(piece, "<0x") && strings.HasSuffix(piece, ">") {
			var b byte
			if _, err := fmt.Sscanf(piece, "<0x%02X>", &b); err == nil {
				out.WriteByte(b)
				continue
			}
		}
		piece = strings.ReplaceAll(piece, "Ġ", " ")
		piece = strings.ReplaceAll(piece, "▁", " ")
		piece = strings.ReplaceAll(piece, "Ċ", "\n")
		out.WriteString(piece)
	}
	return out.String()
}

// CheckpointModel bundles a loaded Topology, CheckpointLayout, resolved canonical
// tensor bindings, shard stream statistics, subword Tokenizer, and weight-populated
// LayerExecutor ready for prefill and greedy or stochastic speculative decoding.
type CheckpointModel struct {
	Dir              string                   `json:"dir"`
	Topology         *Topology                `json:"topology"`
	Layout           *CheckpointLayout        `json:"layout"`
	Bindings         []CanonicalTensorBinding `json:"bindings"`
	StreamStat       RankStreamStats          `json:"stream_stats"`
	Tokenizer        *Tokenizer               `json:"-"`
	Executor         *LayerExecutor           `json:"-"`
	weightsCorrupted bool
}

// CorruptWeightsForTest negates (or restores) layer 0's attention output projection
// weight in Executor and propagates the corruption flag to any device step created by Infer.
func (m *CheckpointModel) CorruptWeightsForTest(corrupt bool) error {
	if m == nil || m.Executor == nil || len(m.Executor.Layers) == 0 {
		return errors.New("checkpoint model: no layer executor weights to corrupt")
	}
	if m.weightsCorrupted == corrupt {
		return nil
	}
	wo := m.Executor.Layers[0].WO
	for i := range wo {
		wo[i] = -wo[i]
	}
	m.weightsCorrupted = corrupt
	return nil
}

// Close releases any device resources owned by CheckpointModel.
func (m *CheckpointModel) Close() error {
	if m == nil || m.Executor == nil {
		return nil
	}
	return m.Executor.Release()
}

// LoadCheckpointDirectory loads a model directory containing config.json, one or
// more .safetensors shards (plus optional model.safetensors.index.json and
// tokenizer.json), detects the checkpoint dialect, resolves canonical tensor and
// slice bindings, streams rank-owned weights via StagingRing, and initializes
// a CheckpointModel.
func LoadCheckpointDirectory(dir string) (*CheckpointModel, error) {
	return LoadCheckpointDirectorySharded(dir, nil, 0, 1)
}

// LoadCheckpointDirectorySharded loads a model directory for a specific Expert Parallel
// rank epRank out of epDegree. The model executes topology t, or
// dir/config.json when t is nil; t is not modified.
func LoadCheckpointDirectorySharded(dir string, t *Topology, epRank, epDegree int) (*CheckpointModel, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, errors.New("load checkpoint directory: empty path")
	}
	if t == nil {
		var err error
		if t, err = LoadCheckpointTopology(dir, ""); err != nil {
			return nil, err
		}
	}
	if err := t.Validate(); err != nil {
		return nil, fmt.Errorf("validate checkpoint topology: %w", err)
	}
	topo := new(Topology)
	*topo = *t
	if t.Quant != nil {
		q := *t.Quant
		topo.Quant = &q
	}

	rawHeaders, err := checkpointRawHeaders(dir)
	if err != nil {
		return nil, err
	}

	layout, err := DetectCheckpointLayout(rawHeaders)
	if err != nil {
		return nil, fmt.Errorf("detect checkpoint layout: %w", err)
	}
	if layout.TiedEmbeddings {
		topo.TieWordEmbeddings = true
	}
	if layout.HasBlockScales && topo.DType != DTypeMXFP8 {
		topo.DType = DTypeMXFP8
		if topo.Quant == nil {
			topo.Quant = &QuantSpec{
				Method:      "mxfp8",
				BlockSize:   32,
				DataFormat:  "e4m3",
				ScaleFormat: "ue8m0",
			}
		}
	}

	bindings, err := ResolveCanonicalBindings(topo, rawHeaders, epRank, epDegree)
	if err != nil {
		return nil, fmt.Errorf("resolve canonical bindings: %w", err)
	}

	ring, err := NewStagingRing(4, 512*1024)
	if err != nil {
		return nil, err
	}
	loadedTensors, streamStats, err := StreamRankShardsParallel(dir, epRank, epDegree, 4, ring)
	if err != nil {
		return nil, fmt.Errorf("stream rank shards: %w", err)
	}

	loadedByName := make(map[string]LoadedTensor, len(loadedTensors))
	for _, lt := range loadedTensors {
		loadedByName[lt.Name] = lt
	}

	defaultSpecK := 4
	if topo.Draft != nil && topo.Draft.NumDraftTokens > 0 {
		defaultSpecK = topo.Draft.NumDraftTokens
	}
	exec, err := NewLayerExecutor(topo, defaultSpecK)
	if err != nil {
		return nil, fmt.Errorf("create layer executor: %w", err)
	}

	if err := populateExecutorWeightsFromBindings(exec, topo, bindings, loadedByName); err != nil {
		if relErr := exec.Release(); relErr != nil {
			return nil, errors.Join(err, relErr)
		}
		return nil, fmt.Errorf("populate executor weights: %w", err)
	}

	var tok *Tokenizer
	tokPath := filepath.Join(dir, "tokenizer.json")
	if _, statErr := os.Stat(tokPath); statErr == nil {
		loadedTok, loadErr := LoadTokenizerJSON(tokPath)
		if loadErr != nil {
			if relErr := exec.Release(); relErr != nil {
				return nil, errors.Join(loadErr, relErr)
			}
			return nil, loadErr
		}
		tok = loadedTok
	} else {
		tok = NewByteLevelTokenizer(topo.VocabSize)
	}

	return &CheckpointModel{
		Dir:        dir,
		Topology:   topo,
		Layout:     layout,
		Bindings:   bindings,
		StreamStat: streamStats,
		Tokenizer:  tok,
		Executor:   exec,
	}, nil
}

func safetensorDTypeToMK(stDType, tensorName string) DType {
	switch strings.ToUpper(strings.TrimSpace(stDType)) {
	case "F32", "FLOAT32":
		return DTypeF32
	case "F8_E4M3", "FLOAT8_E4M3FN":
		return DTypeMXFP8
	case "U8", "UINT8":
		if strings.HasSuffix(tensorName, "_scale") {
			return DTypeMXFP8
		}
		return DTypeFP8E4M3
	default:
		return DTypeBF16
	}
}

func extractBindingF32(b CanonicalTensorBinding, loaded map[string]LoadedTensor) ([]float32, error) {
	src, ok := loaded[b.SourceName]
	if !ok {
		return nil, fmt.Errorf("missing loaded source tensor %q for %q", b.SourceName, b.CanonicalName)
	}
	if b.ByteOffset < 0 || b.ByteLength < 0 || b.ByteOffset+b.ByteLength > int64(len(src.Bytes)) {
		return nil, fmt.Errorf("binding %q byte slice [%d:%d] exceeds source %q length %d",
			b.CanonicalName, b.ByteOffset, b.ByteOffset+b.ByteLength, b.SourceName, len(src.Bytes))
	}
	rawSlice := src.Bytes[b.ByteOffset : b.ByteOffset+b.ByteLength]
	elems := b.RowCount * b.ColCount

	if b.HasScale {
		scTensor, ok := loaded[b.ScaleSourceName]
		if !ok {
			return nil, fmt.Errorf("missing loaded scale tensor %q for %q", b.ScaleSourceName, b.CanonicalName)
		}
		if b.ScaleByteOffset < 0 || b.ScaleByteLength < 0 || b.ScaleByteOffset+b.ScaleByteLength > int64(len(scTensor.Bytes)) {
			return nil, fmt.Errorf("binding %q scale byte slice [%d:%d] exceeds %q length %d",
				b.CanonicalName, b.ScaleByteOffset, b.ScaleByteOffset+b.ScaleByteLength, b.ScaleSourceName, len(scTensor.Bytes))
		}
		scaleSlice := scTensor.Bytes[b.ScaleByteOffset : b.ScaleByteOffset+b.ScaleByteLength]
		return DequantizeMXFP8(rawSlice, scaleSlice)
	}

	switch strings.ToUpper(src.DType) {
	case "F32", "BF16":
		return decodeTensorToF32(rawSlice, strings.ToUpper(src.DType), elems)
	case "F8_E4M3":
		if len(rawSlice) != elems {
			return nil, fmt.Errorf("F8_E4M3 length %d != %d", len(rawSlice), elems)
		}
		out := make([]float32, elems)
		for i, v := range rawSlice {
			out[i] = DecodeFP8E4M3(v)
		}
		return out, nil
	default:
		return decodeTensorToF32(rawSlice, "BF16", elems)
	}
}

func populateExecutorWeightsFromBindings(
	exec *LayerExecutor,
	topo *Topology,
	bindings []CanonicalTensorBinding,
	loaded map[string]LoadedTensor,
) error {
	exec.RealCheckpoint = true
	invFreq, err := topo.RopeInvFreq()
	if err != nil {
		return fmt.Errorf("checkpoint executor: %w", err)
	}
	exec.RopeInvFreq = invFreq
	h := topo.HiddenSize
	hasLMHead := false
	for _, b := range bindings {
		vals, err := extractBindingF32(b, loaded)
		if err != nil {
			return err
		}
		switch b.CanonicalName {
		case "model.embed_tokens.weight":
			if len(vals) == len(exec.EmbedWeight) {
				copy(exec.EmbedWeight, vals)
				copy(exec.Drafter.TokenEmbed, vals)
			}
			continue
		case "model.norm.weight":
			if len(vals) == len(exec.FinalNorm) {
				copy(exec.FinalNorm, vals)
			}
			continue
		case "lm_head.weight":
			if len(vals) == len(exec.LMHeadWeight) {
				copy(exec.LMHeadWeight, vals)
				copy(exec.Drafter.LMHead, vals)
				hasLMHead = true
			}
			continue
		}

		if b.Layer < 0 || b.Layer >= len(exec.Layers) {
			continue
		}
		lw := &exec.Layers[b.Layer]
		cp := fmt.Sprintf("model.layers.%d.", b.Layer)
		suffix := strings.TrimPrefix(b.CanonicalName, cp)

		switch suffix {
		case "input_layernorm.weight":
			copy(lw.AttnNorm, vals)
		case "post_attention_layernorm.weight":
			copy(lw.FFNNorm, vals)
		case "self_attn.q_proj.weight":
			copy(lw.WQ, vals)
		case "self_attn.k_proj.weight":
			copy(lw.WK, vals)
		case "self_attn.v_proj.weight":
			copy(lw.WV, vals)
		case "self_attn.o_proj.weight":
			copy(lw.WO, vals)
		case "mlp.gate_proj.weight":
			lw.WGate = encodeF32SliceToBF16(vals)
		case "mlp.up_proj.weight":
			lw.WUp = encodeF32SliceToBF16(vals)
		case "mlp.down_proj.weight":
			lw.WDown = encodeF32SliceToBF16(vals)
		case "mlp.gate.weight":
			copy(lw.WRouter, vals)
		case "mlp.shared_experts.down_proj.weight":
			// Project [HiddenSize, sharedInter] into lw.WShared [HiddenSize, HiddenSize].
			cols := b.ColCount
			for r := 0; r < h && r < b.RowCount; r++ {
				for c := 0; c < h; c++ {
					lw.WShared[r*h+c] = vals[r*cols+(c%cols)]
				}
			}
		default:
			if b.Expert >= 0 && strings.HasSuffix(suffix, ".gate_proj.weight") && len(lw.WExpert) >= (b.Expert+1)*h {
				// Fold expert gate projection rows [ExpertInterSize, HiddenSize] into lw.WExpert[expert, HiddenSize].
				dst := lw.WExpert[b.Expert*h : (b.Expert+1)*h]
				for c := 0; c < h && c < b.ColCount; c++ {
					var sum float32
					for r := 0; r < b.RowCount; r++ {
						sum += vals[r*b.ColCount+c]
					}
					dst[c] = sum / float32(b.RowCount)
				}
			}
		}
	}
	if !hasLMHead && topo.TieWordEmbeddings && len(exec.LMHeadWeight) == len(exec.EmbedWeight) {
		copy(exec.LMHeadWeight, exec.EmbedWeight)
		copy(exec.Drafter.LMHead, exec.EmbedWeight)
	}
	return nil
}

func encodeF32SliceToBF16(vals []float32) []uint16 {
	out := make([]uint16, len(vals))
	for i, v := range vals {
		out[i] = EncodeBF16(v)
	}
	return out
}

// InferRequest configures an end-to-end checkpoint inference call.
type InferRequest struct {
	Prompt       string         `json:"prompt"`
	PromptTokens []int32        `json:"prompt_tokens,omitempty"`
	MaxTokens    int            `json:"max_tokens"`
	SpecK        int            `json:"spec_k"`
	Sampling     SamplingConfig `json:"sampling"`
}

// InferResult summarizes an end-to-end checkpoint inference execution.
type InferResult struct {
	CheckpointDir      string                   `json:"checkpoint_dir"`
	Dialect            CheckpointDialect        `json:"dialect"`
	DType              DType                    `json:"dtype"`
	TiedEmbeddings     bool                     `json:"tied_embeddings"`
	ExecutionMode      string                   `json:"execution_mode"`
	Qualification      string                   `json:"qualification"`
	LoadedTensors      int                      `json:"loaded_tensors"`
	LoadedBytes        int64                    `json:"loaded_bytes"`
	ResolvedBindings   int                      `json:"resolved_bindings"`
	Prompt             string                   `json:"prompt"`
	PromptTokens       []int32                  `json:"prompt_tokens"`
	GeneratedTokens    []int32                  `json:"generated_tokens"`
	DecodedText        string                   `json:"decoded_text"`
	FullText           string                   `json:"full_text"`
	SpecK              int                      `json:"spec_k"`
	Sampling           SamplingConfig           `json:"sampling"`
	TotalDecodeSteps   int                      `json:"total_decode_steps"`
	TotalDraftedTokens int                      `json:"total_drafted_tokens"`
	TotalAccepted      int                      `json:"total_accepted"`
	AcceptanceRate     float64                  `json:"acceptance_rate"`
	GraphCaptureState  GraphCaptureState        `json:"graph_capture_state"`
	GraphCaptures      int                      `json:"graph_captures"`
	GraphReplays       int                      `json:"graph_replays"`
	GraphLaunchesStep  int                      `json:"graph_launches_per_step"`
	Steps              []InferenceStepTelemetry `json:"steps"`
}

// DraftTokensStochastic runs the lightweight speculative drafter for draftK steps,
// returning both the drafted token IDs and the per-step draft probability distributions
// over the vocabulary.
func DraftTokensStochastic(
	sd *SpecDrafter,
	tapVector []float32,
	bonusToken int32,
	seenTokens []int32,
	cfg SamplingConfig,
	stepBase uint64,
) (drafts []int32, draftProbs [][]float32, err error) {
	if sd == nil {
		return nil, nil, errors.New("draft tokens stochastic: nil SpecDrafter")
	}
	if len(tapVector) != sd.NumTaps*sd.HiddenDim {
		return nil, nil, fmt.Errorf("draft tokens stochastic: tapVector len %d != %d", len(tapVector), sd.NumTaps*sd.HiddenDim)
	}
	if int(bonusToken) < 0 || int(bonusToken) >= sd.VocabSize {
		bonusToken = ((bonusToken % int32(sd.VocabSize)) + int32(sd.VocabSize)) % int32(sd.VocabSize)
	}

	state := make([]float32, sd.HiddenDim)
	sd.fuse(state, tapVector, bonusToken)

	drafts = make([]int32, sd.DraftK)
	draftProbs = make([][]float32, sd.DraftK)
	seenRollout := append([]int32(nil), seenTokens...)

	logits := make([]float32, sd.VocabSize)
	for k := 0; k < sd.DraftK; k++ {
		for d := 0; d < sd.HiddenDim; d++ {
			state[d] *= sd.StepWeights[d]
		}
		for v := 0; v < sd.VocabSize; v++ {
			row := sd.LMHead[v*sd.HiddenDim : (v+1)*sd.HiddenDim]
			var dot float32
			for d := 0; d < sd.HiddenDim; d++ {
				dot += row[d] * state[d]
			}
			logits[v] = dot
		}

		tok, _, dist, sampleErr := SampleTokenHost(logits, seenRollout, cfg, stepBase*1024+uint64(k)+1)
		if sampleErr != nil {
			return nil, nil, sampleErr
		}
		drafts[k] = tok
		draftProbs[k] = dist
		seenRollout = append(seenRollout, tok)

		nextEmbed := sd.TokenEmbed[int(tok)*sd.HiddenDim : (int(tok)+1)*sd.HiddenDim]
		for d := 0; d < sd.HiddenDim; d++ {
			state[d] += 0.25 * nextEmbed[d]
		}
	}
	return drafts, draftProbs, nil
}

// Infer runs prefill and decode (greedy or speculative with deterministic or lossless
// stochastic rejection sampling) over the loaded CheckpointModel.
func (m *CheckpointModel) Infer(req InferRequest) (*InferResult, error) {
	if m == nil || m.Executor == nil || m.Topology == nil {
		return nil, errors.New("checkpoint model infer: uninitialized model")
	}
	if req.MaxTokens <= 0 {
		return nil, fmt.Errorf("checkpoint model infer: max_tokens (%d) must be > 0", req.MaxTokens)
	}
	if req.SpecK < 0 {
		return nil, fmt.Errorf("checkpoint model infer: spec_k (%d) must be >= 0", req.SpecK)
	}
	if err := req.Sampling.Validate(); err != nil {
		return nil, err
	}

	promptTokens := req.PromptTokens
	if len(promptTokens) == 0 {
		promptTokens = m.Tokenizer.Encode(req.Prompt)
	}
	if len(promptTokens) == 0 {
		promptTokens = []int32{1}
	}

	e := m.Executor
	vocabSize := m.Topology.VocabSize
	isStochastic := req.Sampling.Temperature > 0 && req.Sampling.TopK != 1

	// When running greedy single-sequence decode on a real checkpoint with no active
	// penalties and a GPU available, run the bfloat16 device step so mk infer shares
	// the verified device forward path with mk serve.
	hasPenalties := (req.Sampling.RepetitionPenalty > 0 && req.Sampling.RepetitionPenalty != 1.0) ||
		req.Sampling.FrequencyPenalty != 0 || req.Sampling.PresencePenalty != 0
	if req.SpecK == 0 && !isStochastic && !hasPenalties && e.RealCheckpoint && strings.TrimSpace(m.Dir) != "" {
		maxSeq := len(promptTokens) + req.MaxTokens + 16
		if maxSeq < 2048 {
			maxSeq = 2048
		}
		if step, stepErr := NewCheckpointServeStep(m.Dir, m.Topology, 1, maxSeq); stepErr == nil {
			defer func() {
				if closeErr := step.Close(); closeErr != nil {
					return
				}
			}()
			if m.weightsCorrupted {
				if corrErr := step.CorruptWeightsForTest(true); corrErr != nil {
					return nil, corrErr
				}
			}
			prefillRows := make([]serveRow, len(promptTokens))
			for idx, tok := range promptTokens {
				prefillRows[idx] = serveRow{token: tok, slot: 0, pos: idx}
			}
			prefillOuts, prefillErr := step.RunStep(context.Background(), prefillRows, []int{len(prefillRows) - 1})
			if prefillErr == nil && len(prefillOuts) == 1 {
				generated := make([]int32, 0, req.MaxTokens)
				steps := make([]InferenceStepTelemetry, 0, req.MaxTokens)
				curPos := len(promptTokens) - 1
				inTok := promptTokens[len(promptTokens)-1]
				nextTok := prefillOuts[0]
				for stepIdx := 0; stepIdx < req.MaxTokens; stepIdx++ {
					if stepIdx > 0 {
						inTok = generated[stepIdx-1]
						curPos = len(promptTokens) + stepIdx - 1
						outs, decErr := step.RunStep(context.Background(), []serveRow{{
							token: inTok,
							slot:  0,
							pos:   curPos,
						}}, []int{0})
						if decErr != nil {
							return nil, fmt.Errorf("gpu decode step %d: %w", stepIdx, decErr)
						}
						nextTok = outs[0]
					}
					generated = append(generated, nextTok)
					steps = append(steps, InferenceStepTelemetry{
						StepIndex:       stepIdx,
						StartPos:        curPos,
						EndPos:          curPos + 1,
						InputTokens:     []int32{inTok},
						CommittedTokens: []int32{nextTok},
						AcceptedCount:   0,
						GraphState:      string(GraphUncaptured),
						GraphLaunches:   0,
					})
				}
				// No parity check runs on this path, so it never stamps
				// QualNativeVerified; see RunGate1GreedyParity.
				qual := QualSyntheticKernel
				if m.weightsCorrupted {
					qual = QualSimulated
				}
				decodedGen := m.Tokenizer.Decode(generated)
				fullTokens := make([]int32, 0, len(promptTokens)+len(generated))
				fullTokens = append(fullTokens, promptTokens...)
				fullTokens = append(fullTokens, generated...)
				fullText := m.Tokenizer.Decode(fullTokens)
				return &InferResult{
					CheckpointDir:     m.Dir,
					Dialect:           m.Layout.Dialect,
					DType:             m.Topology.DType,
					TiedEmbeddings:    m.Layout.TiedEmbeddings,
					ExecutionMode:     string(ModeNative),
					Qualification:     qual,
					LoadedTensors:     m.StreamStat.LoadedTensorCount,
					LoadedBytes:       m.StreamStat.LoadedBytes,
					ResolvedBindings:  len(m.Bindings),
					Prompt:            req.Prompt,
					PromptTokens:      promptTokens,
					GeneratedTokens:   generated,
					DecodedText:       decodedGen,
					FullText:          fullText,
					SpecK:             req.SpecK,
					Sampling:          req.Sampling,
					TotalDecodeSteps:  len(steps),
					GraphCaptureState: GraphUncaptured,
					Steps:             steps,
				}, nil
			}
		}
	}

	// Reconfigure executor speculative draft width if different from previous call.
	e.SpecK = req.SpecK
	draftK := req.SpecK
	if draftK <= 0 {
		draftK = 1
	}
	if e.Drafter.DraftK != draftK {
		e.Drafter.DraftK = draftK
	}
	if e.SpecCtrl.DraftK != draftK {
		specCtrl, err := NewWholeStepSpecControllerFromTopology(m.Topology, draftK, e.WindowSize, e.MaxSeqLen)
		if err != nil {
			return nil, err
		}
		copy(specCtrl.Drafter.TokenEmbed, e.EmbedWeight)
		copy(specCtrl.Drafter.LMHead, e.LMHeadWeight)
		e.SpecCtrl = specCtrl
	}

	maxBatch := 1
	if req.SpecK > 0 {
		maxBatch = req.SpecK + 1
	}
	stepState, err := NewDeviceStepState(maxBatch)
	if err != nil {
		return nil, err
	}
	graphCtrl, err := NewGraphCaptureController(stepState, 0, false)
	if err != nil {
		return nil, err
	}
	e.StepState = stepState
	e.GraphCtrl = graphCtrl

	// Reset per-layer KV caches for a clean inference pass.
	for lIdx := range e.SlidingKV {
		kv, kvErr := NewSlidingRingKV(e.WindowSize, m.Topology.NumKeyValueHeads, m.Topology.HeadDim)
		if kvErr != nil {
			return nil, kvErr
		}
		e.SlidingKV[lIdx] = kv
	}
	for lIdx := range e.FullKV {
		kv, kvErr := NewFullVerifyKV(e.MaxSeqLen, m.Topology.NumKeyValueHeads, m.Topology.HeadDim)
		if kvErr != nil {
			return nil, kvErr
		}
		e.FullKV[lIdx] = kv
	}
	e.CommittedPos = 0
	e.SelectedTap = 0

	// Prefill all prompt tokens except the last one so the last prompt token drives step 0.
	if len(promptTokens) > 1 {
		prefillRes, prefillErr := e.StepForward(promptTokens[:len(promptTokens)-1], 0, false)
		if prefillErr != nil {
			return nil, fmt.Errorf("prefill forward: %w", prefillErr)
		}
		e.SelectedTap = prefillRes.BatchTokens - 1
	} else {
		zeroTap := make([]float32, m.Topology.HiddenSize)
		for _, lIdx := range e.TapLayers {
			if _, tapErr := e.Taps.CaptureLayer(lIdx, 1, zeroTap); tapErr != nil {
				return nil, tapErr
			}
		}
		e.SelectedTap = 0
	}

	curPos := len(promptTokens) - 1
	curToken := promptTokens[len(promptTokens)-1]
	seenTokens := append([]int32(nil), promptTokens...)

	generated := make([]int32, 0, req.MaxTokens)
	steps := make([]InferenceStepTelemetry, 0, req.MaxTokens)
	totalDrafted := 0
	totalAccepted := 0

	stepIdx := 0
	for len(generated) < req.MaxTokens {
		if req.SpecK == 0 {
			inTokens := []int32{curToken}
			startPos := curPos
			var nextTok int32

			stepErr := e.GraphCtrl.ExecuteStep(
				int32(startPos),
				inTokens,
				e.StepNodeNames,
				nil,
				func() error {
					res, fwdErr := e.StepForward(inTokens, startPos, false)
					if fwdErr != nil {
						return fwdErr
					}
					tok, _, _, sampErr := SampleTokenHost(res.Logits[:vocabSize], seenTokens, req.Sampling, uint64(stepIdx))
					if sampErr != nil {
						return sampErr
					}
					nextTok = tok
					return e.StepState.RecordStepOutputs(
						[]int32{nextTok},
						0,
						nextTok,
						0,
						int32(startPos+1),
						0,
					)
				},
			)
			if stepErr != nil {
				return nil, fmt.Errorf("decode step %d: %w", stepIdx, stepErr)
			}

			generated = append(generated, nextTok)
			seenTokens = append(seenTokens, nextTok)
			steps = append(steps, InferenceStepTelemetry{
				StepIndex:       stepIdx,
				StartPos:        startPos,
				EndPos:          startPos + 1,
				InputTokens:     inTokens,
				CommittedTokens: []int32{nextTok},
				AcceptedCount:   0,
				GraphState:      string(e.GraphCtrl.State),
				GraphLaunches:   e.GraphCtrl.LaunchesPerStep,
			})
			curPos = startPos + 1
			curToken = nextTok
			stepIdx++
			continue
		}

		// Speculative decoding step (SpecK > 0).
		tapVec, tapErr := e.Taps.SelectRow(e.SelectedTap)
		if tapErr != nil {
			return nil, fmt.Errorf("select tap row %d at step %d: %w", e.SelectedTap, stepIdx, tapErr)
		}

		var draftTokens []int32
		var draftProbs [][]float32
		if isStochastic {
			draftTokens, draftProbs, err = DraftTokensStochastic(e.Drafter, tapVec, curToken, seenTokens, req.Sampling, uint64(stepIdx+1))
			if err != nil {
				return nil, fmt.Errorf("stochastic draft step %d: %w", stepIdx, err)
			}
		} else {
			draftTokens, _, err = e.Drafter.DraftTokens(tapVec, curToken, false)
			if err != nil {
				return nil, fmt.Errorf("greedy draft step %d: %w", stepIdx, err)
			}
		}

		verifyBatch := make([]int32, 0, req.SpecK+1)
		verifyBatch = append(verifyBatch, curToken)
		verifyBatch = append(verifyBatch, draftTokens...)

		startPos := curPos
		var acceptedCount int
		var bonusToken int32
		var selectedTapRow int
		var newPos int
		var emittedTokens []int32

		stepErr := e.GraphCtrl.ExecuteStep(
			int32(startPos),
			verifyBatch,
			e.StepNodeNames,
			nil,
			func() error {
				if e.Taps.MaxVerifyTokens != req.SpecK+1 {
					resizedTaps, resizeErr := NewTapCollector(m.Topology.NumLayers, m.Topology.HiddenSize, req.SpecK+1, e.TapLayers)
					if resizeErr != nil {
						return resizeErr
					}
					e.Taps = resizedTaps
				}
				fwdRes, fwdErr := e.StepForward(verifyBatch, startPos, true)
				if fwdErr != nil {
					return fwdErr
				}

				if !isStochastic {
					// Apply repetition/frequency/presence penalties before greedy verification if configured.
					verifyLogits := make([]float32, len(fwdRes.Logits))
					copy(verifyLogits, fwdRes.Logits)
					seenRow := append([]int32(nil), seenTokens...)
					for r := 0; r <= req.SpecK; r++ {
						rowSlice := verifyLogits[r*vocabSize : (r+1)*vocabSize]
						penRow, penErr := ApplyPenaltiesAndTemperature(rowSlice, seenRow, req.Sampling)
						if penErr != nil {
							return penErr
						}
						copy(rowSlice, penRow)
						if r < req.SpecK {
							seenRow = append(seenRow, draftTokens[r])
						}
					}

					e.SpecCtrl.CommittedPos = startPos
					e.SpecCtrl.Tap = e.Taps
					layerFaults := make([]int32, m.Topology.NumLayers)
					stepOut, specErr := e.SpecCtrl.ExecuteStep(draftTokens, verifyLogits, layerFaults)
					if specErr != nil {
						return specErr
					}
					if commitErr := e.CommitSpeculativeStep(stepOut.AcceptedCount); commitErr != nil {
						return commitErr
					}
					acceptedCount = stepOut.AcceptedCount
					bonusToken = stepOut.BonusToken
					selectedTapRow = stepOut.SelectedTapRow
					newPos = stepOut.CommittedPosAfter
					emittedTokens = make([]int32, 0, acceptedCount+1)
					for i := 0; i < acceptedCount; i++ {
						emittedTokens = append(emittedTokens, draftTokens[i])
					}
					emittedTokens = append(emittedTokens, bonusToken)
				} else {
					// Lossless stochastic speculative verification (mk_spec_rejection_sample).
					targetProbs := make([][]float32, req.SpecK+1)
					seenRow := append([]int32(nil), seenTokens...)
					for r := 0; r <= req.SpecK; r++ {
						rowLogits := fwdRes.Logits[r*vocabSize : (r+1)*vocabSize]
						_, _, dist, sampErr := SampleTokenHost(rowLogits, seenRow, req.Sampling, uint64(stepIdx*1024+r))
						if sampErr != nil {
							return sampErr
						}
						targetProbs[r] = dist
						if r < req.SpecK {
							seenRow = append(seenRow, draftTokens[r])
						}
					}

					stochOut, stochErr := VerifySpeculativeStochasticHost(
						draftTokens,
						draftProbs,
						targetProbs,
						req.Sampling.Seed,
						uint64(stepIdx+1),
					)
					if stochErr != nil {
						return stochErr
					}
					if commitErr := e.CommitSpeculativeStep(stochOut.AcceptedCount); commitErr != nil {
						return commitErr
					}
					acceptedCount = stochOut.AcceptedCount
					bonusToken = stochOut.BonusToken
					selectedTapRow = stochOut.SelectedTapRow
					newPos = startPos + acceptedCount + 1
					e.SpecCtrl.CommittedPos = newPos
					emittedTokens = stochOut.EmittedTokens
				}

				return e.StepState.RecordStepOutputs(
					emittedTokens,
					acceptedCount,
					bonusToken,
					selectedTapRow,
					int32(newPos),
					0,
				)
			},
		)
		if stepErr != nil {
			return nil, fmt.Errorf("speculative verify step %d: %w", stepIdx, stepErr)
		}

		totalDrafted += req.SpecK
		totalAccepted += acceptedCount

		remaining := req.MaxTokens - len(generated)
		validCommitted := emittedTokens
		if len(validCommitted) > remaining {
			validCommitted = validCommitted[:remaining]
		}
		generated = append(generated, validCommitted...)
		seenTokens = append(seenTokens, validCommitted...)

		steps = append(steps, InferenceStepTelemetry{
			StepIndex:       stepIdx,
			StartPos:        startPos,
			EndPos:          newPos,
			InputTokens:     verifyBatch,
			DraftTokens:     draftTokens,
			CommittedTokens: validCommitted,
			AcceptedCount:   acceptedCount,
			GraphState:      string(e.GraphCtrl.State),
			GraphLaunches:   e.GraphCtrl.LaunchesPerStep,
		})

		curPos = newPos
		curToken = bonusToken
		e.SelectedTap = selectedTapRow
		e.CommittedPos = curPos
		stepIdx++
	}

	var alpha float64
	if totalDrafted > 0 {
		alpha = float64(totalAccepted) / float64(totalDrafted)
	}

	decodedGen := m.Tokenizer.Decode(generated)
	fullTokens := make([]int32, 0, len(promptTokens)+len(generated))
	fullTokens = append(fullTokens, promptTokens...)
	fullTokens = append(fullTokens, generated...)
	fullText := m.Tokenizer.Decode(fullTokens)

	qual := QualSyntheticKernel
	if e.RealCheckpoint {
		qual = QualSimulated
	}

	return &InferResult{
		CheckpointDir:      m.Dir,
		Dialect:            m.Layout.Dialect,
		DType:              m.Topology.DType,
		TiedEmbeddings:     m.Layout.TiedEmbeddings,
		ExecutionMode:      string(ModeSimulate),
		Qualification:      qual,
		LoadedTensors:      m.StreamStat.LoadedTensorCount,
		LoadedBytes:        m.StreamStat.LoadedBytes,
		ResolvedBindings:   len(m.Bindings),
		Prompt:             req.Prompt,
		PromptTokens:       promptTokens,
		GeneratedTokens:    generated,
		DecodedText:        decodedGen,
		FullText:           fullText,
		SpecK:              req.SpecK,
		Sampling:           req.Sampling,
		TotalDecodeSteps:   len(steps),
		TotalDraftedTokens: totalDrafted,
		TotalAccepted:      totalAccepted,
		AcceptanceRate:     alpha,
		GraphCaptureState:  e.GraphCtrl.State,
		GraphCaptures:      e.GraphCtrl.CaptureCount,
		GraphReplays:       e.GraphCtrl.ReplayCount,
		GraphLaunchesStep:  e.GraphCtrl.LaunchesPerStep,
		Steps:              steps,
	}, nil
}

// WriteSyntheticCheckpointDir synthesizes a complete multi-shard safetensors
// checkpoint directory containing config.json, tokenizer.json,
// model-00001-of-0000N.safetensors .. model-0000N-of-0000N.safetensors, and
// model.safetensors.index.json for the given topology.
func WriteSyntheticCheckpointDir(dir string, topo *Topology, numShards int) error {
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			return err
		}
	}
	if err := topo.Validate(); err != nil {
		return err
	}
	if numShards <= 0 {
		numShards = 2
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("mkdir checkpoint dir: %w", err)
	}

	// 1. Write config.json.
	cfgBytes, err := json.MarshalIndent(topo, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal config.json: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfgBytes, 0o644); err != nil {
		return fmt.Errorf("write config.json: %w", err)
	}

	// 2. Write tokenizer.json.
	tok := NewByteLevelTokenizer(topo.VocabSize)
	if err := tok.WriteTokenizerJSON(filepath.Join(dir, "tokenizer.json")); err != nil {
		return fmt.Errorf("write tokenizer.json: %w", err)
	}

	// 3. Build deterministic weight tensors matching LayerExecutor's harmonic basis.
	refExec, err := NewLayerExecutor(topo, 1)
	if err != nil {
		return err
	}
	defer func() {
		if relErr := refExec.Release(); relErr != nil {
			return
		}
	}()

	specs, err := topo.ExpectedTensors(0, 1)
	if err != nil {
		return err
	}

	var allTensors []safetensors.Tensor
	var scaleCache []uint8

	for _, sp := range specs {
		elems := 1
		for _, d := range sp.Shape {
			elems *= d
		}

		if sp.IsScale {
			scales := scaleCache
			if len(scales) != elems {
				scales = make([]uint8, elems)
				for i := range scales {
					scales[i] = 127
				}
			}
			allTensors = append(allTensors, safetensors.Tensor{Name: sp.Name, Dtype: safetensors.U8, Shape: sp.Shape, Data: scales})
			scaleCache = nil
			continue
		}

		f32Vals := synthesizeCanonicalTensorF32(refExec, topo, sp, elems)
		if sp.DType == DTypeMXFP8 && elems >= 32 && elems%32 == 0 {
			qData, qScales, qErr := QuantizeBlock32MXFP8(f32Vals)
			if qErr != nil {
				return qErr
			}
			scaleCache = qScales
			allTensors = append(allTensors, safetensors.Tensor{Name: sp.Name, Dtype: safetensors.F8E4M3, Shape: sp.Shape, Data: qData})
		} else if sp.DType == DTypeF32 {
			raw := make([]byte, elems*4)
			for i, v := range f32Vals {
				binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
			}
			allTensors = append(allTensors, safetensors.Tensor{Name: sp.Name, Dtype: safetensors.F32, Shape: sp.Shape, Data: raw})
		} else {
			raw := make([]byte, elems*2)
			for i, v := range f32Vals {
				binary.LittleEndian.PutUint16(raw[i*2:], EncodeBF16(v))
			}
			allTensors = append(allTensors, safetensors.Tensor{Name: sp.Name, Dtype: safetensors.BF16, Shape: sp.Shape, Data: raw})
		}
	}

	if numShards > len(allTensors) {
		numShards = len(allTensors)
	}
	if numShards <= 0 {
		numShards = 1
	}

	index := SafetensorsIndex{
		Metadata: map[string]any{
			"format":     string(topo.DType),
			"total_size": int64(0),
		},
		WeightMap: make(map[string]string, len(allTensors)),
	}

	var totalWritten int64
	perShard := (len(allTensors) + numShards - 1) / numShards
	actualShards := 0
	var shardSlices [][]safetensors.Tensor
	for start := 0; start < len(allTensors); start += perShard {
		end := start + perShard
		if end > len(allTensors) {
			end = len(allTensors)
		}
		shardSlices = append(shardSlices, allTensors[start:end])
	}
	actualShards = len(shardSlices)

	for sIdx, shTensors := range shardSlices {
		shardName := fmt.Sprintf("model-%05d-of-%05d.safetensors", sIdx+1, actualShards)
		shardPath := filepath.Join(dir, shardName)
		written, writeErr := writeShard(shardPath, shTensors)
		if writeErr != nil {
			return writeErr
		}
		totalWritten += written
		for _, t := range shTensors {
			index.WeightMap[t.Name] = shardName
		}
	}
	index.Metadata["total_size"] = totalWritten

	idxBytes, err := json.MarshalIndent(index, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idxBytes, 0o644)
}

func synthesizeCanonicalTensorF32(refExec *LayerExecutor, topo *Topology, sp TensorSpec, elems int) []float32 {
	switch sp.Name {
	case "model.embed_tokens.weight":
		if len(refExec.EmbedWeight) == elems {
			out := make([]float32, elems)
			copy(out, refExec.EmbedWeight)
			return out
		}
	case "model.norm.weight":
		if len(refExec.FinalNorm) == elems {
			out := make([]float32, elems)
			copy(out, refExec.FinalNorm)
			return out
		}
	case "lm_head.weight":
		if len(refExec.LMHeadWeight) == elems {
			out := make([]float32, elems)
			copy(out, refExec.LMHeadWeight)
			return out
		}
	}

	if sp.Layer >= 0 && sp.Layer < len(refExec.Layers) {
		lw := refExec.Layers[sp.Layer]
		cp := fmt.Sprintf("model.layers.%d.", sp.Layer)
		suffix := strings.TrimPrefix(sp.Name, cp)
		switch suffix {
		case "input_layernorm.weight":
			if len(lw.AttnNorm) == elems {
				return append([]float32(nil), lw.AttnNorm...)
			}
		case "post_attention_layernorm.weight":
			if len(lw.FFNNorm) == elems {
				return append([]float32(nil), lw.FFNNorm...)
			}
		case "self_attn.q_proj.weight":
			if len(lw.WQ) == elems {
				return append([]float32(nil), lw.WQ...)
			}
		case "self_attn.k_proj.weight":
			if len(lw.WK) == elems {
				return append([]float32(nil), lw.WK...)
			}
		case "self_attn.v_proj.weight":
			if len(lw.WV) == elems {
				return append([]float32(nil), lw.WV...)
			}
		case "self_attn.o_proj.weight":
			if len(lw.WO) == elems {
				return append([]float32(nil), lw.WO...)
			}
		case "mlp.gate.weight":
			if len(lw.WRouter) == elems {
				return append([]float32(nil), lw.WRouter...)
			}
		}
	}

	out := make([]float32, elems)
	scale := float32(0.04 / math.Sqrt(float64(topo.HiddenSize)))
	for i := range out {
		out[i] = float32(math.Sin(float64(sp.Layer*31+i+1)*0.13)) * scale
	}
	return out
}

func runInferCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("infer", flag.ContinueOnError)
	fs.SetOutput(stderr)

	modelDir := fs.String("model", "", "path to safetensors checkpoint directory")
	configPath := fs.String("config", "", "path to topology JSON or model config.json that replaces the checkpoint's config.json")
	preset := fs.String("preset", "small", "topology preset when synthesizing checkpoint directory")
	prompt := fs.String("prompt", "Hello world", "input text prompt to tokenize and complete")
	maxTokens := fs.Int("max-tokens", 16, "number of new tokens to generate")
	temp := fs.Float64("temp", 0.0, "sampling temperature (0.0 for greedy ArgMax)")
	topK := fs.Int("top-k", 0, "top-K sampling filter (0 disables)")
	topP := fs.Float64("top-p", 0.9, "nucleus top-P sampling threshold in (0, 1]")
	minP := fs.Float64("min-p", 0.05, "min-P threshold relative to p_max in [0, 1]")
	repPenalty := fs.Float64("rep-penalty", 1.0, "repetition penalty over seen tokens")
	freqPenalty := fs.Float64("freq-penalty", 0.0, "frequency penalty per occurrence")
	presPenalty := fs.Float64("pres-penalty", 0.0, "presence penalty for seen tokens")
	seed := fs.Uint64("seed", 42, "counter-based PRNG seed")
	specK := fs.Int("spec-k", 4, "speculative draft tokens K per step (0 for standard decode)")
	epDegree := fs.Int("ep", 1, "expert parallel degree")
	epRank := fs.Int("ep-rank", 0, "expert parallel rank")
	syntheticDir := fs.Bool("synthetic-dir", false, "synthesize a multi-shard safetensors checkpoint on the fly")
	jsonOut := fs.Bool("json", false, "emit structured JSON inference report")
	device := fs.Bool("device", false, "decode greedily on the device step only, loading weights once; a device error fails (benchmark mode)")
	promptIDs := fs.String("prompt-ids", "", "with -device, JSON file of prompt token ids (an array, or {\"prompt_tokens\": [...]}) used instead of -prompt")
	warmup := fs.Int("warmup", 1, "with -device, discarded requests before the measured ones")
	runs := fs.Int("runs", 1, "with -device, measured requests")
	ignoreEOS := fs.Bool("ignore-eos", false, "with -device, generate -max-tokens tokens even past EOS")
	outDir := fs.String("out", "", "with -device, directory to write llmbench.json into")
	computeDType := fs.String("compute-dtype", "", "with -device, override the topology's compute_dtype: bf16, or f32 over the bf16 weights")
	parityRef := fs.String("parity-ref", "", "with -device, an ids_reference.py output directory for this checkpoint: decode its prompt and report NATIVE_VERIFIED only if every run passes Gate 1's margin rule against it")
	logitsOut := fs.String("logits-out", "", "with -device, file to write each generated token's float32 logits row to, from one extra untimed request")

	if err := fs.Parse(args); err != nil {
		return err
	}
	if *device {
		return runDeviceInfer(fs, deviceInferFlags{
			model:        strings.TrimSpace(*modelDir),
			config:       *configPath,
			prompt:       *prompt,
			promptIDs:    *promptIDs,
			out:          *outDir,
			logitsOut:    *logitsOut,
			parityRef:    *parityRef,
			computeDType: *computeDType,
			maxTokens:    *maxTokens,
			warmup:       *warmup,
			runs:         *runs,
			ignoreEOS:    *ignoreEOS,
		}, stdout)
	}
	for _, name := range []string{"prompt-ids", "warmup", "runs", "ignore-eos", "out", "logits-out", "compute-dtype", "parity-ref"} {
		if hasFlag(args, "-"+name) || hasFlag(args, "--"+name) {
			return fmt.Errorf("infer: -%s requires -device", name)
		}
	}

	targetDir := strings.TrimSpace(*modelDir)
	if *syntheticDir || targetDir == "" {
		topo, err := PresetTopology(*preset)
		if err != nil {
			return err
		}
		// Keep synthetic CLI checkpoint compact and fast while exercising hybrid attention,
		// MoE + dense layers, block-32 MXFP8 scales, and multi-shard safetensors loading.
		topo.HiddenSize = 64
		topo.IntermediateSize = 128
		topo.NumAttentionHeads = 4
		topo.NumKeyValueHeads = 2
		topo.HeadDim = 16
		topo.VocabSize = 256
		topo.SlidingWindow = 64
		if topo.MoE != nil {
			topo.MoE.NumExperts = 4
			topo.MoE.TopK = 2
			topo.MoE.ExpertInterSize = 64
		}
		if topo.Draft != nil {
			topo.Draft.HiddenSize = 64
		}

		if targetDir == "" {
			tmpDir, err := os.MkdirTemp("", "mk-infer-ckpt-*")
			if err != nil {
				return fmt.Errorf("create ephemeral checkpoint dir: %w", err)
			}
			defer func() {
				if rmErr := os.RemoveAll(tmpDir); rmErr != nil {
					return
				}
			}()
			targetDir = tmpDir
		}
		if err := WriteSyntheticCheckpointDir(targetDir, topo, 2); err != nil {
			return fmt.Errorf("build synthetic checkpoint: %w", err)
		}
	}

	var topo *Topology
	if strings.TrimSpace(*configPath) != "" {
		var err error
		if topo, err = LoadCheckpointTopology(targetDir, *configPath); err != nil {
			return err
		}
	}
	ckpt, err := LoadCheckpointDirectorySharded(targetDir, topo, *epRank, *epDegree)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := ckpt.Close(); closeErr != nil {
			return
		}
	}()

	res, err := ckpt.Infer(InferRequest{
		Prompt:    *prompt,
		MaxTokens: *maxTokens,
		SpecK:     *specK,
		Sampling: SamplingConfig{
			Temperature:       float32(*temp),
			TopK:              *topK,
			TopP:              float32(*topP),
			MinP:              float32(*minP),
			RepetitionPenalty: float32(*repPenalty),
			FrequencyPenalty:  float32(*freqPenalty),
			PresencePenalty:   float32(*presPenalty),
			Seed:              *seed,
		},
	})
	if err != nil {
		return err
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(res)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "=== MK Checkpoint & Tokenizer Inference ===\n")
	fmt.Fprintf(&b, "Checkpoint:          %s (dialect=%s, dtype=%s, tied=%v)\n",
		res.CheckpointDir, res.Dialect, res.DType, res.TiedEmbeddings)
	fmt.Fprintf(&b, "Execution Mode:      %s | Qualification: %s\n",
		res.ExecutionMode, res.Qualification)
	fmt.Fprintf(&b, "Loaded Shards:       %d tensors (%d bytes), %d canonical bindings\n",
		res.LoadedTensors, res.LoadedBytes, res.ResolvedBindings)
	fmt.Fprintf(&b, "Prompt:              %q -> %v\n", res.Prompt, res.PromptTokens)
	fmt.Fprintf(&b, "Sampling:            temp=%.2f top_k=%d top_p=%.2f min_p=%.2f rep=%.2f seed=%d\n",
		res.Sampling.Temperature, res.Sampling.TopK, res.Sampling.TopP, res.Sampling.MinP,
		res.Sampling.RepetitionPenalty, res.Sampling.Seed)
	fmt.Fprintf(&b, "Speculative K:       %d (steps=%d, accepted=%d/%d, alpha=%.4f)\n",
		res.SpecK, res.TotalDecodeSteps, res.TotalAccepted, res.TotalDraftedTokens, res.AcceptanceRate)
	fmt.Fprintf(&b, "Generated Tokens:    %v\n", res.GeneratedTokens)
	fmt.Fprintf(&b, "Decoded Output:      %q\n", res.DecodedText)
	fmt.Fprintf(&b, "Full Text:           %q\n", res.FullText)
	_, wErr := io.WriteString(stdout, b.String())
	return wErr
}
