package parity

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strconv"
)

// HFLogits is a teacher-forced Hugging Face transformers golden: one
// fixed token sequence and, at chosen positions, the reference's argmax
// and some of its logits for the next token. It is the format of
// examples/llama-infer/testdata/qwen3_0.6b_hf_logits.json.
type HFLogits struct {
	Checkpoint       string `json:"checkpoint"`
	CheckpointSHA256 string `json:"checkpoint_sha256"`
	Transformers     string `json:"transformers"`
	Torch            string `json:"torch"`
	DType            string `json:"dtype"`
	Attention        string `json:"attn_implementation"`

	Tokens []int32       `json:"tokens"`
	Steps  []HFLogitStep `json:"steps"`
}

// An HFLogitStep is the reference's prediction after Tokens[:Pos+1].
type HFLogitStep struct {
	Pos    int               `json:"pos"`
	Argmax int32             `json:"argmax"`
	Logits map[int32]float32 `json:"-"`
}

func (s *HFLogitStep) UnmarshalJSON(data []byte) error {
	var raw struct {
		Pos    int                `json:"pos"`
		Argmax int32              `json:"argmax"`
		Logits map[string]float32 `json:"logits"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	s.Pos, s.Argmax, s.Logits = raw.Pos, raw.Argmax, make(map[int32]float32, len(raw.Logits))
	for k, v := range raw.Logits {
		id, err := strconv.ParseInt(k, 10, 32)
		if err != nil {
			return fmt.Errorf("logit key %q: %w", k, err)
		}
		s.Logits[int32(id)] = v
	}
	return nil
}

// ReadHFLogits reads and checks an HFLogits golden: positions strictly
// increasing within the token sequence, finite logits, and each step's
// argmax recorded with the largest logit of the step.
func ReadHFLogits(r io.Reader) (*HFLogits, error) {
	var g HFLogits
	if err := decodeStrict(r, &g); err != nil {
		return nil, fmt.Errorf("parity: hf logits: %w", err)
	}
	if g.CheckpointSHA256 == "" || len(g.Tokens) == 0 || len(g.Steps) == 0 {
		return nil, fmt.Errorf("parity: hf logits: no checkpoint digest, tokens or steps")
	}
	last := -1
	for _, s := range g.Steps {
		if s.Pos <= last || s.Pos >= len(g.Tokens) {
			return nil, fmt.Errorf("parity: hf logits: position %d after %d in %d tokens", s.Pos, last, len(g.Tokens))
		}
		last = s.Pos
		top, ok := s.Logits[s.Argmax]
		if !ok {
			return nil, fmt.Errorf("parity: hf logits: position %d: argmax %d has no logit", s.Pos, s.Argmax)
		}
		for id, x := range s.Logits {
			if !finite(x) || x > top {
				return nil, fmt.Errorf("parity: hf logits: position %d: token %d logit %g against argmax %g", s.Pos, id, x, top)
			}
		}
	}
	return &g, nil
}

// Stream returns the reference's predictions as a stream, one step per
// recorded position. Its gaps are unrecorded: only some logits are kept.
func (g *HFLogits) Stream() Stream {
	s := make(Stream, len(g.Steps))
	for i, st := range g.Steps {
		s[i] = Step{Token: st.Argmax, Logits: st.Logits, Gap: float32(math.NaN())}
	}
	return s
}

// HFGreedy is a set of greedy continuations from Hugging Face
// transformers, in bfloat16 and float32, with the float32 run's top logits
// at its first two steps and a corpus for the loss contract. It is the
// format of examples/llama-infer/testdata/serve_parity_llama32_1b.json.
type HFGreedy struct {
	Model     string           `json:"model"`
	NewTokens int              `json:"new_tokens"`
	Prompts   []HFGreedyPrompt `json:"prompts"`
	Corpus    HFCorpus         `json:"wikitext2"`
}

// An HFGreedyPrompt is one prompt's continuations. A margin is the run's
// top logit less its second at each generated step.
type HFGreedyPrompt struct {
	Text           string    `json:"text"`
	IDs            []int32   `json:"ids"`
	BFloat16       []int32   `json:"bfloat16"`
	BFloat16Margin []float32 `json:"bfloat16_margin"`
	Float32        []int32   `json:"float32"`
	Float32Margin  []float32 `json:"float32_margin"`

	// Float32PrefillTop and Float32DecodeTop are the float32 run's
	// largest logits at its first and second generated steps.
	Float32PrefillTop TopLogits `json:"float32_prefill_top"`
	Float32DecodeTop  TopLogits `json:"float32_decode_top"`
}

// TopLogits are a step's largest logits, largest first.
type TopLogits struct {
	IDs    []int32   `json:"ids"`
	Logits []float32 `json:"logits"`
}

// HFCorpus is a fixed corpus prefix with the reference perplexities.
type HFCorpus struct {
	Dataset     string  `json:"dataset"`
	VLLMVersion string  `json:"vllm_version"`
	Float32PPL  float64 `json:"float32_ppl"`
	BFloat16PPL float64 `json:"bfloat16_ppl"`
	VLLMFP8PPL  float64 `json:"vllm_fp8_ppl"`
	IDs         []int32 `json:"ids"`
}

// ReadHFGreedy reads and checks an HFGreedy golden: every continuation
// and margin NewTokens long, margins nonnegative, and top logits sorted
// and led by the token the run chose.
func ReadHFGreedy(r io.Reader) (*HFGreedy, error) {
	var g HFGreedy
	if err := decodeStrict(r, &g); err != nil {
		return nil, fmt.Errorf("parity: hf greedy: %w", err)
	}
	if g.NewTokens <= 0 || len(g.Prompts) == 0 {
		return nil, fmt.Errorf("parity: hf greedy: %d new tokens, %d prompts", g.NewTokens, len(g.Prompts))
	}
	for i, p := range g.Prompts {
		if len(p.IDs) == 0 {
			return nil, fmt.Errorf("parity: hf greedy: prompt %d has no ids", i)
		}
		for _, run := range []struct {
			tokens  []int32
			margins []float32
		}{{p.BFloat16, p.BFloat16Margin}, {p.Float32, p.Float32Margin}} {
			if len(run.tokens) != g.NewTokens || len(run.margins) != g.NewTokens {
				return nil, fmt.Errorf("parity: hf greedy: prompt %d: %d tokens, %d margins, want %d", i, len(run.tokens), len(run.margins), g.NewTokens)
			}
			for j, m := range run.margins {
				if !finite(m) || m < 0 {
					return nil, fmt.Errorf("parity: hf greedy: prompt %d step %d: margin %g", i, j, m)
				}
			}
		}
		for j, top := range []TopLogits{p.Float32PrefillTop, p.Float32DecodeTop} {
			if err := top.check(p.Float32[j]); err != nil {
				return nil, fmt.Errorf("parity: hf greedy: prompt %d step %d: %w", i, j, err)
			}
		}
	}
	return &g, nil
}

func (t TopLogits) check(chosen int32) error {
	if len(t.IDs) == 0 || len(t.IDs) != len(t.Logits) {
		return fmt.Errorf("%d top ids, %d logits", len(t.IDs), len(t.Logits))
	}
	if t.IDs[0] != chosen {
		return fmt.Errorf("top token %d, run chose %d", t.IDs[0], chosen)
	}
	for k, x := range t.Logits {
		if !finite(x) || k > 0 && x > t.Logits[k-1] {
			return fmt.Errorf("top logits not finite and descending at %d", k)
		}
	}
	return nil
}

// Float32Stream returns the float32 continuation as a stream: every step
// has its gap, and the first two have their top logits.
func (p *HFGreedyPrompt) Float32Stream() Stream {
	s := make(Stream, len(p.Float32))
	for i, tok := range p.Float32 {
		s[i] = Step{Token: tok, Gap: p.Float32Margin[i]}
	}
	for i, top := range []TopLogits{p.Float32PrefillTop, p.Float32DecodeTop} {
		if i < len(s) {
			s[i].Logits = make(map[int32]float32, len(top.IDs))
			for k, id := range top.IDs {
				s[i].Logits[id] = top.Logits[k]
			}
		}
	}
	return s
}

// BFloat16Stream returns the bfloat16 continuation as a stream with its
// gaps.
func (p *HFGreedyPrompt) BFloat16Stream() Stream {
	s := make(Stream, len(p.BFloat16))
	for i, tok := range p.BFloat16 {
		s[i] = Step{Token: tok, Gap: p.BFloat16Margin[i]}
	}
	return s
}

// decodeStrict decodes one JSON value, refusing unknown fields and
// trailing data.
func decodeStrict(r io.Reader, v any) error {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if dec.More() {
		return fmt.Errorf("trailing data")
	}
	return nil
}
