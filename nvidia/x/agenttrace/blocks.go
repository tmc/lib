package agenttrace

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
)

// The constants of the reference expansion (trie/blocks.py).
const (
	kBlock = 0x9E3779B97F4A7C15
	kPos   = 0xD1B54A32D192ED03
	kCycle = 0xA0761D6478BD642F
	mix1   = 0xBF58476D1CE4E5B9
	mix2   = 0x94D049BB133111EB
)

// mix is the splitmix64 finalizer.
func mix(x uint64) uint64 {
	x ^= x >> 30
	x *= mix1
	x ^= x >> 27
	x *= mix2
	return x ^ x>>31
}

// Blocks expands the block runs of one replay cycle of one trace.
type Blocks struct {
	size int
	seed uint64
	pool []int
}

// NewBlocks returns the expander of spec for replay cycle cycle. Every
// replay cycle of a trace gets its own content. The spec's own pool wins
// over pool, which serves a spec without one.
func NewBlocks(spec *BlockSpec, cycle uint64, pool []int) (*Blocks, error) {
	if spec == nil {
		return nil, errors.New("no block_tokens spec")
	}
	if spec.Size <= 0 {
		return nil, errors.New("block_tokens.block_size must be a positive integer")
	}
	if spec.Pool != nil {
		pool = spec.Pool
	}
	if len(pool) < 2 {
		return nil, errors.New("the trace has no block_tokens.pool: give the tokenizer to draw it from")
	}
	return &Blocks{size: spec.Size, seed: spec.Seed ^ (cycle * kCycle), pool: pool}, nil
}

// Size returns the number of tokens per block.
func (b *Blocks) Size() int { return b.size }

// Tokens returns the token ids of the blocks in runs, truncated to n
// tokens when n >= 0.
func (b *Blocks) Tokens(runs []Run, n int) ([]int, error) {
	total := RunBlocks(runs) * uint64(b.size)
	if n >= 0 && uint64(n) > total {
		return nil, fmt.Errorf("block runs hold %d tokens, %d requested", total, n)
	}
	if n < 0 {
		n = int(total)
	}
	out := make([]int, 0, n)
	np := uint64(len(b.pool))
	for _, r := range runs {
		for id := r.First; id < r.First+r.Count; id++ {
			base := id * kBlock
			for p := 0; p < b.size; p++ {
				if len(out) == n {
					return out, nil
				}
				x := mix((base + uint64(p)*kPos) ^ b.seed)
				out = append(out, b.pool[x%np])
			}
		}
	}
	return out, nil
}

// PoolFromTokenizer returns the regular vocabulary ids of the tokenizer in
// dir, sorted: every id of tokenizer.json's model vocabulary except added
// tokens and the pad, bos and eos ids of config.json, limited to its
// vocab_size. It is the pool the reference client draws a portable trace
// from.
func PoolFromTokenizer(dir string) ([]int, error) {
	data, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	var tok struct {
		Model struct {
			Vocab json.RawMessage `json:"vocab"`
		} `json:"model"`
		AddedTokens []struct {
			ID int `json:"id"`
		} `json:"added_tokens"`
	}
	if err := json.Unmarshal(data, &tok); err != nil {
		return nil, fmt.Errorf("tokenizer.json: %w", err)
	}
	ids := map[int]bool{}
	var vocab map[string]int
	if err := json.Unmarshal(tok.Model.Vocab, &vocab); err == nil {
		for _, id := range vocab {
			ids[id] = true
		}
	} else {
		var list []json.RawMessage
		if err := json.Unmarshal(tok.Model.Vocab, &list); err != nil {
			return nil, fmt.Errorf("tokenizer.json: model.vocab is neither an object nor a list")
		}
		for i := range list {
			ids[i] = true
		}
	}
	for _, t := range tok.AddedTokens {
		delete(ids, t.ID)
	}
	if cfg, err := os.ReadFile(filepath.Join(dir, "config.json")); err == nil {
		var c map[string]json.RawMessage
		if err := json.Unmarshal(cfg, &c); err != nil {
			return nil, fmt.Errorf("config.json: %w", err)
		}
		for _, name := range []string{"pad_token_id", "bos_token_id", "eos_token_id"} {
			var one int
			var many []int
			if json.Unmarshal(c[name], &one) == nil && string(c[name]) != "null" {
				delete(ids, one)
			} else if json.Unmarshal(c[name], &many) == nil {
				for _, id := range many {
					delete(ids, id)
				}
			}
		}
		var size int
		if raw, ok := c["vocab_size"]; ok && json.Unmarshal(raw, &size) == nil {
			for id := range ids {
				if id < 0 || id >= size {
					delete(ids, id)
				}
			}
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	pool := make([]int, 0, len(ids))
	for id := range ids {
		pool = append(pool, id)
	}
	sort.Ints(pool)
	return pool, nil
}
