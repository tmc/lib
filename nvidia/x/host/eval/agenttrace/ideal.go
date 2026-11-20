package agenttrace

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"math"
	"sort"
	"sync"
)

// A Registry models one engine with an infinite, never-evicting prefix
// cache in blocks of BlockSize tokens, as the reference client's
// GlobalPrefixRegistry does. Insert records the block chain of a processed
// sequence; Match returns how many tokens of a prompt that engine could
// serve from cache. It is safe for concurrent use.
//
// Chains are keyed by the first 16 bytes of a SHA-256 over the previous
// key and the block's tokens, so a collision is negligible at corpus scale.
type Registry struct {
	size   int
	mu     sync.Mutex
	chains map[[16]byte]struct{}
}

// NewRegistry returns an empty registry of blocks of size tokens.
func NewRegistry(size int) (*Registry, error) {
	if size <= 0 {
		return nil, errors.New("block size must be greater than 0")
	}
	return &Registry{size: size, chains: map[[16]byte]struct{}{}}, nil
}

func digest(prev [16]byte, block []int) [16]byte {
	h := sha256.New()
	h.Write(prev[:])
	var b [8]byte
	for _, t := range block {
		binary.LittleEndian.PutUint64(b[:], uint64(int64(t)))
		h.Write(b[:])
	}
	var out [16]byte
	copy(out[:], h.Sum(nil))
	return out
}

// Insert records every whole block of tokens.
func (r *Registry) Insert(tokens []int) {
	var d [16]byte
	r.mu.Lock()
	defer r.mu.Unlock()
	for start := 0; start+r.size <= len(tokens); start += r.size {
		d = digest(d, tokens[start:start+r.size])
		r.chains[d] = struct{}{}
	}
}

// Match returns the length of the longest block-aligned prefix of tokens
// whose blocks were all inserted. The last prompt token is never counted,
// since its logits must be computed.
func (r *Registry) Match(tokens []int) int {
	usable := max(len(tokens)-1, 0)
	matched := 0
	var d [16]byte
	r.mu.Lock()
	defer r.mu.Unlock()
	for start := 0; start+r.size <= usable; start += r.size {
		d = digest(d, tokens[start:start+r.size])
		if _, ok := r.chains[d]; !ok {
			break
		}
		matched = start + r.size
	}
	return matched
}

// A Reuse counts the prompt tokens of some requests and how many of them a
// cache served (or could serve).
type Reuse struct {
	Requests int
	Prompt   int64
	Cached   int64
}

// Rate returns Cached/Prompt, or NaN for no prompt tokens.
func (u Reuse) Rate() float64 {
	if u.Prompt == 0 {
		return math.NaN()
	}
	return float64(u.Cached) / float64(u.Prompt)
}

func (u *Reuse) add(prompt, cached int) {
	u.Requests++
	u.Prompt += int64(prompt)
	u.Cached += int64(cached)
}

// A CeilingReport is the ideal-cache reuse of a set of tasks: in total and
// per agent, keyed by task id and agent id.
type CeilingReport struct {
	Total    Reuse
	PerAgent map[[2]string]Reuse
}

// A Prompter returns the prompt and output token ids of generate event i
// of agent a of task t in replay cycle 0. A nil prompt leaves the generate
// out, as a replay that skips it would.
type Prompter func(t *Task, a *Agent, i int) (prompt, output []int, err error)

// BlockPrompter returns the Prompter that expands block runs with tokens
// per block (the spec's size if tokens <= 0) and pool for portable specs,
// and passes recorded token ids through.
func BlockPrompter(tokens int, pool []int) Prompter {
	return func(t *Task, a *Agent, i int) ([]int, []int, error) {
		e := &a.Events[i]
		if e.PromptTokens != nil {
			return e.PromptTokens, e.OutputTokens, nil
		}
		if e.PromptRuns == nil {
			return nil, nil, errors.New("generate event has no recorded prompt ids or block runs")
		}
		spec := *a.Block
		if tokens > 0 {
			spec.Size = tokens
		}
		b, err := NewBlocks(&spec, 0, pool)
		if err != nil {
			return nil, nil, err
		}
		p, err := b.Tokens(e.PromptRuns, e.promptLen(a.Block.Size, spec.Size))
		if err != nil {
			return nil, nil, err
		}
		var out []int
		if e.OutputRuns != nil {
			n := min(e.MaxTokens, int(RunBlocks(e.OutputRuns))*spec.Size)
			if out, err = b.Tokens(e.OutputRuns, n); err != nil {
				return nil, nil, err
			}
		}
		return p, out, nil
	}
}

// Ceiling returns the reuse an engine with one infinite cache of block
// tokens per block would see on each task replayed alone, in recorded
// order: each generate is looked up at its recorded start (source_t_s) and
// its prompt and output are inserted at its recorded end (source_t_s plus
// source_api_time_s), so that concurrent agents of a task share only what
// had completed. Tasks without recorded times are taken agent by agent in
// event order. Each task has its own registry, since separate tasks and
// replay cycles never share block content.
func Ceiling(tasks []*Task, block int, prompts Prompter) (*CeilingReport, error) {
	rep := &CeilingReport{PerAgent: map[[2]string]Reuse{}}
	for _, t := range tasks {
		reg, err := NewRegistry(block)
		if err != nil {
			return nil, err
		}
		type item struct {
			at     float64
			insert bool
			seq    int
			a      *Agent
			i      int
			prompt []int
			output []int
		}
		var items []item
		timed := true
		for _, a := range t.Agents {
			for i := range a.Events {
				if a.Events[i].Kind == KindGenerate && !a.Events[i].HasSourceT {
					timed = false
				}
			}
		}
		seq := 0
		for _, a := range t.Agents {
			for i := range a.Events {
				e := &a.Events[i]
				if e.Kind != KindGenerate {
					continue
				}
				p, o, err := prompts(t, a, i)
				if err != nil {
					return nil, err
				}
				if p == nil {
					continue
				}
				start, end := float64(seq), float64(seq)+0.5
				if timed {
					start, end = e.SourceT, e.SourceT+e.SourceAPITime
				}
				items = append(items, item{at: start, seq: seq, a: a, i: i, prompt: p},
					item{at: end, insert: true, seq: seq, a: a, i: i, prompt: p, output: o})
				seq++
			}
		}
		// Inserts at the same instant as a lookup go first: a request that
		// ended when another began could have been cached.
		sort.SliceStable(items, func(x, y int) bool {
			if items[x].at != items[y].at {
				return items[x].at < items[y].at
			}
			if items[x].insert != items[y].insert {
				return items[x].insert
			}
			return items[x].seq < items[y].seq
		})
		for _, it := range items {
			if it.insert {
				reg.Insert(append(append([]int(nil), it.prompt...), it.output...))
				continue
			}
			hit := reg.Match(it.prompt)
			rep.Total.add(len(it.prompt), hit)
			k := [2]string{t.ID, it.a.ID}
			u := rep.PerAgent[k]
			u.add(len(it.prompt), hit)
			rep.PerAgent[k] = u
		}
	}
	return rep, nil
}

// LostReuse returns 1 - h/hstar, the fraction of the ideal cache's reuse
// that a measured hit rate h lost. It is NaN when hstar is 0 or NaN.
func LostReuse(h, hstar float64) float64 {
	if hstar == 0 || math.IsNaN(hstar) {
		return math.NaN()
	}
	return 1 - h/hstar
}
