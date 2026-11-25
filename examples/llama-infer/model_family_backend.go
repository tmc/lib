//go:build !tpu

package main

import (
	"context"
	"fmt"
	"sync"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

type modelFamilyTokenizer interface {
	Tokenizer
	IsStopToken(int32) bool
}

type modelBatchEngine interface {
	PrefillBatch([]int32, [][]int32) ([]int32, error)
	ForwardBatch([]int32, []int32, []int32, bool) ([]int32, [][]float32, error)
}

// modelFamilyBackend maps scheduler states to engine slots. The scheduler may
// overlap prefill workers with decode, but the engine's scratch is shared.
type modelFamilyBackend struct {
	mu          sync.Mutex
	engine      modelBatchEngine
	closeEngine func() error
	tokenizer   modelFamilyTokenizer
	used        []bool
	maxSeq      int
}

func (b *modelFamilyBackend) Close() { _ = b.close() }

func (b *modelFamilyBackend) close() error {
	if b.closeEngine == nil {
		return nil
	}
	return b.closeEngine()
}

func (b *modelFamilyBackend) Release(state *continuousbatch.State) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if slot, ok := state.KV.(int32); ok {
		b.used[slot] = false
		state.KV = nil
	}
}

func (b *modelFamilyBackend) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: state}})[0]
	return r.Token, r.Err
}

func (b *modelFamilyBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]continuousbatch.Result, len(requests))
	var slots []int32
	var prompts [][]int32
	var active []int
	for i, req := range requests {
		if err := req.Context.Err(); err != nil {
			out[i].Err = err
			continue
		}
		prompt := req.State.PromptTokenIDs
		if len(prompt) == 0 {
			var err error
			prompt, err = b.tokenizer.Encode(req.State.Prompt)
			if err != nil {
				out[i].Err = err
				continue
			}
		}
		if len(prompt) == 0 || len(prompt) > b.maxSeq || req.State.Limit > b.maxSeq-len(prompt) {
			out[i].Err = fmt.Errorf("prompt and output must fit context of %d tokens", b.maxSeq)
			continue
		}
		slot := -1
		for j, used := range b.used {
			if !used {
				slot = j
				break
			}
		}
		if slot < 0 {
			out[i].Err = fmt.Errorf("no free serving slot")
			continue
		}
		b.used[slot] = true
		req.State.KV = int32(slot)
		req.State.Position = len(prompt)
		slots = append(slots, int32(slot))
		prompts = append(prompts, prompt)
		active = append(active, i)
	}
	if len(active) != 0 {
		ids, err := b.engine.PrefillBatch(slots, prompts)
		b.fillResults(out, active, ids, err)
	}
	return out
}

func (b *modelFamilyBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	b.mu.Lock()
	defer b.mu.Unlock()
	out := make([]continuousbatch.Result, len(states))
	var ids, slots, positions []int32
	var active []int
	for i, state := range states {
		if err := ctx.Err(); err != nil {
			out[i].Err = err
			continue
		}
		slot, ok := state.KV.(int32)
		if !ok || state.Position < 0 || state.Position >= b.maxSeq {
			out[i].Err = fmt.Errorf("invalid decode slot or position")
			continue
		}
		ids = append(ids, state.Current)
		slots = append(slots, slot)
		positions = append(positions, int32(state.Position))
		active = append(active, i)
	}
	if len(active) != 0 {
		next, _, err := b.engine.ForwardBatch(ids, slots, positions, false)
		b.fillResults(out, active, next, err)
	}
	return out
}

func (b *modelFamilyBackend) fillResults(out []continuousbatch.Result, active []int, ids []int32, err error) {
	if err == nil && len(ids) != len(active) {
		err = fmt.Errorf("engine returned %d tokens for %d requests", len(ids), len(active))
	}
	for j, i := range active {
		if err != nil {
			out[i].Err = err
			continue
		}
		id := ids[j]
		out[i].Token.ID = id
		out[i].Done = b.tokenizer.IsStopToken(id)
	}
}

func (b *modelFamilyBackend) Detokenize(id int32) (string, error) {
	return b.tokenizer.Decode([]int32{id})
}
