//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// serveBackend runs the continuous scheduler on the bfloat16 serving step.
// Each sequence holds one KV slot from prefill until release.
//
// Prompts are prefilled inside decode steps: a prompt that arrives while
// sequences are decoding waits for the next decode step, which carries as
// many of its rows as fit beside the decode rows, and the steps after carry
// the rest. Sharing the step shares its weight reads, which bound a decode
// step's time, so a prefill costs the decoding sequences little. With no
// sequence decoding, the prefill runs its own steps.
type serveBackend struct {
	engine *ModelEngine
	cfg    Config
	step   *serveStep

	// stepMu is held while a step runs.
	stepMu sync.Mutex

	mu      sync.Mutex
	free    []int
	gen     []uint64 // generation of the sequence holding each slot; 0 if free
	next    uint64
	live    int // prefilled sequences not yet released
	pending []*servePrompt
	closed  bool
}

// serveSequence is the scheduler state of a sequence on serveBackend.
type serveSequence struct {
	slot int
	gen  uint64
}

// A servePrompt is a prompt being prefilled.
type servePrompt struct {
	seq    serveSequence
	tokens []int32
	next   int   // first position not yet computed
	first  int32 // the token after the prompt, once done
	err    error
	done   chan struct{}
}

func newServeBackend(engine *ModelEngine, cfg Config, slots int) (*serveBackend, error) {
	step, err := newServeStep(engine.dev, engine.memory, engine.weights, engine.mCfg, slots)
	if err != nil {
		return nil, err
	}
	b := &serveBackend{engine: engine, cfg: cudaServingConfig(engine, cfg), step: step, gen: make([]uint64, slots)}
	for i := slots - 1; i >= 0; i-- {
		b.free = append(b.free, i)
	}
	return b, nil
}

func (b *serveBackend) acquire() (serveSequence, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return serveSequence{}, errors.New("backend closed")
	}
	if len(b.free) == 0 {
		return serveSequence{}, errors.New("no free KV slot")
	}
	slot := b.free[len(b.free)-1]
	b.free = b.free[:len(b.free)-1]
	b.next++
	b.gen[slot] = b.next
	return serveSequence{slot: slot, gen: b.next}, nil
}

// release frees seq's slot. It reports whether seq held it.
func (b *serveBackend) release(seq serveSequence) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.gen[seq.slot] != seq.gen {
		return false
	}
	b.gen[seq.slot] = 0
	b.free = append(b.free, seq.slot)
	return true
}

func (b *serveBackend) holds(seq serveSequence) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return seq.gen != 0 && b.gen[seq.slot] == seq.gen
}

func (b *serveBackend) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: state}})
	return r[0].Token, r[0].Err
}

func (b *serveBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(requests))
	prompts := make([]*servePrompt, len(requests))
	for i, req := range requests {
		p, err := b.newPrompt(req)
		if err != nil {
			results[i].Err = fmt.Errorf("cuda prefill: %w", err)
			continue
		}
		prompts[i] = p
	}
	b.mu.Lock()
	for _, p := range prompts {
		if p != nil {
			b.pending = append(b.pending, p)
		}
	}
	decoding := b.live > 0
	b.mu.Unlock()
	if !decoding {
		b.drain()
	}
	for i, p := range prompts {
		if p == nil {
			continue
		}
		<-p.done
		r := &results[i]
		if p.err != nil {
			b.release(p.seq)
			r.Err = fmt.Errorf("cuda prefill: %w", p.err)
			continue
		}
		text, err := b.engine.tokenizer.Decode([]int32{p.first})
		if err != nil {
			b.release(p.seq)
			r.Err = fmt.Errorf("cuda prefill: decode token: %w", err)
			continue
		}
		b.mu.Lock()
		b.live++
		b.mu.Unlock()
		state := requests[i].State
		state.KV = p.seq
		state.Position = len(p.tokens)
		*r = continuousbatch.Result{Token: continuousbatch.Token{ID: p.first, Text: text}, Done: b.cfg.IsEOS(p.first)}
	}
	return results
}

func (b *serveBackend) newPrompt(req continuousbatch.PrefillRequest) (*servePrompt, error) {
	if err := cudaContextErr(req.Context, "cuda prefill"); err != nil {
		return nil, err
	}
	if err := validateCUDASampler(req.State.Sampler); err != nil {
		return nil, err
	}
	tokens, err := prefillTokens(b.cfg, b.engine.tokenizer, req.State)
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 || len(tokens) >= b.step.cfg.MaxSeqLen {
		return nil, fmt.Errorf("prompt of %d tokens does not fit %d positions", len(tokens), b.step.cfg.MaxSeqLen)
	}
	seq, err := b.acquire()
	if err != nil {
		return nil, err
	}
	return &servePrompt{seq: seq, tokens: tokens, done: make(chan struct{})}, nil
}

// drain runs prefill-only steps until no prompt is pending.
func (b *serveBackend) drain() {
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	for {
		b.mu.Lock()
		n := len(b.pending)
		b.mu.Unlock()
		if n == 0 {
			return
		}
		b.runLocked(context.Background(), nil)
	}
}

// runLocked runs one step: the decode rows, then as many pending prompt rows
// as fit. It returns the next token of each decode row. The caller holds
// stepMu.
func (b *serveBackend) runLocked(ctx context.Context, decode []serveRow) ([]int32, error) {
	rows := decode
	outputs := make([]int, len(decode), serveOutputRows)
	for i := range outputs {
		outputs[i] = i
	}
	type part struct {
		p    *servePrompt
		last bool
	}
	var parts []part
	b.mu.Lock()
	for _, p := range b.pending {
		room := servePrefillRows - len(rows)
		if room == 0 || len(outputs) == cap(outputs) {
			break
		}
		k := min(room, len(p.tokens)-p.next)
		for j := range k {
			rows = append(rows, serveRow{token: p.tokens[p.next+j], slot: p.seq.slot, pos: p.next + j})
		}
		p.next += k
		last := p.next == len(p.tokens)
		if last {
			outputs = append(outputs, len(rows)-1)
		}
		parts = append(parts, part{p, last})
	}
	b.mu.Unlock()
	if len(rows) == 0 {
		return nil, nil
	}
	next, err := b.step.run(ctx, rows, outputs)
	b.mu.Lock()
	j := len(decode)
	finished := 0
	for _, pt := range parts {
		switch {
		case err != nil:
			pt.p.err = err
		case pt.last:
			pt.p.first = next[j]
			j++
		default:
			continue
		}
		finished++
		close(pt.p.done)
	}
	// Finished prompts lead the queue, in the order they were taken.
	b.pending = b.pending[finished:]
	b.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return next[:len(decode)], nil
}

func (b *serveBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(states))
	if err := cudaContextErr(ctx, "cuda decode"); err != nil {
		return batchError(results, err)
	}
	var rows []serveRow
	var owners []int
	for i, state := range states {
		seq, ok := state.KV.(serveSequence)
		switch {
		case !ok || !b.holds(seq):
			results[i].Err = errors.New("cuda decode: invalid cache state")
		case state.Position >= b.step.cfg.MaxSeqLen:
			results[i].Err = errors.New("cuda decode: sequence exceeds cache capacity")
		case len(rows) == serveDecodeRows:
			results[i].Err = fmt.Errorf("cuda decode: more than %d sequences", serveDecodeRows)
		default:
			owners = append(owners, i)
			rows = append(rows, serveRow{token: state.Current, slot: seq.slot, pos: state.Position})
		}
	}
	if len(rows) == 0 {
		return results
	}
	b.stepMu.Lock()
	next, err := b.runLocked(ctx, rows)
	b.stepMu.Unlock()
	if err != nil {
		for _, i := range owners {
			results[i].Err = fmt.Errorf("cuda decode: %w", err)
		}
		return results
	}
	for j, i := range owners {
		text, err := b.engine.tokenizer.Decode([]int32{next[j]})
		results[i] = continuousbatch.Result{Token: continuousbatch.Token{ID: next[j], Text: text}, Done: b.cfg.IsEOS(next[j]), Err: err}
	}
	return results
}

// Release frees the sequence's slot. When the last decoding sequence goes,
// no decode step will take the pending prompts, so they run on their own.
func (b *serveBackend) Release(state *continuousbatch.State) {
	if state == nil {
		return
	}
	seq, ok := state.KV.(serveSequence)
	state.KV = nil
	if !ok || !b.release(seq) {
		return
	}
	b.mu.Lock()
	b.live--
	orphaned := b.live == 0 && len(b.pending) > 0
	b.mu.Unlock()
	if orphaned {
		go b.drain()
	}
}

func (b *serveBackend) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	b.mu.Unlock()
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	_ = b.step.close()
}
