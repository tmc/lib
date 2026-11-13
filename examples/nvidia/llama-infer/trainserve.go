package main

import (
	"fmt"
	"math"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaoptim"
)

// trainServe serves greedy completions while it trains. Each completion
// decodes, with [Forward], from the weights of one published epoch; each
// training step updates float32 master weights with AdamW, using the
// float64 gradient of [llamaF64], and publishes them as the next epoch
// through a [cudamega.WeightShadowRing]. A completion never sees a
// half-written epoch, and training never waits for a completion.
type trainServe struct {
	cfg   *ModelConfig
	model *llamaF64
	ring  *cudamega.WeightShadowRing
	opt   cudaoptim.Config

	mu      sync.Mutex // serializes training steps; guards the fields below
	step    int
	master  []float32
	m, v    []float32
	scratch []uint16 // StepAdamWMasterToBF16's BF16 copy, unused
}

// newTrainServe publishes w as epoch 1.
func newTrainServe(cfg *ModelConfig, w *ModelWeights, opt cudaoptim.Config) (*trainServe, error) {
	model, err := newLlamaF64(cfg, w)
	if err != nil {
		return nil, fmt.Errorf("train serve: %w", err)
	}
	p, err := model.params(w)
	if err != nil {
		return nil, fmt.Errorf("train serve: %w", err)
	}
	ring, err := cudamega.NewWeightShadowRing(cudamega.WeightShadowConfig{FuncPrefix: "llama", TotalParams: model.size, ElemBytes: 4, Banks: 2})
	if err != nil {
		return nil, fmt.Errorf("train serve: %w", err)
	}
	s := &trainServe{
		cfg: cfg, model: model, ring: ring, opt: opt,
		master:  make([]float32, model.size),
		m:       make([]float32, model.size),
		v:       make([]float32, model.size),
		scratch: make([]uint16, model.size),
	}
	for i, x := range p {
		s.master[i] = float32(x)
	}
	if _, _, err := ring.PublishStep(s.master); err != nil {
		return nil, fmt.Errorf("train serve: %w", err)
	}
	return s, nil
}

// generate greedily decodes n tokens after prompt from the latest
// published epoch and reports that epoch.
func (s *trainServe) generate(prompt []int, n int) (epoch uint32, out []int, err error) {
	if len(prompt) == 0 || n < 0 || len(prompt)+n > s.cfg.MaxSeqLen {
		return 0, nil, fmt.Errorf("train serve: prompt %d and %d tokens exceed %d positions", len(prompt), n, s.cfg.MaxSeqLen)
	}
	for i, t := range prompt {
		if t < 0 || t >= s.cfg.VocabSize {
			return 0, nil, fmt.Errorf("train serve: prompt token %d at %d outside [0, %d)", t, i, s.cfg.VocabSize)
		}
	}
	epoch, _, flat := s.ring.AcquireSnapshot()
	return epoch, s.decode(flat, prompt, n), nil
}

// decode greedily decodes n tokens after prompt with the flat weights w.
func (s *trainServe) decode(w []float32, prompt []int, n int) []int {
	p := make([]float64, len(w))
	for i, x := range w {
		p[i] = float64(x)
	}
	mw := s.model.weights(p)
	kv := NewKVCacheState(s.cfg.NumHiddenLayers, s.cfg.MaxSeqLen, s.cfg.NumKeyValueHeads*s.cfg.HeadDim())
	var logits []float32
	for pos, t := range prompt {
		logits = Forward(mw, s.cfg, kv, int32(t), pos)
	}
	out := make([]int, 0, n)
	for i := range n {
		tok := argmaxF32(logits)
		out = append(out, tok)
		if i < n-1 {
			logits = Forward(mw, s.cfg, kv, int32(tok), len(prompt)+i)
		}
	}
	return out
}

// trainStep takes one AdamW step on the loss of tokens against targets
// (see [llamaTape.loss]) and publishes the result. It returns the new epoch
// and the loss before the step. A non-finite gradient leaves the weights,
// the moments and the epoch unchanged.
func (s *trainServe) trainStep(tokens, targets []int) (epoch uint32, loss float64, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	p := make([]float64, len(s.master))
	for i, x := range s.master {
		p[i] = float64(x)
	}
	loss, g, err := s.model.lossAndGrad(p, tokens, targets)
	if err != nil {
		return 0, 0, fmt.Errorf("train serve: %w", err)
	}
	grad := make([]float32, len(g))
	for i, x := range g {
		grad[i] = float32(x)
		if math.IsNaN(float64(grad[i])) || math.IsInf(float64(grad[i]), 0) {
			return 0, loss, fmt.Errorf("train serve: gradient %d is %v", i, grad[i])
		}
	}
	master, m, v := clone32(s.master), clone32(s.m), clone32(s.v)
	if err := cudaoptim.StepAdamWMasterToBF16(master, grad, m, v, s.scratch, s.step+1, s.opt); err != nil {
		return 0, loss, fmt.Errorf("train serve: %w", err)
	}
	epoch, _, err = s.ring.PublishStep(master)
	if err != nil {
		return 0, loss, fmt.Errorf("train serve: %w", err)
	}
	s.master, s.m, s.v = master, m, v
	s.step++
	return epoch, loss, nil
}

func clone32(s []float32) []float32 { return append([]float32(nil), s...) }

func argmaxF32(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
