package main

import (
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaoptim"
)

var trainServeOpt = cudaoptim.Config{LR: 1e-2, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8}

// TestTrainServeLearns trains on one sequence until greedy decoding
// reproduces it.
func TestTrainServeLearns(t *testing.T) {
	for _, tt := range llamaF64Cases[:3] {
		t.Run(tt.name, func(t *testing.T) {
			cfg, w := randomLlama(tt.cfg, tt.bias, tt.tied, 4)
			s, err := newTrainServe(cfg, w, trainServeOpt)
			if err != nil {
				t.Fatal(err)
			}
			seq := []int{2, 7, 1, 8, 2, 8}
			tokens, targets := seq[:len(seq)-1], seq[1:]
			var first, last float64
			for i := range 60 {
				epoch, loss, err := s.trainStep(tokens, targets)
				if err != nil {
					t.Fatal(err)
				}
				if want := uint32(i + 2); epoch != want {
					t.Fatalf("step %d published epoch %d, want %d", i, epoch, want)
				}
				if i == 0 {
					first = loss
				}
				last = loss
			}
			if last > first/10 {
				t.Errorf("loss %.4f after 60 steps, from %.4f", last, first)
			}
			_, got, err := s.generate(seq[:1], len(seq)-1)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, seq[1:]) {
				t.Errorf("generate(%v) = %v, want %v (loss %.4f)", seq[:1], got, seq[1:], last)
			}
		})
	}
}

// TestTrainServeConcurrent serves while training and checks that every
// completion is exactly the one the weights of its reported epoch produce.
func TestTrainServeConcurrent(t *testing.T) {
	cfg, w := randomLlama(llamaF64Cases[0].cfg, false, false, 5)
	s, err := newTrainServe(cfg, w, trainServeOpt)
	if err != nil {
		t.Fatal(err)
	}
	_, _, initial := s.ring.AcquireSnapshot()
	epochs := map[uint32][]float32{1: initial}
	var mu sync.Mutex
	type result struct {
		epoch uint32
		out   []int
	}
	var results []result
	prompt := []int{3, 1, 4}

	var wg sync.WaitGroup
	done := make(chan struct{})
	wg.Add(1)
	go func() {
		defer wg.Done()
		defer close(done)
		for range 20 {
			e, _, err := s.trainStep([]int{5, 9, 2, 6}, []int{9, 2, 6, 5})
			if err != nil {
				t.Error(err)
				return
			}
			// Only this goroutine publishes, so the ring holds epoch e.
			got, _, snap := s.ring.AcquireSnapshot()
			if got != e {
				t.Errorf("ring at epoch %d after publishing %d", got, e)
			}
			mu.Lock()
			epochs[e] = snap
			mu.Unlock()
		}
	}()
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-done:
					return
				default:
				}
				e, out, err := s.generate(prompt, 6)
				if err != nil {
					t.Error(err)
					return
				}
				mu.Lock()
				results = append(results, result{e, out})
				mu.Unlock()
			}
		}()
	}
	wg.Wait()

	seen := map[uint32]bool{}
	for _, r := range results {
		want := s.decode(epochs[r.epoch], prompt, 6)
		if !slices.Equal(r.out, want) {
			t.Fatalf("epoch %d completion %v, its weights give %v", r.epoch, r.out, want)
		}
		seen[r.epoch] = true
	}
	t.Logf("%d completions across %d of 21 epochs", len(results), len(seen))
	if len(seen) < 2 {
		t.Errorf("completions saw %d epochs; serving did not overlap training", len(seen))
	}
}

// TestTrainServeRefusesNonfinite checks that a step whose loss is not
// finite publishes nothing and changes no state.
func TestTrainServeRefusesNonfinite(t *testing.T) {
	cfg, w := randomLlama(llamaF64Cases[0].cfg, false, false, 6)
	s, err := newTrainServe(cfg, w, trainServeOpt)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.trainStep([]int{1, 2}, []int{2, 3}); err != nil {
		t.Fatal(err)
	}
	master, m := clone32(s.master), clone32(s.m)
	s.master[s.model.norm.off] = float32(math.Inf(1))
	if _, _, err := s.trainStep([]int{1, 2}, []int{2, 3}); err == nil {
		t.Fatal("step with an infinite weight: no error")
	}
	if e := s.ring.Epoch(); e != 2 {
		t.Errorf("epoch %d after a refused step, want 2", e)
	}
	if s.step != 1 || !slices.Equal(s.m, m) {
		t.Errorf("refused step changed the optimizer state")
	}
	s.master[s.model.norm.off] = master[s.model.norm.off]
	if !slices.Equal(s.master, master) {
		t.Errorf("refused step changed the master weights")
	}

	for _, bad := range []struct {
		prompt []int
		n      int
	}{{nil, 1}, {[]int{1}, -1}, {[]int{cfg.VocabSize}, 1}, {[]int{1}, cfg.MaxSeqLen}} {
		if _, _, err := s.generate(bad.prompt, bad.n); err == nil {
			t.Errorf("generate(%v, %d): no error", bad.prompt, bad.n)
		}
	}
}

// TestTrainServeAdamW checks three steps against the same steps taken by
// hand with lossAndGrad and cudaoptim.StepAdamWMasterToBF16.
func TestTrainServeAdamW(t *testing.T) {
	cfg, w := randomLlama(llamaF64Cases[0].cfg, false, false, 7)
	s, err := newTrainServe(cfg, w, trainServeOpt)
	if err != nil {
		t.Fatal(err)
	}
	master, m, v := clone32(s.master), make([]float32, len(s.master)), make([]float32, len(s.master))
	scratch := make([]uint16, len(master))
	tokens, targets := []int{4, 8, 15}, []int{8, 15, 16}
	for step := 1; step <= 3; step++ {
		if _, _, err := s.trainStep(tokens, targets); err != nil {
			t.Fatal(err)
		}
		p := make([]float64, len(master))
		for i, x := range master {
			p[i] = float64(x)
		}
		_, g, err := s.model.lossAndGrad(p, tokens, targets)
		if err != nil {
			t.Fatal(err)
		}
		grad := make([]float32, len(g))
		for i, x := range g {
			grad[i] = float32(x)
		}
		if err := cudaoptim.StepAdamWMasterToBF16(master, grad, m, v, scratch, step, trainServeOpt); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(s.master, master) {
			t.Fatalf("step %d: master weights differ from a hand-taken AdamW step", step)
		}
	}
	_, _, published := s.ring.AcquireSnapshot()
	if !slices.Equal(published, master) {
		t.Error("published epoch differs from the master weights")
	}
}
