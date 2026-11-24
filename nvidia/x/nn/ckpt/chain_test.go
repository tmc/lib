package ckpt

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
)

type fakeTarget struct {
	mu          sync.Mutex
	dirty       bool
	reinitCalls int
	reinitErr   error
}

func (t *fakeTarget) Reinit(ctx context.Context) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.reinitCalls++
	if t.reinitErr != nil {
		return t.reinitErr
	}
	t.dirty = false
	return nil
}

type fakeStrategy struct {
	name        string
	available   bool
	availErr    error
	prepareFn   func(ctx context.Context, dst Target) error
	loadFn      func(ctx context.Context, dst Target) error
	finalizeFn  func(ctx context.Context, dst Target) error
	abortCalls  int
	rollbackErr error
	rollbacks   int
	mu          sync.Mutex
}

func (s *fakeStrategy) Name() string { return s.name }
func (s *fakeStrategy) Available(ctx context.Context) (bool, error) {
	return s.available, s.availErr
}
func (s *fakeStrategy) Prepare(ctx context.Context, dst Target) error {
	if s.prepareFn != nil {
		return s.prepareFn(ctx, dst)
	}
	return nil
}
func (s *fakeStrategy) Load(ctx context.Context, dst Target) error {
	if s.loadFn != nil {
		return s.loadFn(ctx, dst)
	}
	return nil
}
func (s *fakeStrategy) Finalize(ctx context.Context, dst Target) error {
	if s.finalizeFn != nil {
		return s.finalizeFn(ctx, dst)
	}
	return nil
}
func (s *fakeStrategy) Abort(ctx context.Context, dst Target) error {
	s.mu.Lock()
	s.abortCalls++
	s.mu.Unlock()
	return nil
}
func (s *fakeStrategy) Rollback(ctx context.Context) error {
	s.mu.Lock()
	s.rollbacks++
	s.mu.Unlock()
	return s.rollbackErr
}

// roundGatherer stores each completed round's gathered payloads cleanly.
type roundGatherer struct {
	n      int
	mu     sync.Mutex
	round  int
	rounds map[int]*gatherRound
	inject func(round, rank int, local []byte) []byte
}

type gatherRound struct {
	mu     sync.Mutex
	values [][]byte
	count  int
	done   chan struct{}
}

func newRoundGatherer(n int) *roundGatherer {
	return &roundGatherer{n: n, rounds: make(map[int]*gatherRound)}
}

func (g *roundGatherer) forRank(rank int) RankGatherer {
	rankRound := 0
	return rankGatherFunc(func(ctx context.Context, phase string, local []byte) ([][]byte, error) {
		r := rankRound
		rankRound++
		g.mu.Lock()
		gr := g.rounds[r]
		if gr == nil {
			gr = &gatherRound{values: make([][]byte, g.n), done: make(chan struct{})}
			g.rounds[r] = gr
		}
		g.mu.Unlock()

		payload := slices.Clone(local)
		if g.inject != nil {
			payload = g.inject(r, rank, payload)
		}

		gr.mu.Lock()
		gr.values[rank] = payload
		gr.count++
		if gr.count == g.n {
			close(gr.done)
		}
		gr.mu.Unlock()

		select {
		case <-gr.done:
			return slices.Clone(gr.values), nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
}

type rankGatherFunc func(ctx context.Context, phase string, local []byte) ([][]byte, error)

func (f rankGatherFunc) AllGather(ctx context.Context, phase string, local []byte) ([][]byte, error) {
	return f(ctx, phase, local)
}

func TestChainMutationReinitAndDeferredRecovery(t *testing.T) {
	t.Run("clean miss skips reinit; mutated failure runs abort rollback reinit", func(t *testing.T) {
		dst := &fakeTarget{}
		s1 := &fakeStrategy{
			name:      "rdma",
			available: true,
			loadFn: func(ctx context.Context, d Target) error {
				return &StrategyError{Strategy: "rdma", Mutated: false, Err: errors.New("no source")}
			},
		}
		s2 := &fakeStrategy{
			name:      "gds",
			available: true,
			loadFn: func(ctx context.Context, d Target) error {
				d.(*fakeTarget).dirty = true
				return &StrategyError{Strategy: "gds", Mutated: true, Err: errors.New("partial io")}
			},
		}
		s3 := &fakeStrategy{
			name:      "default",
			available: true,
			loadFn: func(ctx context.Context, d Target) error {
				if d.(*fakeTarget).dirty {
					return errors.New("target was still dirty from previous strategy")
				}
				return nil
			},
		}
		chain := &Chain{Strategies: []Strategy{s1, s2, s3}}
		winner, err := chain.Run(context.Background(), dst)
		if err != nil {
			t.Fatalf("Chain.Run failed: %v", err)
		}
		if winner != "default" {
			t.Fatalf("winner = %q, want %q", winner, "default")
		}
		if dst.reinitCalls != 1 {
			t.Fatalf("Target.Reinit called %d times, want 1 (only for mutated s2)", dst.reinitCalls)
		}
		if s1.abortCalls != 1 || s1.rollbacks != 1 || s2.abortCalls != 1 || s2.rollbacks != 1 {
			t.Fatalf("abort/rollback counts: s1=(%d,%d) s2=(%d,%d), want (1,1) each",
				s1.abortCalls, s1.rollbacks, s2.abortCalls, s2.rollbacks)
		}
	})

	t.Run("deferred recovery failure propagates to next rank barrier without deadlock", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		errs := make([]error, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				dst := &fakeTarget{}
				if r == 0 {
					dst.reinitErr = errors.New("oom during reinit")
				}
				s1 := &fakeStrategy{
					name:      "first",
					available: true,
					loadFn: func(ctx context.Context, d Target) error {
						return &StrategyError{Strategy: "first", Mutated: true, Err: errors.New("corrupt")}
					},
				}
				s2 := &fakeStrategy{
					name:      "second",
					available: true,
				}
				chain := &Chain{
					Strategies: []Strategy{s1, s2},
					Gatherer:   g.forRank(r),
				}
				_, errs[r] = chain.Run(context.Background(), dst)
			}(rank)
		}
		wg.Wait()
		for rank, err := range errs {
			if !errors.Is(err, ErrRecovery) {
				t.Errorf("rank %d error = %v, want errors.Is(_, ErrRecovery)", rank, err)
			}
		}
	})
}

func TestChainMultiRankAgreement(t *testing.T) {
	t.Run("eligible intersection skips rank-local strategy", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		winners := make([]string, 2)
		errs := make([]error, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				s1 := &fakeStrategy{name: "gds", available: r == 0}
				s2 := &fakeStrategy{name: "default", available: true}
				chain := &Chain{Strategies: []Strategy{s1, s2}, Gatherer: g.forRank(r)}
				winners[r], errs[r] = chain.Run(context.Background(), &fakeTarget{})
			}(rank)
		}
		wg.Wait()
		for r := range 2 {
			if errs[r] != nil || winners[r] != "default" {
				t.Fatalf("rank %d: winner=%q err=%v, want default, nil", r, winners[r], errs[r])
			}
		}
	})

	t.Run("order drift across ranks rejected", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		errs := make([]error, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				a := &fakeStrategy{name: "a", available: true}
				b := &fakeStrategy{name: "b", available: true}
				strats := []Strategy{a, b}
				if r == 1 {
					strats = []Strategy{b, a}
				}
				chain := &Chain{Strategies: strats, Gatherer: g.forRank(r)}
				_, errs[r] = chain.Run(context.Background(), &fakeTarget{})
			}(rank)
		}
		wg.Wait()
		for r, err := range errs {
			if err == nil || !strings.Contains(err.Error(), "order eligible strategies differently") {
				t.Errorf("rank %d err = %v, want order drift error", r, err)
			}
		}
	})

	t.Run("prepare failure on one rank aborts prepared peer and falls back", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		winners := make([]string, 2)
		errs := make([]error, 2)
		aborts := make([]int, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				s1 := &fakeStrategy{
					name:      "rdma",
					available: true,
					prepareFn: func(ctx context.Context, d Target) error {
						if r == 1 {
							return errors.New("rdma peer unreachable")
						}
						return nil
					},
				}
				s2 := &fakeStrategy{name: "default", available: true}
				chain := &Chain{Strategies: []Strategy{s1, s2}, Gatherer: g.forRank(r)}
				winners[r], errs[r] = chain.Run(context.Background(), &fakeTarget{})
				aborts[r] = s1.abortCalls
			}(rank)
		}
		wg.Wait()
		for r := range 2 {
			if errs[r] != nil || winners[r] != "default" {
				t.Fatalf("rank %d: winner=%q err=%v, want default, nil", r, winners[r], errs[r])
			}
		}
		if aborts[0] != 1 || aborts[1] != 0 {
			t.Fatalf("aborts = %v, want [1 0]", aborts)
		}
	})

	t.Run("load failure on one rank forces reinit on peer that succeeded", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		winners := make([]string, 2)
		errs := make([]error, 2)
		reinits := make([]int, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				dst := &fakeTarget{}
				s1 := &fakeStrategy{
					name:      "rdma",
					available: true,
					loadFn: func(ctx context.Context, d Target) error {
						if r == 1 {
							return &StrategyError{Strategy: "rdma", Mutated: false, Err: errors.New("miss")}
						}
						return nil
					},
				}
				s2 := &fakeStrategy{name: "default", available: true}
				chain := &Chain{Strategies: []Strategy{s1, s2}, Gatherer: g.forRank(r)}
				winners[r], errs[r] = chain.Run(context.Background(), dst)
				reinits[r] = dst.reinitCalls
			}(rank)
		}
		wg.Wait()
		for r := range 2 {
			if errs[r] != nil || winners[r] != "default" {
				t.Fatalf("rank %d: winner=%q err=%v, want default, nil", r, winners[r], errs[r])
			}
		}
		if reinits[0] != 1 || reinits[1] != 0 {
			t.Fatalf("reinits = %v, want [1 0] (rank 0 loaded so it must reinit)", reinits)
		}
	})

	t.Run("partial finalize returns ErrRecovery on all ranks without fallback", func(t *testing.T) {
		g := newRoundGatherer(2)
		var wg sync.WaitGroup
		errs := make([]error, 2)
		fallbackRan := make([]bool, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				s1 := &fakeStrategy{
					name:      "rdma",
					available: true,
					finalizeFn: func(ctx context.Context, d Target) error {
						if r == 1 {
							return errors.New("finalize failed on rank 1")
						}
						return nil
					},
				}
				s2 := &fakeStrategy{
					name:      "default",
					available: true,
					loadFn: func(ctx context.Context, d Target) error {
						fallbackRan[r] = true
						return nil
					},
				}
				chain := &Chain{Strategies: []Strategy{s1, s2}, Gatherer: g.forRank(r)}
				_, errs[r] = chain.Run(context.Background(), &fakeTarget{})
			}(rank)
		}
		wg.Wait()
		for r := range 2 {
			if !errors.Is(errs[r], ErrRecovery) {
				t.Errorf("rank %d error = %v, want ErrRecovery on partial finalize", r, errs[r])
			}
			if fallbackRan[r] {
				t.Errorf("rank %d fell back to default after partial finalize", r)
			}
		}
	})

	t.Run("phase mismatch returns ErrRecovery", func(t *testing.T) {
		g := newRoundGatherer(2)
		g.inject = func(round, rank int, local []byte) []byte {
			if round == 1 && rank == 1 {
				b, _ := json.Marshal(phaseEnvelope{Phase: "load:wrong", Payload: json.RawMessage(`{"outcome":"succeeded"}`)})
				return b
			}
			return local
		}
		var wg sync.WaitGroup
		errs := make([]error, 2)
		for rank := range 2 {
			wg.Add(1)
			go func(r int) {
				defer wg.Done()
				s := &fakeStrategy{name: "rdma", available: true}
				chain := &Chain{Strategies: []Strategy{s}, Gatherer: g.forRank(r)}
				_, errs[r] = chain.Run(context.Background(), &fakeTarget{})
			}(rank)
		}
		wg.Wait()
		for r, err := range errs {
			if !errors.Is(err, ErrRecovery) {
				t.Errorf("rank %d err = %v, want ErrRecovery on phase mismatch", r, err)
			}
		}
	})
}

func TestRegisterStrategy(t *testing.T) {
	if err := RegisterStrategy("", func() Strategy { return &fakeStrategy{name: "x"} }); err == nil {
		t.Fatal("expected error for empty strategy name")
	}
	if err := RegisterStrategy("nil-factory", nil); err == nil {
		t.Fatal("expected error for nil factory")
	}

	name := fmt.Sprintf("test-panic-strategy-%p", t)
	if err := RegisterStrategy(name, func() Strategy {
		return &fakeStrategy{
			name:      name,
			available: true,
			loadFn: func(ctx context.Context, dst Target) error {
				panic("boom")
			},
		}
	}); err != nil {
		t.Fatalf("RegisterStrategy(%q) failed: %v", name, err)
	}
	if err := RegisterStrategy(name, func() Strategy { return &fakeStrategy{name: name} }); err == nil {
		t.Fatal("expected duplicate registration error")
	}

	factory, ok := LookupStrategy(name)
	if !ok {
		t.Fatalf("LookupStrategy(%q) returned false", name)
	}
	if !slices.Contains(RegisteredStrategies(), name) {
		t.Fatalf("RegisteredStrategies() missing %q", name)
	}

	dst := &fakeTarget{}
	fallback := &fakeStrategy{name: "fallback", available: true}
	chain := &Chain{Strategies: []Strategy{factory(), fallback}}
	winner, err := chain.Run(context.Background(), dst)
	if err != nil {
		t.Fatalf("Chain.Run failed: %v", err)
	}
	if winner != "fallback" {
		t.Fatalf("winner = %q, want fallback", winner)
	}
	if dst.reinitCalls != 1 {
		t.Fatalf("reinitCalls = %d, want 1 (panic converted to mutated StrategyError)", dst.reinitCalls)
	}
}
