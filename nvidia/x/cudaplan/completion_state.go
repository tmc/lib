package cudaplan

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
)

type completionState struct {
	mu       sync.Mutex
	done     atomic.Bool
	wait     func(context.Context) error
	destroy  func() error
	releases []func()
	once     sync.Once
	outcome  func() error
	result   error
}

func (s *completionState) complete() {
	s.once.Do(func() {
		for _, rel := range s.releases {
			if rel != nil {
				rel()
			}
		}
		s.releases = nil
		s.done.Store(true)
	})
}

func (s *completionState) Wait(ctx context.Context) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if !s.done.Load() {
		if s.wait != nil {
			if err := s.wait(ctx); err != nil {
				return fmt.Errorf("cudaplan: wait: %w", err)
			}
		}
		if s.outcome != nil {
			s.result = s.outcome()
		}
		s.complete()
	}

	if s.destroy != nil {
		if err := s.destroy(); err != nil {
			return fmt.Errorf("cudaplan: destroy completion event: %w", err)
		}
		s.destroy = nil
	}

	return s.result
}

// newHostCompletion creates a completion for an owned drain function.
// Native execution passes Stream.Synchronize; tests may supply a controlled
// wait. A canceled or failed drain retains every release callback.
func newHostCompletion(waitFn func(context.Context) error, destroyFn func() error, releases ...func()) *Completion {
	s := &completionState{
		wait:     waitFn,
		destroy:  destroyFn,
		releases: releases,
	}
	return &Completion{state: s}
}
