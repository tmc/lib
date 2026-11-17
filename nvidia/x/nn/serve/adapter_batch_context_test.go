package serve

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	cudabatch "github.com/tmc/lib/nvidia/x/nn/batch"
	nnkv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// blockingEngine holds each forward step until proceed is closed. It
// records a cancelled wait: its context done or its CancelWait closed.
type blockingEngine struct {
	entered  chan struct{}
	proceed  chan struct{}
	canceled chan struct{}
	waits    atomic.Int32
}

func newBlockingEngine() *blockingEngine {
	return &blockingEngine{entered: make(chan struct{}, 8), proceed: make(chan struct{}), canceled: make(chan struct{})}
}

func (e *blockingEngine) ExecuteForward(ctx context.Context, step *cudabatch.ExecutionStep) (map[string]int32, map[string]error, error) {
	e.entered <- struct{}{}
	var err error
	select {
	case <-e.proceed:
	case <-ctx.Done():
		err = ctx.Err()
	case <-step.CancelWait:
		err = errors.New("wait cancelled")
	}
	if err != nil {
		if e.waits.Add(1) == 1 {
			close(e.canceled)
		}
		return nil, nil, err
	}
	out := make(map[string]int32)
	for _, row := range step.Metadata.RowBindings {
		if !row.IsPrefill || row.IsLastPrefill {
			out[row.SeqID] = 200
		}
	}
	return out, nil, nil
}

func newBlockingAdapter() (*BatchEngineAdapter, *blockingEngine) {
	scheduler := cudabatch.NewBatchScheduler(cudabatch.SchedulerConfig{MaxBatchSize: 2, MaxBudgetTokens: 4, ChunkSize: 2}, cudabatch.NewMemoryBudgetTracker(nnkv.NewBlockAllocator(16, 8)))
	engine := newBlockingEngine()
	return NewBatchEngineAdapter(scheduler, engine, &cancellationTokenizer{}), engine
}

// TestAdapterRequestCancelLeavesForwardWait cancels one of two requests
// while their shared forward step waits on the device. The cancellation
// must remove only that request: the wait is not cancelled and the other
// request completes.
func TestAdapterRequestCancelLeavesForwardWait(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	adapter, engine := newBlockingAdapter()
	defer adapter.Close()
	badCtx, cancelBad := context.WithCancel(ctx)
	defer cancelBad()
	badTokens, healthyTokens := make(chan string, 4), make(chan string, 4)
	badDone, healthyDone := make(chan error, 1), make(chan error, 1)
	go func() {
		badDone <- adapter.Generate(badCtx, ChatCompletionRequest{Messages: []ChatMessage{{Role: "user", Content: "cancel-this"}}, MaxTokens: 1}, badTokens)
	}()
	go func() {
		healthyDone <- adapter.Generate(ctx, ChatCompletionRequest{Messages: []ChatMessage{{Role: "user", Content: "healthy"}}, MaxTokens: 1}, healthyTokens)
	}()
	awaitCancellationRequests(t, ctx, adapter)
	stepDone := make(chan error, 1)
	go func() { stepDone <- adapter.StepIteration(ctx) }()
	select {
	case <-engine.entered:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	cancelBad()
	select {
	case err := <-badDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled request: %v", err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	// Give a cancellation that reached the wait time to arrive.
	select {
	case <-engine.canceled:
	case <-time.After(100 * time.Millisecond):
	}
	close(engine.proceed)
	if err := <-stepDone; err != nil {
		t.Errorf("step: %v", err)
	}
	if n := engine.waits.Load(); n != 0 {
		t.Errorf("a request's cancellation cancelled the batch's forward wait")
	}
	select {
	case err := <-healthyDone:
		if err != nil {
			t.Errorf("healthy request: %v", err)
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if len(healthyTokens) != 1 || len(badTokens) != 0 {
		t.Errorf("tokens: healthy %d, cancelled %d; want 1 and 0", len(healthyTokens), len(badTokens))
	}
}

// TestAdapterCloseCancelsForwardWait closes the adapter while a forward
// step waits. Close is the batch owner's abort: it cancels the wait and
// fails every row.
func TestAdapterCloseCancelsForwardWait(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	adapter, engine := newBlockingAdapter()
	tokens := make(chan string, 4)
	done := make(chan error, 1)
	go func() {
		done <- adapter.Generate(ctx, ChatCompletionRequest{Messages: []ChatMessage{{Role: "user", Content: "healthy"}}, MaxTokens: 1}, tokens)
	}()
	for {
		adapter.mu.Lock()
		n := len(adapter.listeners)
		adapter.mu.Unlock()
		if n == 1 {
			break
		}
		if ctx.Err() != nil {
			t.Fatal(ctx.Err())
		}
		time.Sleep(time.Millisecond)
	}
	stepDone := make(chan error, 1)
	go func() { stepDone <- adapter.StepIteration(ctx) }()
	<-engine.entered
	adapter.Close()
	select {
	case <-engine.canceled:
	case <-ctx.Done():
		t.Fatal("Close did not cancel the forward wait")
	}
	<-stepDone
	select {
	case err := <-done:
		if err == nil {
			t.Error("request succeeded after Close cancelled its step")
		}
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}

// TestAdapterStepContextOwnsNoForwardWait drives StepIteration with one
// request's context, as a handler that steps the batch itself would, and
// stops the wait two ways. Cancelling that context must leave the shared
// forward wait running so the other request completes; only Close, the
// batch owner's abort, may cancel it.
func TestAdapterStepContextOwnsNoForwardWait(t *testing.T) {
	tests := []struct {
		name       string
		stop       func(adapter *BatchEngineAdapter, cancelBad context.CancelFunc)
		wantCancel bool
	}{
		{
			name:       "request context",
			stop:       func(_ *BatchEngineAdapter, cancelBad context.CancelFunc) { cancelBad() },
			wantCancel: false,
		},
		{
			name:       "close",
			stop:       func(adapter *BatchEngineAdapter, _ context.CancelFunc) { adapter.Close() },
			wantCancel: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			adapter, engine := newBlockingAdapter()
			defer adapter.Close()
			badCtx, cancelBad := context.WithCancel(ctx)
			defer cancelBad()
			badTokens, healthyTokens := make(chan string, 4), make(chan string, 4)
			badDone, healthyDone := make(chan error, 1), make(chan error, 1)
			go func() {
				badDone <- adapter.Generate(badCtx, ChatCompletionRequest{Messages: []ChatMessage{{Role: "user", Content: "cancel-this"}}, MaxTokens: 1}, badTokens)
			}()
			go func() {
				healthyDone <- adapter.Generate(ctx, ChatCompletionRequest{Messages: []ChatMessage{{Role: "user", Content: "healthy"}}, MaxTokens: 1}, healthyTokens)
			}()
			awaitCancellationRequests(t, ctx, adapter)
			stepDone := make(chan error, 1)
			go func() { stepDone <- adapter.StepIteration(badCtx) }()
			select {
			case <-engine.entered:
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			tt.stop(adapter, cancelBad)
			// Give a cancellation that reached the wait time to arrive.
			select {
			case <-engine.canceled:
			case <-time.After(100 * time.Millisecond):
			}
			close(engine.proceed)
			stepErr := <-stepDone
			if got := engine.waits.Load() != 0; got != tt.wantCancel {
				t.Fatalf("forward wait cancelled = %v, want %v", got, tt.wantCancel)
			}
			var healthyErr error
			select {
			case healthyErr = <-healthyDone:
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
			if tt.wantCancel {
				if healthyErr == nil {
					t.Error("healthy request succeeded after Close cancelled its step")
				}
				return
			}
			if stepErr != nil {
				t.Errorf("step: %v", stepErr)
			}
			if healthyErr != nil {
				t.Errorf("healthy request: %v", healthyErr)
			}
			if len(healthyTokens) != 1 {
				t.Errorf("healthy tokens = %d, want 1", len(healthyTokens))
			}
		})
	}
}
