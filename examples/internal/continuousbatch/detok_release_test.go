package continuousbatch

import (
	"context"
	"errors"
	"sync"
	"testing"
	"testing/synctest"
)

var errBadToken = errors.New("bad token")

// releaseBackend decodes Current+1 and fails to detokenize token 2. Its
// second decode step waits, inside DecodeBatch, until the detokenization
// of token 2 has failed, and records any Release that comes while a
// DecodeBatch holds the states.
type releaseBackend struct {
	mu       sync.Mutex
	calls    int
	inDecode bool
	early    []string // states released while a DecodeBatch held them

	entered chan struct{} // closed when the second DecodeBatch starts
	failed  chan struct{} // closed when token 2 fails to detokenize
}

func (b *releaseBackend) Prefill(_ context.Context, st *State) (Token, error) {
	st.KV = new(int)
	return Token{ID: 1}, nil
}

func (b *releaseBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	b.mu.Lock()
	b.calls++
	call := b.calls
	b.inDecode = true
	b.mu.Unlock()
	if call == 2 {
		close(b.entered)
		<-b.failed
		// Hold the step until the detokenization goroutine has done
		// what it does after the failure, as a step on the device
		// would still be running.
		synctest.Wait()
	}
	results := make([]Result, len(states))
	for i, st := range states {
		results[i] = Result{Token: Token{ID: st.Current + 1}}
	}
	b.mu.Lock()
	b.inDecode = false
	b.mu.Unlock()
	return results
}

func (b *releaseBackend) Release(st *State) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.inDecode {
		b.early = append(b.early, st.ID)
	}
}

func (b *releaseBackend) Detokenize(id int32) (string, error) {
	if id == 2 {
		<-b.entered
		close(b.failed)
		return "", errBadToken
	}
	return "t", nil
}

// TestDetokenizerErrorReleasesAfterStep checks that a request failed by
// its detokenization is released by the scheduler's decode loop after
// the step in flight, not by the detokenization goroutine during it: a
// backend frees the state's KV slot on Release, and a step that still
// holds the state would run its row on a slot it no longer holds.
func TestDetokenizerErrorReleasesAfterStep(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		b := &releaseBackend{entered: make(chan struct{}), failed: make(chan struct{})}
		s := newTestScheduler(t, b, Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 8})
		resp, err := s.Submit(context.Background(), Request{ID: "r", MaxTokens: 8})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := collect(t, resp); !errors.Is(err, errBadToken) {
			t.Fatalf("request ended with %v, want the detokenization error", err)
		}
		b.mu.Lock()
		defer b.mu.Unlock()
		if len(b.early) > 0 {
			t.Fatalf("released %v while a DecodeBatch held them", b.early)
		}
	})
}

// capacityBackend decodes token 2, then fails the next step at the
// cache's capacity. Detokenizing token 2 waits until the request is
// released, so that it fails after the decode loop has ended the
// request with the capacity error.
type capacityBackend struct {
	mu    sync.Mutex
	calls int
	gate  chan struct{}
	once  sync.Once
}

func (b *capacityBackend) Prefill(_ context.Context, st *State) (Token, error) {
	st.KV = new(int)
	return Token{ID: 1}, nil
}

func (b *capacityBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	b.mu.Lock()
	b.calls++
	call := b.calls
	b.mu.Unlock()
	results := make([]Result, len(states))
	for i := range states {
		if call == 1 {
			results[i] = Result{Token: Token{ID: 2}}
		} else {
			results[i] = Result{Err: errors.New("sequence exceeds cache capacity")}
		}
	}
	return results
}

func (b *capacityBackend) Release(*State) { b.once.Do(func() { close(b.gate) }) }

func (b *capacityBackend) Detokenize(id int32) (string, error) {
	if id == 2 {
		<-b.gate
		return "", errBadToken
	}
	return "t", nil
}

// TestDetokenizerErrorOutranksEnding checks that a request whose
// detokenization failed after another error ended it reports the
// detokenization failure. Its tokens from the failure on were dropped, so
// the other ending, here the cache's capacity, would tell the client it
// was delivered every token the request generated.
func TestDetokenizerErrorOutranksEnding(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		b := &capacityBackend{gate: make(chan struct{})}
		s := newTestScheduler(t, b, Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 8})
		resp, err := s.Submit(context.Background(), Request{ID: "r", MaxTokens: 8})
		if err != nil {
			t.Fatal(err)
		}
		tokens, err := collect(t, resp)
		if !errors.Is(err, errBadToken) {
			t.Fatalf("request ended with %v after %d tokens, want the detokenization error", err, len(tokens))
		}
		if len(tokens) != 1 {
			t.Fatalf("delivered %d tokens, want 1: the token that failed to detokenize is dropped", len(tokens))
		}
	})
}
