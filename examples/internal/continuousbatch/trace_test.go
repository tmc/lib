package continuousbatch

import (
	"context"
	"sync"
	"testing"
)

// traceBackend records the Trace of every state each call sees.
type traceBackend struct {
	mu       sync.Mutex
	prefill  []any
	decode   []any
	released []any
}

func (b *traceBackend) Prefill(_ context.Context, st *State) (Token, error) {
	b.mu.Lock()
	b.prefill = append(b.prefill, st.Trace)
	b.mu.Unlock()
	return Token{ID: 1}, nil
}

func (b *traceBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	b.mu.Lock()
	for _, st := range states {
		b.decode = append(b.decode, st.Trace)
	}
	b.mu.Unlock()
	return make([]Result, len(states))
}

func (b *traceBackend) Release(st *State) {
	b.mu.Lock()
	b.released = append(b.released, st.Trace)
	b.mu.Unlock()
}

// TestTraceReachesBackend submits a traced and an untraced request and
// checks that the backend sees the traced request's Trace, and only its,
// in every call.
func TestTraceReachesBackend(t *testing.T) {
	b := &traceBackend{}
	s, err := New(b, Config{MaxActive: 4, MaxBatch: 4})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	tr := new(int)
	for _, req := range []Request{
		{ID: "traced", Prompt: "p", MaxTokens: 3, Trace: tr},
		{ID: "plain", Prompt: "p", MaxTokens: 3},
	} {
		resp, err := s.Submit(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		for range resp.Tokens {
		}
		if err := <-resp.Done; err != nil {
			t.Fatal(err)
		}
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, c := range []struct {
		name  string
		calls []any
		want  int
	}{
		{"prefill", b.prefill, 1},
		{"decode", b.decode, 2},
		{"release", b.released, 1},
	} {
		traced, plain := 0, 0
		for _, tc := range c.calls {
			switch tc {
			case nil:
				plain++
			case any(tr):
				traced++
			default:
				t.Errorf("%s: unexpected trace %v", c.name, tc)
			}
		}
		if traced != c.want || plain != c.want {
			t.Errorf("%s: %d traced and %d plain states, want %d of each", c.name, traced, plain, c.want)
		}
	}
}
