package continuousbatch

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"
)

// streamBackend is a PrefillStreamer whose prefills finish when the test
// calls finish. Each DecodeBatch reports its width on entered and waits on
// gate, until free is closed.
type streamBackend struct {
	mu      sync.Mutex
	reports map[string]func(Result)
	started chan []string // ids of each StartPrefill call
	entered chan int
	gate    chan struct{}
	free    chan struct{}
	once    sync.Once
}

func newStreamBackend() *streamBackend {
	return &streamBackend{
		reports: make(map[string]func(Result)),
		started: make(chan []string, 8),
		entered: make(chan int),
		gate:    make(chan struct{}),
		free:    make(chan struct{}),
	}
}

func (*streamBackend) Prefill(context.Context, *State) (Token, error) {
	return Token{}, errors.New("unbatched prefill")
}

func (b *streamBackend) StartPrefill(requests []PrefillRequest, report func(int, Result)) {
	ids := make([]string, len(requests))
	b.mu.Lock()
	for i, req := range requests {
		ids[i] = req.State.ID
		b.reports[req.State.ID] = func(r Result) { report(i, r) }
	}
	b.mu.Unlock()
	b.started <- ids
}

// finish reports the prefill of request id.
func (b *streamBackend) finish(id string) {
	b.mu.Lock()
	report := b.reports[id]
	delete(b.reports, id)
	b.mu.Unlock()
	report(Result{Token: Token{ID: 1, Text: "1"}})
}

func (b *streamBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	select {
	case b.entered <- len(states):
		<-b.gate
	case <-b.free:
	}
	results := make([]Result, len(states))
	for i, state := range states {
		results[i].Token = Token{ID: state.Current + 1}
	}
	return results
}

func (*streamBackend) Release(*State) {}

// end unblocks decoding and fails the prefills not yet finished, so the
// scheduler can close after a failed test.
func (b *streamBackend) end() {
	b.unblock()
	b.mu.Lock()
	reports := b.reports
	b.reports = nil
	b.mu.Unlock()
	for _, report := range reports {
		report(Result{Err: errors.New("test ended")})
	}
}

// unblock lets every decode step run without waiting.
func (b *streamBackend) unblock() {
	b.once.Do(func() {
		close(b.free)
		close(b.gate)
	})
}

// startDecoding submits a long-running request and returns once its first
// decode step has entered DecodeBatch, where it waits on gate.
func startDecoding(t *testing.T, s *Scheduler, b *streamBackend) {
	t.Helper()
	r, err := s.Submit(context.Background(), Request{ID: "decoding", MaxTokens: 1 << 20})
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for range r.Tokens {
		}
	}()
	<-b.started
	b.finish("decoding")
	<-b.entered
}

func submit(t *testing.T, s *Scheduler, id string) *Response {
	t.Helper()
	r, err := s.Submit(context.Background(), Request{ID: id, MaxTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// TestStreamedPrefillEmitsEachPromptAsReported prefills two prompts in one
// StartPrefill call and finishes only the second. Its first token must
// reach the client while the first prompt is still prefilling.
func TestStreamedPrefillEmitsEachPromptAsReported(t *testing.T) {
	b := newStreamBackend()
	s := newTestScheduler(t, b, Config{MaxActive: 4, MaxQueue: 4, TokenBuffer: 8})
	defer b.end()
	startDecoding(t, s, b)
	long, short := submit(t, s, "long"), submit(t, s, "short")
	b.gate <- struct{}{}
	if ids := <-b.started; !slices.Equal(ids, []string{"long", "short"}) {
		t.Fatalf("StartPrefill(%v), want one call with long and short", ids)
	}
	b.finish("short")
	select {
	case <-short.Tokens:
	case <-time.After(time.Second):
		t.Fatal("short prompt's first token waited for the long prompt")
	}
	b.finish("long")
	b.unblock()
	for _, r := range []*Response{long, short} {
		if _, err := collect(t, r); err != nil {
			t.Fatal(err)
		}
	}
}

// TestStreamedPrefillAdmitsWhilePrefilling submits a request while another
// is prefilling. It must reach the backend without waiting for the first.
func TestStreamedPrefillAdmitsWhilePrefilling(t *testing.T) {
	b := newStreamBackend()
	s := newTestScheduler(t, b, Config{MaxActive: 4, MaxQueue: 4, TokenBuffer: 8})
	defer b.end()
	b.unblock()
	first := submit(t, s, "first")
	<-b.started
	second := submit(t, s, "second")
	select {
	case ids := <-b.started:
		if !slices.Equal(ids, []string{"second"}) {
			t.Fatalf("StartPrefill(%v), want second", ids)
		}
	case <-time.After(time.Second):
		t.Fatal("second request waited for the first prefill")
	}
	b.finish("first")
	b.finish("second")
	for _, r := range []*Response{first, second} {
		if _, err := collect(t, r); err != nil {
			t.Fatal(err)
		}
	}
}

// TestPrefilledSequencesJoinNextDecode finishes four prefills during a
// decode step. All four must join the step after it.
func TestPrefilledSequencesJoinNextDecode(t *testing.T) {
	b := newStreamBackend()
	s := newTestScheduler(t, b, Config{MaxActive: 8, MaxQueue: 8, TokenBuffer: 8})
	defer b.end()
	startDecoding(t, s, b)
	ids := []string{"a", "b", "c", "d"}
	var responses []*Response
	for _, id := range ids {
		responses = append(responses, submit(t, s, id))
	}
	b.gate <- struct{}{}
	if got := <-b.started; !slices.Equal(got, ids) {
		t.Fatalf("StartPrefill(%v), want %v", got, ids)
	}
	if n := <-b.entered; n != 1 {
		t.Fatalf("decode width %d, want 1", n)
	}
	for _, id := range ids {
		b.finish(id)
	}
	b.gate <- struct{}{}
	if n := <-b.entered; n != 1+len(ids) {
		t.Fatalf("decode width %d after %d prefills finished, want %d", n, len(ids), 1+len(ids))
	}
	b.unblock()
	for _, r := range responses {
		if _, err := collect(t, r); err != nil {
			t.Fatal(err)
		}
	}
}

// TestStreamedPrefillStartsBeforeNextDecode submits requests while a decode
// step runs. Each must be handed to StartPrefill before the next step
// enters DecodeBatch, so that step can carry its prompt rows.
func TestStreamedPrefillStartsBeforeNextDecode(t *testing.T) {
	b := newStreamBackend()
	s := newTestScheduler(t, b, Config{MaxActive: 32, MaxQueue: 32, TokenBuffer: 8})
	defer b.end()
	startDecoding(t, s, b)
	var responses []*Response
	for i := range 20 {
		id := fmt.Sprint("r", i)
		responses = append(responses, submit(t, s, id))
		b.gate <- struct{}{}
		<-b.entered
		select {
		case ids := <-b.started:
			if !slices.Equal(ids, []string{id}) {
				t.Fatalf("StartPrefill(%v), want %s", ids, id)
			}
		default:
			t.Fatalf("submit %d: decode step entered before StartPrefill", i)
		}
		b.finish(id)
	}
	b.unblock()
	for _, r := range responses {
		if _, err := collect(t, r); err != nil {
			t.Fatal(err)
		}
	}
}

// liveBackend reports a held prompt only once no sequence it prefilled is
// live, as serveBackend does when no decode step will carry its rows.
type liveBackend struct {
	mu      sync.Mutex
	live    int
	decodes int
	held    []func(Result)
	started chan int
	entered chan struct{}
	gate    chan struct{}
}

func (*liveBackend) Prefill(context.Context, *State) (Token, error) {
	return Token{}, errors.New("unbatched prefill")
}

func (b *liveBackend) StartPrefill(requests []PrefillRequest, report func(int, Result)) {
	b.mu.Lock()
	for i, req := range requests {
		b.held = append(b.held, func(r Result) {
			if r.Err == nil {
				req.State.KV = true
			}
			report(i, r)
		})
	}
	b.mu.Unlock()
	b.started <- len(requests)
}

// reportFirst reports the first held prompt as prefilled.
func (b *liveBackend) reportFirst() {
	b.mu.Lock()
	report := b.held[0]
	b.held = b.held[1:]
	b.live++
	b.mu.Unlock()
	report(Result{Token: Token{ID: 1}})
}

// DecodeBatch waits on gate the first time and on ctx after that.
func (b *liveBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	b.mu.Lock()
	b.decodes++
	first := b.decodes == 1
	b.mu.Unlock()
	if first {
		b.entered <- struct{}{}
		<-b.gate
	} else {
		select {
		case b.entered <- struct{}{}:
		default:
		}
		<-ctx.Done()
	}
	results := make([]Result, len(states))
	for i := range results {
		results[i].Token = Token{ID: 2}
	}
	return results
}

func (b *liveBackend) Release(state *State) {
	if state.KV == nil {
		return
	}
	state.KV = nil
	b.mu.Lock()
	b.live--
	var held []func(Result)
	if b.live == 0 {
		held, b.held = b.held, nil
	}
	b.mu.Unlock()
	for _, report := range held {
		report(Result{Err: ErrClosed})
	}
}

// TestCloseReleasesReportedPrefills closes the scheduler while one prompt
// of a StartPrefill call is reported but not yet taken by the scheduler and
// the backend holds the other until no sequence is live. Close must release
// the reported one so the backend reports the other, and then return.
func TestCloseReleasesReportedPrefills(t *testing.T) {
	for range 10 {
		b := &liveBackend{started: make(chan int, 2), entered: make(chan struct{}, 2), gate: make(chan struct{})}
		s, err := New(b, Config{MaxActive: 4, MaxQueue: 4, TokenBuffer: 8})
		if err != nil {
			t.Fatal(err)
		}
		r, err := s.Submit(context.Background(), Request{ID: "decoding", MaxTokens: 1 << 20})
		if err != nil {
			t.Fatal(err)
		}
		go func() {
			for range r.Tokens {
			}
		}()
		<-b.started
		b.reportFirst()
		<-b.entered
		submit(t, s, "a")
		submit(t, s, "b")
		close(b.gate)
		if n := <-b.started; n != 2 {
			t.Fatalf("StartPrefill of %d requests, want 2", n)
		}
		<-b.entered
		b.reportFirst()
		closed := make(chan struct{})
		go func() {
			s.Close()
			close(closed)
		}()
		select {
		case <-closed:
		case <-time.After(5 * time.Second):
			t.Fatal("Close did not return")
		}
	}
}
