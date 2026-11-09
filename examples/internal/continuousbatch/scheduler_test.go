package continuousbatch

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"
)

type fakeBackend struct {
	mu        sync.Mutex
	batches   []int
	prefill   time.Duration
	decode    time.Duration
	failState string
}

type fakeBatchBackend struct {
	fakeBackend
	prefillBatches []int
}

type pressurePrefillBackend struct {
	started chan struct{}
	unblock chan struct{}
	once    sync.Once
}

func (b *pressurePrefillBackend) Prefill(ctx context.Context, state *State) (Token, error) {
	b.once.Do(func() { close(b.started) })
	select {
	case <-b.unblock:
		state.KV = new(int)
		return Token{ID: 1, Text: "1"}, nil
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}
}

func (*pressurePrefillBackend) DecodeBatch(context.Context, []*State) []Result { return nil }
func (*pressurePrefillBackend) Release(*State)                                 {}

func (b *fakeBatchBackend) PrefillBatch(requests []PrefillRequest) []Result {
	b.mu.Lock()
	b.prefillBatches = append(b.prefillBatches, len(requests))
	b.mu.Unlock()
	results := make([]Result, len(requests))
	for i, request := range requests {
		if err := request.Context.Err(); err != nil {
			results[i].Err = err
			continue
		}
		if request.State.ID == b.failState {
			results[i].Err = errors.New("injected prefill failure")
			continue
		}
		request.State.KV = new(int)
		results[i].Token = Token{ID: 1, Text: "1"}
	}
	return results
}

func (b *fakeBackend) Prefill(ctx context.Context, state *State) (Token, error) {
	select {
	case <-time.After(b.prefill):
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}
	state.KV = new(int)
	return Token{ID: 1, Text: "1"}, nil
}

func (b *fakeBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	time.Sleep(b.decode)
	b.mu.Lock()
	b.batches = append(b.batches, len(states))
	b.mu.Unlock()
	results := make([]Result, len(states))
	for i, state := range states {
		if state.ID == b.failState {
			results[i].Err = errors.New("injected")
			continue
		}
		next := state.Current + 1
		results[i].Token = Token{ID: next, Text: string(rune('0' + next))}
	}
	return results
}

func (b *fakeBackend) Release(*State) {}

func newTestScheduler(t *testing.T, backend Backend, cfg Config) *Scheduler {
	t.Helper()
	s, err := New(backend, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s
}

func collect(t *testing.T, response *Response) ([]Token, error) {
	t.Helper()
	var tokens []Token
	for token := range response.Tokens {
		tokens = append(tokens, token)
	}
	return tokens, <-response.Done
}

func TestStaggeredUnequalRequestsShareDecodeBatch(t *testing.T) {
	backend := &fakeBackend{prefill: 2 * time.Millisecond, decode: time.Millisecond}
	s := newTestScheduler(t, backend, Config{MaxActive: 4, MaxQueue: 8, MaxBatch: 4, BatchWait: 4 * time.Millisecond, TokenBuffer: 16})
	var responses []*Response
	for i, limit := range []int{5, 3, 4} {
		response, err := s.Submit(context.Background(), Request{ID: string(rune('a' + i)), MaxTokens: limit})
		if err != nil {
			t.Fatal(err)
		}
		responses = append(responses, response)
		time.Sleep(time.Millisecond)
	}
	for i, response := range responses {
		tokens, err := collect(t, response)
		if err != nil {
			t.Fatal(err)
		}
		want := []int{5, 3, 4}[i]
		if len(tokens) != want {
			t.Fatalf("request %d got %d tokens, want %d", i, len(tokens), want)
		}
	}
	backend.mu.Lock()
	defer backend.mu.Unlock()
	shared := false
	for _, n := range backend.batches {
		if n > 1 {
			shared = true
		}
	}
	if !shared {
		t.Fatalf("decode batch sizes %v contain no shared operation", backend.batches)
	}
}

func TestCancellationAndFailureIsolation(t *testing.T) {
	backend := &fakeBackend{decode: time.Millisecond, failState: "bad"}
	s := newTestScheduler(t, backend, Config{MaxActive: 4, MaxQueue: 8, MaxBatch: 4, BatchWait: time.Millisecond, TokenBuffer: 16})
	good, _ := s.Submit(context.Background(), Request{ID: "good", MaxTokens: 5})
	bad, _ := s.Submit(context.Background(), Request{ID: "bad", MaxTokens: 5})
	canceled, _ := s.Submit(context.Background(), Request{ID: "cancel", MaxTokens: 20})
	canceled.Cancel()
	if tokens, err := collect(t, good); err != nil || len(tokens) != 5 {
		t.Fatalf("good: tokens=%d err=%v", len(tokens), err)
	}
	if _, err := collect(t, bad); err == nil {
		t.Fatal("failed request succeeded")
	}
	if _, err := collect(t, canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancel error = %v", err)
	}
}

func TestBatchedPrefillExcludesCanceledAndIsolatesFailure(t *testing.T) {
	backend := &fakeBatchBackend{fakeBackend: fakeBackend{failState: "bad"}}
	s := newTestScheduler(t, backend, Config{MaxActive: 4, MaxQueue: 4, MaxBatch: 4, BatchWait: 5 * time.Millisecond, TokenBuffer: 8, PrefillWorkers: 4})
	good, err := s.Submit(context.Background(), Request{ID: "good", MaxTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	bad, err := s.Submit(context.Background(), Request{ID: "bad", MaxTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	canceled, err := s.Submit(context.Background(), Request{ID: "canceled", MaxTokens: 2})
	if err != nil {
		t.Fatal(err)
	}
	canceled.Cancel()
	if tokens, err := collect(t, good); err != nil || len(tokens) != 2 {
		t.Fatalf("good: tokens=%d err=%v", len(tokens), err)
	}
	if _, err := collect(t, bad); err == nil {
		t.Fatal("injected prefill failure succeeded")
	}
	if _, err := collect(t, canceled); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled error = %v", err)
	}
	backend.mu.Lock()
	defer backend.mu.Unlock()
	if len(backend.prefillBatches) != 1 || backend.prefillBatches[0] != 2 {
		t.Fatalf("prefill batches = %v, want [2]", backend.prefillBatches)
	}
}

func TestSlowConsumerAndQueuePressure(t *testing.T) {
	backend := &fakeBackend{decode: time.Millisecond}
	s := newTestScheduler(t, backend, Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, BatchWait: time.Millisecond, TokenBuffer: 1})
	slow, err := s.Submit(context.Background(), Request{ID: "slow", MaxTokens: 20})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-slow.Done:
		if !errors.Is(err, ErrSlowConsumer) {
			t.Fatalf("slow consumer error = %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("slow consumer did not finish")
	}
	for range slow.Tokens {
	}

	blocker, _ := s.Submit(context.Background(), Request{ID: "blocker", MaxTokens: 20})
	queued, err := s.Submit(context.Background(), Request{ID: "queued", MaxTokens: 20})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Submit(context.Background(), Request{ID: "overflow", MaxTokens: 20}); !errors.Is(err, ErrQueueFull) {
		t.Fatalf("overflow error = %v", err)
	}
	blocker.Cancel()
	queued.Cancel()
}

func TestCanceledSubmitDoesNotConsumeQueueCapacity(t *testing.T) {
	backend := &pressurePrefillBackend{started: make(chan struct{}), unblock: make(chan struct{})}
	s := newTestScheduler(t, backend, Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1})
	first, err := s.Submit(context.Background(), Request{ID: "running", MaxTokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	<-backend.started
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s.Submit(canceled, Request{ID: "already-canceled", MaxTokens: 1}); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled submit error = %v, want context.Canceled", err)
	}
	queued, err := s.Submit(context.Background(), Request{ID: "queued", MaxTokens: 1})
	if err != nil {
		t.Fatalf("healthy submit behind canceled request: %v", err)
	}
	close(backend.unblock)
	if _, err := collect(t, first); err != nil {
		t.Fatal(err)
	}
	if _, err := collect(t, queued); err != nil {
		t.Fatal(err)
	}
}

type sharedHTTPBatchBackend struct {
	fakeBackend
	prefillCount  int
	allPrefills   chan struct{}
	firstDecode   chan int
	releaseDecode chan struct{}
	decodeOnce    sync.Once
}

func (b *sharedHTTPBatchBackend) Prefill(ctx context.Context, state *State) (Token, error) {
	b.mu.Lock()
	b.prefillCount++
	if b.prefillCount == 4 {
		close(b.allPrefills)
	}
	b.mu.Unlock()
	select {
	case <-b.allPrefills:
		state.KV = new(int)
		return Token{ID: 1, Text: "1"}, nil
	case <-ctx.Done():
		return Token{}, ctx.Err()
	}
}

func (b *sharedHTTPBatchBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	b.decodeOnce.Do(func() {
		b.firstDecode <- len(states)
		select {
		case <-b.releaseDecode:
		case <-ctx.Done():
		}
	})
	return b.fakeBackend.DecodeBatch(ctx, states)
}

func TestHTTPRequestsReachSharedDecodeBatch(t *testing.T) {
	backend := &sharedHTTPBatchBackend{
		allPrefills: make(chan struct{}), firstDecode: make(chan int, 1), releaseDecode: make(chan struct{}),
	}
	s := newTestScheduler(t, backend, Config{MaxActive: 8, MaxQueue: 16, MaxBatch: 8, TokenBuffer: 16, PrefillWorkers: 4})
	server := httptest.NewServer(&Handler{Scheduler: s, Model: "fake"})
	defer server.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(backend.releaseDecode) }) }
	defer release()
	start := make(chan struct{})
	errCh := make(chan error, 4)
	for i := 0; i < 4; i++ {
		go func() {
			<-start
			body, _ := json.Marshal(map[string]any{"prompt": "hello", "max_tokens": 6, "stream": true})
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, server.URL, bytes.NewReader(body))
			if err == nil {
				req.Header.Set("Content-Type", "application/json")
				var resp *http.Response
				resp, err = http.DefaultClient.Do(req)
				if err == nil {
					if resp.StatusCode != http.StatusOK {
						err = fmt.Errorf("HTTP status %s", resp.Status)
					} else {
						_, err = io.Copy(io.Discard, resp.Body)
					}
					resp.Body.Close()
				}
			}
			errCh <- err
		}()
	}
	close(start)
	var firstWidth int
	select {
	case firstWidth = <-backend.firstDecode:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	// All four prefills have started before any can complete. While the first
	// decode is blocked, wait for each remaining prefill result and put it
	// back. The next scheduler iteration must admit them before decoding.
	ready := make([]prefillResult, 0, 4-firstWidth)
	for len(ready) < cap(ready) {
		select {
		case result := <-s.prefilled:
			if !result.active {
				t.Fatal("HTTP request did not finish prefill")
			}
			ready = append(ready, result)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	}
	for _, result := range ready {
		s.prefilled <- result
	}
	release()
	for i := 0; i < 4; i++ {
		if err := <-errCh; err != nil {
			t.Fatal(err)
		}
	}
	backend.mu.Lock()
	defer backend.mu.Unlock()
	if len(backend.batches) < 2 || backend.batches[1] != 4 {
		t.Fatalf("decode batches = %v, want second batch width 4", backend.batches)
	}
}

func TestShutdownFinishesRequests(t *testing.T) {
	backend := &fakeBackend{prefill: 50 * time.Millisecond}
	s, err := New(backend, Config{MaxActive: 1, MaxQueue: 4, MaxBatch: 1})
	if err != nil {
		t.Fatal(err)
	}
	response, _ := s.Submit(context.Background(), Request{ID: "shutdown", MaxTokens: 2})
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	for range response.Tokens {
	}
	if err := <-response.Done; !errors.Is(err, ErrClosed) {
		t.Fatalf("shutdown error = %v", err)
	}
	metrics := s.Metrics()
	if metrics.Active != 0 || metrics.Queued != 0 {
		t.Fatalf("terminal gauges = active %d queued %d, want zero", metrics.Active, metrics.Queued)
	}
}

// eosBackend reports end of sequence for every decoded token.
type eosBackend struct{ fakeBackend }

func (b *eosBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	results := b.fakeBackend.DecodeBatch(ctx, states)
	for i := range results {
		results[i].Done = true
	}
	return results
}

func TestMinTokensDefersEOS(t *testing.T) {
	tests := []struct {
		name      string
		minTokens int
		want      int
	}{
		{"eos honored", 0, 2},
		{"eos after min", 4, 4},
		{"ignore eos", 6, 6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := newTestScheduler(t, &eosBackend{}, Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 16})
			response, err := s.Submit(context.Background(), Request{ID: "a", MaxTokens: 6, MinTokens: tt.minTokens})
			if err != nil {
				t.Fatal(err)
			}
			tokens, err := collect(t, response)
			if err != nil {
				t.Fatal(err)
			}
			if len(tokens) != tt.want {
				t.Fatalf("got %d tokens, want %d", len(tokens), tt.want)
			}
		})
	}
}

type waveCapturingBackend struct {
	fakeBackend
	mu    sync.Mutex
	waves []Wave
}

func (b *waveCapturingBackend) Prefill(ctx context.Context, state *State) (Token, error) {
	if w, ok := WaveFromContext(ctx); ok {
		b.mu.Lock()
		b.waves = append(b.waves, w)
		b.mu.Unlock()
	}
	return b.fakeBackend.Prefill(ctx, state)
}

func (b *waveCapturingBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	if w, ok := WaveFromContext(ctx); ok {
		b.mu.Lock()
		b.waves = append(b.waves, w)
		b.mu.Unlock()
	}
	return b.fakeBackend.DecodeBatch(ctx, states)
}

func TestWaveFromContext(t *testing.T) {
	backend := &waveCapturingBackend{}
	s := newTestScheduler(t, backend, Config{MaxActive: 2, MaxQueue: 2, MaxBatch: 2, TokenBuffer: 8})
	resp, err := s.Submit(context.Background(), Request{ID: "req-wave-1", MaxTokens: 3})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := collect(t, resp); err != nil {
		t.Fatal(err)
	}
	backend.mu.Lock()
	defer backend.mu.Unlock()
	if len(backend.waves) < 3 {
		t.Fatalf("captured %d waves, want >= 3", len(backend.waves))
	}
	if backend.waves[0].Phase != "prefill" || len(backend.waves[0].RequestIDs) != 1 || backend.waves[0].RequestIDs[0] != "req-wave-1" {
		t.Fatalf("first wave = %+v, want prefill for req-wave-1", backend.waves[0])
	}
	if backend.waves[1].Phase != "decode" || backend.waves[1].ID <= backend.waves[0].ID {
		t.Fatalf("second wave = %+v, want decode with increasing ID", backend.waves[1])
	}
}

type asyncDetokBackend struct {
	mu           sync.Mutex
	decodeCalls  int
	step2Entered chan struct{}
	step1Detok   chan struct{}
	failTokenID  int32
}

func (b *asyncDetokBackend) Prefill(_ context.Context, state *State) (Token, error) {
	state.KV = new(int)
	return Token{ID: 1}, nil
}

func (b *asyncDetokBackend) StartPrefill(requests []PrefillRequest, report func(int, Result)) {
	for i, req := range requests {
		if err := req.Context.Err(); err != nil {
			report(i, Result{Err: err})
			continue
		}
		req.State.KV = new(int)
		report(i, Result{Token: Token{ID: 1}})
	}
}

func (b *asyncDetokBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	b.mu.Lock()
	b.decodeCalls++
	call := b.decodeCalls
	step2 := b.step2Entered
	b.mu.Unlock()
	if call == 2 && step2 != nil {
		close(step2)
	}
	results := make([]Result, len(states))
	for i, st := range states {
		next := st.Current + 1
		if st.ID == "bad-detok" && next == 3 {
			next = b.failTokenID
		}
		results[i] = Result{Token: Token{ID: next}}
	}
	return results
}

func (b *asyncDetokBackend) Release(*State) {}

func (b *asyncDetokBackend) Detokenize(id int32) (string, error) {
	if b.failTokenID != 0 && id == b.failTokenID {
		return "", errors.New("bad token id")
	}
	if id == 2 && b.step1Detok != nil {
		select {
		case <-b.step1Detok:
		default:
			close(b.step1Detok)
			<-b.step2Entered
		}
	}
	return string(rune('a' + id - 1)), nil
}

func TestDetokenizerOffCriticalPath(t *testing.T) {
	backend := &asyncDetokBackend{
		step2Entered: make(chan struct{}),
		step1Detok:   make(chan struct{}),
	}
	s := newTestScheduler(t, backend, Config{
		MaxActive:   8,
		MaxQueue:    16,
		MaxBatch:    8,
		TokenBuffer: 16,
	})
	const nReq = 4
	const nTok = 6
	resps := make([]*Response, nReq)
	for i := range resps {
		resp, err := s.Submit(context.Background(), Request{
			ID:        string(rune('A' + i)),
			MaxTokens: nTok,
		})
		if err != nil {
			t.Fatal(err)
		}
		resps[i] = resp
	}
	for i, resp := range resps {
		tokens, err := collect(t, resp)
		if err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		if len(tokens) != nTok {
			t.Fatalf("request %d got %d tokens, want %d", i, len(tokens), nTok)
		}
		for j, tok := range tokens {
			wantID := int32(j + 1)
			wantText := string(rune('a' + j))
			if tok.ID != wantID || tok.Text != wantText {
				t.Fatalf("request %d token %d = %+v, want ID=%d Text=%q", i, j, tok, wantID, wantText)
			}
		}
	}
}

func TestDetokenizerErrorIsolationAndBackpressure(t *testing.T) {
	backend := &asyncDetokBackend{failTokenID: 99}
	s := newTestScheduler(t, backend, Config{
		MaxActive:   4,
		MaxQueue:    4,
		MaxBatch:    4,
		TokenBuffer: 8,
	})
	good, err := s.Submit(context.Background(), Request{ID: "good", MaxTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	bad, err := s.Submit(context.Background(), Request{ID: "bad-detok", MaxTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	tokens, err := collect(t, good)
	if err != nil || len(tokens) != 5 {
		t.Fatalf("good: len=%d err=%v", len(tokens), err)
	}
	if _, err := collect(t, bad); err == nil {
		t.Fatal("expected detokenize error for bad-detok")
	}

	slowS := newTestScheduler(t, &asyncDetokBackend{}, Config{
		MaxActive:   1,
		MaxQueue:    1,
		MaxBatch:    1,
		TokenBuffer: 1,
	})
	slow, err := slowS.Submit(context.Background(), Request{ID: "slow", MaxTokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(10 * time.Millisecond)
	for range slow.Tokens {
	}
	if err := <-slow.Done; !errors.Is(err, ErrSlowConsumer) {
		t.Fatalf("slow consumer error = %v, want ErrSlowConsumer", err)
	}
}
