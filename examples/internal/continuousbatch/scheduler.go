// Package continuousbatch schedules concurrent generation requests into decode batches.
package continuousbatch

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// Wave identifies one scheduler prefill or decode step wave and the request IDs
// participating in that wave, for host-device causal stitching.
type Wave struct {
	ID         uint64
	Phase      string // "prefill" or "decode"
	RequestIDs []string
	StartedAt  time.Time
}

type waveContextKey struct{}

// WithWave returns a copy of ctx carrying wave metadata.
func WithWave(ctx context.Context, w Wave) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, waveContextKey{}, w)
}

// WaveFromContext extracts the scheduler Wave attached to ctx, if any.
func WaveFromContext(ctx context.Context) (Wave, bool) {
	if ctx == nil {
		return Wave{}, false
	}
	w, ok := ctx.Value(waveContextKey{}).(Wave)
	return w, ok
}

var (
	ErrClosed       = errors.New("scheduler closed")
	ErrQueueFull    = errors.New("scheduler queue full")
	ErrSlowConsumer = errors.New("token consumer too slow")
)

type Token struct {
	ID                 int32
	Text               string
	StepID             uint64
	AdmissionStepID    uint64
	SettingsGeneration uint64
	// LogProb is the token's log-probability as the step that drew it
	// recorded it, or nil when the backend records none.
	LogProb *logprob.Position
	// CachedPromptTokens, on a request's first token, is how many prompt
	// tokens the backend's prefix cache served instead of prefilling.
	// It is valid only when CachedPromptKnown is set: a backend that
	// does not look up a prefix cache leaves both zero.
	CachedPromptTokens int
	CachedPromptKnown  bool
}

// State is the per-request state owned by the scheduler and passed to Backend.
// Backend may store a device-specific KV cache in KV and sampler state in Sampler.
type State struct {
	ID     string
	Prompt string
	// SubmittedAt is fixed at submission. LastTokenAt records when the
	// scheduler queued the preceding token for delivery; asynchronous
	// detokenization may finish later. Backends must not retain a pointer
	// to these fields past a synchronous decode.
	SubmittedAt time.Time
	LastTokenAt time.Time
	// PromptTokenIDs bypasses tokenization when non-empty. The slice is copied
	// at submission so callers may reuse their input after Submit returns.
	PromptTokenIDs []int32
	Position       int
	Current        int32
	Generated      int
	Limit          int
	// MinTokens is the number of tokens generated before a backend's
	// end-of-sequence is honored. Limit still ends the sequence.
	MinTokens int
	KV        any
	Sampler   any
	// Trace is the request's trace state, or nil when the request is not
	// traced. The scheduler carries it, and tells it when prefill starts if
	// it is a PrefillObserver; a backend that traces steps decides from its
	// type which steps to trace.
	Trace any
}

// A PrefillObserver is a State.Trace that is told when the scheduler hands
// its request to the backend for prefill: when it calls Prefill, or when it
// adds the request to a PrefillBatch or StartPrefill call. A streaming
// backend may run the prompt's first rows later. PrefillStarted runs on a
// scheduler goroutine and must return promptly.
type PrefillObserver interface {
	PrefillStarted(time.Time)
}

// notePrefill tells st's trace that its prefill starts at t.
func notePrefill(st *State, t time.Time) {
	if o, ok := st.Trace.(PrefillObserver); ok {
		o.PrefillStarted(t)
	}
}

// Backend performs model work. DecodeBatch must isolate per-state failures by
// returning one Result for every input state.
type Backend interface {
	Prefill(context.Context, *State) (Token, error)
	DecodeBatch(context.Context, []*State) []Result
	Release(*State)
}

// SettingsStepBackend optionally pins a settings snapshot at the backend's
// step boundary before the scheduler selects a decode batch. It calls run
// synchronously exactly once, retaining that boundary until run returns. The
// supplied context is preserved when adding wave metadata for DecodeBatch.
type SettingsStepBackend interface {
	WithSettingsStep(context.Context, func(context.Context, *servesettings.Snapshot))
}

// PrefillRequest binds one request context to its mutable scheduler state.
type PrefillRequest struct {
	Context context.Context
	State   *State
}

// BatchPrefiller optionally executes queued prefills as one bounded device
// wave. It must return one result for every request, in order.
type BatchPrefiller interface {
	PrefillBatch([]PrefillRequest) []Result
}

// PrefillStreamer optionally prefills requests alongside running decode
// steps. StartPrefill queues the requests and returns without waiting for
// them. It later calls report once for each request, from any goroutine and
// in any order, as soon as that request is prefilled; i is the request's
// index in requests. Every request must be reported, even after the
// scheduler is closed, and report must not be called with locks held that
// Release takes.
type PrefillStreamer interface {
	StartPrefill(requests []PrefillRequest, report func(i int, r Result))
}

// Detokenizer optionally decodes token IDs into text off the decode step's
// critical path. When Backend implements Detokenizer, Prefill, StartPrefill,
// and DecodeBatch may leave Token.Text empty and let the scheduler populate
// it before delivering tokens to callers while the next device step runs.
type Detokenizer interface {
	Detokenize(id int32) (string, error)
}

type Result struct {
	// Tokens, when non-empty, replaces Token with an ordered verified block.
	// Done applies only to its final token. The scheduler enforces Limit
	// and cancellation between tokens, including asynchronous detokenization.
	Tokens []Token
	Token  Token
	Done   bool
	Err    error
}

type Request struct {
	ID             string
	Prompt         string
	PromptTokenIDs []int32
	MaxTokens      int
	// MinTokens suppresses end of sequence until that many tokens are
	// generated. Setting it to MaxTokens generates exactly MaxTokens.
	MinTokens int
	Sampler   any
	// Trace becomes State.Trace.
	Trace any
}

type Response struct {
	Tokens <-chan Token
	Done   <-chan error
	cancel context.CancelFunc
}

func (r *Response) Cancel() { r.cancel() }

// RequestObservation reports one finished request's scheduler token latencies.
// FirstToken distinguishes an unobserved TTFT from a measured zero duration.
// Observers may run concurrently and must return promptly. Err includes delivery
// and cancellation failures; TTFT and MaxITL measure scheduler token readiness.
// PromptTokens is the length of the request's prompt token IDs and Generated
// the number of tokens it generated.
type RequestObservation struct {
	ID           string
	Trace        any
	FirstToken   bool
	TTFT         time.Duration
	MaxITL       time.Duration
	Err          error
	SubmittedAt  time.Time
	PromptTokens int
	Generated    int
}

type Config struct {
	// Settings supplies immutable runtime values for each scheduler step.
	// A nil manager uses the fixed fields below.
	Settings  *servesettings.Manager
	MaxActive int
	MaxQueue  int
	MaxBatch  int
	// ObserveRequest receives each request once after channel completion.
	ObserveRequest func(RequestObservation)
	// BatchWait is how long a decode step or prefill batch waits for more
	// work to join it. Zero starts each one as soon as it has work.
	BatchWait time.Duration
	// BurstCoalesce holds queued prompts until the oldest prompt reaches this
	// age. It does not delay decode steps. Zero disables the hold.
	BurstCoalesce time.Duration
	// ObserveAdmission receives admission decisions on the scheduler goroutine.
	// The callback must not block or call scheduler methods.
	ObserveAdmission func(AdmissionDecision)
	TokenBuffer      int
	PrefillWorkers   int
}

type Metrics struct {
	Submitted      uint64
	Rejected       uint64
	Canceled       uint64
	Failed         uint64
	Completed      uint64
	Prefills       uint64
	DecodeBatches  uint64
	DecodeDispatch uint64
	Tokens         uint64
	BatchSizes     map[int]uint64
	QueueTime      time.Duration
	TTFT           []time.Duration
	// TPOT has one amortized elapsed/tokens sample per request decode step.
	TPOT   []time.Duration
	Active int
	Queued int
	// Prefilling counts sequences admitted to prefill whose first token
	// has not been reported.
	Prefilling int
}

// Load is a scheduler's sequence counts as of its last scheduling pass.
type Load struct {
	Active     int // decoding
	Queued     int // waiting for admission
	Prefilling int // admitted, first token not yet reported
}

type Summary struct {
	Metrics
	TTFTP50 time.Duration
	TTFTP95 time.Duration
	TPOTP50 time.Duration
	TPOTP95 time.Duration
}

// done reports whether a sequence that has just generated a token, and whose
// backend reported eos for it, is complete.
func (st *State) done(eos bool) bool {
	return st.Generated >= st.Limit || eos && st.Generated >= st.MinTokens
}

type sequence struct {
	state       State
	ctx         context.Context
	cancel      context.CancelFunc
	tokens      chan Token
	done        chan error
	queuedAt    time.Time
	firstAt     time.Time
	lastAt      time.Time
	maxITL      time.Duration
	finish      sync.Once
	detokMu     sync.Mutex
	inFlight    int
	detokClosed bool
	detokErr    error
}

// endErr returns why the run goroutine must end an active sequence before
// its next step: a failed detokenization, or the end of its context. Only
// the goroutine that owns a sequence ends it, so that Release never frees
// a state a DecodeBatch holds.
func (seq *sequence) endErr() error {
	seq.detokMu.Lock()
	err := seq.detokErr
	seq.detokMu.Unlock()
	if err != nil {
		return err
	}
	return seq.ctx.Err()
}

type detokItem struct {
	seq    *sequence
	tok    Token
	finish bool
	err    error
}

type Scheduler struct {
	backend    Backend
	streamer   PrefillStreamer // nil unless backend implements it
	detok      Detokenizer     // nil unless backend implements it
	cfg        Config
	submit     chan *sequence
	prefill    chan *sequence
	prefilled  chan prefillResult
	wake       chan struct{}
	stop       chan struct{}
	done       chan struct{}
	shutdown   chan struct{}
	workers    sync.WaitGroup
	prefilling sync.WaitGroup // prefills started on streamer, not yet reported
	admission  chan struct{}
	workCtx    context.Context
	workCancel context.CancelFunc

	detokMu   sync.Mutex
	detokQ    []detokItem
	detokWake chan struct{}
	detokDone chan struct{}
	detokStop bool

	mu      sync.Mutex
	closed  bool
	live    map[*sequence]struct{}
	metrics Metrics
	waveSeq atomic.Uint64
}

type prefillResult struct {
	seq    *sequence
	active bool
}

func New(backend Backend, cfg Config) (*Scheduler, error) {
	if backend == nil {
		return nil, errors.New("nil backend")
	}
	if cfg.MaxActive <= 0 {
		cfg.MaxActive = 32
	}
	if cfg.MaxQueue <= 0 {
		cfg.MaxQueue = 128
	}
	if cfg.MaxBatch <= 0 || cfg.MaxBatch > cfg.MaxActive {
		cfg.MaxBatch = cfg.MaxActive
	}
	if cfg.BurstCoalesce < 0 {
		return nil, errors.New("negative burst coalesce duration")
	}
	if cfg.BatchWait < 0 {
		cfg.BatchWait = 0
	}
	if cfg.TokenBuffer <= 0 {
		cfg.TokenBuffer = 8
	}
	if cfg.PrefillWorkers <= 0 {
		cfg.PrefillWorkers = 1
	}
	workers := cfg.PrefillWorkers
	streamer, _ := backend.(PrefillStreamer)
	detok, _ := backend.(Detokenizer)
	if toggle, ok := backend.(interface{ AsyncDetokenize() bool }); ok && !toggle.AsyncDetokenize() {
		detok = nil
	}
	if _, ok := backend.(BatchPrefiller); ok {
		workers = 1
	}
	if streamer != nil {
		workers = 0
	}
	workCtx, workCancel := context.WithCancel(context.Background())
	s := &Scheduler{
		backend: backend, streamer: streamer, detok: detok, cfg: cfg,
		submit: make(chan *sequence, cfg.MaxActive+cfg.MaxQueue), prefill: make(chan *sequence, cfg.MaxActive),
		prefilled: make(chan prefillResult, cfg.MaxActive), wake: make(chan struct{}, 1),
		stop: make(chan struct{}), done: make(chan struct{}), shutdown: make(chan struct{}),
		admission: make(chan struct{}, cfg.MaxActive+cfg.MaxQueue), workCtx: workCtx, workCancel: workCancel,
		live:    make(map[*sequence]struct{}),
		metrics: Metrics{BatchSizes: make(map[int]uint64)},
	}
	if detok != nil {
		s.detokWake = make(chan struct{}, 1)
		s.detokDone = make(chan struct{})
		go s.detokLoop()
	}
	for i := 0; i < workers; i++ {
		s.workers.Add(1)
		go func() { defer s.workers.Done(); s.prefillLoop() }()
	}
	go s.run()
	return s, nil
}

func (s *Scheduler) Submit(ctx context.Context, req Request) (*Response, error) {
	if req.ID == "" {
		return nil, errors.New("empty request id")
	}
	if req.MaxTokens <= 0 {
		return nil, errors.New("max tokens must be positive")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	seq := &sequence{state: State{ID: req.ID, Prompt: req.Prompt, PromptTokenIDs: append([]int32(nil), req.PromptTokenIDs...), Limit: req.MaxTokens, MinTokens: req.MinTokens, Sampler: req.Sampler, Trace: req.Trace}, ctx: ctx, cancel: cancel, tokens: make(chan Token, s.cfg.TokenBuffer), done: make(chan error, 1), queuedAt: time.Now()}
	seq.state.SubmittedAt = seq.queuedAt
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		cancel()
		return nil, ErrClosed
	}
	s.metrics.Submitted++
	select {
	case s.admission <- struct{}{}:
		s.live[seq] = struct{}{}
		s.mu.Unlock()
		s.submit <- seq
		s.signal()
		return &Response{Tokens: seq.tokens, Done: seq.done, cancel: cancel}, nil
	default:
		s.metrics.Rejected++
		s.mu.Unlock()
		cancel()
		return nil, ErrQueueFull
	}
}

func (s *Scheduler) run() {
	defer close(s.done)
	active := make([]*sequence, 0, s.cfg.MaxActive)
	queued := make([]*sequence, 0, s.cfg.MaxQueue)
	inflight := 0
	admit := func(result prefillResult) {
		inflight--
		if result.active {
			active = append(active, result.seq)
		}
	}
	var decodeAt time.Time
	for {
		// Take every arrival and prefill result already waiting before
		// choosing what to run. Taking one per pass would let a ready decode
		// deadline win the select about half the time, so k waiting events
		// would join over about k decode steps.
	take:
		for {
			select {
			case seq := <-s.submit:
				queued = append(queued, seq)
			case result := <-s.prefilled:
				admit(result)
			case <-s.stop:
				s.stopRun(active, inflight)
				return
			default:
				break take
			}
		}
		step := s.stepSettings()
		queued, inflight = s.dispatchStep(queued, len(active), inflight, step)
		s.setCounts(len(active), len(queued)+len(s.submit), inflight)
		if len(active) > 0 {
			decodeAt = DecodeDeadline(decodeAt, time.Now(), step.batchWait())
			if wait := time.Until(decodeAt); wait > 0 {
				timer := time.NewTimer(wait)
				select {
				case seq := <-s.submit:
					queued = append(queued, seq)
				case result := <-s.prefilled:
					admit(result)
				case <-s.wake:
				case <-s.stop:
					timer.Stop()
					s.stopRun(active, inflight)
					return
				case <-timer.C:
				}
				timer.Stop()
				continue
			}
			decodeAt = time.Time{}
			active = s.decodeStep(active, step)
			continue
		}
		decodeAt = time.Time{}
		var admissionTimer *time.Timer
		var admissionReady <-chan time.Time
		if wait := s.coalesceWaitStep(queued, time.Now(), step); wait > 0 {
			admissionTimer = time.NewTimer(wait)
			admissionReady = admissionTimer.C
		}
		select {
		case seq := <-s.submit:
			queued = append(queued, seq)
		case result := <-s.prefilled:
			admit(result)
		case <-s.wake:
		case <-admissionReady:
		case <-s.stop:
			s.stopRun(active, inflight)
			if admissionTimer != nil {
				admissionTimer.Stop()
			}
			return
		}
		if admissionTimer != nil {
			admissionTimer.Stop()
		}
	}
}

// stopRun ends the active sequences when the scheduler stops. With a
// streaming backend it also waits for the inflight prefills and ends each
// as it is reported. A backend may hold a prompt until no sequence it has
// prefilled is live, so a prefilled sequence left unreleased in s.prefilled
// would keep the prompts behind it from ever being reported.
func (s *Scheduler) stopRun(active []*sequence, inflight int) {
	for _, seq := range active {
		s.finish(seq, ErrClosed)
	}
	if s.streamer == nil {
		return
	}
	for ; inflight > 0; inflight-- {
		result := <-s.prefilled
		s.finish(result.seq, ErrClosed)
	}
}

// dispatchStep starts prefilling queued sequences while the active and
// prefilling sequences leave room, and returns the rest of queued and the
// new count of prefilling sequences.
func (s *Scheduler) dispatchStep(queued []*sequence, active, inflight int, step schedulerSettings) ([]*sequence, int) {
	live := queued[:0]
	for _, seq := range queued {
		if err := seq.ctx.Err(); err != nil {
			s.finish(seq, err)
		} else {
			live = append(live, seq)
		}
	}
	queued = live
	if len(queued) > 0 && s.coalesceWaitStep(queued, time.Now(), step) > 0 {
		s.observeAdmissionStep(queued, "burst_coalesce", step)
		return queued, inflight
	}
	n := Admit(len(queued), step.maxActive(), active+inflight)
	if n == 0 {
		return queued, inflight
	}
	s.observeAdmissionStep(queued[:n], "admit", step)
	if s.streamer == nil {
		for range n {
			select {
			case s.prefill <- queued[0]:
				queued = queued[1:]
				inflight++
			default:
				return queued, inflight
			}
		}
		return queued, inflight
	}
	requests := make([]PrefillRequest, 0, n)
	ready := make([]*sequence, 0, n)
	for _, seq := range queued[:n] {
		if err := seq.ctx.Err(); err != nil {
			s.finish(seq, err)
			continue
		}
		requests = append(requests, PrefillRequest{Context: seq.ctx, State: &seq.state})
		ready = append(ready, seq)
	}
	queued = queued[n:]
	if len(ready) == 0 {
		return queued, inflight
	}
	now := time.Now()
	waveID := s.waveSeq.Add(1)
	reqIDs := make([]string, len(ready))
	for i, seq := range ready {
		reqIDs[i] = seq.state.ID
		notePrefill(&seq.state, now)
	}
	wave := Wave{ID: waveID, Phase: "prefill", RequestIDs: reqIDs, StartedAt: now}
	for i := range requests {
		requests[i].Context = WithWave(requests[i].Context, wave)
	}
	s.mu.Lock()
	for _, seq := range ready {
		s.metrics.Prefills++
		s.metrics.QueueTime += now.Sub(seq.queuedAt)
	}
	s.mu.Unlock()
	s.prefilling.Add(len(ready))
	s.streamer.StartPrefill(requests, func(i int, r Result) {
		s.completePrefill(ready[i], r)
		s.prefilling.Done()
	})
	return queued, inflight + len(ready)
}

func (s *Scheduler) prefillLoop() {
	if backend, ok := s.backend.(BatchPrefiller); ok {
		s.prefillBatchLoop(backend)
		return
	}
	for {
		select {
		case seq := <-s.prefill:
			if err := seq.ctx.Err(); err != nil {
				s.finish(seq, err)
				s.prefilled <- prefillResult{seq: seq}
				continue
			}
			queueTime := time.Since(seq.queuedAt)
			wave := Wave{
				ID:         s.waveSeq.Add(1),
				Phase:      "prefill",
				RequestIDs: []string{seq.state.ID},
				StartedAt:  time.Now(),
			}
			notePrefill(&seq.state, wave.StartedAt)
			tok, err := s.backend.Prefill(WithWave(seq.ctx, wave), &seq.state)
			s.mu.Lock()
			s.metrics.Prefills++
			s.metrics.QueueTime += queueTime
			s.mu.Unlock()
			if err != nil {
				s.finish(seq, fmt.Errorf("prefill: %w", err))
				s.prefilled <- prefillResult{seq: seq}
				continue
			}
			seq.state.Current = tok.ID
			seq.state.Generated = 1
			now := time.Now()
			seq.firstAt, seq.lastAt = now, now
			seq.state.LastTokenAt = now
			s.recordTTFT(now.Sub(seq.queuedAt))
			if !s.emit(seq, tok) {
				s.prefilled <- prefillResult{seq: seq}
				continue
			}
			if seq.state.Generated >= seq.state.Limit {
				s.finish(seq, nil)
				s.prefilled <- prefillResult{seq: seq}
				continue
			}
			s.prefilled <- prefillResult{seq: seq, active: true}
			s.signal()
		case <-s.stop:
			return
		}
	}
}

func (s *Scheduler) prefillBatchLoop(backend BatchPrefiller) {
	for {
		var first *sequence
		select {
		case first = <-s.prefill:
		case <-s.stop:
			return
		}
		step := s.stepSettings()
		batch := []*sequence{first}
		timer := time.NewTimer(step.batchWait())
	collect:
		for len(batch) < s.cfg.MaxBatch {
			select {
			case seq := <-s.prefill:
				batch = append(batch, seq)
			case <-timer.C:
				break collect
			case <-s.stop:
				if !timer.Stop() {
					select {
					case <-timer.C:
					default:
					}
				}
				return
			}
		}
		if !timer.Stop() {
			select {
			case <-timer.C:
			default:
			}
		}

		requests := make([]PrefillRequest, 0, len(batch))
		ready := make([]*sequence, 0, len(batch))
		for _, seq := range batch {
			if err := seq.ctx.Err(); err != nil {
				s.finish(seq, err)
				s.prefilled <- prefillResult{seq: seq}
				continue
			}
			requests = append(requests, PrefillRequest{Context: seq.ctx, State: &seq.state})
			ready = append(ready, seq)
		}
		if len(ready) == 0 {
			continue
		}
		started := time.Now()
		waveID := s.waveSeq.Add(1)
		reqIDs := make([]string, len(ready))
		for i, seq := range ready {
			reqIDs[i] = seq.state.ID
			notePrefill(&seq.state, started)
		}
		wave := Wave{ID: waveID, Phase: "prefill", RequestIDs: reqIDs, StartedAt: started}
		for i := range requests {
			requests[i].Context = WithWave(requests[i].Context, wave)
		}
		results := backend.PrefillBatch(requests)
		if len(results) != len(ready) {
			err := fmt.Errorf("prefill batch returned %d results for %d states", len(results), len(ready))
			for _, seq := range ready {
				s.finish(seq, err)
				s.prefilled <- prefillResult{seq: seq}
			}
			continue
		}
		for i, seq := range ready {
			s.mu.Lock()
			s.metrics.Prefills++
			s.metrics.QueueTime += started.Sub(seq.queuedAt)
			s.mu.Unlock()
			s.completePrefill(seq, results[i])
		}
	}
}

func (s *Scheduler) completePrefill(seq *sequence, result Result) {
	if result.Err != nil {
		s.finish(seq, fmt.Errorf("prefill: %w", result.Err))
		s.prefilled <- prefillResult{seq: seq}
		return
	}
	seq.state.Current = result.Token.ID
	seq.state.Generated = 1
	now := time.Now()
	seq.firstAt, seq.lastAt = now, now
	seq.state.LastTokenAt = now
	s.recordTTFT(now.Sub(seq.queuedAt))
	if !s.emit(seq, result.Token) {
		s.prefilled <- prefillResult{seq: seq}
		return
	}
	if seq.state.done(result.Done) {
		s.finish(seq, nil)
		s.prefilled <- prefillResult{seq: seq}
		return
	}
	s.prefilled <- prefillResult{seq: seq, active: true}
	s.signal()
}

func (s *Scheduler) decodeStep(active []*sequence, step schedulerSettings) []*sequence {
	var batch, canceled []*sequence
	rest := active[:0]
	var results []Result
	run := func(ctx context.Context, _ *servesettings.Snapshot) {
		batchLimit := s.cfg.MaxBatch
		batch = make([]*sequence, 0, batchLimit)
		for _, seq := range active {
			if seq.endErr() != nil {
				canceled = append(canceled, seq)
			} else if len(batch) < batchLimit {
				batch = append(batch, seq)
			} else {
				rest = append(rest, seq)
			}
		}
		if len(batch) == 0 {
			return
		}
		states := make([]*State, len(batch))
		reqIDs := make([]string, len(batch))
		for i := range batch {
			states[i] = &batch[i].state
			reqIDs[i] = batch[i].state.ID
		}
		wave := Wave{
			ID:         s.waveSeq.Add(1),
			Phase:      "decode",
			RequestIDs: reqIDs,
			StartedAt:  time.Now(),
		}
		results = s.backend.DecodeBatch(WithWave(ctx, wave), states)
	}
	if backend, ok := s.backend.(SettingsStepBackend); ok {
		backend.WithSettingsStep(s.workCtx, run)
	} else {
		run(s.workCtx, step.snapshot)
	}
	// Release may take the same device lock as WithSettingsStep. Process all
	// completions, including cancellation, after leaving the step boundary.
	for _, seq := range canceled {
		s.finish(seq, seq.endErr())
	}
	if len(batch) == 0 {
		return rest
	}
	s.mu.Lock()
	s.metrics.DecodeBatches++
	s.metrics.DecodeDispatch++
	s.metrics.BatchSizes[len(batch)]++
	s.mu.Unlock()
	if len(results) != len(batch) {
		err := fmt.Errorf("decode batch returned %d results for %d states", len(results), len(batch))
		for _, seq := range batch {
			s.finish(seq, err)
		}
		return rest
	}
	for i, result := range results {
		seq := batch[i]
		if err := seq.endErr(); err != nil {
			s.finish(seq, err)
			continue
		}
		if result.Err != nil {
			s.finish(seq, fmt.Errorf("decode: %w", result.Err))
			continue
		}
		tokens := result.Tokens
		if len(tokens) == 0 {
			tokens = []Token{result.Token}
		}
		tokens = tokens[:min(len(tokens), max(0, seq.state.Limit-seq.state.Generated))]
		if len(tokens) == 0 {
			s.finish(seq, nil)
			continue
		}
		stepAt := time.Now()
		elapsed := stepAt.Sub(seq.lastAt)
		seq.maxITL = max(seq.maxITL, elapsed)
		seq.lastAt = stepAt
		seq.state.LastTokenAt = stepAt
		emitted := 0
		finished := false
		complete := false
		for j, tok := range tokens {
			if err := seq.endErr(); err != nil {
				s.finish(seq, err)
				finished = true
				break
			}
			seq.state.Current = tok.ID
			seq.state.Position++
			seq.state.Generated++
			if !s.emit(seq, tok) {
				finished = true
				break
			}
			emitted++
			if seq.state.done(result.Done && j == len(tokens)-1) {
				complete = true
				finished = true
				break
			}
		}
		if emitted > 0 {
			s.recordTPOT(elapsed / time.Duration(emitted))
		}
		if complete {
			s.finish(seq, nil)
		}
		if finished {
			continue
		}
		rest = append(rest, seq)
	}
	return rest
}

func (s *Scheduler) emit(seq *sequence, tok Token) bool {
	if s.detok != nil {
		if err := seq.endErr(); err != nil {
			s.finish(seq, err)
			return false
		}
		seq.detokMu.Lock()
		if seq.detokClosed {
			seq.detokMu.Unlock()
			return false
		}
		if len(seq.tokens)+seq.inFlight >= cap(seq.tokens) {
			seq.detokMu.Unlock()
			s.finish(seq, ErrSlowConsumer)
			return false
		}
		seq.inFlight++
		s.enqueueDetok(detokItem{seq: seq, tok: tok})
		seq.detokMu.Unlock()
		return true
	}
	select {
	case seq.tokens <- tok:
		s.mu.Lock()
		s.metrics.Tokens++
		s.mu.Unlock()
		return true
	case <-seq.ctx.Done():
		s.finish(seq, seq.ctx.Err())
		return false
	default:
		s.finish(seq, ErrSlowConsumer)
		return false
	}
}

func (s *Scheduler) enqueueDetok(item detokItem) {
	s.detokMu.Lock()
	s.detokQ = append(s.detokQ, item)
	s.detokMu.Unlock()
	select {
	case s.detokWake <- struct{}{}:
	default:
	}
}

func (s *Scheduler) detokLoop() {
	defer close(s.detokDone)
	var batch []detokItem
	for {
		s.detokMu.Lock()
		batch = append(batch[:0], s.detokQ...)
		clear(s.detokQ)
		s.detokQ = s.detokQ[:0]
		stopping := s.detokStop && len(batch) == 0
		s.detokMu.Unlock()
		if stopping {
			return
		}
		if len(batch) == 0 {
			<-s.detokWake
			continue
		}
		for _, item := range batch {
			seq := item.seq
			if item.finish {
				// A failed detokenization ends the request with its
				// error, whatever else ended it: the tokens after the
				// failure were dropped, and the request must not report
				// an ending that implies they were delivered.
				err := item.err
				seq.detokMu.Lock()
				if seq.detokErr != nil {
					err = seq.detokErr
				}
				seq.detokMu.Unlock()
				s.finishChannels(seq, err)
				continue
			}
			seq.detokMu.Lock()
			failed := seq.detokErr != nil
			seq.detokMu.Unlock()
			if failed {
				seq.detokMu.Lock()
				seq.inFlight--
				seq.detokMu.Unlock()
				continue
			}
			tok := item.tok
			if tok.Text == "" {
				text, err := s.detok.Detokenize(tok.ID)
				if err != nil {
					detokErr := fmt.Errorf("detokenize: %w", err)
					seq.detokMu.Lock()
					seq.inFlight--
					if seq.detokErr == nil {
						seq.detokErr = detokErr
					}
					seq.detokMu.Unlock()
					// The sequence may be in a decode step. The run
					// goroutine, which owns it, ends it at its next step
					// boundary (endErr), so that its state is not
					// released while a DecodeBatch holds it.
					s.signal()
					continue
				}
				tok.Text = text
			}
			seq.detokMu.Lock()
			seq.inFlight--
			if seq.detokErr == nil {
				seq.tokens <- tok
				s.mu.Lock()
				s.metrics.Tokens++
				s.mu.Unlock()
			}
			seq.detokMu.Unlock()
		}
	}
}

func (s *Scheduler) finish(seq *sequence, err error) {
	seq.finish.Do(func() {
		s.mu.Lock()
		closed := s.closed
		s.mu.Unlock()
		if closed && errors.Is(err, context.Canceled) {
			err = ErrClosed
		}
		seq.cancel()
		s.backend.Release(&seq.state)
		if s.detok != nil {
			seq.detokMu.Lock()
			seq.detokClosed = true
			s.enqueueDetok(detokItem{seq: seq, finish: true, err: err})
			seq.detokMu.Unlock()
			return
		}
		s.finishChannels(seq, err)
	})
}

func (s *Scheduler) finishChannels(seq *sequence, err error) {
	close(seq.tokens)
	s.mu.Lock()
	delete(s.live, seq)
	<-s.admission
	switch {
	case errors.Is(err, context.Canceled):
		s.metrics.Canceled++
	case err != nil:
		s.metrics.Failed++
	default:
		s.metrics.Completed++
	}
	if len(s.live) == 0 {
		s.metrics.Active, s.metrics.Queued = 0, 0
	}
	s.mu.Unlock()
	// Publish completion after terminal accounting, so callers that drained
	// every response can immediately read completed metrics.
	seq.done <- err
	close(seq.done)
	if observe := s.cfg.ObserveRequest; observe != nil {
		var ttft time.Duration
		if !seq.firstAt.IsZero() {
			ttft = seq.firstAt.Sub(seq.queuedAt)
		}
		observe(RequestObservation{ID: seq.state.ID, Trace: seq.state.Trace, FirstToken: !seq.firstAt.IsZero(), TTFT: ttft, MaxITL: seq.maxITL, Err: err,
			SubmittedAt: seq.state.SubmittedAt, PromptTokens: len(seq.state.PromptTokenIDs), Generated: seq.state.Generated})
	}
}

func (s *Scheduler) abortAll(err error) {
	s.mu.Lock()
	live := make([]*sequence, 0, len(s.live))
	for seq := range s.live {
		live = append(live, seq)
	}
	s.mu.Unlock()
	for _, seq := range live {
		s.finish(seq, err)
	}
}

func (s *Scheduler) Close() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		<-s.shutdown
		return nil
	}
	s.closed = true
	s.workCancel()
	close(s.stop)
	live := make([]*sequence, 0, len(s.live))
	for seq := range s.live {
		live = append(live, seq)
	}
	s.mu.Unlock()
	for _, seq := range live {
		seq.cancel()
	}
	<-s.done
	s.workers.Wait()
	s.prefilling.Wait()
	s.abortAll(ErrClosed)
	if s.detok != nil {
		s.detokMu.Lock()
		s.detokStop = true
		s.detokMu.Unlock()
		select {
		case s.detokWake <- struct{}{}:
		default:
		}
		<-s.detokDone
	}
	s.setCounts(0, 0, 0)
	close(s.shutdown)
	return nil
}

func (s *Scheduler) Metrics() Metrics {
	s.mu.Lock()
	defer s.mu.Unlock()
	m := s.metrics
	m.BatchSizes = make(map[int]uint64, len(s.metrics.BatchSizes))
	for k, v := range s.metrics.BatchSizes {
		m.BatchSizes[k] = v
	}
	m.TTFT = append([]time.Duration(nil), s.metrics.TTFT...)
	m.TPOT = append([]time.Duration(nil), s.metrics.TPOT...)
	return m
}

// Load reports the counts of the last scheduling pass. Unlike Metrics it
// copies no latency samples, so a controller may call it every few
// milliseconds.
func (s *Scheduler) Load() Load {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Load{Active: s.metrics.Active, Queued: s.metrics.Queued, Prefilling: s.metrics.Prefilling}
}

func (s *Scheduler) Summary() Summary {
	m := s.Metrics()
	return Summary{Metrics: m, TTFTP50: percentile(m.TTFT, 0.50), TTFTP95: percentile(m.TTFT, 0.95), TPOTP50: percentile(m.TPOT, 0.50), TPOTP95: percentile(m.TPOT, 0.95)}
}

func percentile(samples []time.Duration, q float64) time.Duration {
	if len(samples) == 0 {
		return 0
	}
	samples = slices.Clone(samples)
	slices.Sort(samples)
	i := int(float64(len(samples)-1)*q + 0.5)
	return samples[i]
}

func (s *Scheduler) signal() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}
func (s *Scheduler) setCounts(active, queued, prefilling int) {
	s.mu.Lock()
	s.metrics.Active, s.metrics.Queued, s.metrics.Prefilling = active, queued, prefilling
	s.mu.Unlock()
}
func (s *Scheduler) recordTTFT(d time.Duration) {
	s.mu.Lock()
	s.metrics.TTFT = append(s.metrics.TTFT, d)
	s.mu.Unlock()
}
func (s *Scheduler) recordTPOT(d time.Duration) {
	s.mu.Lock()
	s.metrics.TPOT = append(s.metrics.TPOT, d)
	s.mu.Unlock()
}
