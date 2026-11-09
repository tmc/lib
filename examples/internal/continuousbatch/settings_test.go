package continuousbatch

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

func newSettingsManager(t *testing.T) *servesettings.Manager {
	t.Helper()
	m, err := servesettings.New(servesettings.Options{
		Bootstrap:  map[string]any{"serve.batch_wait_ms": 2.0, "serve.burst_coalesce_ms": 10.0, "serve.admission_log": true},
		Transition: func(_ context.Context, _, _ *servesettings.Snapshot, activate func()) error { activate(); return nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// A step keeps its pointer even when an admin update becomes active between
// its admission check and the emitted decision. Reloading a live field inside
// coalesceWaitStep is the direct-read mutant for this test.
func TestSettingsSnapshotConsistency(t *testing.T) {
	m := newSettingsManager(t)
	s := &Scheduler{cfg: Config{Settings: m, MaxActive: 8}}
	step := s.stepSettings()
	generation := step.snapshot.Generation
	now := time.Unix(100, 0)
	queued := []*sequence{{queuedAt: now}}
	if got := s.coalesceWaitStep(queued, now, step); got != 10*time.Millisecond {
		t.Fatalf("initial wait %v", got)
	}
	result := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "later", Values: map[string]any{"serve.batch_wait_ms": 20.0, "serve.burst_coalesce_ms": 100.0}})
	if !result.ACK {
		t.Fatalf("apply: %+v", result)
	}
	if m.Snapshot().Generation == generation {
		t.Fatal("update did not advance generation")
	}
	if got := s.coalesceWaitStep(queued, now, step); got != 10*time.Millisecond {
		t.Fatalf("step mixed generations: wait %v, want 10ms", got)
	}
	if got := step.batchWait(); got != 2*time.Millisecond {
		t.Fatalf("step mixed generations: batch wait %v", got)
	}
	var decision AdmissionDecision
	s.cfg.ObserveAdmission = func(d AdmissionDecision) { decision = d }
	s.observeAdmissionStep(queued, "burst_coalesce", step)
	if decision.SettingsGeneration != generation || !decision.Deadline.Equal(now.Add(10*time.Millisecond)) {
		t.Fatalf("decision mixed generations: %+v", decision)
	}
	next := s.stepSettings()
	if got := s.coalesceWaitStep(queued, now, next); got != 100*time.Millisecond {
		t.Fatalf("next step did not see update: %v", got)
	}
}

func TestSettingsAdmissionSlots(t *testing.T) {
	m := newSettingsManager(t)
	s := &Scheduler{cfg: Config{Settings: m, MaxActive: 8}}
	step := s.stepSettings()
	if got := step.maxActive(); got != 8 {
		t.Fatalf("default slots %d", got)
	}
	result := m.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "slots", Values: map[string]any{"serve.max_active": 3}})
	if !result.ACK {
		t.Fatalf("apply: %+v", result)
	}
	if got := step.maxActive(); got != 8 {
		t.Fatalf("inflight step slots changed: %d", got)
	}
	if got := s.stepSettings().maxActive(); got != 3 {
		t.Fatalf("new slots %d", got)
	}
}

func TestSettingsAdmissionCapDoesNotEvictActive(t *testing.T) {
	manager := newSettingsManager(t)
	result := manager.Apply(context.Background(), servesettings.Update{Layer: "admin", Version: "one", Values: map[string]any{"serve.max_active": 1, "serve.burst_coalesce_ms": 0.0}})
	if !result.ACK {
		t.Fatal(result.Error)
	}
	s := &Scheduler{cfg: Config{Settings: manager, MaxActive: 8}, prefill: make(chan *sequence, 8)}
	queued := []*sequence{{ctx: context.Background(), state: State{ID: "waiting"}}}
	rest, inflight := s.dispatchStep(queued, 3, 0, s.stepSettings())
	if len(rest) != 1 || inflight != 0 || len(s.prefill) != 0 {
		t.Fatalf("admitted above cap: queued=%d inflight=%d pending=%d", len(rest), inflight, len(s.prefill))
	}
	rest, inflight = s.dispatchStep(rest, 0, 0, s.stepSettings())
	if len(rest) != 0 || inflight != 1 || len(s.prefill) != 1 {
		t.Fatalf("did not admit below cap: queued=%d inflight=%d pending=%d", len(rest), inflight, len(s.prefill))
	}
}

type settingsBoundaryKey struct{}

type settingsBoundaryBackend struct {
	fakeBackend
	manager        *servesettings.Manager
	pinned         *servesettings.Snapshot
	seenGeneration uint64
	batch          int
	updateError    string
}

func (b *settingsBoundaryBackend) WithSettingsStep(ctx context.Context, run func(context.Context, *servesettings.Snapshot)) {
	// Reproduce an update that completes while the scheduler is waiting for
	// the device boundary. Its outer-loop pointer is now stale.
	result := b.manager.Apply(ctx, servesettings.Update{Layer: "admin", Version: "at-boundary", Values: map[string]any{"serve.max_active": 1}})
	if !result.ACK {
		b.updateError = result.Error
	}
	b.pinned = b.manager.Snapshot()
	run(context.WithValue(ctx, settingsBoundaryKey{}, b.pinned), b.pinned)
}

func (b *settingsBoundaryBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	snapshot, _ := ctx.Value(settingsBoundaryKey{}).(*servesettings.Snapshot)
	if snapshot != nil {
		b.seenGeneration = snapshot.Generation
	}
	b.batch = len(states)
	results := make([]Result, len(states))
	for i := range results {
		results[i].Token.ID = 7
	}
	return results
}

// This exercises the real scheduler decode path and the context passed to
// the backend. Admission limits affect newly dispatched prompts; lowering
// the limit does not throttle already-admitted sequences.
func TestSettingsDecodeBoundaryConsistency(t *testing.T) {
	manager := newSettingsManager(t)
	backend := &settingsBoundaryBackend{manager: manager}
	s := &Scheduler{
		cfg:     Config{Settings: manager, MaxActive: 3, MaxBatch: 3},
		backend: backend,
		workCtx: context.Background(),
		metrics: Metrics{BatchSizes: make(map[int]uint64)},
	}
	outer := s.stepSettings()
	active := make([]*sequence, 3)
	for i := range active {
		active[i] = &sequence{ctx: context.Background(), state: State{ID: string(rune('a' + i)), Limit: 10}, tokens: make(chan Token, 1), lastAt: time.Now()}
	}
	rest := s.decodeStep(active, outer)
	if backend.updateError != "" {
		t.Fatal(backend.updateError)
	}
	if backend.pinned.Generation == outer.snapshot.Generation {
		t.Fatal("boundary update did not advance settings")
	}
	if backend.batch != 3 || backend.seenGeneration != backend.pinned.Generation {
		t.Fatalf("decode mixed generations: batch=%d backend_generation=%d pinned_generation=%d", backend.batch, backend.seenGeneration, backend.pinned.Generation)
	}
	if len(rest) != 3 {
		t.Fatalf("active sequences=%d, want 3", len(rest))
	}
	var generated int
	for _, seq := range rest {
		generated += seq.state.Generated
	}
	if generated != 3 {
		t.Fatalf("generated rows=%d, want 3", generated)
	}
}

func ExampleSettingsStepBackend() {
	manager, _ := servesettings.New(servesettings.Options{Transition: servesettings.ImmediateTransition})
	backend := &settingsBoundaryBackend{manager: manager}
	var boundary SettingsStepBackend = backend
	boundary.WithSettingsStep(context.Background(), func(_ context.Context, snapshot *servesettings.Snapshot) {
		fmt.Println(snapshot.Admission.MaxActive)
	})
	// Output: 1
}

type releaseBoundaryBackend struct {
	fakeBackend
	manager       *servesettings.Manager
	inBoundary    bool
	releaseInside bool
	released      int
	result        Result
}

func (b *releaseBoundaryBackend) WithSettingsStep(ctx context.Context, run func(context.Context, *servesettings.Snapshot)) {
	b.inBoundary = true
	defer func() { b.inBoundary = false }()
	run(ctx, b.manager.Snapshot())
}

func (b *releaseBoundaryBackend) DecodeBatch(ctx context.Context, states []*State) []Result {
	if wave, ok := WaveFromContext(ctx); !ok || wave.Phase != "decode" || len(wave.RequestIDs) != len(states) {
		return nil
	}
	out := make([]Result, len(states))
	for i := range out {
		out[i] = b.result
	}
	return out
}

func (b *releaseBoundaryBackend) Release(*State) {
	b.releaseInside = b.releaseInside || b.inBoundary
	b.released++
}

// Real device backends acquire their step mutex in both WithSettingsStep and
// Release. A completion inside the callback would therefore deadlock.
func TestSettingsReleaseAfterBoundary(t *testing.T) {
	for _, tt := range []struct {
		name   string
		result Result
		cancel bool
	}{
		{name: "complete", result: Result{Token: Token{ID: 1}, Done: true}},
		{name: "backend error", result: Result{Err: fmt.Errorf("device error")}},
		{name: "canceled", cancel: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			manager := newSettingsManager(t)
			backend := &releaseBoundaryBackend{manager: manager, result: tt.result}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			if tt.cancel {
				cancel()
			}
			seq := &sequence{
				ctx: ctx, cancel: cancel, state: State{ID: "request", Limit: 2},
				tokens: make(chan Token, 2), done: make(chan error, 1), lastAt: time.Now(),
			}
			s := &Scheduler{
				cfg: Config{Settings: manager, MaxActive: 1, MaxBatch: 1}, backend: backend,
				workCtx: context.Background(), metrics: Metrics{BatchSizes: make(map[int]uint64)},
				live: map[*sequence]struct{}{seq: {}}, admission: make(chan struct{}, 1),
			}
			s.admission <- struct{}{}
			if rest := s.decodeStep([]*sequence{seq}, s.stepSettings()); len(rest) != 0 {
				t.Fatalf("active requests %d, want 0", len(rest))
			}
			if backend.releaseInside || backend.released != 1 {
				t.Fatalf("release inside boundary=%v, calls=%d", backend.releaseInside, backend.released)
			}
			<-seq.done
			if got := s.Metrics(); got.Completed+got.Canceled+got.Failed != 1 {
				t.Fatalf("completion published before terminal metrics: %+v", got)
			}
		})
	}
}

type metadataDetokBackend struct{ fakeBackend }

func (*metadataDetokBackend) Prefill(_ context.Context, state *State) (Token, error) {
	state.KV = new(int)
	return Token{ID: 1, StepID: 11, AdmissionStepID: 11, SettingsGeneration: 3}, nil
}

func (*metadataDetokBackend) DecodeBatch(_ context.Context, states []*State) []Result {
	out := make([]Result, len(states))
	for i, state := range states {
		out[i].Token = Token{ID: state.Current + 1, StepID: uint64(11 + state.Generated), AdmissionStepID: 11, SettingsGeneration: 4}
	}
	return out
}

func (*metadataDetokBackend) Detokenize(id int32) (string, error) {
	return string(rune('a' + id - 1)), nil
}

func TestSettingsTokenMetadataSurvivesDetokenization(t *testing.T) {
	s := newTestScheduler(t, &metadataDetokBackend{}, Config{MaxActive: 1, TokenBuffer: 4})
	response, err := s.Submit(context.Background(), Request{ID: "request", MaxTokens: 3})
	if err != nil {
		t.Fatal(err)
	}
	tokens, err := collect(t, response)
	if err != nil || len(tokens) != 3 {
		t.Fatalf("tokens=%v, err=%v", tokens, err)
	}
	for i, token := range tokens {
		generation := uint64(4)
		if i == 0 {
			generation = 3
		}
		if token.StepID != uint64(11+i) || token.AdmissionStepID != 11 || token.SettingsGeneration != generation || token.Text != string(rune('a'+i)) {
			t.Fatalf("token %d metadata changed: %+v", i, token)
		}
	}
}
