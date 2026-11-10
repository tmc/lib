//go:build !tpu

package main

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// pdFakeLocal is GPU 1's backend: it prefills its own prompts and decodes
// only sequences whose KV it holds.
type pdFakeLocal struct {
	mu       sync.Mutex
	prefills []string
	released []any
}

func (b *pdFakeLocal) StartPrefill(requests []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	for i, req := range requests {
		b.mu.Lock()
		b.prefills = append(b.prefills, req.State.ID)
		b.mu.Unlock()
		req.State.KV = "local"
		report(i, continuousbatch.Result{Token: continuousbatch.Token{ID: 7}})
	}
}

func (b *pdFakeLocal) Prefill(ctx context.Context, st *continuousbatch.State) (continuousbatch.Token, error) {
	return continuousbatch.Token{}, errors.New("unused")
}

func (b *pdFakeLocal) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(states))
	for i, st := range states {
		if st.KV != "local" {
			results[i].Err = errors.New("decode of a sequence local does not hold")
		}
	}
	return results
}

func (b *pdFakeLocal) Release(st *continuousbatch.State) {
	b.mu.Lock()
	b.released = append(b.released, st.KV)
	b.mu.Unlock()
}

func (b *pdFakeLocal) Detokenize(int32) (string, error) { return "", nil }
func (b *pdFakeLocal) AsyncDetokenize() bool            { return true }

// pdFakeRemote is GPU 0 as a prefiller: it reports from another goroutine,
// as a serve step does.
type pdFakeRemote struct {
	prefills []string
	fail     bool
}

func (b *pdFakeRemote) StartPrefill(requests []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	for _, req := range requests {
		b.prefills = append(b.prefills, req.State.ID)
	}
	go func() {
		for i, req := range requests {
			if b.fail {
				report(i, continuousbatch.Result{Err: errors.New("prefill step failed")})
				continue
			}
			req.State.KV = "remote"
			req.State.Position = 5
			report(i, continuousbatch.Result{Token: continuousbatch.Token{ID: 9}})
		}
	}()
}

func TestServePDHandoff(t *testing.T) {
	for _, tt := range []struct {
		name         string
		split        bool
		remoteFail   bool
		moveErr      error
		wantKV       any
		wantErr      bool
		wantLocal    int
		wantRemote   int
		wantMoves    int
		wantTransfer int
	}{
		{name: "local prefill when not split", wantKV: "local", wantLocal: 1},
		{name: "split moves the prefill", split: true, wantKV: "local", wantRemote: 1, wantMoves: 1, wantTransfer: 1},
		{name: "failed move fails the request", split: true, moveErr: errors.New("copy failed"), wantKV: nil, wantErr: true, wantRemote: 1, wantMoves: 1},
		{name: "failed prefill moves nothing", split: true, remoteFail: true, wantKV: nil, wantErr: true, wantRemote: 1},
	} {
		t.Run(tt.name, func(t *testing.T) {
			local, remote := &pdFakeLocal{}, &pdFakeRemote{fail: tt.remoteFail}
			stats := &servePDStats{}
			moves := 0
			h := &servePDHandoff{local: local, remote: remote, stats: stats, move: func(st *continuousbatch.State) (servePDTransfer, error) {
				moves++
				if st.KV != "remote" || st.Position != 5 {
					t.Errorf("move of KV %v at position %d, want a finished remote prefill", st.KV, st.Position)
				}
				if tt.moveErr != nil {
					st.KV = nil
					return servePDTransfer{}, tt.moveErr
				}
				st.KV = "local"
				now := time.Now()
				return servePDTransfer{RequestID: st.ID, Bytes: 5 << 15, Start: now, End: now.Add(time.Millisecond)}, nil
			}}
			h.setSplit(tt.split)
			st := &continuousbatch.State{ID: "r"}
			_, err := h.Prefill(context.Background(), st)
			if (err != nil) != tt.wantErr {
				t.Fatalf("Prefill error %v, want error %v", err, tt.wantErr)
			}
			if st.KV != tt.wantKV {
				t.Errorf("state KV %v, want %v", st.KV, tt.wantKV)
			}
			if len(local.prefills) != tt.wantLocal || len(remote.prefills) != tt.wantRemote || moves != tt.wantMoves {
				t.Errorf("local %d remote %d moves %d, want %d %d %d", len(local.prefills), len(remote.prefills), moves, tt.wantLocal, tt.wantRemote, tt.wantMoves)
			}
			if got := stats.summary().Transfers; got != tt.wantTransfer {
				t.Errorf("%d transfers recorded, want %d", got, tt.wantTransfer)
			}
			if h.inflight() != 0 {
				t.Errorf("%d hand-offs in flight after the report, want 0", h.inflight())
			}
			if err == nil {
				if r := h.DecodeBatch(context.Background(), []*continuousbatch.State{st}); r[0].Err != nil {
					t.Errorf("decode after prefill: %v", r[0].Err)
				}
			}
		})
	}
}

type pdFakeEngine struct {
	mu        sync.Mutex
	submitted []string
	load      continuousbatch.Load
	closed    bool
}

func (e *pdFakeEngine) Submit(_ context.Context, req continuousbatch.Request) (*continuousbatch.Response, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.submitted = append(e.submitted, req.ID)
	return &continuousbatch.Response{}, nil
}

func (e *pdFakeEngine) Load() continuousbatch.Load {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.load
}

func (e *pdFakeEngine) Close() error { e.closed = true; return nil }

type pdFakeSwitch struct {
	split   bool
	pending int
}

func (s *pdFakeSwitch) setSplit(on bool) { s.split = on }
func (s *pdFakeSwitch) inflight() int    { return s.pending }

func newTestPDRouter(t *testing.T, mode string) (*servePDRouter, [2]*pdFakeEngine, *pdFakeSwitch) {
	t.Helper()
	r, err := newServePDRouter(mode, &servePDStats{})
	if err != nil {
		t.Fatal(err)
	}
	e := [2]*pdFakeEngine{{}, {}}
	sw := &pdFakeSwitch{}
	r.run([2]servePDEngine{e[0], e[1]}, sw, time.Hour)
	t.Cleanup(func() { r.Close() })
	return r, e, sw
}

func submitN(t *testing.T, r *servePDRouter, ids ...string) {
	t.Helper()
	for _, id := range ids {
		if _, err := r.Submit(context.Background(), continuousbatch.Request{ID: id, MaxTokens: 1}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestServePDRouterMixed2Balances(t *testing.T) {
	r, e, sw := newTestPDRouter(t, "mixed2")
	if sw.split {
		t.Fatal("mixed2 started with the hand-off on")
	}
	submitN(t, r, "a", "b", "c", "d")
	if got := [2]int{len(e[0].submitted), len(e[1].submitted)}; got != [2]int{2, 2} {
		t.Fatalf("requests per engine %v, want [2 2]", got)
	}
	// Two of engine 0's finish: the next two go to it.
	r.observer(0)(continuousbatch.RequestObservation{})
	r.observer(0)(continuousbatch.RequestObservation{})
	submitN(t, r, "e", "f")
	if got := e[0].submitted; len(got) != 4 {
		t.Fatalf("engine 0 has %v, want e and f added", got)
	}
}

func TestServePDRouterSplitSendsAllToDecodeGPU(t *testing.T) {
	r, e, sw := newTestPDRouter(t, "split")
	if !sw.split {
		t.Fatal("split started with the hand-off off")
	}
	submitN(t, r, "a", "b", "c")
	if len(e[0].submitted) != 0 || len(e[1].submitted) != 3 {
		t.Fatalf("engine 0 %v engine 1 %v, want all on engine 1", e[0].submitted, e[1].submitted)
	}
	if s := r.summary(); s.Role != "prefill" || s.RoleChanges != 0 {
		t.Fatalf("summary %+v, want GPU 0 prefilling and no role changes", s)
	}
}

// TestServePDRouterRoleChangesDrain walks the dynamic mode's two changes
// and checks that each waits for its drain before taking effect.
func TestServePDRouterRoleChangesDrain(t *testing.T) {
	r, e, sw := newTestPDRouter(t, "dynamic")
	submitN(t, r, "a", "b") // one per engine
	submitN(t, r, "c")      // engine 0
	t0 := r.start.Add(3 * time.Second)

	r.advance(servePDPrefill, t0)
	if r.role != servePDMixed || sw.split {
		t.Fatalf("role %v split %v while GPU 0 holds 2 requests, want mixed and no hand-off", r.role, sw.split)
	}
	// One of GPU 0's finishes: it now has no more outstanding than GPU 1,
	// yet a draining GPU 0 takes nothing new.
	r.observer(0)(continuousbatch.RequestObservation{})
	submitN(t, r, "d")
	if len(e[0].submitted) != 2 {
		t.Fatalf("draining GPU 0 took a new request: %v", e[0].submitted)
	}
	r.advance(servePDPrefill, t0.Add(time.Second))
	if r.role != servePDMixed {
		t.Fatal("role changed with a request still on GPU 0")
	}
	r.observer(0)(continuousbatch.RequestObservation{})
	r.advance(servePDPrefill, t0.Add(2*time.Second))
	if r.role != servePDPrefill || !sw.split {
		t.Fatalf("role %v split %v after the drain, want prefill and the hand-off on", r.role, sw.split)
	}

	sw.pending = 1
	r.advance(servePDMixed, t0.Add(3*time.Second))
	if sw.split {
		t.Fatal("hand-off still on after the change to mixed began")
	}
	if r.role != servePDPrefill {
		t.Fatal("role changed to mixed with a hand-off in flight")
	}
	submitN(t, r, "e")
	if len(e[0].submitted) != 2 {
		t.Fatalf("GPU 0 took a request before its hand-offs finished: %v", e[0].submitted)
	}
	sw.pending = 0
	r.advance(servePDMixed, t0.Add(4*time.Second))
	if r.role != servePDMixed {
		t.Fatal("role did not return to mixed after the hand-offs finished")
	}
	s := r.summary()
	if s.RoleChanges != 2 || len(s.RoleChangeDrainMS) != 2 || s.RoleChangeDrainMS[0] != 2000 || s.RoleChangeDrainMS[1] != 1000 {
		t.Fatalf("summary %+v, want 2 changes draining 2000 and 1000 ms", s)
	}
	if c := r.stats.changes; c[0].Drained != 2 || c[1].Drained != 1 {
		t.Fatalf("drained %d and %d, want 2 and 1", c[0].Drained, c[1].Drained)
	}
}

// TestServePDRouterControlFollowsPolicy checks that the controller maps the
// engines' load through the pdsim reactive node policy.
func TestServePDRouterControlFollowsPolicy(t *testing.T) {
	r, e, _ := newTestPDRouter(t, "dynamic")
	now := r.start.Add(10 * time.Second)
	e[0].load = continuousbatch.Load{Queued: 3, Prefilling: 1}
	e[1].load = continuousbatch.Load{Queued: 3, Prefilling: 1, Active: 12}
	r.control(now)
	if r.target != servePDPrefill {
		t.Fatalf("target %v with 8 queued prompts, want prefill", r.target)
	}
	if r.role != servePDPrefill {
		t.Fatalf("role %v with GPU 0 idle, want the change to complete at once", r.role)
	}
	e[0].load, e[1].load = continuousbatch.Load{}, continuousbatch.Load{Active: 2}
	r.control(now.Add(time.Second))
	if r.target != servePDPrefill {
		t.Fatal("role changed back before the policy's minimum reconfiguration interval")
	}
	r.control(now.Add(10 * time.Second))
	if r.role != servePDMixed {
		t.Fatalf("role %v with nothing queued, want mixed", r.role)
	}
}

func TestServePDStatsPercentiles(t *testing.T) {
	var s servePDStats
	base := time.Unix(0, 0)
	for i := 100; i >= 1; i-- {
		s.addTransfer(servePDTransfer{Bytes: 1, Start: base, End: base.Add(time.Duration(i) * time.Millisecond)})
	}
	got := s.summary()
	if got.Transfers != 100 || got.TransferBytes != 100 || got.TransferP50MS != 50 || got.TransferP99MS != 99 || got.TransferMaxMS != 100 {
		t.Fatalf("summary %+v, want 100 transfers, p50 50 ms, p99 99 ms, max 100 ms", got)
	}
	s.reset()
	if got := s.summary(); got.Transfers != 0 || got.TransferP99MS != 0 {
		t.Fatalf("after reset %+v", got)
	}
}

func TestValidatePDSettings(t *testing.T) {
	for _, tt := range []struct {
		name    string
		set     map[string]any
		wantErr bool
	}{
		{"off ignores the rest", map[string]any{"serve.pd_roles": "off", "serve.tensor_parallel": 2}, false},
		{"split", map[string]any{"serve.pd_roles": "split"}, false},
		{"prefix cache", map[string]any{"serve.pd_roles": "dynamic", "serve.prefix_cache": true}, false},
		{"tensor parallel", map[string]any{"serve.pd_roles": "split", "serve.tensor_parallel": 2}, true},
		{"fp8 weights", map[string]any{"serve.pd_roles": "split", "serve.weight_dtype": "fp8"}, true},
		{"spec ngram", map[string]any{"serve.pd_roles": "split", "serve.spec_ngram": 2}, true},
		{"step log", map[string]any{"serve.pd_roles": "mixed2", "serve.step_log_path": "steps.jsonl"}, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			m, err := servesettings.New(servesettings.Options{Bootstrap: tt.set})
			if err != nil {
				t.Fatal(err)
			}
			if err := validatePDSettings(m.Snapshot()); (err != nil) != tt.wantErr {
				t.Fatalf("validatePDSettings: %v, want error %v", err, tt.wantErr)
			}
		})
	}
}
