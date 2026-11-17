//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdsim"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// Two-GPU prefill/decode roles (serve.pd_roles).
//
// GPU 0 and GPU 1 each run an engine with its own scheduler. GPU 1's
// backend is a servePDHandoff: while split, it prefills its prompts on
// GPU 0, copies each finished prompt's KV cache to a slot of its own, and
// decodes there, so its decode steps carry no prompt rows. The router
// assigns requests:
//
//   - mixed2: both engines prefill and decode their own requests; each
//     request goes to the engine with fewer outstanding.
//   - split: every request goes to GPU 1, which prefills on GPU 0.
//   - dynamic: a pdsim node-level policy picks GPU 0's role. A change
//     drains first: to split, GPU 0's own requests finish before the
//     hand-off starts; to mixed, the hand-offs in flight finish before
//     GPU 0 takes requests again.
//
// serve.pd_roles is off by default, and nothing turns it on. On two L4s
// with Llama 3.2 1B (lane 55 L4 closeout, 2026-11-10, report.md under
// 20261110-lane-55-l4), against mixed2, split lowered ITL p99 in all 8
// workload and concurrency cells but raised TTFT p99 in all 8 and lowered
// throughput in 7 (27-35% at 128 concurrent requests); dynamic was worse
// on throughput and TTFT p99 in all 8. Split trades throughput and TTFT
// for steadier decode latency; it is not an overall improvement.

// continuousSubmitter is what the server needs of its continuous
// scheduler: one scheduler, or the two-GPU router over two.
type continuousSubmitter interface {
	Submit(context.Context, continuousbatch.Request) (*continuousbatch.Response, error)
	Close() error
}

// servePDRole is GPU 0's role.
type servePDRole uint8

const (
	servePDMixed   servePDRole = iota // GPU 0 serves its own requests
	servePDPrefill                    // GPU 0 prefills GPU 1's prompts
)

func (r servePDRole) String() string {
	if r == servePDPrefill {
		return "prefill"
	}
	return "mixed"
}

// servePDEnabled reports whether s asks for two-GPU roles.
func servePDEnabled(s *servesettings.Snapshot) bool {
	return s != nil && s.Model.PDRoles != "" && s.Model.PDRoles != "off"
}

// validatePDSettings rejects settings the two-GPU roles do not support.
// The hand-off copies the dense bfloat16 serve-step KV cache and nothing
// else, and each engine has its own step, so per-step logs and traces
// would need one destination per engine.
func validatePDSettings(s *servesettings.Snapshot) error {
	if !servePDEnabled(s) {
		return nil
	}
	t, err := s.Tracing.Resolve()
	if err != nil {
		return err
	}
	switch {
	case s.Model.TensorParallel > 1:
		return errors.New("serve.pd_roles: tensor_parallel=2 already uses both GPUs")
	case s.Model.WeightDType != "bf16":
		return errors.New("serve.pd_roles: replicating the model to GPU 1 requires bfloat16 weights")
	case s.Model.PagedKV || s.Model.FP8KV:
		return errors.New("serve.pd_roles: the KV hand-off supports only the dense bfloat16 cache")
	case s.Model.SpecNgram > 0:
		return errors.New("serve.pd_roles: speculative history does not move with the KV cache")
	case s.Server.ServeDescriptors:
		return errors.New("serve.pd_roles: serve.descriptors is not supported")
	case t.StepLogPath != "" || t.RequestsEnabled || t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "" || s.Compiler.FlightDir != "":
		return errors.New("serve.pd_roles: step logs and IKET, request and flight tracing are not supported")
	}
	return nil
}

// servePDEngine is one GPU's scheduler as the router drives it.
type servePDEngine interface {
	Submit(context.Context, continuousbatch.Request) (*continuousbatch.Response, error)
	Load() continuousbatch.Load
	Close() error
}

// servePDSwitch turns GPU 1's hand-off on and off.
type servePDSwitch interface {
	setSplit(bool)
	// inflight counts prompts prefilling on GPU 0 not yet handed off.
	inflight() int
}

// servePDLocal is GPU 1's own backend.
type servePDLocal interface {
	continuousbatch.Backend
	continuousbatch.PrefillStreamer
	continuousbatch.Detokenizer
	AsyncDetokenize() bool
}

// servePDHandoff is GPU 1's backend. While split it prefills on remote and
// moves each finished prompt to local; otherwise local prefills its own.
type servePDHandoff struct {
	local  servePDLocal
	remote continuousbatch.PrefillStreamer
	// move makes state, prefilled on remote, a sequence of local. On
	// error it releases state's remote slot and leaves state.KV nil.
	move  func(*continuousbatch.State) (servePDTransfer, error)
	stats *servePDStats

	split   atomic.Bool
	pending atomic.Int64
}

func (h *servePDHandoff) setSplit(on bool) { h.split.Store(on) }
func (h *servePDHandoff) inflight() int    { return int(h.pending.Load()) }

func (h *servePDHandoff) StartPrefill(requests []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	if !h.split.Load() {
		h.local.StartPrefill(requests, report)
		return
	}
	h.pending.Add(int64(len(requests)))
	h.remote.StartPrefill(requests, func(i int, r continuousbatch.Result) {
		defer h.pending.Add(-1)
		if r.Err == nil {
			tr, err := h.move(requests[i].State)
			if err != nil {
				r = continuousbatch.Result{Err: fmt.Errorf("kv handoff: %w", err)}
			} else {
				h.stats.addTransfer(tr)
			}
		}
		report(i, r)
	})
}

func (h *servePDHandoff) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	done := make(chan continuousbatch.Result, 1)
	h.StartPrefill([]continuousbatch.PrefillRequest{{Context: ctx, State: state}}, func(_ int, r continuousbatch.Result) { done <- r })
	r := <-done
	return r.Token, r.Err
}

func (h *servePDHandoff) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	return h.local.DecodeBatch(ctx, states)
}

func (h *servePDHandoff) Release(state *continuousbatch.State) { h.local.Release(state) }

func (h *servePDHandoff) Detokenize(id int32) (string, error) { return h.local.Detokenize(id) }

func (h *servePDHandoff) AsyncDetokenize() bool { return h.local.AsyncDetokenize() }

// servePDTransfer is one KV hand-off, timed by the host wall clock from
// the first copy's issue to the copy stream's completion.
type servePDTransfer struct {
	RequestID string
	Src, Dst  int
	Positions int
	Bytes     int
	Start     time.Time
	End       time.Time
}

// servePDRoleChange is one completed change of GPU 0's role. Its cost is
// the drain: from the decision to the moment the new role took effect.
type servePDRoleChange struct {
	From, To servePDRole
	Start    time.Time
	End      time.Time
	// Drained counts the requests (to prefill) or hand-offs (to mixed)
	// the change waited for.
	Drained int
}

// servePDStats records hand-offs and role changes since the last reset.
type servePDStats struct {
	mu        sync.Mutex
	transfers []servePDTransfer
	changes   []servePDRoleChange
}

func (s *servePDStats) addTransfer(t servePDTransfer) {
	s.mu.Lock()
	s.transfers = append(s.transfers, t)
	s.mu.Unlock()
}

func (s *servePDStats) addChange(c servePDRoleChange) {
	s.mu.Lock()
	s.changes = append(s.changes, c)
	s.mu.Unlock()
}

func (s *servePDStats) reset() {
	s.mu.Lock()
	s.transfers, s.changes = nil, nil
	s.mu.Unlock()
}

// servePDSummary is what /api/runtime/pd reports.
type servePDSummary struct {
	Mode              string    `json:"mode"`
	Role              string    `json:"gpu0_role"`
	Transfers         int       `json:"transfers"`
	TransferBytes     int64     `json:"transfer_bytes"`
	TransferP50MS     float64   `json:"transfer_p50_ms"`
	TransferP99MS     float64   `json:"transfer_p99_ms"`
	TransferMaxMS     float64   `json:"transfer_max_ms"`
	RoleChanges       int       `json:"role_changes"`
	RoleChangeDrainMS []float64 `json:"role_change_drain_ms"`
}

func (s *servePDStats) summary() servePDSummary {
	s.mu.Lock()
	defer s.mu.Unlock()
	var sum servePDSummary
	ms := make([]float64, len(s.transfers))
	for i, t := range s.transfers {
		ms[i] = float64(t.End.Sub(t.Start).Nanoseconds()) / 1e6
		sum.TransferBytes += int64(t.Bytes)
	}
	slices.Sort(ms)
	sum.Transfers = len(ms)
	sum.TransferP50MS, sum.TransferP99MS = nearestRank(ms, 0.50), nearestRank(ms, 0.99)
	if len(ms) > 0 {
		sum.TransferMaxMS = ms[len(ms)-1]
	}
	sum.RoleChanges = len(s.changes)
	sum.RoleChangeDrainMS = make([]float64, len(s.changes))
	for i, c := range s.changes {
		sum.RoleChangeDrainMS[i] = float64(c.End.Sub(c.Start).Nanoseconds()) / 1e6
	}
	return sum
}

// nearestRank returns the q quantile of sorted by the nearest-rank method.
func nearestRank(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(math.Ceil(float64(len(sorted))*q)) - 1
	return sorted[min(max(i, 0), len(sorted)-1)]
}

// servePDRouter assigns requests to the two engines and, for the dynamic
// mode, runs the role controller.
type servePDRouter struct {
	mode    string
	engines [2]servePDEngine
	handoff servePDSwitch
	stats   *servePDStats
	// policy and minWait drive the dynamic mode.
	policy  pdsim.Policy
	minWait time.Duration
	// close releases what the engines do not own, after they close.
	close func() error

	start time.Time
	stop  chan struct{}
	done  chan struct{}

	mu          sync.Mutex
	role        servePDRole
	target      servePDRole // == role unless a change is draining
	changeStart time.Time
	changeWait  int
	lastChange  time.Time
	outstanding [2]int
	closed      bool
}

// newServePDRouter returns a router in mode. Its engines are attached by
// run, after the schedulers that report to its observers exist.
func newServePDRouter(mode string, stats *servePDStats) (*servePDRouter, error) {
	r := &servePDRouter{mode: mode, stats: stats, stop: make(chan struct{}), done: make(chan struct{})}
	switch mode {
	case "mixed2", "dynamic":
	case "split":
		r.role, r.target = servePDPrefill, servePDPrefill
	default:
		return nil, fmt.Errorf("serve.pd_roles: unknown mode %q", mode)
	}
	if mode == "dynamic" {
		// Lane 26 found the reactive and predictive node controllers equal
		// within 0.1% on 2xL4; the reactive one needs no length predictor.
		r.policy = pdsim.NewReactivePolicy()
		r.minWait = pdsim.DurationFromMS(pdsim.DefaultL4Llama1BCostModel().ReconfigMinIntervalMS(pdsim.LevelNode))
	}
	return r, nil
}

// observer returns the request observer for engine i's scheduler.
func (r *servePDRouter) observer(i int) func(continuousbatch.RequestObservation) {
	return func(continuousbatch.RequestObservation) {
		r.mu.Lock()
		r.outstanding[i]--
		r.mu.Unlock()
	}
}

// run attaches the engines and starts the controller for the dynamic mode.
func (r *servePDRouter) run(engines [2]servePDEngine, handoff servePDSwitch, tick time.Duration) {
	r.engines, r.handoff = engines, handoff
	r.start = time.Now()
	r.lastChange = r.start
	handoff.setSplit(r.role == servePDPrefill)
	if r.policy == nil {
		close(r.done)
		return
	}
	go func() {
		defer close(r.done)
		t := time.NewTicker(tick)
		defer t.Stop()
		for {
			select {
			case <-r.stop:
				return
			case now := <-t.C:
				r.control(now)
			}
		}
	}()
}

// control asks the policy for GPU 0's role and advances a change.
func (r *servePDRouter) control(now time.Time) {
	l0, l1 := r.engines[0].Load(), r.engines[1].Load()
	r.mu.Lock()
	alloc := pdsim.Allocation{MixedGPUs: 2}
	if r.role == servePDPrefill {
		alloc = pdsim.Allocation{PrefillGPUs: 1, DecodeGPUs: 1}
	}
	state := pdsim.ClusterState{
		Now:               now.Sub(r.start),
		Level:             pdsim.LevelNode,
		NumGPUs:           2,
		QueuedPrompts:     l0.Queued + l0.Prefilling + l1.Queued + l1.Prefilling,
		ActiveDecodeSeqs:  l0.Active + l1.Active,
		CurrentAllocation: alloc,
		LastReconfigTime:  r.lastChange.Sub(r.start),
		MinReconfigWait:   r.minWait,
	}
	r.mu.Unlock()
	want := servePDMixed
	if r.policy.Decide(state).PrefillGPUs > 0 {
		want = servePDPrefill
	}
	r.advance(want, now)
}

// advance starts a change to want when none is draining, and completes a
// draining change once its drain is done.
func (r *servePDRouter) advance(want servePDRole, now time.Time) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.target == r.role && want != r.role {
		r.target, r.changeStart = want, now
		switch want {
		case servePDMixed:
			// GPU 1 prefills its new prompts itself from now on.
			r.handoff.setSplit(false)
			r.changeWait = r.handoff.inflight()
		case servePDPrefill:
			// Routing sends no new requests to GPU 0 from now on.
			r.changeWait = r.outstanding[0]
		}
	}
	if r.target == r.role {
		return
	}
	switch r.target {
	case servePDMixed:
		if r.handoff.inflight() > 0 {
			return
		}
	case servePDPrefill:
		if r.outstanding[0] > 0 {
			return
		}
		r.handoff.setSplit(true)
	}
	r.stats.addChange(servePDRoleChange{From: r.role, To: r.target, Start: r.changeStart, End: now, Drained: r.changeWait})
	r.role, r.lastChange = r.target, now
}

// pick returns the engine for the next request and counts it outstanding.
func (r *servePDRouter) pick() (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return 0, continuousbatch.ErrClosed
	}
	i := 1
	if r.role == servePDMixed && r.target == servePDMixed && r.outstanding[0] <= r.outstanding[1] {
		i = 0
	}
	r.outstanding[i]++
	return i, nil
}

func (r *servePDRouter) Submit(ctx context.Context, req continuousbatch.Request) (*continuousbatch.Response, error) {
	i, err := r.pick()
	if err != nil {
		return nil, err
	}
	resp, err := r.engines[i].Submit(ctx, req)
	if err != nil {
		r.mu.Lock()
		r.outstanding[i]--
		r.mu.Unlock()
	}
	return resp, err
}

// summary reports the mode, GPU 0's role, and the recorded hand-offs and
// role changes.
func (r *servePDRouter) summary() servePDSummary {
	s := r.stats.summary()
	r.mu.Lock()
	s.Mode, s.Role = r.mode, r.role.String()
	r.mu.Unlock()
	return s
}

// Close stops the controller and closes both engines, GPU 1's first so
// no hand-off is left waiting on GPU 0.
func (r *servePDRouter) Close() error {
	r.mu.Lock()
	if r.closed {
		r.mu.Unlock()
		return nil
	}
	r.closed = true
	r.mu.Unlock()
	close(r.stop)
	if r.handoff != nil {
		<-r.done
	}
	var errs []error
	for _, i := range []int{1, 0} {
		if r.engines[i] != nil {
			errs = append(errs, r.engines[i].Close())
		}
	}
	if r.close != nil {
		errs = append(errs, r.close())
	}
	return errors.Join(errs...)
}

// traceID names the router's trace: one per server start.
func (r *servePDRouter) traceID() string {
	return cudaprof.DeterministicTraceID("llama-infer", "pd_roles", strconv.FormatInt(r.start.UnixNano(), 10))
}

// handleRuntimePD reports the two-GPU roles' hand-offs and role changes
// since the last reset, as JSON or, with format=spans, as cudaotlp spans
// in JSON Lines; POST resets them, as between benchmark runs.
func (s *TelemetryServer) handleRuntimePD(w http.ResponseWriter, r *http.Request) {
	if s.pd == nil {
		http.Error(w, "serve.pd_roles is off", http.StatusNotFound)
		return
	}
	switch r.Method {
	case http.MethodGet:
		if r.URL.Query().Get("format") == "spans" {
			spans, err := s.pd.stats.spans(s.pd.traceID())
			if err != nil {
				http.Error(w, err.Error(), http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "application/jsonl")
			_ = cudaprof.WriteSpansJSONL(w, spans)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(s.pd.summary())
	case http.MethodPost:
		s.pd.stats.reset()
		w.WriteHeader(http.StatusNoContent)
	default:
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
	}
}
