//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
)

// serveFlightOptions is the typed seam for lane63's live Tracing resource.
// Defaults remain off; Dir opts in at startup. Live changes require draining the
// old recorder before replacing its immutable retention and sampling policy.
type serveFlightOptions struct {
	ignoreErrors              bool
	eventBudget               int
	TestDelayStep             uint64
	TestDelay                 time.Duration
	Dir                       string
	Ring, MaxBytes, PerMinute int
	// SampleEvery captures one healthy request in SampleEvery as a
	// baseline bundle. Zero, the default, captures none, so -flight-dir
	// holds only tail bundles unless a caller opts in.
	SampleEvery                          uint64
	StepThreshold, TTFTTarget, ITLTarget time.Duration
	// Reproducers keeps a standalone reproducer of each step at or over
	// StepThreshold, at most PerMinute a minute, under Dir/reproducers.
	// ReproducerKV is how it keeps the KV state the step read:
	// "prefill" (the default) records prefix tokens to rebuild it, and
	// "pages" copies it.
	Reproducers  bool
	ReproducerKV string
}

func (o serveFlightOptions) withDefaults() serveFlightOptions {
	if o.Ring == 0 {
		o.Ring = 4
	}
	if o.MaxBytes == 0 {
		o.MaxBytes = 128 << 20
	}
	if o.PerMinute == 0 {
		o.PerMinute = 2
	}
	if o.StepThreshold == 0 {
		o.StepThreshold = 50 * time.Millisecond
	}
	if o.TTFTTarget == 0 {
		o.TTFTTarget = 500 * time.Millisecond
	}
	if o.ITLTarget == 0 {
		o.ITLTarget = 50 * time.Millisecond
	}
	if o.ReproducerKV == "" {
		o.ReproducerKV = cudaflightrecorder.KVPrefill
	}
	return o
}
func (o serveFlightOptions) validate() error {
	if (o.TestDelayStep == 0) != (o.TestDelay == 0) || o.TestDelay < 0 || o.TestDelay > time.Second || o.Dir == "" || o.Ring < 2 || o.Ring > 64 || o.MaxBytes < 4096 || o.MaxBytes > 1<<30 || o.PerMinute < 1 || o.PerMinute > 60 || o.StepThreshold < 0 || o.TTFTTarget < 0 || o.ITLTarget < 0 || o.Reproducers && (o.StepThreshold == 0 || o.ReproducerKV != cudaflightrecorder.KVPrefill && o.ReproducerKV != cudaflightrecorder.KVPages) {
		return errors.New("serve flight recorder: invalid configuration")
	}
	return nil
}

// budgets returns the escalation budgets of the recorder's coordinator.
func (o serveFlightOptions) budgets() cudaflightrecorder.Budgets {
	b := cudaflightrecorder.DefaultBudgets()
	b.HysteresisCount = 1
	b.MaxRetainedBytes = int64(o.MaxBytes) + 2<<20
	b.MaxTenantCapturesPerHour = o.PerMinute * 60
	return b
}

// tailConfig returns the tail recorder policy for a ring of n device
// buffers. The caller supplies EncodeSnapshot.
func (o serveFlightOptions) tailConfig(n int) cudaflightrecorder.TailConfig {
	return cudaflightrecorder.TailConfig{MaxSteps: n + 1, MaxBytes: o.MaxBytes, Predecessors: n, SnapshotsPerMinute: o.PerMinute, StepThreshold: o.StepThreshold, TTFTTarget: o.TTFTTarget, ITLTarget: o.ITLTarget, SampleEvery: o.SampleEvery, TenantID: "llama-serve"}
}

// serveFlightRecorder joins scheduler completion to asynchronous drain completion.
// plan must precede GPU launch; record must copy raw data before slot release.
// The request and step bounds also bound pending completion metadata. It never
// claims an absent or overwritten device buffer was captured.
type serveFlightRecorder struct {
	ignoreErrors          bool
	delay                 *serveFlightDelay
	cleanup               func() error
	stopManual            func()
	latest                uint64
	suppressed            uint64
	captureSuppressed     uint64
	mu                    sync.Mutex
	tail                  *cudaflightrecorder.TailRecorder
	requests              map[string]*serveFlightRequest
	maxRequests, maxSteps int
	ready                 chan *serveFlightRequest
	done                  chan struct{}
	report                func(error)
}
type serveFlightRequest struct {
	reason      string
	id          string
	ids         []uint64
	pending     int
	lost        uint64
	observation *continuousbatch.RequestObservation
}

func newServeFlightRecorder(tail *cudaflightrecorder.TailRecorder, maxRequests, maxSteps int, report func(error)) (*serveFlightRecorder, error) {
	if tail == nil || maxRequests <= 0 || maxSteps <= 0 || report == nil {
		return nil, errors.New("serve flight recorder: invalid configuration")
	}
	f := &serveFlightRecorder{tail: tail, requests: make(map[string]*serveFlightRequest), maxRequests: maxRequests, maxSteps: maxSteps, ready: make(chan *serveFlightRequest, maxRequests), done: make(chan struct{}), report: report}
	go f.run()
	return f, nil
}

// plan registers every batch member, including requests without trace headers.
// Caller must record or abandon every successfully planned step, even on failure.
func (f *serveFlightRecorder) plan(id uint64, requestIDs []string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.latest = id
	seen := make(map[string]bool, len(requestIDs))
	missing := 0
	for _, rid := range requestIDs {
		if rid == "" || seen[rid] {
			return errors.New("serve flight recorder: invalid batch membership")
		}
		seen[rid] = true
		if f.requests[rid] == nil {
			missing++
		}
	}
	if len(f.requests)+missing > f.maxRequests {
		return errors.New("serve flight recorder: request metadata capacity exceeded")
	}
	for _, rid := range requestIDs {
		r := f.requests[rid]
		if r == nil {
			r = &serveFlightRequest{id: rid}
			f.requests[rid] = r
		}
		if len(r.ids) == f.maxSteps {
			r.lost = r.ids[0]
			copy(r.ids, r.ids[1:])
			r.ids = r.ids[:len(r.ids)-1]
		}
		r.ids = append(r.ids, id)
		r.pending++
	}
	return nil
}

// record owns the input bytes before returning; callers may then reuse the slot.
func (f *serveFlightRecorder) record(ctx context.Context, step cudaflightrecorder.TailStep, tracked bool) error {
	fired, err := f.tail.Record(step)
	if fired {
		f.mu.Lock()
		f.enqueueLocked(&serveFlightRequest{reason: "step_latency", ids: []uint64{step.ID}})
		f.mu.Unlock()
	}
	if tracked {
		f.drained(step.RequestIDs)
	}
	return err
}

// abandon closes pending drain ownership without inventing a captured step.
func (f *serveFlightRecorder) abandon(requestIDs []string) { f.drained(requestIDs) }
func (f *serveFlightRecorder) drained(requestIDs []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, id := range requestIDs {
		r := f.requests[id]
		if r == nil {
			continue
		}
		r.pending--
		if r.pending == 0 && r.observation != nil {
			f.enqueueLocked(r)
			delete(f.requests, id)
		}
	}
}

// observe is installed as continuousbatch.Config.ObserveRequest. It queues a
// completion only after every planned device copy has completed or failed.
func (f *serveFlightRecorder) observe(o continuousbatch.RequestObservation) {
	f.mu.Lock()
	defer f.mu.Unlock()
	r := f.requests[o.ID]
	if r == nil {
		f.report(errors.New("serve flight recorder: completed request has no retained step links"))
		return
	}
	r.observation = &o
	if r.pending == 0 {
		f.enqueueLocked(r)
		delete(f.requests, o.ID)
	}
}

// enqueueLocked suppresses overload explicitly; it never stalls device drains.
func (f *serveFlightRecorder) enqueueLocked(r *serveFlightRequest) {
	select {
	case f.ready <- r:
	default:
		f.captureSuppressed++
		f.report(errors.New("serve flight recorder: capture queue capacity exceeded"))
	}
}

func (f *serveFlightRecorder) run() {
	defer close(f.done)
	for r := range f.ready {
		if r.reason != "" {
			if _, err := f.tail.Trigger(context.Background(), r.reason, r.ids); err != nil {
				f.report(err)
			}
			continue
		}
		ids := r.ids
		if r.lost != 0 {
			ids = append(append([]uint64(nil), ids...), r.lost, 0)
		}
		o := r.observation
		_, err := f.tail.Complete(context.Background(), r.id, ids, o.TTFT, o.MaxITL, o.Err != nil && !f.ignoreErrors)
		if err != nil {
			f.report(err)
		}
	}
}

// close follows scheduler shutdown and device-drain completion. Pending entries
// are a failure receipt, not a successful capture. No other method may run after.
func (f *serveFlightRecorder) close() error {
	if f.stopManual != nil {
		f.stopManual()
	}
	f.mu.Lock()
	pending := len(f.requests)
	suppressed := f.suppressed
	captureSuppressed := f.captureSuppressed
	close(f.ready)
	f.mu.Unlock()
	<-f.done
	if suppressed > 0 {
		f.report(fmt.Errorf("ring suppressed %d steps", suppressed))
	}
	if captureSuppressed > 0 {
		f.report(fmt.Errorf("capture queue suppressed %d decisions", captureSuppressed))
	}
	var err error
	if f.cleanup != nil {
		err = f.cleanup()
	}
	if pending != 0 {
		f.report(errors.New("serve flight recorder: undrained requests at shutdown"))
		return errors.Join(err, errors.New("serve flight recorder: undrained requests at shutdown"))
	}
	return err
}
