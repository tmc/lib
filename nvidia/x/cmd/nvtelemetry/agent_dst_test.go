package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/budget"
	"github.com/tmc/lib/nvidia/x/obs/telemetry"
)

// agentSim drives an Agent's target lifecycle inside a synctest bubble.
// The sampler and the OTLP endpoints are fakes whose behavior the tape sets,
// so a collector can hang, an export can stall or be rejected, and a target
// build can fail, each at a chosen point between reloads and scrapes.
//
// The agent is not started: Start listens on a socket and installs signal
// handlers, neither of which belongs in a bubble. Init builds and starts the
// first target as Start does, ops call ReloadConfig and Shutdown directly,
// and pollFatal stands in for Start's wait on targetFatalErr.
type agentSim struct {
	a   *Agent
	cfg ParsedConfig // the configuration the next reload applies
	mux *http.ServeMux

	mu       sync.Mutex
	sampler  samplerMode
	endpoint map[string]endpointMode // by signal: "metrics", "logs"
	release  chan struct{}           // closed to free held samplers and requests

	builds     int // target builds attempted
	failBuilds int // upcoming builds that fail
	deliveries []*telemetry.Delivery
	ledger     budget.Ledger

	pending    chan error // result of a reload running on its own goroutine
	lastErr    error      // result of the last completed reload
	buildFails int        // builds that failed during the last reload
	fatal      error      // received from targetFatalErr
	down       bool       // Shutdown has run
	early      bool       // Shutdown reported an incomplete delivery
}

type samplerMode int

const (
	samplerHealthy samplerMode = iota
	samplerHold                // blocks, ignoring cancellation, until released
	samplerFail                // returns an error, which ends the collector
)

type endpointMode int

const (
	endpointOK     endpointMode = iota
	endpointOutage              // 503
	endpointReject              // 400
	endpointStall               // blocks until released or canceled
	endpointHold                // blocks, ignoring cancellation, until released
)

var endpointModes = []endpointMode{endpointOK, endpointOutage, endpointReject, endpointStall, endpointHold}

func (m endpointMode) String() string {
	return [...]string{"ok", "outage", "reject", "stall", "hold"}[m]
}

// The timeouts are pairwise incommensurate, so that two timers rarely fire
// at the same virtual instant: goroutines woken together run in no fixed
// order, and a failing input should replay to the same failure.
const (
	dstInterval = time.Second
	dstDrain    = 2*time.Second + 3*time.Millisecond
	dstRequest  = 500*time.Millisecond + 7*time.Microsecond
	dstBatch    = time.Second + 11*time.Microsecond
	dstClose    = time.Second + 13*time.Microsecond
)

func newAgentSim(t *fuzztape.T) *agentSim {
	s := &agentSim{
		endpoint: map[string]endpointMode{},
		release:  make(chan struct{}),
		cfg: ParsedConfig{
			Interval:          dstInterval,
			MaxAge:            3 * dstInterval,
			ShutdownTimeout:   dstDrain,
			Budget:            10,
			OTLPMetricsConfig: "metrics",
		},
	}
	if t.Bool() {
		s.cfg.OTLPLogsConfig = "logs"
	}
	s.ledger.Balanced(t)
	cfg := s.cfg
	a, err := NewAgent(&cfg, "", io.Discard, io.Discard)
	if err != nil {
		t.Fatalf("NewAgent: %v", err)
	}
	a.ctx, a.cancel = context.WithCancel(context.Background())
	a.samplerFactory = s.newSampler
	a.deliveryFactory = s.newDelivery
	s.a = a
	s.mux = http.NewServeMux()
	a.setupRoutes(s.mux)

	tgt, err := a.buildTarget(a.cfg)
	if err != nil {
		t.Fatalf("buildTarget: %v", err)
	}
	a.setTarget(tgt)
	a.startTarget(tgt)
	// Let the collector take its first sample before the first op, which
	// may change what the sampler does.
	synctest.Wait()
	t.Cleanup(func() { s.finish(t) })
	return s
}

func (s *agentSim) newSampler(cfg *ParsedConfig) (telemetry.Sampler, func(), error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.builds++
	if s.failBuilds > 0 {
		s.failBuilds--
		s.buildFails++
		return nil, nil, errors.New("dst: sampler unavailable")
	}
	name := fmt.Sprintf("sampler#%d", s.builds)
	s.ledger.Acquire(name)
	fake := telemetry.NewFakeSampler(telemetry.DeviceMetadata{UUID: "GPU-dst", Model: "synthetic", Status: telemetry.DeviceStatusOk})
	fake.SetFallback(func(ctx context.Context) ([]telemetry.Reading, error) {
		s.mu.Lock()
		mode, release := s.sampler, s.release
		s.mu.Unlock()
		switch mode {
		case samplerHold:
			<-release
		case samplerFail:
			return nil, errors.New("dst: sampler failed")
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return []telemetry.Reading{{Name: telemetry.MetricPowerUsageMW, Unit: telemetry.UnitMilliwatts, DeviceUUID: "GPU-dst", Evidence: telemetry.EvidenceDerived, Backend: "dst", Value: 30000, TimestampUnix: time.Now().UnixNano()}}, nil
	})
	return fake, func() { s.ledger.Release(name) }, nil
}

func (s *agentSim) newDelivery(path string, logs bool) (*telemetry.Delivery, func(), error) {
	c := telemetry.DeliveryConfig{
		Endpoint:           "http://dst.invalid/v1/" + path,
		Client:             &http.Client{Transport: dstTransport{s, path}},
		MaxQueuedBatches:   2,
		MaxQueuedBytes:     1 << 16,
		MaxBatchBytes:      1 << 15,
		MaxBatchDataPoints: 64,
		MaxResponseBytes:   1 << 10,
		MaxAttempts:        2,
		// A one-nanosecond backoff skips the retry jitter, which draws
		// from the global math/rand source and would make replay depend
		// on it.
		InitialBackoff:  1,
		MaxBackoff:      1,
		BatchTimeout:    dstBatch,
		RequestTimeout:  dstRequest,
		ShutdownTimeout: dstClose,
	}
	newDelivery := telemetry.NewDelivery
	if logs {
		newDelivery = telemetry.NewLogsDelivery
	}
	d, err := newDelivery(c)
	if err != nil {
		return nil, nil, err
	}
	s.mu.Lock()
	s.deliveries = append(s.deliveries, d)
	name := fmt.Sprintf("delivery#%d", len(s.deliveries))
	s.mu.Unlock()
	s.ledger.Acquire(name)
	return d, func() { s.ledger.Release(name) }, nil
}

type dstTransport struct {
	s      *agentSim
	signal string
}

func (tr dstTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	tr.s.mu.Lock()
	mode, release := tr.s.endpoint[tr.signal], tr.s.release
	tr.s.mu.Unlock()
	status := http.StatusOK
	switch mode {
	case endpointOutage:
		status = http.StatusServiceUnavailable
	case endpointReject:
		status = http.StatusBadRequest
	case endpointStall:
		select {
		case <-release:
		case <-req.Context().Done():
			return nil, req.Context().Err()
		}
	case endpointHold:
		<-release
	}
	return &http.Response{StatusCode: status, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(`{}`)), Request: req}, nil
}

// releaseAll frees every held sampler and request.
func (s *agentSim) releaseAll() {
	s.mu.Lock()
	close(s.release)
	s.release = make(chan struct{})
	s.mu.Unlock()
}

// reload applies the next configuration as ReloadConfig does, under ctx.
func (s *agentSim) reload(ctx context.Context, cfg *ParsedConfig) error {
	s.a.mu.Lock()
	defer s.a.mu.Unlock()
	if s.a.shuttingDown.Load() {
		return errors.New("cannot reload: agent is shutting down")
	}
	return s.a.applyReloadLocked(ctx, cfg)
}

// startReload starts a reload on its own goroutine. It applies either a
// new configuration, which replaces the target, or the agent's current one
// again, as a SIGHUP with an unchanged file does: that retries a reload that
// failed and is a no-op otherwise.
func (s *agentSim) startReload(t *fuzztape.T) {
	var cfg ParsedConfig
	if t.IntN(3) == 0 {
		cfg = *s.a.cfg
	} else {
		s.cfg.Budget++
		cfg = s.cfg
	}
	var ctx context.Context = context.Background()
	var cancel context.CancelFunc = func() {}
	if t.Bool() {
		ctx, cancel = context.WithTimeout(ctx, fuzztape.Duration(0, 2*dstDrain)(t.Tape))
	}
	s.mu.Lock()
	s.buildFails = 0
	s.mu.Unlock()
	done := make(chan error, 1)
	go func() {
		defer cancel()
		done <- s.reload(ctx, &cfg)
	}()
	s.pending = done
}

func (s *agentSim) awaitReload() {
	s.lastErr = <-s.pending
	s.pending = nil
}

// pollFatal does what Start does with a fatal target error: it records it
// and shuts the agent down.
func (s *agentSim) pollFatal() {
	select {
	case err := <-s.a.targetFatalErr:
		s.fatal = err
		if s.fatal == nil {
			s.fatal = errors.New("nil fatal error")
		}
	default:
	}
}

func (s *agentSim) shutdown() {
	err := s.a.Shutdown(context.Background())
	s.down = true
	s.early = errors.Is(err, telemetry.ErrDeliveryIncomplete)
}

func (s *agentSim) status(path string) int {
	code, _ := s.get(path)
	return code
}

func (s *agentSim) get(path string) (int, string) {
	w := httptest.NewRecorder()
	s.mux.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
	return w.Code, w.Body.String()
}

// checkHealthz asserts that /healthz reports a missing collector, and only
// that: 503 naming the failure while no target runs, 200 while one does.
func (s *agentSim) checkHealthz(t *fuzztape.T) {
	code, body := s.get("/healthz")
	if s.a.targetRunning() {
		if code != http.StatusOK {
			t.Fatalf("GET /healthz = %d %q with a running target, want 200", code, body)
		}
		return
	}
	if code != http.StatusServiceUnavailable || !strings.HasPrefix(body, "no collector: ") {
		t.Fatalf("GET /healthz = %d %q with the target %s after %v, want 503 no collector", code, body, describeTarget(s.a.target), s.lastErr)
	}
}

func (s *agentSim) live() bool { return !s.down && s.fatal == nil }

// check asserts that the agent is in one of the states its reload contract
// allows. With no reload in flight and no fatal error raised:
//
//   - after a successful reload, the target is running;
//   - after a failed one, the old target is retained (stopping) or retired
//     (nil) while a later reload may still replace it;
//   - but after a failed build, the previous configuration was rolled back
//     and is running, or the failure was raised as fatal.
//
// A running target whose collector has exited without raising a fatal
// error is never allowed: nothing would ever restart it. In every state,
// /healthz must say whether a collector runs.
func (s *agentSim) check(t *fuzztape.T) {
	synctest.Wait()
	s.pollFatal()
	if !s.live() || s.pending != nil {
		return
	}
	s.a.viewMu.Lock()
	tgt := s.a.target
	s.a.viewMu.Unlock()
	s.mu.Lock()
	buildFails := s.buildFails
	s.mu.Unlock()
	s.checkHealthz(t)
	switch {
	case tgt != nil && !tgt.stopping.Load():
		select {
		case <-tgt.collectorDone:
			t.Fatalf("running target's collector exited (%v) and no fatal error was raised", tgt.collectorErr)
		default:
		}
	case s.lastErr == nil:
		t.Fatalf("reload succeeded but target is %s", describeTarget(tgt))
	case buildFails > 0:
		t.Fatalf("reload failed to build a target (%v) and left it %s without raising a fatal error", s.lastErr, describeTarget(tgt))
	}
}

func describeTarget(tgt *runningTarget) string {
	if tgt == nil {
		return "nil"
	}
	return "stopping"
}

// finish checks that the agent converges once every fault clears: a reload
// with the same configuration replaces whatever a failed reload retained,
// and a shutdown then accounts for every delivery exactly once and releases
// every sampler and delivery.
func (s *agentSim) finish(t *fuzztape.T) {
	if s.pending != nil {
		s.releaseAll()
		s.awaitReload()
	}
	s.mu.Lock()
	s.sampler = samplerHealthy
	clear(s.endpoint)
	s.failBuilds = 0
	s.mu.Unlock()
	s.releaseAll()
	synctest.Wait()
	s.pollFatal()
	if s.live() {
		// Retry the applied configuration first, as an unchanged SIGHUP
		// would, then move on to the next one. A reload that reports
		// success must leave a running target.
		var err error
		for _, cfg := range []ParsedConfig{*s.a.cfg, *s.a.cfg, s.cfg, s.cfg} {
			err = s.reload(context.Background(), &cfg)
			synctest.Wait()
			s.pollFatal()
			if s.fatal != nil {
				break
			}
			if err == nil {
				if !s.a.targetRunning() {
					t.Errorf("reload after faults cleared returned nil and left the target %s", describeTarget(s.a.target))
				}
				s.checkHealthz(t)
				break
			}
		}
		if err != nil && s.fatal == nil {
			t.Errorf("reload after faults cleared: %v", err)
		}
	}
	if !s.down {
		s.shutdown()
	}
	synctest.Wait()

	// Each delivery is retired once, with its final counts: a reload
	// retires it only after its worker exits, and so does a shutdown that
	// drained in time. A shutdown that reports an incomplete delivery may
	// have retired the counts a running worker had then, which can only be
	// lower.
	var want telemetry.DeliveryStats
	for _, d := range s.deliveries {
		<-d.Done()
		st := d.Stats()
		want.SucceededBatches += st.SucceededBatches
		want.FailedBatches += st.FailedBatches
		want.DroppedBatches += st.DroppedBatches
	}
	m := s.a.metrics
	for _, c := range []struct {
		name      string
		got, want uint64
	}{
		{"successes", m.retiredDeliverySuccesses.Load(), want.SucceededBatches},
		{"failures", m.retiredDeliveryFailures.Load(), want.FailedBatches},
		{"drops", m.retiredDeliveryDropped.Load(), want.DroppedBatches},
	} {
		if c.got > c.want || !s.early && c.got != c.want {
			t.Errorf("retired delivery %s = %d, deliveries report %d (shutdown incomplete: %v)", c.name, c.got, c.want, s.early)
		}
	}
}

func agentMachine() fuzztape.Machine[*agentSim] {
	return fuzztape.Machine[*agentSim]{
		Name:   "FuzzAgentMachine",
		Bubble: true,
		Stall:  10 * time.Second,
		Init:   newAgentSim,
		Ops: []fuzztape.Op[*agentSim]{
			{Name: "tick", Weight: 3, Apply: func(t *fuzztape.T, s *agentSim) {
				d := fuzztape.Duration(0, 2*dstInterval)(t.Tape)
				t.Logf("tick %v", d)
				time.Sleep(d)
			}},
			{Name: "reload", Weight: 3, When: func(s *agentSim) bool { return s.live() && s.pending == nil },
				Apply: func(t *fuzztape.T, s *agentSim) {
					s.startReload(t)
					s.awaitReload()
					t.Logf("reload: %v", s.lastErr)
				}},
			{Name: "reload-async", When: func(s *agentSim) bool { return s.live() && s.pending == nil },
				Apply: func(t *fuzztape.T, s *agentSim) { s.startReload(t) }},
			{Name: "await", When: func(s *agentSim) bool { return s.pending != nil },
				Apply: func(t *fuzztape.T, s *agentSim) {
					s.awaitReload()
					t.Logf("reload: %v", s.lastErr)
				}},
			{Name: "sampler", When: func(s *agentSim) bool { return s.live() }, Apply: func(t *fuzztape.T, s *agentSim) {
				mode := samplerMode(t.IntN(3))
				t.Logf("sampler mode %d", mode)
				s.mu.Lock()
				s.sampler = mode
				s.mu.Unlock()
			}},
			{Name: "endpoint", When: func(s *agentSim) bool { return s.live() }, Apply: func(t *fuzztape.T, s *agentSim) {
				signal := fuzztape.Pick(t.Tape, []string{"metrics", "logs"})
				mode := fuzztape.Pick(t.Tape, endpointModes)
				t.Logf("endpoint %s %v", signal, mode)
				s.mu.Lock()
				s.endpoint[signal] = mode
				s.mu.Unlock()
			}},
			{Name: "fail-builds", When: func(s *agentSim) bool { return s.live() && s.pending == nil }, Apply: func(t *fuzztape.T, s *agentSim) {
				n := 1 + t.IntN(2)
				t.Logf("fail next %d builds", n)
				s.mu.Lock()
				s.failBuilds = n
				s.mu.Unlock()
			}},
			{Name: "release", Apply: func(t *fuzztape.T, s *agentSim) { s.releaseAll() }},
			{Name: "scrape", Apply: func(t *fuzztape.T, s *agentSim) {
				for _, path := range []string{"/healthz", "/readyz", "/metrics"} {
					if code := s.status(path); code != http.StatusOK && code != http.StatusServiceUnavailable {
						t.Fatalf("GET %s = %d", path, code)
					}
				}
			}},
			{Name: "shutdown", When: func(s *agentSim) bool { return !s.down && s.pending == nil }, Apply: func(t *fuzztape.T, s *agentSim) {
				s.shutdown()
			}},
		},
		Check: func(t *fuzztape.T, s *agentSim) { s.check(t) },
	}
}

func FuzzAgentMachine(f *testing.F) { agentMachine().Fuzz(f) }
func TestAgentMachine(t *testing.T) { agentMachine().Run(t, 300) }
