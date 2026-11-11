package main

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/regime"
	"github.com/tmc/lib/nvidia/x/changeadmission"
)

type fakeRegimeClock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *fakeRegimeClock) now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *fakeRegimeClock) set(t time.Time) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = t
}

func (c *fakeRegimeClock) advance(d time.Duration) time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.t = c.t.Add(d)
	return c.t
}

// regimeHarness is a watcher on a fake clock whose re-extractions block
// until release and then return result.
type regimeHarness struct {
	w       *serveRegimeWatcher
	clock   *fakeRegimeClock
	calls   atomic.Int32
	started chan regime.Features
	release chan changeadmission.Verdict
}

func newRegimeHarness(t *testing.T) *regimeHarness {
	t.Helper()
	h := &regimeHarness{clock: &fakeRegimeClock{t: time.Date(2026, 11, 9, 0, 0, 0, 0, time.UTC)}, started: make(chan regime.Features, 8), release: make(chan changeadmission.Verdict)}
	w, err := newServeRegimeWatcher(func(ctx context.Context, f regime.Features) (changeadmission.Verdict, string) {
		h.calls.Add(1)
		h.started <- f
		select {
		case v := <-h.release:
			return v, "test"
		case <-ctx.Done():
			return changeadmission.Withheld, ctx.Err().Error()
		}
	}, h.clock.now, t.Logf)
	if err != nil {
		t.Fatal(err)
	}
	h.w = w
	t.Cleanup(w.close)
	return h
}

// feed finishes five requests per second for d, each with the given
// prompt and output lengths and a 500ms latency.
func (h *regimeHarness) feed(d time.Duration, prompt, output int) {
	h.feedEvery(200*time.Millisecond, d, prompt, output)
}

// feedEvery finishes one request every gap for d.
func (h *regimeHarness) feedEvery(gap, d time.Duration, prompt, output int) {
	for end := h.clock.now().Add(d); h.clock.now().Before(end); {
		now := h.clock.advance(gap)
		h.w.observe(continuousbatch.RequestObservation{FirstToken: true, SubmittedAt: now.Add(-500 * time.Millisecond), PromptTokens: prompt, Generated: output})
	}
}

func (h *regimeHarness) stats() (regime.Stats, string) { return h.w.stats() }

// wait waits for the background re-extraction to report.
func (h *regimeHarness) wait(t *testing.T, done func(regime.Stats) bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(time.Millisecond) {
		if s, _ := h.stats(); done(s) {
			return
		}
	}
	s, _ := h.stats()
	t.Fatalf("re-extraction did not report: stats %+v", s)
}

func TestServeRegimeNoShift(t *testing.T) {
	h := newRegimeHarness(t)
	h.feed(time.Hour, 300, 100)
	s, cur := h.stats()
	if s.Switches != 0 || s.Reextracts != 0 || s.Fallbacks != 0 || cur != "chat" || h.calls.Load() != 0 {
		t.Errorf("steady chat: stats %+v, current %s, %d re-extractions; want none on chat", s, cur, h.calls.Load())
	}
}

// TestServeRegimeOutsideCalibration checks that load beyond what was
// recorded, in each feature, re-extracts rather than running chat's plan.
func TestServeRegimeOutsideCalibration(t *testing.T) {
	tests := []struct {
		name           string
		gap            time.Duration
		prompt, output int
	}{
		{"long prompt", 200 * time.Millisecond, 4000, 100},
		{"short prompt", 200 * time.Millisecond, 50, 100},
		{"long output", 200 * time.Millisecond, 300, 1000},
		{"fast arrivals", 50 * time.Millisecond, 300, 100},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := newRegimeHarness(t)
			h.feed(10*time.Minute, 300, 100)
			h.feedEvery(tt.gap, 5*time.Minute, tt.prompt, tt.output)
			<-h.started
			s, cur := h.stats()
			if s.Reextracts != 1 || s.Switches != 0 || cur != "chat" || s.Fallbacks == 0 {
				t.Errorf("stats %+v, current %s; want one re-extraction, falling back on chat", s, cur)
			}
		})
	}
}

func TestServeRegimeReextract(t *testing.T) {
	h := newRegimeHarness(t)
	h.feed(5*time.Minute, 300, 100)
	h.feed(5*time.Minute, 50000, 100)
	f := <-h.started
	if f.PromptTokens < 8192 {
		t.Errorf("re-extraction for prompt %.0f, inside the hull", f.PromptTokens)
	}
	// Pending: the result is not used, and the server runs the nearest
	// in-hull regime.
	h.feed(5*time.Minute, 50000, 100)
	s, cur := h.stats()
	if s.Admitted != 0 || cur != "chat" || s.Fallbacks == 0 {
		t.Errorf("pending: stats %+v, current %s; want fallbacks on chat, nothing admitted", s, cur)
	}
	h.release <- changeadmission.Retained
	h.wait(t, func(s regime.Stats) bool { return s.Admitted == 1 })
	h.feed(5*time.Minute, 50000, 100)
	s, cur = h.stats()
	if s.Admitted != 1 || cur != "reextract-1" || h.calls.Load() != 1 {
		t.Errorf("admitted: stats %+v, current %s, %d re-extractions; want one, now current", s, cur, h.calls.Load())
	}
}

// TestServeRegimeRefused refuses a re-extraction whose verdict is not
// RETAINED: a round that could not run, and one that ran but promoted no
// candidate.
func TestServeRegimeRefused(t *testing.T) {
	for _, v := range []changeadmission.Verdict{changeadmission.Withheld, changeadmission.Rejected} {
		t.Run(string(v), func(t *testing.T) {
			h := newRegimeHarness(t)
			h.feed(5*time.Minute, 50000, 100)
			<-h.started
			h.release <- v
			h.wait(t, func(s regime.Stats) bool { return s.Refused == 1 })
			h.feed(10*time.Minute, 50000, 100)
			s, cur := h.stats()
			if s.Refused != 1 || s.Admitted != 0 || cur != "chat" || h.calls.Load() != 1 {
				t.Errorf("refused: stats %+v, current %s, %d re-extractions; want one refused, on chat", s, cur, h.calls.Load())
			}
		})
	}
}

func TestServeRegimeIgnores(t *testing.T) {
	h := newRegimeHarness(t)
	now := h.clock.advance(time.Second)
	h.w.observe(continuousbatch.RequestObservation{SubmittedAt: now, PromptTokens: 50000})                // no token
	h.w.observe(continuousbatch.RequestObservation{FirstToken: true, PromptTokens: 50000})                // no submission
	h.w.observe(continuousbatch.RequestObservation{FirstToken: true, SubmittedAt: now, PromptTokens: -1}) // invalid
	h.w.close()
	h.w.observe(continuousbatch.RequestObservation{FirstToken: true, SubmittedAt: now, PromptTokens: 50000}) // closed
	if s, _ := h.stats(); s.Observations != 0 {
		t.Errorf("observations = %d, want 0", s.Observations)
	}
}

func TestServeRegimeContext(t *testing.T) {
	tests := []struct {
		prompt      float64
		parity, max int
		want        int
		wantErr     bool
	}{
		{4000.4, 16, 8192, 4000, false},
		{0, 16, 8192, 1, false},
		{50000, 16, 8192, 8176, false},
		{100, 16, 16, 0, true},
	}
	for _, tt := range tests {
		got, err := serveRegimeContext(regime.Features{PromptTokens: tt.prompt}, tt.parity, tt.max)
		if got != tt.want || (err != nil) != tt.wantErr {
			t.Errorf("serveRegimeContext(%g, %d, %d) = %d, %v; want %d, error %v", tt.prompt, tt.parity, tt.max, got, err, tt.want, tt.wantErr)
		}
	}
}
