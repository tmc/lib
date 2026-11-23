// SPDX-License-Identifier: Apache-2.0

package fallback

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func newFakeClock(t time.Time) *fakeClock {
	return &fakeClock{now: t}
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

func TestBreakerConfigValidation(t *testing.T) {
	tests := []struct {
		name    string
		cfg     BreakerConfig
		wantErr bool
	}{
		{
			name:    "zero config",
			cfg:     BreakerConfig{},
			wantErr: true,
		},
		{
			name:    "zero threshold",
			cfg:     BreakerConfig{FailureThreshold: 0, OpenCooldown: time.Second},
			wantErr: true,
		},
		{
			name:    "negative threshold",
			cfg:     BreakerConfig{FailureThreshold: -2, OpenCooldown: time.Second},
			wantErr: true,
		},
		{
			name:    "zero cooldown",
			cfg:     BreakerConfig{FailureThreshold: 3, OpenCooldown: 0},
			wantErr: true,
		},
		{
			name:    "negative cooldown",
			cfg:     BreakerConfig{FailureThreshold: 3, OpenCooldown: -time.Second},
			wantErr: true,
		},
		{
			name:    "valid minimal",
			cfg:     BreakerConfig{FailureThreshold: 1, OpenCooldown: time.Millisecond},
			wantErr: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.cfg.Validate()
			if (err != nil) != tc.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tc.wantErr)
			}
			b, err := NewBreaker(tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("NewBreaker() error = %v, wantErr %v", err, tc.wantErr)
			}
			if !tc.wantErr && b.State() != StateClosed {
				t.Fatalf("initial state = %v, want %v", b.State(), StateClosed)
			}
		})
	}
}

func TestStateStringAndMarshalText(t *testing.T) {
	tests := []struct {
		state State
		want  string
	}{
		{StateClosed, "closed"},
		{StateOpen, "open"},
		{StateHalfOpen, "half-open"},
		{State(99), "state(99)"},
	}
	for _, tc := range tests {
		if got := tc.state.String(); got != tc.want {
			t.Errorf("State(%d).String() = %q, want %q", tc.state, got, tc.want)
		}
		text, err := tc.state.MarshalText()
		if err != nil {
			t.Errorf("State(%d).MarshalText() err = %v", tc.state, err)
		}
		if string(text) != tc.want {
			t.Errorf("State(%d).MarshalText() = %q, want %q", tc.state, text, tc.want)
		}
	}
}

func TestBreakerTransitions(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	b, err := NewBreaker(BreakerConfig{
		FailureThreshold: 3,
		OpenCooldown:     10 * time.Second,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}

	// Below threshold stays closed, and success resets failure count.
	b.RecordFailure(false, 0)
	b.RecordFailure(false, 0)
	if got := b.State(); got != StateClosed {
		t.Fatalf("after 2 failures: state = %v, want closed", got)
	}
	b.RecordSuccess(false)
	if snap := b.Snapshot(); snap.ConsecutiveFailures != 0 {
		t.Fatalf("after success: ConsecutiveFailures = %d, want 0", snap.ConsecutiveFailures)
	}

	// Three consecutive failures trip open.
	for i := 0; i < 3; i++ {
		probe, state := b.Allow()
		if probe || state != StateClosed {
			t.Fatalf("failure %d: Allow() = (%v, %v), want (false, closed)", i, probe, state)
		}
		b.RecordFailure(probe, 0)
	}
	if got := b.State(); got != StateOpen {
		t.Fatalf("after 3 failures: state = %v, want open", got)
	}

	// Before cooldown expires, Allow returns (false, StateOpen).
	clock.Advance(9 * time.Second)
	if probe, state := b.Allow(); probe || state != StateOpen {
		t.Fatalf("before cooldown: Allow() = (%v, %v), want (false, open)", probe, state)
	}

	// At cooldown expiry, first Allow transitions to HalfOpen with probe=true.
	clock.Advance(1 * time.Second)
	probe, state := b.Allow()
	if !probe || state != StateHalfOpen {
		t.Fatalf("at cooldown: Allow() = (%v, %v), want (true, half-open)", probe, state)
	}
	if snap := b.Snapshot(); !snap.ProbeInFlight || snap.State != StateHalfOpen {
		t.Fatalf("snapshot in half-open = %+v, want ProbeInFlight=true State=half-open", snap)
	}

	// Second concurrent caller sees (false, StateHalfOpen).
	if p2, s2 := b.Allow(); p2 || s2 != StateHalfOpen {
		t.Fatalf("concurrent in half-open: Allow() = (%v, %v), want (false, half-open)", p2, s2)
	}

	// Releasing probe (e.g. client 4xx or cancel) does not trip or close; next caller can probe.
	b.ReleaseProbe()
	if got := b.State(); got != StateHalfOpen {
		t.Fatalf("after ReleaseProbe: state = %v, want half-open", got)
	}
	probe, state = b.Allow()
	if !probe || state != StateHalfOpen {
		t.Fatalf("after ReleaseProbe: Allow() = (%v, %v), want (true, half-open)", probe, state)
	}

	// Failed half-open probe trips immediately back to Open with a fresh cooldown.
	b.RecordFailure(probe, 0)
	if got := b.State(); got != StateOpen {
		t.Fatalf("after failed probe: state = %v, want open", got)
	}
	clock.Advance(5 * time.Second)
	if p, s := b.Allow(); p || s != StateOpen {
		t.Fatalf("mid second cooldown: Allow() = (%v, %v), want (false, open)", p, s)
	}

	// Cooldown expires again, probe succeeds -> Closed.
	clock.Advance(5 * time.Second)
	probe, state = b.Allow()
	if !probe || state != StateHalfOpen {
		t.Fatalf("second cooldown expiry: Allow() = (%v, %v), want (true, half-open)", probe, state)
	}
	b.RecordSuccess(probe)
	snap := b.Snapshot()
	if snap.State != StateClosed || snap.ConsecutiveFailures != 0 || snap.ProbeInFlight {
		t.Fatalf("after probe success: snapshot = %+v", snap)
	}
	if snap.Transitions != 5 {
		t.Fatalf("transitions = %d, want 5 (closed->open->half->open->half->closed)", snap.Transitions)
	}
}

func TestBreakerRetryAfterHonored(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	b, err := NewBreaker(BreakerConfig{
		FailureThreshold: 1,
		OpenCooldown:     5 * time.Second,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}

	// Retry-After (20s) > OpenCooldown (5s) extends open window to 20s.
	b.RecordFailure(false, 20*time.Second)
	clock.Advance(19 * time.Second)
	if probe, state := b.Allow(); probe || state != StateOpen {
		t.Fatalf("at 19s with 20s Retry-After: Allow() = (%v, %v), want (false, open)", probe, state)
	}

	clock.Advance(1 * time.Second)
	probe, state := b.Allow()
	if !probe || state != StateHalfOpen {
		t.Fatalf("at 20s: Allow() = (%v, %v), want (true, half-open)", probe, state)
	}

	// Retry-After (2s) < OpenCooldown (5s) still waits the full OpenCooldown (5s).
	b.RecordFailure(probe, 2*time.Second)
	clock.Advance(4 * time.Second)
	if p, s := b.Allow(); p || s != StateOpen {
		t.Fatalf("at 4s with 2s Retry-After (cooldown 5s): Allow() = (%v, %v), want (false, open)", p, s)
	}
	clock.Advance(1 * time.Second)
	if p, s := b.Allow(); !p || s != StateHalfOpen {
		t.Fatalf("at 5s cooldown: Allow() = (%v, %v), want (true, half-open)", p, s)
	}
}

func TestBreakerHalfOpenStampedeControl(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	b, err := NewBreaker(BreakerConfig{
		FailureThreshold: 1,
		OpenCooldown:     5 * time.Second,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}
	b.RecordFailure(false, 0)
	clock.Advance(5 * time.Second)

	const callers = 32
	start := make(chan struct{})
	var probes atomic.Int32
	var nonProbes atomic.Int32
	var wg sync.WaitGroup
	wg.Add(callers)

	for i := 0; i < callers; i++ {
		go func() {
			defer wg.Done()
			<-start
			probe, state := b.Allow()
			if state != StateHalfOpen {
				t.Errorf("Allow() state = %v, want half-open", state)
			}
			if probe {
				probes.Add(1)
			} else {
				nonProbes.Add(1)
			}
		}()
	}

	close(start)
	wg.Wait()

	if got := probes.Load(); got != 1 {
		t.Fatalf("half-open probes admitted = %d, want exactly 1", got)
	}
	if got := nonProbes.Load(); got != callers-1 {
		t.Fatalf("non-probe callers = %d, want %d", got, callers-1)
	}
}

func TestBreakerConcurrentRace(t *testing.T) {
	clock := newFakeClock(time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC))
	b, err := NewBreaker(BreakerConfig{
		FailureThreshold: 2,
		OpenCooldown:     50 * time.Millisecond,
		Now:              clock.Now,
	})
	if err != nil {
		t.Fatalf("NewBreaker: %v", err)
	}

	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				if i%10 == 0 {
					clock.Advance(25 * time.Millisecond)
				}
				probe, state := b.Allow()
				_ = b.State()
				_ = b.Snapshot()
				if state == StateOpen || (state == StateHalfOpen && !probe) {
					continue
				}
				switch (id + i) % 5 {
				case 0, 1:
					b.RecordFailure(probe, 0)
				case 2:
					if probe {
						b.ReleaseProbe()
					}
				default:
					b.RecordSuccess(probe)
				}
			}
		}(g)
	}
	wg.Wait()
}
