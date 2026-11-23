// SPDX-License-Identifier: Apache-2.0

package fallback

import (
	"fmt"
	"sync"
	"time"
)

// State represents the current state of a [Breaker].
type State int

const (
	// StateClosed routes requests to the primary cloud endpoint.
	StateClosed State = iota
	// StateOpen routes requests directly to the edge backend until the cooldown elapses.
	StateOpen
	// StateHalfOpen admits a single cloud probe while routing concurrent traffic to the edge.
	StateHalfOpen
)

// String returns the canonical lowercase name of s.
func (s State) String() string {
	switch s {
	case StateClosed:
		return "closed"
	case StateOpen:
		return "open"
	case StateHalfOpen:
		return "half-open"
	default:
		return fmt.Sprintf("state(%d)", int(s))
	}
}

// MarshalText encodes s as its lowercase state name.
func (s State) MarshalText() ([]byte, error) {
	return []byte(s.String()), nil
}

// BreakerConfig configures a three-state circuit [Breaker].
// The zero value is not valid; set positive FailureThreshold and OpenCooldown.
type BreakerConfig struct {
	// FailureThreshold is the number of consecutive failures required to trip
	// the breaker from StateClosed to StateOpen. Must be positive.
	FailureThreshold int

	// OpenCooldown is the minimum duration the breaker remains in StateOpen
	// before admitting a single StateHalfOpen probe. Must be positive.
	OpenCooldown time.Duration

	// Now returns the current time. If nil, time.Now is used.
	Now func() time.Time
}

// Validate checks that c has positive threshold and cooldown settings.
func (c BreakerConfig) Validate() error {
	if c.FailureThreshold <= 0 {
		return fmt.Errorf("fallback: failure threshold must be positive, got %d", c.FailureThreshold)
	}
	if c.OpenCooldown <= 0 {
		return fmt.Errorf("fallback: open cooldown must be positive, got %s", c.OpenCooldown)
	}
	return nil
}

// BreakerSnapshot captures a point-in-time view of a [Breaker].
type BreakerSnapshot struct {
	State               State     `json:"state"`
	ConsecutiveFailures int       `json:"consecutive_failures"`
	ProbeInFlight       bool      `json:"probe_in_flight"`
	OpenUntil           time.Time `json:"open_until,omitempty"`
	LastFailure         time.Time `json:"last_failure,omitempty"`
	Transitions         uint64    `json:"transitions"`
}

// Breaker is a thread-safe three-state circuit breaker that guards a primary
// cloud endpoint and prevents half-open probe stampedes.
// The zero value is not usable; construct one with [NewBreaker].
type Breaker struct {
	mu                  sync.Mutex
	cfg                 BreakerConfig
	now                 func() time.Time
	state               State
	consecutiveFailures int
	openUntil           time.Time
	lastFailure         time.Time
	probeInFlight       bool
	transitions         uint64
}

// NewBreaker validates cfg and returns a new [Breaker] starting in [StateClosed].
func NewBreaker(cfg BreakerConfig) (*Breaker, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}
	return &Breaker{
		cfg:   cfg,
		now:   nowFn,
		state: StateClosed,
	}, nil
}

// Allow reports whether the caller may attempt the primary cloud endpoint.
//
// In [StateClosed], Allow returns (false, StateClosed).
// In [StateOpen] before the cooldown expires, Allow returns (false, StateOpen),
// signaling the caller to route directly to the edge backend.
// In [StateOpen] once the cooldown has elapsed, Allow transitions the breaker
// to [StateHalfOpen] and returns (true, StateHalfOpen) for exactly one caller;
// concurrent callers arriving while that probe is in flight receive
// (false, StateHalfOpen) and route directly to the edge backend.
func (b *Breaker) Allow() (probe bool, state State) {
	b.mu.Lock()
	defer b.mu.Unlock()

	switch b.state {
	case StateClosed:
		return false, StateClosed
	case StateOpen:
		now := b.now()
		if now.Before(b.openUntil) {
			return false, StateOpen
		}
		b.state = StateHalfOpen
		b.probeInFlight = true
		b.transitions++
		return true, StateHalfOpen
	case StateHalfOpen:
		if b.probeInFlight {
			return false, StateHalfOpen
		}
		b.probeInFlight = true
		return true, StateHalfOpen
	default:
		return false, b.state
	}
}

// RecordSuccess records a successful primary cloud response.
// It resets the consecutive failure count and closes the breaker.
func (b *Breaker) RecordSuccess(probe bool) {
	b.mu.Lock()
	defer b.mu.Unlock()

	switch b.state {
	case StateClosed:
		b.consecutiveFailures = 0
	case StateHalfOpen:
		if !probe {
			return
		}
		b.state = StateClosed
		b.consecutiveFailures = 0
		b.probeInFlight = false
		b.openUntil = time.Time{}
		b.transitions++
	case StateOpen:
		if !probe {
			return
		}
		b.state = StateClosed
		b.consecutiveFailures = 0
		b.probeInFlight = false
		b.openUntil = time.Time{}
		b.transitions++
	}
}

// RecordFailure records a primary cloud outage failure (such as HTTP 503 or a
// transport error). It trips the breaker to [StateOpen] when consecutive
// failures reach FailureThreshold or when a [StateHalfOpen] probe fails.
// If retryAfter exceeds OpenCooldown, the open window is extended to retryAfter.
func (b *Breaker) RecordFailure(probe bool, retryAfter time.Duration) {
	b.mu.Lock()
	defer b.mu.Unlock()

	now := b.now()
	b.lastFailure = now
	b.consecutiveFailures++

	cooldown := b.cfg.OpenCooldown
	if retryAfter > cooldown {
		cooldown = retryAfter
	}

	if probe || b.consecutiveFailures >= b.cfg.FailureThreshold {
		if b.state != StateOpen {
			b.state = StateOpen
			b.transitions++
		}
		b.probeInFlight = false
		until := now.Add(cooldown)
		if until.After(b.openUntil) {
			b.openUntil = until
		}
	}
}

// ReleaseProbe releases an in-flight half-open probe slot without tripping or
// closing the breaker, for example when a probe request receives a 4xx client
// error or is canceled by the caller before a cloud outage can be determined.
func (b *Breaker) ReleaseProbe() {
	b.mu.Lock()
	defer b.mu.Unlock()

	if b.state == StateHalfOpen {
		b.probeInFlight = false
	}
}

// State returns the current breaker state without mutating it.
func (b *Breaker) State() State {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.state
}

// Snapshot returns a point-in-time copy of the breaker's state and counters.
func (b *Breaker) Snapshot() BreakerSnapshot {
	b.mu.Lock()
	defer b.mu.Unlock()
	return BreakerSnapshot{
		State:               b.state,
		ConsecutiveFailures: b.consecutiveFailures,
		ProbeInFlight:       b.probeInFlight,
		OpenUntil:           b.openUntil,
		LastFailure:         b.lastFailure,
		Transitions:         b.transitions,
	}
}
