package cudaflightrecorder

import (
	"context"
	"errors"
	"testing"
	"time"
)

type classTestCapture struct{}

func (classTestCapture) Capture(context.Context, *Recorder, TriggerRequest, func()) (CaptureReport, error) {
	return CaptureReport{Provider: "host_fake", Closed: true}, nil
}

// newClassTestCoordinator returns an armed coordinator with DefaultBudgets
// (hysteresis 2 within 5s, 5s cooldown, 30 captures per hour).
func newClassTestCoordinator(t *testing.T) (*EscalationCoordinator, *FakeClock) {
	t.Helper()
	rec, err := New(Config{Capacity: 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := rec.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { rec.Stop() })
	clock := NewFakeClock(time.Unix(1, 0))
	ec, err := NewEscalationCoordinator(rec, DefaultBudgets(), WithClock(clock), WithResourceSampler(&FakeResourceSampler{}), WithCUPTINegotiator(&FakeCUPTINegotiator{}), WithIncidentCapture(classTestCapture{}))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ec.Stop() })
	if err := ec.Arm(); err != nil {
		t.Fatal(err)
	}
	return ec, clock
}

// TestEscalationClassesKeepSeparateState checks that healthy baseline
// triggers neither count toward nor clear an incident's hysteresis, and
// that each class reports only its own cooldown.
func TestEscalationClassesKeepSeparateState(t *testing.T) {
	ec, clock := newClassTestCoordinator(t)
	ctx := context.Background()
	req := TriggerRequest{TenantID: "t", Reason: "request_error", MetricName: "tail_capture", MetricValue: 1}
	healthy := TriggerRequest{TenantID: "t", Reason: "healthy", MetricName: "tail_capture", MetricValue: 1}
	state := func(h bool) (State, time.Duration) {
		ec.mu.Lock()
		defer ec.mu.Unlock()
		return ec.classStateLocked(h)
	}

	if _, err := ec.Trigger(ctx, req); !errors.Is(err, ErrEscalationRefused) {
		t.Fatalf("first incident trigger: %v, want hysteresis refusal", err)
	}
	clock.Advance(time.Second)
	if _, err := ec.trigger(ctx, healthy, true); !errors.Is(err, ErrEscalationRefused) {
		t.Fatalf("first healthy trigger: %v, want hysteresis refusal (incident history must not count)", err)
	}
	clock.Advance(time.Second)
	if r, err := ec.trigger(ctx, healthy, true); err != nil || r.Outcome != "captured" {
		t.Fatalf("second healthy trigger: %+v %v, want captured", r, err)
	}
	if st, rem := state(true); st != StateCooldown || rem != 5*time.Second {
		t.Fatalf("healthy class after its capture: %s %v, want cooldown 5s", st, rem)
	}
	if st, rem := ec.State(), ec.CooldownRemaining(); st != StateArmed || rem != 0 {
		t.Fatalf("incident class after a healthy capture: %s %v, want armed 0s", st, rem)
	}
	clock.Advance(time.Second)
	// The incident's first trigger, 3s ago, is still inside the 5s window.
	if r, err := ec.Trigger(ctx, req); err != nil || r.Outcome != "captured" {
		t.Fatalf("second incident trigger: %+v %v, want captured", r, err)
	}
	if st, rem := ec.State(), ec.CooldownRemaining(); st != StateCooldown || rem != 5*time.Second {
		t.Fatalf("incident class after its capture: %s %v, want cooldown 5s", st, rem)
	}
	if st, rem := state(true); st != StateCooldown || rem != 4*time.Second {
		t.Fatalf("healthy class after an incident capture: %s %v, want its own cooldown 4s", st, rem)
	}
	clock.Advance(5 * time.Second)
	if st, rem := ec.State(), ec.CooldownRemaining(); st != StateArmed || rem != 0 {
		t.Fatalf("incident class after cooldown: %s %v, want armed 0s", st, rem)
	}
}

// TestEscalationRejectsNULTenant checks that a tenant ID cannot name another
// tenant's healthy class through the NUL-separated budget key.
func TestEscalationRejectsNULTenant(t *testing.T) {
	ec, _ := newClassTestCoordinator(t)
	req := TriggerRequest{TenantID: "t\x00healthy", Reason: "request_error", MetricName: "tail_capture", MetricValue: 1}
	if _, err := ec.Trigger(context.Background(), req); err == nil || errors.Is(err, ErrEscalationRefused) {
		t.Fatalf("Trigger with NUL tenant: %v, want a validation error", err)
	}
	if _, err := ec.TriggerAsync(context.Background(), req); err == nil {
		t.Fatal("TriggerAsync accepted a NUL tenant")
	}
}
