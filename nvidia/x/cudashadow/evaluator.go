package cudashadow

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
)

// Policy defines an observational policy evaluator.
type Policy interface {
	// Info returns the policy's name, version, domain, and seed.
	Info() PolicyInfo
	// Evaluate produces a proposed decision given an observed input.
	Evaluate(ctx context.Context, in Input) (Decision, error)
}

// Evaluator manages shadow policy evaluation, freshness checks, sequence ordering,
// and bounded snapshot recording.
type Evaluator struct {
	mu           sync.Mutex
	evalMu       sync.Mutex
	capacity     int
	snapshots    []Snapshot
	head         int
	totalCount   uint64
	lastSequence uint64
	lastNano     int64
	nextID       uint64
	clockFunc    func() int64
}

// NewEvaluator creates a new Evaluator with a bounded snapshot capacity.
// Capacity must be greater than zero.
func NewEvaluator(capacity int) (*Evaluator, error) {
	if capacity <= 0 {
		return nil, errors.New("cudashadow: capacity must be greater than zero")
	}
	return &Evaluator{
		capacity:  capacity,
		snapshots: make([]Snapshot, 0, capacity),
		clockFunc: func() int64 { return time.Now().UnixNano() },
	}, nil
}

// SetClock sets a custom clock in the same domain as input timestamps.
// The default clock and TimestampNano use Unix nanoseconds.
func (e *Evaluator) SetClock(fn func() int64) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if fn != nil {
		e.clockFunc = fn
	}
}

// Evaluate records proposed decisions. The evaluator never executes them.
// Policy implementations are caller code and must themselves be observational.
func (e *Evaluator) Evaluate(ctx context.Context, pol Policy, in Input) (Snapshot, error) {
	if pol == nil || reflect.ValueOf(pol).Kind() == reflect.Pointer && reflect.ValueOf(pol).IsNil() {
		return Snapshot{}, errors.New("cudashadow: policy cannot be nil")
	}
	if err := ctx.Err(); err != nil {
		return Snapshot{}, fmt.Errorf("cudashadow: %w", err)
	}

	e.evalMu.Lock()
	defer e.evalMu.Unlock()
	e.mu.Lock()
	clock := e.clockFunc
	e.mu.Unlock()
	in = cloneInput(in)

	id := fmt.Sprintf("snap-%08d", atomic.AddUint64(&e.nextID, 1))
	evalTime := clock()
	polInfo := pol.Info()
	if err := polInfo.Validate(); err != nil {
		return Snapshot{}, err
	}

	// 1. Validate mandatory fields
	if err := in.Validate(); err != nil {
		snap := Snapshot{
			ID:         id,
			Provenance: in.Provenance,
			Policy:     polInfo,
			Input:      in,
			Decision: Decision{
				Type:   DecisionReject,
				Reason: fmt.Sprintf("invalid input: %v", err),
			},
			Status: StatusUnsupported,
		}
		e.storeSnapshotLocked(snap)
		return snap, fmt.Errorf("cudashadow: %w", err)
	}

	// 2. Domain compatibility check
	if polInfo.Domain != in.Domain {
		snap := Snapshot{
			ID:         id,
			Provenance: in.Provenance,
			Policy:     polInfo,
			Input:      in,
			Decision: Decision{
				Type:   DecisionReject,
				Reason: fmt.Sprintf("domain mismatch: policy %q handles %s, input is %s", polInfo.Name, polInfo.Domain, in.Domain),
			},
			Status: StatusUnsupported,
		}
		e.storeSnapshotLocked(snap)
		return snap, fmt.Errorf("cudashadow: domain %s unsupported by policy domain %s: %w", in.Domain, polInfo.Domain, cudaerrors.ErrUnsupported)
	}

	// 3. Stale checks: TTL expiration or sequence disorder
	isStale := false
	var staleReason string
	if evalTime < in.Provenance.TimestampNano {
		isStale = true
		staleReason = "input timestamp is in the future"
	}
	if in.Provenance.TTL > 0 && evalTime > in.Provenance.TimestampNano {
		age := time.Duration(evalTime - in.Provenance.TimestampNano)
		if age > in.Provenance.TTL {
			isStale = true
			staleReason = fmt.Sprintf("input age %v exceeds ttl %v", age, in.Provenance.TTL)
		}
	}
	if in.Provenance.Sequence > 0 && e.lastSequence > 0 && in.Provenance.Sequence <= e.lastSequence {
		isStale = true
		staleReason = fmt.Sprintf("out-of-order sequence %d (last seen %d)", in.Provenance.Sequence, e.lastSequence)
	}

	if isStale {
		snap := Snapshot{
			ID:         id,
			Provenance: in.Provenance,
			Policy:     polInfo,
			Input:      in,
			Decision: Decision{
				Type:   DecisionSkip,
				Reason: fmt.Sprintf("stale input: %s", staleReason),
			},
			Status: StatusStale,
		}
		e.storeSnapshotLocked(snap)
		return snap, nil
	}

	// 4. Fresh and valid: evaluate policy
	dec, err := pol.Evaluate(ctx, cloneInput(in))
	if err != nil {
		snap := Snapshot{
			ID:         id,
			Provenance: in.Provenance,
			Policy:     polInfo,
			Input:      in,
			Decision: Decision{
				Type:   DecisionReject,
				Reason: fmt.Sprintf("evaluation error: %v", err),
			},
			Status: StatusUnsupported,
		}
		e.storeSnapshotLocked(snap)
		return snap, fmt.Errorf("cudashadow evaluate: %w", err)
	}

	// Update sequence tracker
	if in.Provenance.Sequence > 0 {
		e.lastSequence = in.Provenance.Sequence
	}
	e.lastNano = in.Provenance.TimestampNano

	snap := Snapshot{
		ID:         id,
		Provenance: in.Provenance,
		Policy:     polInfo,
		Input:      in,
		Decision:   dec,
		Status:     StatusValid,
	}
	e.storeSnapshotLocked(snap)
	return snap, nil
}

// storeSnapshotLocked adds an independent snapshot to the bounded ring buffer.
func (e *Evaluator) storeSnapshotLocked(snap Snapshot) {
	e.mu.Lock()
	defer e.mu.Unlock()
	snap = cloneSnapshot(snap)
	e.totalCount++
	if len(e.snapshots) < e.capacity {
		e.snapshots = append(e.snapshots, snap)
	} else {
		e.snapshots[e.head] = snap
		e.head = (e.head + 1) % e.capacity
	}
}

// Snapshots returns an ordered slice of all currently buffered snapshots.
func (e *Evaluator) Snapshots() []Snapshot {
	e.mu.Lock()
	defer e.mu.Unlock()

	n := len(e.snapshots)
	out := make([]Snapshot, n)
	if n < e.capacity {
		for i := range e.snapshots {
			out[i] = cloneSnapshot(e.snapshots[i])
		}
		return out
	}
	// Ring buffer is wrapped: head points to the oldest entry
	copy(out, e.snapshots[e.head:])
	copy(out[n-e.head:], e.snapshots[:e.head])
	for i := range out {
		out[i] = cloneSnapshot(out[i])
	}
	return out
}

// TotalEvaluated returns the cumulative count of evaluated inputs.
func (e *Evaluator) TotalEvaluated() uint64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.totalCount
}

// RecordOutcome updates a previously recorded snapshot with the observed outcome from baseline execution.
func (e *Evaluator) RecordOutcome(snapshotID string, outcome ObservedOutcome) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	for i := range e.snapshots {
		if e.snapshots[i].ID == snapshotID {
			outcome.Details = maps.Clone(outcome.Details)
			e.snapshots[i].ObservedOutcome = &outcome
			return nil
		}
	}
	return fmt.Errorf("cudashadow: snapshot %q not found", snapshotID)
}

// Replay re-evaluates a sequence of recorded snapshots against the policy,
// asserting deterministic reproduction of decisions.
func (e *Evaluator) Replay(ctx context.Context, pol Policy, history []Snapshot) ([]Snapshot, error) {
	if pol == nil || reflect.ValueOf(pol).Kind() == reflect.Pointer && reflect.ValueOf(pol).IsNil() {
		return nil, errors.New("cudashadow replay: policy cannot be nil")
	}
	replayed := make([]Snapshot, 0, len(history))

	for i, snap := range history {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("cudashadow replay canceled at step %d: %w", i, err)
		}

		if !reflect.DeepEqual(pol.Info(), snap.Policy) {
			return nil, fmt.Errorf("cudashadow replay step %d: policy identity mismatch", i)
		}
		// Re-evaluate input if original status was valid
		if snap.Status == StatusValid {
			dec, err := pol.Evaluate(ctx, cloneInput(snap.Input))
			if err != nil {
				return nil, fmt.Errorf("cudashadow replay step %d (id %s): evaluation failed: %w", i, snap.ID, err)
			}
			if dec.Type != snap.Decision.Type {
				return nil, fmt.Errorf("cudashadow replay step %d (id %s): decision mismatch: recorded %s, got %s",
					i, snap.ID, snap.Decision.Type, dec.Type)
			}
			if !reflect.DeepEqual(dec.Parameters, snap.Decision.Parameters) {
				return nil, fmt.Errorf("cudashadow replay step %d (id %s): parameter mismatch: recorded %v, got %v",
					i, snap.ID, snap.Decision.Parameters, dec.Parameters)
			}
			snapCopy := snap
			snapCopy.Decision = dec
			replayed = append(replayed, snapCopy)
		} else {
			// Retain non-valid snapshot as recorded
			replayed = append(replayed, snap)
		}
	}

	return replayed, nil
}

func cloneInput(in Input) Input {
	if in.Eviction != nil {
		v := *in.Eviction
		in.Eviction = &v
	}
	if in.Prefetch != nil {
		v := *in.Prefetch
		in.Prefetch = &v
	}
	if in.Scheduling != nil {
		v := *in.Scheduling
		in.Scheduling = &v
	}
	if in.PTX != nil {
		v := *in.PTX
		in.PTX = &v
	}
	return in
}
func cloneSnapshot(s Snapshot) Snapshot {
	s.Input = cloneInput(s.Input)
	s.Policy.Parameters = maps.Clone(s.Policy.Parameters)
	s.Decision.Parameters = maps.Clone(s.Decision.Parameters)
	if s.ObservedOutcome != nil {
		v := *s.ObservedOutcome
		v.Details = maps.Clone(v.Details)
		s.ObservedOutcome = &v
	}
	return s
}
