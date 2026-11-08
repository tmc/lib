package cudaplan

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
)

// BufferRole classifies the mutability and lifetime contract of a buffer
// managed within a [SequencePlanScope] or [StepTransaction].
type BufferRole uint8

const (
	// RoleReadOnly marks immutable buffers such as model weights or normalization scales.
	// Any modification during a [StepTransaction] causes [StepTransaction.Commit] to fail
	// and automatically roll back transactional state.
	RoleReadOnly BufferRole = iota + 1

	// RoleWriteOnly marks scratch or output buffers written during a step.
	RoleWriteOnly

	// RoleReadWriteTransactional marks stateful per-sequence buffers (such as KV cache
	// pages, recurrent state, or committed token counters) that are snapshotted at
	// [SequencePlanScope.BeginStep] and restored on [StepTransaction.Rollback] or
	// failed [StepTransaction.Commit].
	RoleReadWriteTransactional

	// RoleEphemeralStep marks step-scoped temporary buffers acquired via
	// [StepTransaction.AcquireEphemeral] that must be explicitly released via
	// [OwnedBufferLease.Release] before [StepTransaction.Commit].
	RoleEphemeralStep
)

// Valid reports whether r is a defined [BufferRole].
func (r BufferRole) Valid() bool {
	return r >= RoleReadOnly && r <= RoleEphemeralStep
}

// String returns the canonical name of r.
func (r BufferRole) String() string {
	switch r {
	case RoleReadOnly:
		return "read_only"
	case RoleWriteOnly:
		return "write_only"
	case RoleReadWriteTransactional:
		return "read_write_transactional"
	case RoleEphemeralStep:
		return "ephemeral_step"
	default:
		return fmt.Sprintf("BufferRole(%d)", uint8(r))
	}
}

// OwnedBufferLease tracks an explicitly owned buffer slice and its release obligation.
// Calling [OwnedBufferLease.Release] zeroes the underlying buffer slice and runs
// the optional release callback. If the callback fails, the lease remains unreleased
// so a subsequent [OwnedBufferLease.Release] call can retry cleanup.
type OwnedBufferLease struct {
	mu           sync.Mutex
	name         string
	role         BufferRole
	data         []byte
	onRelease    func() error
	afterRelease func()
	released     bool
}

// Name returns the buffer lease identifier.
func (l *OwnedBufferLease) Name() string {
	if l == nil {
		return ""
	}
	return l.name
}

// Role returns the [BufferRole] assigned to the lease.
func (l *OwnedBufferLease) Role() BufferRole {
	if l == nil {
		return 0
	}
	return l.role
}

// Bytes returns the underlying byte slice while the lease is active, or nil once released.
func (l *OwnedBufferLease) Bytes() []byte {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.released {
		return nil
	}
	return l.data
}

// Released reports whether the lease has been successfully released.
func (l *OwnedBufferLease) Released() bool {
	if l == nil {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.released
}

// Release zeroes the leased buffer slice and invokes the release callback if present.
// If the callback returns an error, Release retains ownership in the unreleased state
// so that a subsequent retry can complete cleanup without double-releasing.
func (l *OwnedBufferLease) Release() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.released {
		return nil
	}
	clear(l.data)
	if l.onRelease != nil {
		if err := l.onRelease(); err != nil {
			return fmt.Errorf("cudaplan: release buffer lease %q: %w", l.name, err)
		}
	}
	if l.afterRelease != nil {
		l.afterRelease()
		l.afterRelease = nil
	}
	l.data = nil
	l.released = true
	return nil
}

type registeredSequenceBuffer struct {
	name    string
	role    BufferRole
	data    []byte
	onClose func() error
}

// SequencePlanScope owns per-sequence buffer registrations, ephemeral scratchpad
// accounting, and transactional step execution state. Sibling scopes are isolated
// from one another so rolling back or closing one sequence never perturbs another.
type SequencePlanScope struct {
	mu                   sync.Mutex
	seqID                string
	maxEphemeralBytes    int
	activeEphemeralBytes atomic.Int64
	committedSteps       int
	buffers              map[string]*registeredSequenceBuffer
	order                []string
	activeTx             *StepTransaction
	closed               bool
}

// NewSequencePlanScope creates a [SequencePlanScope] for seqID with the given maximum
// concurrent ephemeral buffer budget in bytes.
func NewSequencePlanScope(seqID string, maxEphemeralBytes int) (*SequencePlanScope, error) {
	if strings.TrimSpace(seqID) == "" {
		return nil, errors.New("cudaplan: empty sequence ID")
	}
	if maxEphemeralBytes < 0 {
		return nil, fmt.Errorf("cudaplan: negative max ephemeral bytes %d", maxEphemeralBytes)
	}
	return &SequencePlanScope{
		seqID:             seqID,
		maxEphemeralBytes: maxEphemeralBytes,
		buffers:           make(map[string]*registeredSequenceBuffer),
	}, nil
}

// SeqID returns the sequence identifier owned by s.
func (s *SequencePlanScope) SeqID() string {
	if s == nil {
		return ""
	}
	return s.seqID
}

// CommittedSteps returns the number of successfully committed [StepTransaction] steps on s.
func (s *SequencePlanScope) CommittedSteps() int {
	if s == nil {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.committedSteps
}

// RegisterBuffer registers a named buffer with s under role, copying initial into
// scope-owned storage and associating an optional onClose cleanup callback.
func (s *SequencePlanScope) RegisterBuffer(name string, role BufferRole, initial []byte, onClose func() error) error {
	if s == nil {
		return errors.New("cudaplan: nil sequence plan scope")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return ErrClosed
	}
	if s.activeTx != nil {
		return fmt.Errorf("%w: cannot register buffer %q while step transaction is active", ErrInvocationInFlight, name)
	}
	if strings.TrimSpace(name) == "" {
		return errors.New("cudaplan: empty buffer name")
	}
	if !role.Valid() || role == RoleEphemeralStep {
		return fmt.Errorf("cudaplan: invalid persistent buffer role %v for %q", role, name)
	}
	if initial == nil {
		return fmt.Errorf("%w: buffer %q", ErrNilBuffer, name)
	}
	if _, exists := s.buffers[name]; exists {
		return fmt.Errorf("cudaplan: buffer %q already registered in sequence %q", name, s.seqID)
	}

	copied := make([]byte, len(initial))
	copy(copied, initial)
	s.buffers[name] = &registeredSequenceBuffer{
		name:    name,
		role:    role,
		data:    copied,
		onClose: onClose,
	}
	s.order = append(s.order, name)
	return nil
}

// BufferBytes returns the live byte slice for a registered buffer name.
func (s *SequencePlanScope) BufferBytes(name string) ([]byte, bool) {
	if s == nil {
		return nil, false
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	buf, ok := s.buffers[name]
	if !ok || buf == nil {
		return nil, false
	}
	return buf.data, true
}

// MutateBuffer writes src into the registered buffer name starting at offset.
func (s *SequencePlanScope) MutateBuffer(name string, offset int, src []byte) error {
	if s == nil {
		return errors.New("cudaplan: nil sequence plan scope")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return ErrClosed
	}
	buf, ok := s.buffers[name]
	if !ok || buf == nil {
		return fmt.Errorf("%w: buffer %q", ErrMissingBinding, name)
	}
	if offset < 0 || offset > len(buf.data) || len(src) > len(buf.data)-offset {
		return fmt.Errorf("%w: mutate buffer %q range [%d, %d) out of bounds for length %d",
			ErrShapeMismatch, name, offset, offset+len(src), len(buf.data))
	}
	copy(buf.data[offset:offset+len(src)], src)
	return nil
}

// BeginStep starts a new [StepTransaction] on s, capturing SHA-256 digests of all
// [RoleReadOnly] buffers and byte-for-byte snapshots of all [RoleReadWriteTransactional]
// buffers. Only one step transaction may be active on a scope at a time.
func (s *SequencePlanScope) BeginStep() (*StepTransaction, error) {
	if s == nil {
		return nil, errors.New("cudaplan: nil sequence plan scope")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil, ErrClosed
	}
	if s.activeTx != nil {
		return nil, fmt.Errorf("%w: sequence %q already has an active step transaction", ErrInvocationInFlight, s.seqID)
	}

	tx := &StepTransaction{
		scope:                  s,
		readOnlyDigests:        make(map[string][32]byte),
		readOnlySnapshots:      make(map[string][]byte),
		transactionalSnapshots: make(map[string][]byte),
		writeOnlySnapshots:     make(map[string][]byte),
	}

	for _, name := range s.order {
		buf := s.buffers[name]
		if buf == nil {
			continue
		}
		switch buf.role {
		case RoleReadOnly:
			tx.readOnlyDigests[name] = sha256.Sum256(buf.data)
			snap := make([]byte, len(buf.data))
			copy(snap, buf.data)
			tx.readOnlySnapshots[name] = snap
		case RoleReadWriteTransactional:
			snap := make([]byte, len(buf.data))
			copy(snap, buf.data)
			tx.transactionalSnapshots[name] = snap
		case RoleWriteOnly:
			snap := make([]byte, len(buf.data))
			copy(snap, buf.data)
			tx.writeOnlySnapshots[name] = snap
		}
	}

	s.activeTx = tx
	return tx, nil
}

// Close releases all registered buffers via their onClose callbacks. If any callback
// returns an error, Close retains the unclosed entries so a retry of Close can complete
// cleanup without double-releasing already-closed buffers.
func (s *SequencePlanScope) Close() error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	s.closed = true

	if s.activeTx != nil {
		for _, lease := range s.activeTx.leases {
			if !lease.Released() {
				if err := lease.Release(); err != nil {
					return fmt.Errorf("cudaplan: close active ephemeral lease %q: %w", lease.Name(), err)
				}
			}
		}
		s.activeTx.rolledBack = true
		s.activeTx = nil
	}

	for _, name := range s.order {
		buf, ok := s.buffers[name]
		if !ok || buf == nil {
			continue
		}
		if buf.onClose != nil {
			if err := buf.onClose(); err != nil {
				return fmt.Errorf("cudaplan: close buffer %q in sequence %q: %w", name, s.seqID, err)
			}
		}
		clear(buf.data)
		delete(s.buffers, name)
	}
	s.order = nil
	return nil
}

// StepTransaction manages a single execution step within a [SequencePlanScope],
// enforcing [RoleReadOnly] immutability, [RoleEphemeralStep] lease release, and
// atomic rollback of [RoleReadWriteTransactional] state on fault or cancellation.
type StepTransaction struct {
	scope                  *SequencePlanScope
	readOnlyDigests        map[string][32]byte
	readOnlySnapshots      map[string][]byte
	transactionalSnapshots map[string][]byte
	writeOnlySnapshots     map[string][]byte
	leases                 []*OwnedBufferLease
	committed              bool
	rolledBack             bool
}

// AcquireEphemeral allocates a step-scoped [OwnedBufferLease] with role [RoleEphemeralStep],
// enforcing the parent scope's maximum ephemeral byte budget ([ErrWorkspaceBudgetExceeded]).
func (tx *StepTransaction) AcquireEphemeral(name string, sizeBytes int, onRelease func() error) (*OwnedBufferLease, error) {
	if tx == nil || tx.scope == nil {
		return nil, errors.New("cudaplan: nil step transaction")
	}
	s := tx.scope
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return nil, ErrClosed
	}
	if tx.committed || tx.rolledBack {
		return nil, errors.New("cudaplan: step transaction already finalized")
	}
	if strings.TrimSpace(name) == "" {
		return nil, errors.New("cudaplan: empty ephemeral buffer name")
	}
	if sizeBytes <= 0 {
		return nil, fmt.Errorf("cudaplan: invalid ephemeral buffer size %d for %q", sizeBytes, name)
	}

	active := int(s.activeEphemeralBytes.Load())
	if sizeBytes > s.maxEphemeralBytes-active {
		return nil, fmt.Errorf("%w: ephemeral lease %q (%d bytes) with %d active bytes exceeds budget of %d bytes",
			ErrWorkspaceBudgetExceeded, name, sizeBytes, active, s.maxEphemeralBytes)
	}

	s.activeEphemeralBytes.Add(int64(sizeBytes))
	lease := &OwnedBufferLease{
		name:      name,
		role:      RoleEphemeralStep,
		data:      make([]byte, sizeBytes),
		onRelease: onRelease,
		afterRelease: func() {
			s.activeEphemeralBytes.Add(-int64(sizeBytes))
		},
	}
	tx.leases = append(tx.leases, lease)
	return lease, nil
}

func (tx *StepTransaction) restoreSnapshotsLocked() {
	s := tx.scope
	for _, name := range s.order {
		buf, ok := s.buffers[name]
		if !ok || buf == nil {
			continue
		}
		switch buf.role {
		case RoleReadOnly:
			if snap, ok := tx.readOnlySnapshots[name]; ok && len(buf.data) == len(snap) {
				copy(buf.data, snap)
			}
		case RoleReadWriteTransactional:
			if snap, ok := tx.transactionalSnapshots[name]; ok && len(buf.data) == len(snap) {
				copy(buf.data, snap)
			}
		case RoleWriteOnly:
			if snap, ok := tx.writeOnlySnapshots[name]; ok && len(buf.data) == len(snap) {
				copy(buf.data, snap)
			}
		}
	}
}

// Commit verifies that all [RoleReadOnly] buffer SHA-256 digests are unchanged and
// that all [RoleEphemeralStep] leases acquired during the step have been released.
// If any read-only buffer was mutated or any ephemeral lease remains unreleased,
// Commit automatically rolls back transactional buffers to their pre-step snapshots
// and returns a descriptive error without incrementing [SequencePlanScope.CommittedSteps].
func (tx *StepTransaction) Commit() error {
	if tx == nil || tx.scope == nil {
		return errors.New("cudaplan: nil step transaction")
	}
	s := tx.scope
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return ErrClosed
	}
	if tx.committed {
		return errors.New("cudaplan: step transaction already committed")
	}
	if tx.rolledBack {
		return errors.New("cudaplan: step transaction already rolled back")
	}

	var violations []string
	for _, name := range s.order {
		buf, ok := s.buffers[name]
		if !ok || buf == nil || buf.role != RoleReadOnly {
			continue
		}
		wantDigest, hasDigest := tx.readOnlyDigests[name]
		gotDigest := sha256.Sum256(buf.data)
		if !hasDigest || gotDigest != wantDigest || !bytesEqual(buf.data, tx.readOnlySnapshots[name]) {
			violations = append(violations, fmt.Sprintf(
				"read-only buffer %q mutated (sha256 got %s, want %s)",
				name, hex.EncodeToString(gotDigest[:]), hex.EncodeToString(wantDigest[:]),
			))
		}
	}

	for _, lease := range tx.leases {
		if !lease.Released() {
			violations = append(violations, fmt.Sprintf("ephemeral lease %q not released before commit", lease.Name()))
		}
	}

	if len(violations) > 0 {
		tx.restoreSnapshotsLocked()
		tx.rolledBack = true
		if s.activeTx == tx {
			s.activeTx = nil
		}
		return fmt.Errorf("cudaplan: commit rejected for sequence %q: %s", s.seqID, strings.Join(violations, "; "))
	}

	s.committedSteps++
	tx.committed = true
	if s.activeTx == tx {
		s.activeTx = nil
	}
	return nil
}

// Rollback restores all [RoleReadWriteTransactional] buffers (and any mutated
// [RoleReadOnly] or [RoleWriteOnly] buffers) to their pre-step snapshots and releases
// any still-held [RoleEphemeralStep] leases. Rollback is safe to call on context
// cancellation or kernel fault without affecting sibling [SequencePlanScope] instances.
func (tx *StepTransaction) Rollback() error {
	if tx == nil || tx.scope == nil {
		return errors.New("cudaplan: nil step transaction")
	}
	s := tx.scope
	s.mu.Lock()
	defer s.mu.Unlock()

	if tx.committed {
		return errors.New("cudaplan: cannot roll back committed step transaction")
	}

	tx.restoreSnapshotsLocked()
	if s.activeTx == tx {
		s.activeTx = nil
	}

	for _, lease := range tx.leases {
		if !lease.Released() {
			if err := lease.Release(); err != nil {
				return fmt.Errorf("cudaplan: rollback ephemeral lease %q in sequence %q: %w", lease.Name(), s.seqID, err)
			}
		}
	}

	tx.rolledBack = true
	return nil
}

func bytesEqual(a, b []byte) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
