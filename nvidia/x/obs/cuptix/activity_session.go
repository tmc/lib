package cuptix

import (
	"errors"
)

// Session owns an activity collection. A Session must not be copied after use.
// Close drains activity buffers but does not synchronize application GPU work.
type ActivitySession struct {
	owner      *activityOwner
	collection *collection
}

// Result is a snapshot of collection data and losses. Records own their data.
// A clean result requires a closed session, nonzero complete records, no pending
// buffers, no losses, and no errors; it is not a performance qualification.
type ActivityResult struct {
	Records           []ActivityRecord
	Closed            bool
	PendingBuffers    int
	RefusedBuffers    uint64
	IncompleteRecords uint64
	DiscardedRecords  uint64
	DroppedRecords    uint64
	CallbackErrors    uint64
	TotalDriverAPIs   uint64
	KeptDriverAPIs    uint64
	DroppedDriverAPIs uint64
	CallbackNanos     uint64
	FirstError        error
}

// CheckFirewall returns [ErrBlindAPIFirewall] if all driver API records were
// dropped while device work or driver API calls occurred.
func (r ActivityResult) CheckFirewall() error {
	var deviceWork uint64
	for _, rec := range r.Records {
		if isDeviceExecutionKind(rec.Kind) {
			deviceWork++
		}
	}
	return FirewallStats{
		TotalDriverAPIs:   r.TotalDriverAPIs,
		KeptDriverAPIs:    r.KeptDriverAPIs,
		DroppedDriverAPIs: r.DroppedDriverAPIs,
		CallbackNanos:     r.CallbackNanos,
	}.CheckBlind(deviceWork)
}

// Close stops owned activity kinds and flushes their buffers. Native cleanup
// failures retain ownership for a later retry. Close leaves the process-wide
// activity callbacks registered for reuse by Start. Callers must synchronize their
// workload before Close if they require complete device timestamps.
func (s *ActivitySession) Close() error {
	if s == nil {
		return nil
	}
	if s.owner == nil {
		return errors.New("cuptiactivity: uninitialized session")
	}
	s.owner.mu.Lock()
	alreadyClosed := s.owner.closed
	s.owner.mu.Unlock()
	if alreadyClosed {
		return nil
	}
	if err := s.owner.close(); err != nil {
		return err
	}
	if s.collection != nil {
		if err := s.collection.checkBlindFirewall(); err != nil {
			return err
		}
	}
	return nil
}

// Result returns a copied snapshot. A snapshot taken before Close is not final.
func (s *ActivitySession) Result() ActivityResult {
	if s == nil || s.owner == nil || s.collection == nil {
		return ActivityResult{FirstError: errors.New("cuptiactivity: uninitialized session")}
	}
	s.owner.mu.Lock()
	closed := s.owner.closed
	s.owner.mu.Unlock()
	c := s.collection
	c.mu.Lock()
	r := ActivityResult{
		Records: append([]ActivityRecord(nil), c.records...), Closed: closed,
		IncompleteRecords: c.incomplete, DiscardedRecords: c.discarded,
		DroppedRecords: c.nativeDropped, CallbackErrors: c.failures,
		TotalDriverAPIs: c.totalDriverAPIs, KeptDriverAPIs: c.keptDriverAPIs,
		DroppedDriverAPIs: c.droppedDriverAPIs, CallbackNanos: c.callbackNanos,
		FirstError: c.firstError,
	}
	c.mu.Unlock()
	r.PendingBuffers, r.RefusedBuffers = c.pool.status()
	return r
}
