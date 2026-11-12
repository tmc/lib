package cuptipcsampling

import (
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/internal/cuptiowner"
)

// samplingSession joins control, configured output, and a distinct drain
// buffer. Its owner serializes access and records each returned batch with
// range/process/module identity. It does not synchronize or replay a workload.
type samplingSession struct {
	device          uint32
	driverVersion   int
	cuptiLibrary    string
	nvperfHost      string
	lease           *cuptiowner.Lease
	control         *samplingControl
	drain           *samplingBuffer
	ring            *RingBuffer
	names           *samplingNames
	nameMu          sync.Mutex
	consumerMu      sync.Mutex
	consumers       uint
	consumerErr     error
	consumerLoss    bool
	query           func(*cupti.PCSamplingGetDataParams) error
	maxReads, reads uint
	closed          bool
	lossObserved    bool
	final           samplingBatch
	finalErr        error

	// Totals over every valid batch the session has produced, by Read, by
	// a concurrent drain, and as the final batch.
	countMu                     sync.Mutex
	samples, nonUser, pcRecords uint64
	droppedTotal                uint64
}

// account adds a produced batch to the session totals.
func (s *samplingSession) account(b samplingBatch) {
	if !b.valid {
		return
	}
	s.countMu.Lock()
	defer s.countMu.Unlock()
	s.samples += b.total
	s.nonUser += b.nonUser
	s.droppedTotal += b.dropped
	s.pcRecords += uint64(len(b.pcs))
}

// counts returns the session totals.
func (s *samplingSession) counts() (samples, nonUser, dropped, pcRecords uint64) {
	s.countMu.Lock()
	defer s.countMu.Unlock()
	return s.samples, s.nonUser, s.droppedTotal, s.pcRecords
}

func (s *samplingSession) begin() error {
	if s.control == nil || s.control.config == nil || s.drain == nil || s.names == nil || s.query == nil || s.maxReads == 0 || s.closed || s.drain == s.control.config.output {
		return errors.New("cuptipcsampling: invalid sampling session")
	}
	if err := s.reserveRead(); err != nil {
		return err
	}
	if err := s.acquire(); err != nil {
		return err
	}
	if err := s.control.prepare(); err != nil {
		s.control.failed = true
		return err
	}
	if err := s.control.start(); err != nil {
		return err
	}
	return nil
}

func (s *samplingSession) reserveRead() error {
	// Preserve worst-case name storage for disable's configured buffer, even
	// when all names returned by this read are new to the session.
	a, b := len(s.drain.pcs), len(s.control.config.output.pcs)
	if a > int(^uint(0)>>1)-b {
		return errors.New("cuptipcsampling: name reservation overflows")
	}
	return s.names.reserve(a + b)
}

func (s *samplingSession) read() (samplingBatch, error) {
	_, consumerErr, _ := s.consumerState()
	if consumerErr != nil {
		s.control.failed = true
		return samplingBatch{}, consumerErr
	}
	if s.closed || s.control == nil || !s.control.enabled || s.control.failed {
		return samplingBatch{}, errors.New("cuptipcsampling: sampling session cannot read")
	}
	if s.reads >= s.maxReads {
		s.control.failed = true
		return samplingBatch{}, errors.New("cuptipcsampling: sampling read budget exhausted")
	}
	s.nameMu.Lock()
	err := s.reserveRead()
	s.nameMu.Unlock()
	if err != nil {
		s.control.failed = true
		return samplingBatch{}, err
	}
	s.reads++

	var (
		batch samplingBatch
	)
	if s.ring != nil {
		slot, aErr := s.ring.Acquire()
		if aErr != nil {
			s.lossObserved = true
			s.control.failed = true
			return samplingBatch{}, aErr
		}
		s.nameMu.Lock()
		batch, err = slot.sampling.drainOwned(s.control.ctx, s.control.version, s.query, s.names)
		s.nameMu.Unlock()
		s.ring.Release(slot)
	} else {
		s.nameMu.Lock()
		batch, err = s.drain.drainOwned(s.control.ctx, s.control.version, s.query, s.names)
		s.nameMu.Unlock()
	}

	if batch.dropped != 0 || batch.hardwareFull != 0 {
		s.lossObserved = true
	}
	if err != nil {
		s.control.failed = true
	}
	s.account(batch)
	return batch, err
}

// finish requires the declared workload boundary and completion of every
// consumer sharing native names. Failed disable retains all storage for an
// explicit retry. After successful disable, final output is copied before
// freeing tracked names or unpinning buffers. Invalid native output remains
// diagnostic; unvalidated addresses are never passed to free.
func (s *samplingSession) finish(sharingComplete bool) (samplingBatch, error) {
	if s.closed {
		return s.final, s.finalErr
	}
	consumers, consumerErr, consumerLoss := s.consumerState()
	if !sharingComplete || consumers != 0 || (s.ring != nil && s.ring.Stats().Ready != 0) || s.control == nil || s.control.config == nil || s.drain == nil || s.names == nil {
		return samplingBatch{}, errors.New("cuptipcsampling: sampling consumers have not completed")
	}
	stopErr := s.control.shutdown()
	if !s.control.canRelease() {
		return samplingBatch{}, stopErr
	}
	s.nameMu.Lock()
	batch, copyErr := s.control.config.output.snapshotOwned(s.names)
	s.nameMu.Unlock()
	var lossErr error
	if s.lossObserved || consumerLoss || batch.remaining != 0 || batch.dropped != 0 || batch.hardwareFull != 0 {
		lossErr = fmt.Errorf("cuptipcsampling: final sampling output has loss or remaining PCs: remaining %d, dropped %d, hardware buffer full %d, earlier read loss %v, consumer loss %v",
			batch.remaining, batch.dropped, batch.hardwareFull, s.lossObserved, consumerLoss)
	}
	s.account(batch)
	samples, nonUser, dropped, pcRecords := s.counts()
	s.final, s.finalErr = batch, errors.Join(stopErr, copyErr, lossErr, consumerErr,
		unattributed(samples, nonUser, dropped, pcRecords, s.control.version, s.driverVersion, s.nvperfHost),
		// Start admitted the context with none, so any are the session's.
		moduleProfiled(cuptiowner.ModulesProfiled(uintptr(s.control.ctx))))
	if s.control.failed && s.finalErr == nil {
		s.finalErr = errors.New("cuptipcsampling: sampling session previously failed")
	}
	if s.finalErr != nil {
		s.control.failed = true
	}
	s.nameMu.Lock()
	s.names.release()
	s.nameMu.Unlock()
	if s.ring != nil {
		s.ring.Close()
	} else {
		s.drain.release()
	}
	s.control.config.output.release()
	s.control.config.release()
	s.closed = true
	s.releaseOwnership()
	return s.final, s.finalErr
}

func (s *samplingSession) consumerState() (uint, error, bool) {
	s.consumerMu.Lock()
	defer s.consumerMu.Unlock()
	return s.consumers, s.consumerErr, s.consumerLoss
}
