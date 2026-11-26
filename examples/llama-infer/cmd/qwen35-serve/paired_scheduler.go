package main

import "fmt"

// pairedDecodeStep may decline before changing state. A successful step commits
// one or two inputs per slot. If any result would terminate the cohort, the
// backend must commit only the first input for every slot.
type pairedDecodeStep func(tokens, slots, positions []int32, stopOnEOS []bool, permitSecond func() bool) ([]pairedDecodeOutput, bool, error)

type pairedDecodeOutput struct {
	first, second int32
	hasSecond     bool
}

func (s *batchServer) tryPairedDecode(batch []*activeSlot, tokens, slots, positions []int32) ([]pairedDecodeOutput, bool, error) {
	if s.pair == nil || s.maxBatch != 8 || len(batch) != 7 {
		return nil, false, nil
	}
	stopOnEOS := make([]bool, len(batch))
	for i, as := range batch {
		if as.job.cancelled() || as.pending || as.job.nonGreedy || len(as.job.stops) != 0 ||
			as.job.maxTokens-len(as.generated) < 3 || int(as.pos)+2 >= s.maxSeq-1 {
			return nil, false, nil
		}
		stopOnEOS[i] = !as.job.ignoreEOS
	}
	eligible := func() bool {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.stopping || len(s.queue) != 0 {
			return false
		}
		for _, as := range batch {
			if as.job.cancelled() {
				return false
			}
		}
		return true
	}
	if !eligible() {
		return nil, false, nil
	}

	// Seal the second-state decision once, after verification. Jobs arriving
	// before the seal cause a first-only commit. Intake after the seal waits
	// until the paired step returns. The scheduler then publishes both
	// committed outputs before admitting any new job.
	var checked, sealed bool
	permitSecond := func() bool {
		if checked {
			return sealed
		}
		checked = true
		if !s.reserveAdmission(nil) {
			return false
		}
		if !eligible() {
			s.releaseAdmission()
			return false
		}
		sealed = true
		return true
	}
	defer func() {
		if sealed {
			s.releaseAdmission()
		}
	}()
	out, used, err := s.pair(tokens, slots, positions, stopOnEOS, permitSecond)
	if err != nil || !used {
		return nil, used, err
	}
	if len(out) != len(batch) {
		return nil, true, fmt.Errorf("paired decode returned %d rows for %d slots", len(out), len(batch))
	}
	terminal, paired := false, false
	for i, row := range out {
		paired = paired || row.hasSecond
		if stopOnEOS[i] && (s.tok.IsStopToken(row.first) || row.hasSecond && s.tok.IsStopToken(row.second)) {
			terminal = true
		}
	}
	if paired && !sealed {
		return nil, true, fmt.Errorf("paired decode returned a second token without sealing admission")
	}
	if terminal && paired {
		return nil, true, fmt.Errorf("paired decode returned a second token for a terminating cohort")
	}
	return out, true, nil
}

func (s *batchServer) emitDecoded(slots []*activeSlot, as *activeSlot, token int32) {
	as.pos++
	as.lastTok = token
	s.handleGeneratedToken(slots, as, token)
}

func (s *batchServer) emitPaired(slots, batch []*activeSlot, out []pairedDecodeOutput) {
	for i, as := range batch {
		row := out[i]
		s.emitDecoded(slots, as, row.first)
		if row.hasSecond && slots[as.slot] == as {
			as.pending, as.pendingTok = true, row.second
		}
	}
}

// drainPaired emits already verified tokens before any slot is admitted or
// used for another model step. It consumes no target work.
func (s *batchServer) drainPaired(slots []*activeSlot) {
	for _, as := range slots {
		if as != nil && as.pending {
			token := as.pendingTok
			as.pending, as.pendingTok = false, 0
			s.emitDecoded(slots, as, token)
		}
	}
}
