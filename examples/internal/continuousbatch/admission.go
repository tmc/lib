package continuousbatch

import (
	"time"

	"github.com/tmc/lib/examples/internal/servesettings"
)

// AdmissionDecision records why queued requests were held or dispatched.
// Deadline is the oldest request's fixed coalescing deadline.
type AdmissionDecision struct {
	SettingsGeneration uint64    `json:"settings_generation"`
	RequestIDs         []string  `json:"request_ids"`
	Reason             string    `json:"reason"`
	Deadline           time.Time `json:"deadline,omitempty"`
}

// Admit returns how many of queued waiting requests may start prefill when
// running requests, decoding or prefilling, hold slots out of maxActive.
// It is the scheduler's admission rule; the pdsim simulator calls it too,
// so the rule exists in one copy.
func Admit(queued, maxActive, running int) int {
	return max(0, min(queued, maxActive-running))
}

// schedulerSettings pins one immutable settings generation for a scheduler
// decision. The fixed config is retained for callers without a manager.
type schedulerSettings struct {
	snapshot *servesettings.Snapshot
	config   Config
}

func (s *Scheduler) stepSettings() schedulerSettings {
	step := schedulerSettings{config: s.cfg}
	if s.cfg.Settings != nil {
		step.snapshot = s.cfg.Settings.Snapshot()
	}
	return step
}

func (step schedulerSettings) batchWait() time.Duration {
	if step.snapshot != nil {
		return time.Duration(step.snapshot.Scheduler.BatchWaitMS * float64(time.Millisecond))
	}
	return step.config.BatchWait
}

func (step schedulerSettings) burstCoalesce() time.Duration {
	if step.snapshot != nil {
		return time.Duration(step.snapshot.Scheduler.BurstCoalesceMS * float64(time.Millisecond))
	}
	return step.config.BurstCoalesce
}

func (step schedulerSettings) maxActive() int {
	if step.snapshot != nil {
		return min(step.config.MaxActive, step.snapshot.Admission.MaxActive)
	}
	return step.config.MaxActive
}

// CoalesceHold returns how much longer queued prompts are held so that a
// burst admits together: until the oldest, queued at oldest, reaches age
// wait. Zero admits now. It is the scheduler's BurstCoalesce rule; the
// pdsim simulator calls it too.
func CoalesceHold(oldest, now time.Time, wait time.Duration) time.Duration {
	if wait <= 0 {
		return 0
	}
	return max(0, oldest.Add(wait).Sub(now))
}

// DecodeDeadline returns when the next decode step starts. A zero
// deadline opens a window of wait at now; an open window is kept while
// admission and prefill events arrive, since resetting it on every arrival
// would let a saturated submit stream starve active generation. It is the
// scheduler's BatchWait rule; the pdsim simulator calls it too.
func DecodeDeadline(deadline, now time.Time, wait time.Duration) time.Time {
	if deadline.IsZero() {
		return now.Add(wait)
	}
	return deadline
}

func (s *Scheduler) coalesceWaitStep(queued []*sequence, now time.Time, step schedulerSettings) time.Duration {
	if len(queued) == 0 {
		return 0
	}
	return CoalesceHold(queued[0].queuedAt, now, step.burstCoalesce())
}

func (s *Scheduler) observeAdmissionStep(queued []*sequence, reason string, step schedulerSettings) {
	if s.cfg.ObserveAdmission == nil || step.snapshot != nil && !step.snapshot.Scheduler.AdmissionLog {
		return
	}
	d := AdmissionDecision{Reason: reason}
	if step.snapshot != nil {
		d.SettingsGeneration = step.snapshot.Generation
	}
	for _, seq := range queued {
		d.RequestIDs = append(d.RequestIDs, seq.state.ID)
	}
	if wait := step.burstCoalesce(); len(queued) > 0 && wait > 0 {
		d.Deadline = queued[0].queuedAt.Add(wait)
	}
	s.cfg.ObserveAdmission(d)
}
