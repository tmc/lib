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

func (s *Scheduler) coalesceWaitStep(queued []*sequence, now time.Time, step schedulerSettings) time.Duration {
	wait := step.burstCoalesce()
	if len(queued) == 0 || wait <= 0 {
		return 0
	}
	return max(0, queued[0].queuedAt.Add(wait).Sub(now))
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
