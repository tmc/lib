package hotreload

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/driver"
)

// Sentinel errors returned by [Ratchet].
var (
	ErrHypothesisRefuted = errors.New("hotreload: hypothesis key already refuted")
	ErrQueueEmpty        = errors.New("hotreload: hypothesis queue is empty")
)

// Hypothesis status values.
const (
	HypothesisQueued         = "queued"
	HypothesisRunning        = "running"
	HypothesisAccepted       = "accepted"
	HypothesisRefuted        = "refuted"
	HypothesisSkippedRefuted = "skipped_refuted"
	HypothesisFailed         = "failed"
	HypothesisTimedOut       = "timed_out"
)

// Hypothesis describes one candidate optimization queued for the [Ratchet].
type Hypothesis struct {
	ID       string        `json:"id"`
	Key      string        `json:"key"`
	SlotName string        `json:"slot_name"`
	Summary  string        `json:"summary"`
	Source   string        `json:"source"`
	Launch   LaunchConfig  `json:"launch"`
	Fidelity FidelityLevel `json:"fidelity,omitempty"`
	Status   string        `json:"status"`
}

// BestState tracks the currently promoted best candidate.
type BestState struct {
	GenerationID int          `json:"generation_id"`
	Digest       string       `json:"digest"`
	Source       string       `json:"source,omitempty"`
	Launch       LaunchConfig `json:"launch"`
	StagingRef   string       `json:"staging_ref,omitempty"`
	Score        ScoreResult  `json:"score"`
}

// AttemptRecord captures one executed or rejected ratchet attempt, including
// its isolated staging ref (never auto-merged to main).
type AttemptRecord struct {
	GenerationID    int          `json:"generation_id"`
	RunID           string       `json:"run_id"`
	HypothesisID    string       `json:"hypothesis_id"`
	HypothesisKey   string       `json:"hypothesis_key"`
	SlotName        string       `json:"slot_name"`
	CandidateDigest string       `json:"candidate_digest"`
	StagingRef      string       `json:"staging_ref"`
	Score           *ScoreResult `json:"score,omitempty"`
	PromotionPassed bool         `json:"promotion_passed"`
	Promoted        bool         `json:"promoted"`
	RecoveredFault  bool         `json:"recovered_fault,omitempty"`
	Err             string       `json:"err,omitempty"`
	StartedAt       time.Time    `json:"started_at"`
	FinishedAt      time.Time    `json:"finished_at"`
}

// FaultRecovery configures automatic worker restart on CUDA context poison
// (illegal address, trap, or hang watchdog timeout) without losing the
// session's RunID or monotonic GenerationID sequence.
type FaultRecovery struct {
	// MaxRestarts bounds automatic worker restarts per Ratchet. Zero defaults to 3.
	MaxRestarts int

	// RestartFunc restarts the GPU worker process and restores session state.
	RestartFunc func(ctx context.Context, reason string) error

	// IsPoisoned classifies errors that require a worker restart.
	// When nil, [IsContextPoisonError] is used.
	IsPoisoned func(err error) bool
}

// IsContextPoisonError reports whether err indicates a poisoned CUDA context
// (illegal address, hardware trap, destroyed context, or watchdog timeout).
func IsContextPoisonError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, driver.ErrIllegalAddress) ||
		errors.Is(err, driver.ErrAssert) ||
		errors.Is(err, driver.ErrLaunchTimeout) ||
		errors.Is(err, driver.ErrContextIsDestroyed) {
		return true
	}
	msg := strings.ToLower(err.Error())
	for _, needle := range []string{
		"cudaerrorillegaladdress",
		"illegal memory access",
		"illegal address",
		"cudaerrordeviceassert",
		"cudaerrorlaunchtimeout",
		"warp illegal",
		"trap",
		"context is destroyed",
		"watchdog timeout",
	} {
		if strings.Contains(msg, needle) {
			return true
		}
	}
	return false
}

// EvaluateFunc compiles, runs, and scores candidate h against best.
type EvaluateFunc func(ctx context.Context, h Hypothesis, best BestState) (ScoreResult, error)

// PromotionGateFunc runs an optional final gate (such as compute-sanitizer or
// fidelity-b verification) before advancing the ratchet's best pointer.
type PromotionGateFunc func(ctx context.Context, h Hypothesis, score ScoreResult) error

// RatchetConfig configures a [Ratchet].
type RatchetConfig struct {
	Session        *Session
	Registry       *SlotRegistry
	AttemptTimeout time.Duration
	FaultRecovery  FaultRecovery
	PromotionGate  PromotionGateFunc
	StagingPrefix  string
}

// Ratchet coordinates autonomous optimization attempts with a hypothesis queue,
// per-attempt time box, refuted-key memory, fault recovery, and strict
// best-so-far promotion gating.
type Ratchet struct {
	mu             sync.Mutex
	sess           *Session
	registry       *SlotRegistry
	attemptTimeout time.Duration
	fault          FaultRecovery
	promotionGate  PromotionGateFunc
	stagingPrefix  string

	queue    []Hypothesis
	refuted  map[string]struct{}
	best     BestState
	attempts []AttemptRecord
	restarts int
}

// NewRatchet creates a [Ratchet] bound to cfg.Session (or a new session if nil).
func NewRatchet(cfg RatchetConfig) *Ratchet {
	sess := cfg.Session
	if sess == nil {
		sess = NewSession("", 0)
	}
	timeout := cfg.AttemptTimeout
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	prefix := cfg.StagingPrefix
	if prefix == "" {
		prefix = "refs/staging"
	}
	fault := cfg.FaultRecovery
	if fault.MaxRestarts <= 0 {
		fault.MaxRestarts = 3
	}
	if fault.IsPoisoned == nil {
		fault.IsPoisoned = IsContextPoisonError
	}
	return &Ratchet{
		sess:           sess,
		registry:       cfg.Registry,
		attemptTimeout: timeout,
		fault:          fault,
		promotionGate:  cfg.PromotionGate,
		stagingPrefix:  strings.TrimRight(prefix, "/"),
		refuted:        make(map[string]struct{}),
	}
}

// Session returns the underlying [Session] whose RunID and GenerationID remain
// monotonic across fault recoveries.
func (r *Ratchet) Session() *Session {
	return r.sess
}

// SeedRefuted pre-populates refuted hypothesis keys or source digests (for
// example from prior notebooks) so they are never retried.
func (r *Ratchet) SeedRefuted(keys ...string) {
	r.mu.Lock()
	for _, k := range keys {
		if k != "" {
			r.refuted[k] = struct{}{}
		}
	}
	r.mu.Unlock()
}

// IsRefuted reports whether key has been marked refuted.
func (r *Ratchet) IsRefuted(key string) bool {
	if key == "" {
		return false
	}
	r.mu.Lock()
	_, ok := r.refuted[key]
	r.mu.Unlock()
	return ok
}

// RefutedKeys returns all refuted keys in sorted order.
func (r *Ratchet) RefutedKeys() []string {
	r.mu.Lock()
	out := make([]string, 0, len(r.refuted))
	for k := range r.refuted {
		out = append(out, k)
	}
	r.mu.Unlock()
	sort.Strings(out)
	return out
}

// Restarts returns the number of automatic worker restarts performed.
func (r *Ratchet) Restarts() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.restarts
}

// Best returns the current best-so-far state.
func (r *Ratchet) Best() BestState {
	r.mu.Lock()
	defer r.mu.Unlock()
	cp := r.best
	cp.Launch.ParamSizes = slices.Clone(r.best.Launch.ParamSizes)
	return cp
}

// Attempts returns a copy of all recorded attempts.
func (r *Ratchet) Attempts() []AttemptRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.attempts)
}

// Enqueue adds h to the hypothesis queue, rejecting keys that are already
// refuted with [ErrHypothesisRefuted].
func (r *Ratchet) Enqueue(h Hypothesis) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if h.Key != "" {
		if _, ok := r.refuted[h.Key]; ok {
			return fmt.Errorf("%w: %s", ErrHypothesisRefuted, h.Key)
		}
	}
	if h.Status == "" {
		h.Status = HypothesisQueued
	}
	h.Launch.ParamSizes = slices.Clone(h.Launch.ParamSizes)
	r.queue = append(r.queue, h)
	return nil
}

// RunNext dequeues and evaluates the next hypothesis under the configured
// attempt timeout, promotion gate, and fault-recovery policy.
func (r *Ratchet) RunNext(ctx context.Context, eval EvaluateFunc) (AttemptRecord, error) {
	if eval == nil {
		return AttemptRecord{}, fmt.Errorf("hotreload: ratchet eval func is required")
	}

	r.mu.Lock()
	if len(r.queue) == 0 {
		r.mu.Unlock()
		return AttemptRecord{}, ErrQueueEmpty
	}
	h := r.queue[0]
	r.queue = r.queue[1:]
	if h.Key != "" {
		if _, ok := r.refuted[h.Key]; ok {
			r.mu.Unlock()
			return AttemptRecord{}, fmt.Errorf("%w: %s", ErrHypothesisRefuted, h.Key)
		}
	}
	best := r.best
	r.mu.Unlock()

	started := time.Now().UTC()

	// Validate candidate against slot registry if configured.
	var digest string
	if r.registry != nil && h.SlotName != "" {
		var err error
		digest, err = r.registry.ValidateCandidate(h.SlotName, h.Source, h.Launch)
		if err != nil {
			r.markRefuted(h.Key, "")
			return AttemptRecord{
				RunID:         r.sess.RunID(),
				HypothesisID:  h.ID,
				HypothesisKey: h.Key,
				SlotName:      h.SlotName,
				Err:           err.Error(),
				StartedAt:     started,
				FinishedAt:    time.Now().UTC(),
			}, err
		}
	} else {
		digest = SourceSHA256(h.Source)
	}

	if r.IsRefuted(digest) {
		return AttemptRecord{}, fmt.Errorf("%w: digest %s", ErrHypothesisRefuted, digest)
	}

	g := r.sess.BeginAttempt(digest)
	shortDigest := digest
	if len(shortDigest) > 12 {
		shortDigest = shortDigest[:12]
	}
	stagingRef := fmt.Sprintf("%s/%s/gen-%d-%s", r.stagingPrefix, r.sess.RunID(), g.ID, shortDigest)

	rec := AttemptRecord{
		GenerationID:    g.ID,
		RunID:           r.sess.RunID(),
		HypothesisID:    h.ID,
		HypothesisKey:   h.Key,
		SlotName:        h.SlotName,
		CandidateDigest: digest,
		StagingRef:      stagingRef,
		StartedAt:       started,
	}

	attemptCtx, cancel := context.WithTimeout(ctx, r.attemptTimeout)
	score, evalErr := eval(attemptCtx, h, best)
	cancel()

	if evalErr != nil {
		rec.Err = evalErr.Error()
		if r.fault.IsPoisoned(evalErr) {
			if recErr := r.recoverFault(ctx, evalErr.Error()); recErr != nil {
				rec.Err = fmt.Sprintf("%s; recovery failed: %v", evalErr.Error(), recErr)
			} else {
				rec.RecoveredFault = true
			}
		}
		g.Status = StatusTestFailed
		g.Swap = "ratchet"
		g.ParityPassed = false
		g.Err = rec.Err
		r.sess.Record(g, nil)
		r.markRefuted(h.Key, digest)
		rec.FinishedAt = time.Now().UTC()
		r.appendAttempt(rec)
		return rec, evalErr
	}

	scoreCopy := score
	rec.Score = &scoreCopy

	canPromote := score.Verdict == VerdictSignificantWin &&
		score.ParityPassed &&
		score.HeldOutPassed

	if canPromote {
		if r.promotionGate != nil {
			gateCtx, gateCancel := context.WithTimeout(ctx, r.attemptTimeout)
			gateErr := r.promotionGate(gateCtx, h, score)
			gateCancel()
			if gateErr != nil {
				rec.Err = fmt.Sprintf("promotion gate failed: %v", gateErr)
				canPromote = false
			} else {
				rec.PromotionPassed = true
			}
		} else {
			rec.PromotionPassed = true
		}
	}

	g.Swap = "ratchet"
	g.ParityPassed = score.ParityPassed && score.HeldOutPassed && rec.PromotionPassed && canPromote
	if canPromote {
		g.Status = StatusOK
		rec.Promoted = true
		r.mu.Lock()
		r.best = BestState{
			GenerationID: g.ID,
			Digest:       digest,
			Source:       h.Source,
			Launch:       h.Launch,
			StagingRef:   stagingRef,
			Score:        score,
		}
		r.mu.Unlock()
	} else {
		if score.Verdict == VerdictInvalid || !score.ParityPassed {
			g.Status = StatusTestFailed
		} else {
			g.Status = StatusOK
		}
		if rec.Err == "" {
			rec.Err = score.Reason
		}
		g.Err = rec.Err
		r.markRefuted(h.Key, digest)
	}

	r.sess.Record(g, nil)
	rec.FinishedAt = time.Now().UTC()
	r.appendAttempt(rec)
	return rec, nil
}

// RunAll drains the hypothesis queue until empty or ctx is cancelled.
func (r *Ratchet) RunAll(ctx context.Context, eval EvaluateFunc) ([]AttemptRecord, error) {
	var out []AttemptRecord
	for {
		if err := ctx.Err(); err != nil {
			return out, err
		}
		rec, err := r.RunNext(ctx, eval)
		if errors.Is(err, ErrQueueEmpty) {
			return out, nil
		}
		if errors.Is(err, ErrHypothesisRefuted) {
			continue
		}
		out = append(out, rec)
	}
}

func (r *Ratchet) recoverFault(ctx context.Context, reason string) error {
	r.mu.Lock()
	if r.restarts >= r.fault.MaxRestarts {
		r.mu.Unlock()
		return fmt.Errorf("hotreload: max fault restarts (%d) exceeded", r.fault.MaxRestarts)
	}
	restartFn := r.fault.RestartFunc
	if restartFn == nil {
		r.mu.Unlock()
		return fmt.Errorf("hotreload: no fault restart function configured")
	}
	r.restarts++
	r.mu.Unlock()
	return restartFn(ctx, reason)
}

func (r *Ratchet) markRefuted(key, digest string) {
	r.mu.Lock()
	if key != "" {
		r.refuted[key] = struct{}{}
	}
	if digest != "" {
		r.refuted[digest] = struct{}{}
	}
	r.mu.Unlock()
}

func (r *Ratchet) appendAttempt(rec AttemptRecord) {
	r.mu.Lock()
	r.attempts = append(r.attempts, rec)
	r.mu.Unlock()
}
