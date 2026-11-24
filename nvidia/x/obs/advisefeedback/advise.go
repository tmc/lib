package advisefeedback

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Table names emitted by [Store] to a configured [Sink].
const (
	TableFindings = "advise_findings"
	TableOutcomes = "advise_outcomes"
	TableFeedback = "advise_feedback"
)

// Sink receives normalized advise rows for external persistence (for example,
// into nvidia/x/obs/tracedb or another SQL/telemetry backend).
type Sink interface {
	IngestRows(ctx context.Context, table string, rows []map[string]any) error
}

// SinkFunc adapts a plain function to the [Sink] interface.
type SinkFunc func(ctx context.Context, table string, rows []map[string]any) error

// IngestRows calls f(ctx, table, rows).
func (f SinkFunc) IngestRows(ctx context.Context, table string, rows []map[string]any) error {
	return f(ctx, table, rows)
}

// Verdict classifies a scorer-measured attempt outcome attributed to a finding.
type Verdict string

const (
	VerdictHelped   Verdict = "helped"
	VerdictNoEffect Verdict = "no_effect"
	VerdictHurt     Verdict = "hurt"
	VerdictInvalid  Verdict = "invalid"
	VerdictPending  Verdict = "pending"
)

// FeedbackKind classifies explicit agent or human feedback on findings.
type FeedbackKind string

const (
	FeedbackCorrection FeedbackKind = "correction"
	FeedbackSuggestion FeedbackKind = "suggestion"
	FeedbackConfusing  FeedbackKind = "confusing"
)

// EvidenceKind classifies verifiable evidence attached to explicit feedback.
type EvidenceKind string

const (
	EvidenceQueryHash             EvidenceKind = "query_hash"
	EvidenceCapture               EvidenceKind = "capture"
	EvidenceCounterExampleAttempt EvidenceKind = "counter_example_attempt"
)

const (
	// DefaultNoiseThreshold is the default minimum fractional speedup (0.02 = 2%)
	// required to classify an outcome as helped or hurt rather than no_effect.
	DefaultNoiseThreshold      = 0.02
	DefaultMaxHurtRate         = 0.25
	DefaultMinHurtSample       = 3
	DefaultMaxCorrectionRate   = 0.20
	DefaultMinCorrectionSample = 2
	DefaultExplorationMinActed = 3
	defaultPriorExpectedGain   = DefaultNoiseThreshold
	wilsonZ95                  = 1.959963984540054 // 95% confidence z-score
)

var (
	// ErrSelfReportForbidden rejects agent/worker self-reported "this helped" outcomes.
	ErrSelfReportForbidden = errors.New("advise: self-reported outcomes are forbidden; only scorer-measured outcomes count")

	// ErrWorkerUIDForbidden rejects outcomes attributed to or executed under the worker UID.
	ErrWorkerUIDForbidden = errors.New("advise: scorer_uid must be distinct from worker_uid")

	// ErrMissingReceipt rejects outcomes without an auditable receipt link.
	ErrMissingReceipt = errors.New("advise: receipt_id is required to audit scorer outcomes")

	// ErrInvalidGain rejects non-finite (NaN or ±Inf) gain or noise threshold values.
	ErrInvalidGain = errors.New("advise: gain and noise threshold must be finite numbers")

	// ErrFindingNotFound indicates a referenced finding_id does not exist.
	ErrFindingNotFound = errors.New("advise: finding not found")

	// ErrRuleIDMismatch rejects feedback whose explicit rule_id disagrees with
	// the referenced finding's rule_id.
	ErrRuleIDMismatch = errors.New("advise: rule_id does not match referenced finding")

	// ErrInvalidFeedbackKind indicates an unknown advise feedback kind.
	ErrInvalidFeedbackKind = errors.New("advise: invalid feedback kind (must be correction, suggestion, or confusing)")

	// ErrEvidenceRequired rejects correction feedback without verifiable evidence.
	ErrEvidenceRequired = errors.New("advise: correction feedback requires verifiable evidence (query_hash, capture, or counter_example_attempt)")

	// ErrInvalidEvidence indicates malformed evidence kind or empty evidence reference.
	ErrInvalidEvidence = errors.New("advise: invalid evidence kind or empty reference")

	// ErrMissingNote rejects explicit feedback without an explanatory note.
	ErrMissingNote = errors.New("advise: feedback note is required")

	// ErrActsOnNotDeclaredBeforeEdit rejects pending outcomes whose acts_on
	// finding_id was not declared before the attempt's edit was submitted.
	ErrActsOnNotDeclaredBeforeEdit = errors.New("advise: acts_on finding_id must be declared before edit")
)

// Evidence links a feedback record to a verifiable artifact.
type Evidence struct {
	Kind EvidenceKind `json:"evidence_kind"`
	Ref  string       `json:"evidence_ref"`
}

// Valid reports whether e carries a recognized EvidenceKind and non-empty Ref.
func (e Evidence) Valid() bool {
	if strings.TrimSpace(e.Ref) == "" {
		return false
	}
	switch e.Kind {
	case EvidenceQueryHash, EvidenceCapture, EvidenceCounterExampleAttempt:
		return true
	default:
		return false
	}
}

// RuleDefinition describes optional versioned rule metadata registered in a
// [Store] via [WithRules]. Rules are never automatically mutated by feedback;
// rule changes go through reviewed commits.
type RuleDefinition struct {
	RuleID          string             `json:"rule_id"`
	Version         string             `json:"rule_version"`
	KernelClass     string             `json:"kernel_class"`
	DefaultSeverity string             `json:"default_severity"`
	Title           string             `json:"title"`
	Remedy          string             `json:"remedy"`
	Thresholds      map[string]float64 `json:"thresholds"`
}

// ComputeFindingID computes the canonical deterministic 16-hex-char finding
// identifier using NUL-byte separation to prevent delimiter injection:
// sha256(rule_id + "\x00" + kernel + "\x00" + source_loc + "\x00" + capture_digest)[:16].
func ComputeFindingID(ruleID, kernel, sourceLoc, captureDigest string) string {
	key := ruleID + "\x00" + kernel + "\x00" + sourceLoc + "\x00" + captureDigest
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:])[:16]
}

// ComputeFindingIDForModel computes the canonical deterministic 16-hex-char
// finding identifier keyed by model when model != "":
//   - model != "": sha256(rule_id + "\x00" + model + "\x00" + kernel + "\x00" + source_loc + "\x00" + capture_digest)[:16]
//   - model == "": ComputeFindingID(rule_id, kernel, source_loc, capture_digest)
func ComputeFindingIDForModel(ruleID, model, kernel, sourceLoc, captureDigest string) string {
	model = strings.TrimSpace(model)
	if model == "" {
		return ComputeFindingID(ruleID, kernel, sourceLoc, captureDigest)
	}
	key := ruleID + "\x00" + model + "\x00" + kernel + "\x00" + sourceLoc + "\x00" + captureDigest
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:])[:16]
}

// Finding represents a surfaced kernel-optimization finding with its evidence
// and attached per-rule historical track record.
type Finding struct {
	FindingID          string             `json:"finding_id"`
	RuleID             string             `json:"rule_id"`
	RuleVersion        string             `json:"rule_version"`
	Model              string             `json:"model"`
	Device             string             `json:"device"`
	Kernel             string             `json:"kernel"`
	KernelClass        string             `json:"kernel_class"`
	SourceLoc          string             `json:"source_loc"`
	CaptureDigest      string             `json:"capture_digest"`
	GenerationID       int64              `json:"generation_id"`
	Severity           string             `json:"severity"`
	Summary            string             `json:"summary"`
	Remedy             string             `json:"remedy,omitempty"`
	Metrics            map[string]float64 `json:"metrics"`
	Thresholds         map[string]float64 `json:"thresholds"`
	SurfacedAt         time.Time          `json:"surfaced_at"`
	LastSeenAt         time.Time          `json:"last_seen_at,omitempty"`
	SurfacedCount      int                `json:"surfaced_count,omitempty"`
	Stats              *RuleStats         `json:"stats,omitempty"`
	TrackRecord        string             `json:"track_record,omitempty"`
	PendingCorrections int                `json:"pending_corrections"`
	RankScore          float64            `json:"rank_score"`
}

// ScorerContext carries trusted scorer-only measurement context for an attempt
// acting on a finding.
type ScorerContext struct {
	ScorerUID      string  `json:"scorer_uid"`
	WorkerUID      string  `json:"worker_uid"`
	Actor          string  `json:"actor,omitempty"`
	SelfReported   bool    `json:"self_reported,omitempty"`
	Model          string  `json:"model,omitempty"`
	SessionID      string  `json:"session_id"`
	AttemptID      string  `json:"attempt_id"`
	GenerationID   int64   `json:"generation_id"`
	ReceiptID      string  `json:"receipt_id"`
	ParityPassed   bool    `json:"parity_passed"`
	CompileFailed  bool    `json:"compile_failed,omitempty"`
	Gain           float64 `json:"gain"`                      // Positive fractional speedup: (baseline - candidate) / baseline; positive = speedup (helped), negative = regression (hurt).
	NoiseThreshold float64 `json:"noise_threshold,omitempty"` // Fractional noise threshold; defaults to DefaultNoiseThreshold (0.02).
}

// ScorerOutcomeInput carries external-scorer verdict inputs for resolving a
// pending outcome or recording a new verified outcome for a finding.
type ScorerOutcomeInput struct {
	FindingID      string  `json:"finding_id"`
	Model          string  `json:"model"`
	Device         string  `json:"device,omitempty"`
	KernelClass    string  `json:"kernel_class,omitempty"`
	SessionID      string  `json:"session_id"`
	AttemptID      string  `json:"attempt_id"`
	GenerationID   int64   `json:"generation_id"`
	ReceiptID      string  `json:"receipt_id"`
	ParityPassed   bool    `json:"parity_passed"`
	CompileFailed  bool    `json:"compile_failed,omitempty"`
	Gain           float64 `json:"gain"`                      // Positive fractional speedup: (baseline - candidate) / baseline.
	NoiseThreshold float64 `json:"noise_threshold,omitempty"` // Fractional noise threshold; defaults to DefaultNoiseThreshold (0.02).
}

// PendingOutcomeInput records an attempt that declared acts_on before editing,
// awaiting a verified verdict from an external scorer. Pending verdicts are
// never inferred and never counted toward scored RuleStats or Wilson LCB.
type PendingOutcomeInput struct {
	FindingID          string `json:"finding_id"`
	SessionID          string `json:"session_id"`
	AttemptID          string `json:"attempt_id"`
	GenerationID       int64  `json:"generation_id"`
	ReceiptID          string `json:"receipt_id"`
	Model              string `json:"model"`
	Device             string `json:"device"`
	KernelClass        string `json:"kernel_class"`
	DeclaredBeforeEdit bool   `json:"declared_before_edit"`
}

// Outcome is a scorer-verified (or pending pre-edit acts_on) verdict attributed
// to a finding_id and linked to a receipt.
type Outcome struct {
	OutcomeID    string    `json:"outcome_id"`
	FindingID    string    `json:"finding_id"`
	RuleID       string    `json:"rule_id"`
	RuleVersion  string    `json:"rule_version"`
	Model        string    `json:"model"`
	Device       string    `json:"device"`
	KernelClass  string    `json:"kernel_class"`
	SessionID    string    `json:"session_id"`
	AttemptID    string    `json:"attempt_id"`
	GenerationID int64     `json:"generation_id"`
	ReceiptID    string    `json:"receipt_id"`
	Verdict      Verdict   `json:"verdict"`
	Gain         float64   `json:"gain"` // Positive fractional speedup: (baseline - candidate) / baseline.
	ParityPassed bool      `json:"parity_passed"`
	ScorerUID    string    `json:"scorer_uid"`
	RecordedAt   time.Time `json:"recorded_at"`
}

// FeedbackInput is the input to [Store.RecordFeedback].
type FeedbackInput struct {
	FindingID string       `json:"finding_id,omitempty"`
	RuleID    string       `json:"rule_id,omitempty"`
	Kind      FeedbackKind `json:"kind"`
	Note      string       `json:"note"`
	Evidence  *Evidence    `json:"evidence,omitempty"`
	Actor     string       `json:"actor"`
	SessionID string       `json:"session_id"`
	ReceiptID string       `json:"receipt_id"`
}

// Feedback is a stored explicit feedback record.
type Feedback struct {
	FeedbackID   string       `json:"feedback_id"`
	FindingID    string       `json:"finding_id,omitempty"`
	RuleID       string       `json:"rule_id"`
	Kind         FeedbackKind `json:"kind"`
	Note         string       `json:"note"`
	EvidenceKind EvidenceKind `json:"evidence_kind,omitempty"`
	EvidenceRef  string       `json:"evidence_ref,omitempty"`
	Actor        string       `json:"actor"`
	SessionID    string       `json:"session_id"`
	ReceiptID    string       `json:"receipt_id"`
	CreatedAt    time.Time    `json:"created_at"`
}

// RuleStats aggregates surfaced counts, scorer outcomes, pending verdicts,
// corrections, Wilson LCB, and review status per
// (rule_id, rule_version, model, device, kernel_class).
type RuleStats struct {
	RuleID             string   `json:"rule_id"`
	RuleVersion        string   `json:"rule_version"`
	Model              string   `json:"model"`
	Device             string   `json:"device"`
	KernelClass        string   `json:"kernel_class"`
	Surfaced           int      `json:"surfaced"`
	ActedOn            int      `json:"acted_on"`  // Helped + NoEffect + Hurt + Invalid (excludes Pending)
	Evaluated          int      `json:"evaluated"` // Helped + NoEffect + Hurt (valid evaluated outcomes; WilsonLCB denominator)
	PendingCount       int      `json:"pending_count"`
	Helped             int      `json:"helped"`
	NoEffect           int      `json:"no_effect"`
	Hurt               int      `json:"hurt"`
	Invalid            int      `json:"invalid"`
	CorrectionCount    int      `json:"correction_count"`
	SuggestionCount    int      `json:"suggestion_count"`
	ConfusingCount     int      `json:"confusing_count"`
	MedianVerifiedGain float64  `json:"median_verified_gain"` // Positive fractional speedup across Helped outcomes.
	HelpRate           float64  `json:"help_rate"`            // Helped / Evaluated when Evaluated > 0.
	HurtRate           float64  `json:"hurt_rate"`            // Hurt / Evaluated when Evaluated > 0.
	CorrectionRate     float64  `json:"correction_rate"`
	WilsonLCB          float64  `json:"wilson_lcb"` // WilsonLCB(Helped, Evaluated).
	ExplorationPrior   float64  `json:"exploration_prior"`
	RankScore          float64  `json:"rank_score"`
	FlaggedForReview   bool     `json:"flagged_for_review"`
	ReviewReasons      []string `json:"review_reasons,omitempty"`
	TrackRecord        string   `json:"track_record"`
}

// ModelTransferEntry summarizes scorer-verified rule effectiveness for one
// (rule_id, rule_version, model, device, kernel_class) slice (or per-model
// aggregate in [TransferMatrixReport.ByModel]).
type ModelTransferEntry struct {
	RuleID             string  `json:"rule_id,omitempty"`
	RuleVersion        string  `json:"rule_version,omitempty"`
	Model              string  `json:"model"`
	Device             string  `json:"device"`
	KernelClass        string  `json:"kernel_class"`
	Surfaced           int     `json:"surfaced"`
	ActedOn            int     `json:"acted_on"`
	Evaluated          int     `json:"evaluated"`
	PendingCount       int     `json:"pending_count"`
	Helped             int     `json:"helped"`
	NoEffect           int     `json:"no_effect"`
	Hurt               int     `json:"hurt"`
	Invalid            int     `json:"invalid"`
	HelpRate           float64 `json:"help_rate"`
	HurtRate           float64 `json:"hurt_rate"`
	WilsonLCB          float64 `json:"wilson_lcb"`
	MedianVerifiedGain float64 `json:"median_verified_gain"`
}

// ModelTransferPair compares verified effectiveness of a rule between two models
// (for example model_a vs model_b).
type ModelTransferPair struct {
	ModelA          string  `json:"model_a"`
	ModelB          string  `json:"model_b"`
	SampleSizeA     int     `json:"sample_size_a"`
	SampleSizeB     int     `json:"sample_size_b"`
	HelpRateA       float64 `json:"help_rate_a"`
	HelpRateB       float64 `json:"help_rate_b"`
	HelpRateDelta   float64 `json:"help_rate_delta"`
	MedianGainA     float64 `json:"median_gain_a"`
	MedianGainB     float64 `json:"median_gain_b"`
	MedianGainDelta float64 `json:"median_gain_delta"`
	Transfers       bool    `json:"transfers"`
}

// TransferMatrixReport compares a rule's verified help rate, median gain, and
// sample size across models. Pending outcomes are excluded from scored metrics.
type TransferMatrixReport struct {
	RuleID  string                        `json:"rule_id"`
	Models  []string                      `json:"models"`
	Entries []ModelTransferEntry          `json:"entries"`
	ByModel map[string]ModelTransferEntry `json:"by_model"`
	Pairs   []ModelTransferPair           `json:"pairs,omitempty"`
}

// ReviewItem represents an entry in the human review queue: either a rule whose
// hurt or correction rate crossed threshold, or a candidate rule from suggestion
// feedback backed by verifiable evidence.
type ReviewItem struct {
	Kind          string     `json:"kind"` // "flagged_rule" or "candidate_rule"
	RuleID        string     `json:"rule_id"`
	RuleVersion   string     `json:"rule_version,omitempty"`
	Model         string     `json:"model,omitempty"`
	Device        string     `json:"device,omitempty"`
	KernelClass   string     `json:"kernel_class,omitempty"`
	Reasons       []string   `json:"reasons,omitempty"`
	Stats         *RuleStats `json:"stats,omitempty"`
	EvidenceCount int        `json:"evidence_count,omitempty"`
	EvidenceRefs  []string   `json:"evidence_refs,omitempty"`
	SampleNotes   []string   `json:"sample_notes,omitempty"`
}

// WorkedAdvice summarizes verified helped advice for a specific kernel, model,
// and device ("advice that worked" view).
type WorkedAdvice struct {
	FindingID      string   `json:"finding_id"`
	RuleID         string   `json:"rule_id"`
	RuleVersion    string   `json:"rule_version"`
	Model          string   `json:"model"`
	Device         string   `json:"device"`
	Kernel         string   `json:"kernel"`
	KernelClass    string   `json:"kernel_class"`
	SourceLoc      string   `json:"source_loc"`
	Summary        string   `json:"summary"`
	Remedy         string   `json:"remedy,omitempty"`
	HelpedCount    int      `json:"helped_count"`
	EvaluatedCount int      `json:"evaluated_count"`
	ActedOnCount   int      `json:"acted_on_count"`
	MedianGain     float64  `json:"median_gain"`
	ReceiptIDs     []string `json:"receipt_ids"`
	TrackRecord    string   `json:"track_record"`
}

// StoreConfig tunes review thresholds and exploration prior behavior.
type StoreConfig struct {
	NoiseThreshold      float64
	MaxHurtRate         float64
	MinHurtSample       int
	MaxCorrectionRate   float64
	MinCorrectionSample int
	ExplorationMinActed int
}

func defaultStoreConfig() StoreConfig {
	return StoreConfig{
		NoiseThreshold:      DefaultNoiseThreshold,
		MaxHurtRate:         DefaultMaxHurtRate,
		MinHurtSample:       DefaultMinHurtSample,
		MaxCorrectionRate:   DefaultMaxCorrectionRate,
		MinCorrectionSample: DefaultMinCorrectionSample,
		ExplorationMinActed: DefaultExplorationMinActed,
	}
}

// StoreOption customizes a [Store].
type StoreOption func(*Store)

// WithConfig overrides review and ranking thresholds.
func WithConfig(cfg StoreConfig) StoreOption {
	return func(s *Store) {
		if isFinitePositive(cfg.NoiseThreshold) {
			s.cfg.NoiseThreshold = cfg.NoiseThreshold
		}
		if isFinitePositive(cfg.MaxHurtRate) {
			s.cfg.MaxHurtRate = cfg.MaxHurtRate
		}
		if cfg.MinHurtSample > 0 {
			s.cfg.MinHurtSample = cfg.MinHurtSample
		}
		if isFinitePositive(cfg.MaxCorrectionRate) {
			s.cfg.MaxCorrectionRate = cfg.MaxCorrectionRate
		}
		if cfg.MinCorrectionSample > 0 {
			s.cfg.MinCorrectionSample = cfg.MinCorrectionSample
		}
		if cfg.ExplorationMinActed > 0 {
			s.cfg.ExplorationMinActed = cfg.ExplorationMinActed
		}
	}
}

// WithRules registers versioned rule metadata in the immutable catalog at
// [Store] construction time. Rules cannot be mutated afterward.
func WithRules(rules ...RuleDefinition) StoreOption {
	return func(s *Store) {
		for _, r := range rules {
			id := strings.TrimSpace(r.RuleID)
			if id == "" {
				continue
			}
			cp := r
			cp.RuleID = id
			if strings.TrimSpace(cp.Version) == "" {
				cp.Version = "v1"
			}
			if strings.TrimSpace(cp.KernelClass) == "" {
				cp.KernelClass = "general"
			}
			if strings.TrimSpace(cp.DefaultSeverity) == "" {
				cp.DefaultSeverity = "warn"
			}
			cp.Thresholds = cloneFloatMap(r.Thresholds)
			s.rules[id] = cp
		}
	}
}

// Store manages advise findings, scorer-only outcomes, explicit feedback,
// Wilson LCB statistics, and optional synchronization to a [Sink].
type Store struct {
	mu       sync.RWMutex
	sink     Sink
	cfg      StoreConfig
	rules    map[string]RuleDefinition // immutable after NewStore
	findings map[string]Finding        // finding_id -> Finding
	surfaced []Finding                 // append-only surfaced history
	outcomes []Outcome
	feedback []Feedback
	seq      atomic.Int64
}

// NewStore creates a new generic advise [Store] optionally synced into sink
// ([TableFindings], [TableOutcomes], [TableFeedback]). Passing sink == nil runs
// purely in memory. Domain-specific rules are not hardcoded; register optional
// rule metadata with [WithRules].
func NewStore(sink Sink, opts ...StoreOption) *Store {
	s := &Store{
		sink:     sink,
		cfg:      defaultStoreConfig(),
		rules:    make(map[string]RuleDefinition),
		findings: make(map[string]Finding),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	return s
}

// Rules returns a sorted snapshot copy of the immutable rule metadata catalog.
func (s *Store) Rules() []RuleDefinition {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]RuleDefinition, 0, len(s.rules))
	for _, r := range s.rules {
		cp := r
		cp.Thresholds = cloneFloatMap(r.Thresholds)
		out = append(out, cp)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].RuleID < out[j].RuleID })
	return out
}

// GetFinding returns a deep-cloned, stats-enriched copy of the finding with
// findingID, or (Finding{}, false) if not found.
func (s *Store) GetFinding(findingID string) (Finding, bool) {
	findingID = strings.TrimSpace(findingID)
	s.mu.RLock()
	defer s.mu.RUnlock()
	f, ok := s.findings[findingID]
	if !ok {
		return Finding{}, false
	}
	return s.enrichFindingLocked(f), true
}

// SurfaceFinding records a finding with its deterministic finding_id, attaches
// current rule stats and pending corrections, and syncs it to [TableFindings]
// when a [Sink] is configured. On re-surface of an existing finding_id,
// first-seen metadata is preserved while LastSeenAt is updated and
// SurfacedCount is incremented. If syncing to the configured [Sink] fails, no
// in-memory state is mutated.
func (s *Store) SurfaceFinding(ctx context.Context, f Finding) (Finding, error) {
	f.RuleID = strings.TrimSpace(f.RuleID)
	if f.RuleID == "" {
		return Finding{}, errors.New("advise: rule_id is required")
	}
	if strings.TrimSpace(f.RuleVersion) == "" {
		if def, ok := s.rules[f.RuleID]; ok {
			f.RuleVersion = def.Version
		} else {
			f.RuleVersion = "v1"
		}
	}
	if strings.TrimSpace(f.KernelClass) == "" {
		if def, ok := s.rules[f.RuleID]; ok {
			f.KernelClass = def.KernelClass
		} else {
			f.KernelClass = "general"
		}
	}
	if strings.TrimSpace(f.Severity) == "" {
		if def, ok := s.rules[f.RuleID]; ok {
			f.Severity = def.DefaultSeverity
		} else {
			f.Severity = "warn"
		}
	}
	if strings.TrimSpace(f.Remedy) == "" {
		if def, ok := s.rules[f.RuleID]; ok {
			f.Remedy = def.Remedy
		}
	}
	if f.SurfacedAt.IsZero() {
		f.SurfacedAt = time.Now().UTC()
	}
	f.Model = strings.TrimSpace(f.Model)
	f.Device = strings.TrimSpace(f.Device)
	f.KernelClass = strings.TrimSpace(f.KernelClass)
	f.FindingID = ComputeFindingIDForModel(f.RuleID, f.Model, f.Kernel, f.SourceLoc, f.CaptureDigest)
	f.Metrics = cloneFloatMap(f.Metrics)
	f.Thresholds = cloneFloatMap(f.Thresholds)
	f.Stats = nil

	if s.sink != nil {
		metricsJSON, err := json.Marshal(f.Metrics)
		if err != nil {
			return Finding{}, fmt.Errorf("advise: marshal finding metrics: %w", err)
		}
		thresholdsJSON, err := json.Marshal(f.Thresholds)
		if err != nil {
			return Finding{}, fmt.Errorf("advise: marshal finding thresholds: %w", err)
		}
		row := map[string]any{
			"finding_id":      f.FindingID,
			"rule_id":         f.RuleID,
			"rule_version":    f.RuleVersion,
			"model":           f.Model,
			"device":          f.Device,
			"kernel":          f.Kernel,
			"kernel_class":    f.KernelClass,
			"source_loc":      f.SourceLoc,
			"capture_digest":  f.CaptureDigest,
			"generation_id":   f.GenerationID,
			"severity":        f.Severity,
			"summary":         f.Summary,
			"metrics_json":    string(metricsJSON),
			"thresholds_json": string(thresholdsJSON),
			"surfaced_at":     f.SurfacedAt.UTC().Format(time.RFC3339Nano),
		}
		if err := s.sink.IngestRows(ctx, TableFindings, []map[string]any{row}); err != nil {
			return Finding{}, fmt.Errorf("advise: ingest finding: %w", err)
		}
	}

	s.mu.Lock()
	var stored Finding
	if prev, exists := s.findings[f.FindingID]; exists {
		if prev.LastSeenAt.IsZero() || f.SurfacedAt.After(prev.LastSeenAt) {
			prev.LastSeenAt = f.SurfacedAt
		}
		if prev.SurfacedCount <= 0 {
			prev.SurfacedCount = 1
		}
		prev.SurfacedCount++
		s.findings[f.FindingID] = prev
		stored = prev
	} else {
		f.LastSeenAt = f.SurfacedAt
		f.SurfacedCount = 1
		stored = cloneFinding(f)
		s.findings[f.FindingID] = stored
	}
	s.surfaced = append(s.surfaced, cloneFinding(stored))
	enriched := s.enrichFindingLocked(stored)
	s.mu.Unlock()

	return enriched, nil
}

// RecordPendingOutcome records a pre-edit acts_on outcome with [VerdictPending]
// while awaiting a verified verdict from an external scorer. If syncing to a
// configured [Sink] fails, no in-memory state is mutated.
//
// Pending outcomes are never inferred and never counted toward Helped, NoEffect,
// Hurt, Invalid, ActedOn, Evaluated, or Wilson LCB ranking until promoted by
// [Store.RecordScorerOutcome] or [Store.RecordScorerOutcomeWithInput].
func (s *Store) RecordPendingOutcome(ctx context.Context, in PendingOutcomeInput) (Outcome, error) {
	if !in.DeclaredBeforeEdit {
		return Outcome{}, ErrActsOnNotDeclaredBeforeEdit
	}
	findingID := strings.TrimSpace(in.FindingID)

	s.mu.RLock()
	finding, ok := s.findings[findingID]
	s.mu.RUnlock()
	if !ok {
		return Outcome{}, fmt.Errorf("%w: %s", ErrFindingNotFound, findingID)
	}

	model := strings.TrimSpace(in.Model)
	if model == "" {
		model = finding.Model
	}
	device := strings.TrimSpace(in.Device)
	if device == "" {
		device = finding.Device
	}
	kernelClass := strings.TrimSpace(in.KernelClass)
	if kernelClass == "" {
		kernelClass = finding.KernelClass
	}

	seq := s.seq.Add(1)
	now := time.Now().UTC()
	out := Outcome{
		OutcomeID:    fmt.Sprintf("out-pending-%d-%04d", now.UnixNano(), seq),
		FindingID:    finding.FindingID,
		RuleID:       finding.RuleID,
		RuleVersion:  finding.RuleVersion,
		Model:        model,
		Device:       device,
		KernelClass:  kernelClass,
		SessionID:    strings.TrimSpace(in.SessionID),
		AttemptID:    strings.TrimSpace(in.AttemptID),
		GenerationID: in.GenerationID,
		ReceiptID:    strings.TrimSpace(in.ReceiptID),
		Verdict:      VerdictPending,
		Gain:         0,
		ParityPassed: false,
		ScorerUID:    "",
		RecordedAt:   now,
	}

	if err := s.ingestOutcome(ctx, out); err != nil {
		return Outcome{}, err
	}

	s.mu.Lock()
	replaced := false
	for i := range s.outcomes {
		if matchesPendingTuple(s.outcomes[i], out.FindingID, out.SessionID, out.AttemptID, out.GenerationID) {
			s.outcomes[i] = out
			replaced = true
			break
		}
	}
	if !replaced {
		s.outcomes = append(s.outcomes, out)
	}
	s.mu.Unlock()

	return out, nil
}

// PendingOutcomes returns a snapshot of unresolved [VerdictPending] outcomes,
// optionally filtered by ruleID and/or model.
func (s *Store) PendingOutcomes(ruleID, model string) []Outcome {
	ruleID = strings.TrimSpace(ruleID)
	model = strings.TrimSpace(model)
	s.mu.RLock()
	defer s.mu.RUnlock()
	var out []Outcome
	for _, o := range s.outcomes {
		if o.Verdict != VerdictPending {
			continue
		}
		if ruleID != "" && o.RuleID != ruleID {
			continue
		}
		if model != "" && o.Model != model {
			continue
		}
		out = append(out, o)
	}
	return out
}

// RecordScorerOutcomeWithInput records a scorer-measured outcome using an
// explicit [ScorerOutcomeInput] alongside the trusted [ScorerContext] identity.
// It enforces the same anti-self-report, worker-UID, and finite-gain checks as
// [Store.RecordScorerOutcome] and resolves any matching [VerdictPending] outcome.
func (s *Store) RecordScorerOutcomeWithInput(ctx context.Context, sc ScorerContext, in ScorerOutcomeInput) (Outcome, error) {
	merged := sc
	if strings.TrimSpace(in.Model) != "" {
		merged.Model = strings.TrimSpace(in.Model)
	}
	if strings.TrimSpace(in.SessionID) != "" {
		merged.SessionID = strings.TrimSpace(in.SessionID)
	}
	if strings.TrimSpace(in.AttemptID) != "" {
		merged.AttemptID = strings.TrimSpace(in.AttemptID)
	}
	if in.GenerationID != 0 {
		merged.GenerationID = in.GenerationID
	}
	if strings.TrimSpace(in.ReceiptID) != "" {
		merged.ReceiptID = strings.TrimSpace(in.ReceiptID)
	}
	merged.ParityPassed = in.ParityPassed
	merged.CompileFailed = in.CompileFailed
	merged.Gain = in.Gain
	if math.IsNaN(in.NoiseThreshold) || math.IsInf(in.NoiseThreshold, 0) || in.NoiseThreshold > 0 {
		merged.NoiseThreshold = in.NoiseThreshold
	}
	return s.recordScorerOutcome(ctx, strings.TrimSpace(in.FindingID), merged, strings.TrimSpace(in.Device), strings.TrimSpace(in.KernelClass))
}

// RecordScorerOutcome records a scorer-measured attempt outcome for findingID.
// Self-reported outcomes, outcomes executed under or attributed to the worker
// UID, and non-finite (NaN/±Inf) gains or noise thresholds are strictly rejected
// so only valid trusted scorer measurements feed statistics. If a matching
// [VerdictPending] outcome exists for (finding_id, session_id, attempt_id,
// generation_id), it is resolved in place so PendingCount drops by 1. If syncing
// to a configured [Sink] fails, no in-memory state is mutated.
func (s *Store) RecordScorerOutcome(ctx context.Context, findingID string, sc ScorerContext) (Outcome, error) {
	return s.recordScorerOutcome(ctx, strings.TrimSpace(findingID), sc, "", "")
}

func (s *Store) recordScorerOutcome(ctx context.Context, findingID string, sc ScorerContext, deviceOverride, kernelClassOverride string) (Outcome, error) {
	if sc.SelfReported {
		return Outcome{}, ErrSelfReportForbidden
	}
	scorerUID := strings.TrimSpace(sc.ScorerUID)
	workerUID := strings.TrimSpace(sc.WorkerUID)
	if scorerUID == "" || workerUID == "" {
		return Outcome{}, fmt.Errorf("%w: both scorer_uid and worker_uid must be non-empty", ErrWorkerUIDForbidden)
	}
	if scorerUID == workerUID {
		return Outcome{}, fmt.Errorf("%w: scorer_uid %q equals worker_uid %q", ErrWorkerUIDForbidden, scorerUID, workerUID)
	}
	if strings.TrimSpace(sc.Actor) != "" && strings.TrimSpace(sc.Actor) == workerUID {
		return Outcome{}, fmt.Errorf("%w: actor %q matches worker_uid", ErrSelfReportForbidden, sc.Actor)
	}
	if strings.TrimSpace(sc.ReceiptID) == "" {
		return Outcome{}, ErrMissingReceipt
	}
	if math.IsNaN(sc.Gain) || math.IsInf(sc.Gain, 0) {
		return Outcome{}, fmt.Errorf("%w: gain=%v", ErrInvalidGain, sc.Gain)
	}
	if math.IsNaN(sc.NoiseThreshold) || math.IsInf(sc.NoiseThreshold, 0) {
		return Outcome{}, fmt.Errorf("%w: noise_threshold=%v", ErrInvalidGain, sc.NoiseThreshold)
	}

	sessionID := strings.TrimSpace(sc.SessionID)
	attemptID := strings.TrimSpace(sc.AttemptID)

	s.mu.RLock()
	finding, ok := s.findings[findingID]
	var pendingPrev *Outcome
	if ok {
		for i := range s.outcomes {
			if matchesPendingTuple(s.outcomes[i], finding.FindingID, sessionID, attemptID, sc.GenerationID) {
				cp := s.outcomes[i]
				pendingPrev = &cp
				break
			}
		}
	}
	s.mu.RUnlock()
	if !ok {
		return Outcome{}, fmt.Errorf("%w: %s", ErrFindingNotFound, findingID)
	}

	noise := sc.NoiseThreshold
	if noise <= 0 {
		noise = s.cfg.NoiseThreshold
	}
	verdict := ClassifyVerdict(sc.ParityPassed, sc.CompileFailed, sc.Gain, noise)

	model := strings.TrimSpace(sc.Model)
	if model == "" {
		model = finding.Model
	}
	if model == "" && pendingPrev != nil {
		model = pendingPrev.Model
	}
	device := deviceOverride
	if device == "" {
		device = finding.Device
	}
	if device == "" && pendingPrev != nil {
		device = pendingPrev.Device
	}
	kernelClass := kernelClassOverride
	if kernelClass == "" {
		kernelClass = finding.KernelClass
	}
	if kernelClass == "" && pendingPrev != nil {
		kernelClass = pendingPrev.KernelClass
	}

	seq := s.seq.Add(1)
	now := time.Now().UTC()
	out := Outcome{
		OutcomeID:    fmt.Sprintf("out-%d-%04d", now.UnixNano(), seq),
		FindingID:    finding.FindingID,
		RuleID:       finding.RuleID,
		RuleVersion:  finding.RuleVersion,
		Model:        model,
		Device:       device,
		KernelClass:  kernelClass,
		SessionID:    sessionID,
		AttemptID:    attemptID,
		GenerationID: sc.GenerationID,
		ReceiptID:    strings.TrimSpace(sc.ReceiptID),
		Verdict:      verdict,
		Gain:         sc.Gain,
		ParityPassed: sc.ParityPassed,
		ScorerUID:    scorerUID,
		RecordedAt:   now,
	}

	if err := s.ingestOutcome(ctx, out); err != nil {
		return Outcome{}, err
	}

	s.mu.Lock()
	resolvedIdx := -1
	for i := range s.outcomes {
		if matchesPendingTuple(s.outcomes[i], out.FindingID, out.SessionID, out.AttemptID, out.GenerationID) {
			resolvedIdx = i
			break
		}
	}
	if resolvedIdx >= 0 {
		prev := s.outcomes[resolvedIdx]
		if out.Model == "" {
			out.Model = prev.Model
		}
		if out.Device == "" {
			out.Device = prev.Device
		}
		if out.KernelClass == "" {
			out.KernelClass = prev.KernelClass
		}
		s.outcomes[resolvedIdx] = out
	} else {
		s.outcomes = append(s.outcomes, out)
	}
	s.mu.Unlock()

	return out, nil
}

func matchesPendingTuple(o Outcome, findingID, sessionID, attemptID string, generationID int64) bool {
	return o.Verdict == VerdictPending &&
		o.FindingID == findingID &&
		o.SessionID == sessionID &&
		o.AttemptID == attemptID &&
		o.GenerationID == generationID
}

func (s *Store) ingestOutcome(ctx context.Context, out Outcome) error {
	if s.sink == nil {
		return nil
	}
	row := map[string]any{
		"outcome_id":    out.OutcomeID,
		"finding_id":    out.FindingID,
		"rule_id":       out.RuleID,
		"rule_version":  out.RuleVersion,
		"model":         out.Model,
		"device":        out.Device,
		"kernel_class":  out.KernelClass,
		"session_id":    out.SessionID,
		"attempt_id":    out.AttemptID,
		"generation_id": out.GenerationID,
		"receipt_id":    out.ReceiptID,
		"verdict":       string(out.Verdict),
		"gain":          out.Gain,
		"parity_passed": out.ParityPassed,
		"scorer_uid":    out.ScorerUID,
		"recorded_at":   out.RecordedAt.UTC().Format(time.RFC3339Nano),
	}
	if err := s.sink.IngestRows(ctx, TableOutcomes, []map[string]any{row}); err != nil {
		return fmt.Errorf("advise: ingest outcome: %w", err)
	}
	return nil
}

// ClassifyVerdict deterministically maps parity/compile state and measured
// fractional speedup gain = (baseline - candidate) / baseline against
// noiseThreshold into a [Verdict]:
//   - !parityPassed, compileFailed, or non-finite gain/noiseThreshold -> [VerdictInvalid]
//   - gain >= noiseThreshold  -> [VerdictHelped] (significant speedup)
//   - gain <= -noiseThreshold -> [VerdictHurt] (significant regression)
//   - otherwise               -> [VerdictNoEffect] (within noise)
func ClassifyVerdict(parityPassed, compileFailed bool, gain, noiseThreshold float64) Verdict {
	if !parityPassed || compileFailed ||
		math.IsNaN(gain) || math.IsInf(gain, 0) ||
		math.IsNaN(noiseThreshold) || math.IsInf(noiseThreshold, 0) {
		return VerdictInvalid
	}
	if noiseThreshold <= 0 {
		noiseThreshold = DefaultNoiseThreshold
	}
	if gain >= noiseThreshold {
		return VerdictHelped
	}
	if gain <= -noiseThreshold {
		return VerdictHurt
	}
	return VerdictNoEffect
}

// RecordFeedback records explicit feedback (correction, suggestion, or confusing).
//   - correction MUST reference an existing finding AND carry verifiable evidence
//     (query_hash, capture, or counter_example_attempt).
//   - suggestion may reference a finding or propose a new candidate rule.
//   - confusing MUST reference an existing finding.
//   - if both finding_id and rule_id are provided, they MUST match or
//     [ErrRuleIDMismatch] is returned.
//
// If syncing to a configured [Sink] fails, no in-memory state is mutated.
// Feedback never mutates rules automatically; rules needing attention appear in
// [Store.ReviewQueue].
func (s *Store) RecordFeedback(ctx context.Context, in FeedbackInput) (Feedback, error) {
	switch in.Kind {
	case FeedbackCorrection, FeedbackSuggestion, FeedbackConfusing:
	default:
		return Feedback{}, fmt.Errorf("%w: %q", ErrInvalidFeedbackKind, in.Kind)
	}
	if strings.TrimSpace(in.Note) == "" {
		return Feedback{}, ErrMissingNote
	}

	if in.Kind == FeedbackCorrection {
		if in.Evidence == nil || !in.Evidence.Valid() {
			return Feedback{}, ErrEvidenceRequired
		}
	} else if in.Evidence != nil && (in.Evidence.Kind != "" || strings.TrimSpace(in.Evidence.Ref) != "") {
		if !in.Evidence.Valid() {
			return Feedback{}, ErrInvalidEvidence
		}
	}

	ruleID := strings.TrimSpace(in.RuleID)
	findingID := strings.TrimSpace(in.FindingID)

	s.mu.RLock()
	if findingID != "" {
		f, ok := s.findings[findingID]
		if !ok {
			s.mu.RUnlock()
			return Feedback{}, fmt.Errorf("%w: %s", ErrFindingNotFound, findingID)
		}
		if ruleID == "" {
			ruleID = f.RuleID
		} else if ruleID != f.RuleID {
			s.mu.RUnlock()
			return Feedback{}, fmt.Errorf("%w: got %q, finding %s has %q", ErrRuleIDMismatch, ruleID, findingID, f.RuleID)
		}
	} else if in.Kind != FeedbackSuggestion {
		s.mu.RUnlock()
		return Feedback{}, fmt.Errorf("%w: finding_id is required for %s feedback", ErrFindingNotFound, in.Kind)
	}
	s.mu.RUnlock()

	if ruleID == "" {
		ruleID = "candidate.unspecified"
	}

	seq := s.seq.Add(1)
	now := time.Now().UTC()
	fb := Feedback{
		FeedbackID: fmt.Sprintf("fb-%d-%04d", now.UnixNano(), seq),
		FindingID:  findingID,
		RuleID:     ruleID,
		Kind:       in.Kind,
		Note:       strings.TrimSpace(in.Note),
		Actor:      strings.TrimSpace(in.Actor),
		SessionID:  strings.TrimSpace(in.SessionID),
		ReceiptID:  strings.TrimSpace(in.ReceiptID),
		CreatedAt:  now,
	}
	if in.Evidence != nil && in.Evidence.Valid() {
		fb.EvidenceKind = in.Evidence.Kind
		fb.EvidenceRef = strings.TrimSpace(in.Evidence.Ref)
	}

	if s.sink != nil {
		row := map[string]any{
			"feedback_id":   fb.FeedbackID,
			"finding_id":    fb.FindingID,
			"rule_id":       fb.RuleID,
			"kind":          string(fb.Kind),
			"note":          fb.Note,
			"evidence_kind": string(fb.EvidenceKind),
			"evidence_ref":  fb.EvidenceRef,
			"actor":         fb.Actor,
			"session_id":    fb.SessionID,
			"receipt_id":    fb.ReceiptID,
			"created_at":    fb.CreatedAt.UTC().Format(time.RFC3339Nano),
		}
		if err := s.sink.IngestRows(ctx, TableFeedback, []map[string]any{row}); err != nil {
			return Feedback{}, fmt.Errorf("advise: ingest feedback: %w", err)
		}
	}

	s.mu.Lock()
	s.feedback = append(s.feedback, fb)
	s.mu.Unlock()

	return fb, nil
}

// WilsonLCB computes the 95% confidence Wilson score lower bound for successes
// out of total valid evaluated trials. Returns 0 when total <= 0 or successes <= 0.
func WilsonLCB(successes, total int) float64 {
	if total <= 0 || successes <= 0 {
		return 0
	}
	if successes > total {
		successes = total
	}
	n := float64(total)
	p := float64(successes) / n
	z := wilsonZ95
	z2 := z * z
	denom := 1.0 + z2/n
	center := p + z2/(2.0*n)
	rad := z * math.Sqrt((p*(1.0-p)+z2/(4.0*n))/n)
	lcb := (center - rad) / denom
	if lcb < 0 {
		return 0
	}
	if lcb > 1 {
		return 1
	}
	return lcb
}

type ruleBucketKey struct {
	ruleID      string
	ruleVersion string
	model       string
	device      string
	kernelClass string
}

// Stats computes per-(rule_id, rule_version, model, device, kernel_class)
// statistics, optionally filtered by ruleID and/or device.
func (s *Store) Stats(ruleID, device string) []RuleStats {
	return s.StatsForModel(ruleID, "", device, "")
}

// StatsForModel computes per-(rule_id, rule_version, model, device, kernel_class)
// statistics, optionally filtered by ruleID, model, device, and/or kernelClass.
func (s *Store) StatsForModel(ruleID, model, device, kernelClass string) []RuleStats {
	ruleID = strings.TrimSpace(ruleID)
	model = strings.TrimSpace(model)
	device = strings.TrimSpace(device)
	kernelClass = strings.TrimSpace(kernelClass)

	s.mu.RLock()
	defer s.mu.RUnlock()
	all := s.computeAllStatsLocked()
	var out []RuleStats
	for _, st := range all {
		if ruleID != "" && st.RuleID != ruleID {
			continue
		}
		if model != "" && st.Model != model {
			continue
		}
		if device != "" && st.Device != device {
			continue
		}
		if kernelClass != "" && st.KernelClass != kernelClass {
			continue
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].RankScore != out[j].RankScore {
			return out[i].RankScore > out[j].RankScore
		}
		if out[i].RuleID != out[j].RuleID {
			return out[i].RuleID < out[j].RuleID
		}
		if out[i].RuleVersion != out[j].RuleVersion {
			return out[i].RuleVersion < out[j].RuleVersion
		}
		if out[i].Model != out[j].Model {
			return out[i].Model < out[j].Model
		}
		if out[i].Device != out[j].Device {
			return out[i].Device < out[j].Device
		}
		return out[i].KernelClass < out[j].KernelClass
	})
	return out
}

// TransferMatrix returns cross-model transfer evidence for ruleID, comparing
// verified help rate, median gain, Wilson LCB, and sample size across models.
// Entries retain rule_version and are sorted deterministically. Pending and
// invalid outcomes are excluded from valid evaluated sample sizes and Wilson LCB.
func (s *Store) TransferMatrix(ruleID string) TransferMatrixReport {
	ruleID = strings.TrimSpace(ruleID)
	s.mu.RLock()
	defer s.mu.RUnlock()

	all := s.computeAllStatsLocked()
	report := TransferMatrixReport{
		RuleID:  ruleID,
		ByModel: make(map[string]ModelTransferEntry),
	}

	type modelAgg struct {
		surfaced    int
		actedOn     int
		evaluated   int
		pending     int
		helped      int
		noEffect    int
		hurt        int
		invalid     int
		helpedGains []float64
	}
	aggByModel := make(map[string]*modelAgg)
	getAgg := func(m string) *modelAgg {
		a, ok := aggByModel[m]
		if !ok {
			a = &modelAgg{}
			aggByModel[m] = a
		}
		return a
	}

	for _, st := range all {
		if ruleID != "" && st.RuleID != ruleID {
			continue
		}
		report.Entries = append(report.Entries, ModelTransferEntry{
			RuleID:             st.RuleID,
			RuleVersion:        st.RuleVersion,
			Model:              st.Model,
			Device:             st.Device,
			KernelClass:        st.KernelClass,
			Surfaced:           st.Surfaced,
			ActedOn:            st.ActedOn,
			Evaluated:          st.Evaluated,
			PendingCount:       st.PendingCount,
			Helped:             st.Helped,
			NoEffect:           st.NoEffect,
			Hurt:               st.Hurt,
			Invalid:            st.Invalid,
			HelpRate:           st.HelpRate,
			HurtRate:           st.HurtRate,
			WilsonLCB:          st.WilsonLCB,
			MedianVerifiedGain: st.MedianVerifiedGain,
		})
		a := getAgg(st.Model)
		a.surfaced += st.Surfaced
		a.actedOn += st.ActedOn
		a.evaluated += st.Evaluated
		a.pending += st.PendingCount
		a.helped += st.Helped
		a.noEffect += st.NoEffect
		a.hurt += st.Hurt
		a.invalid += st.Invalid
	}

	// Collect exact raw helped gains per model so ByModel median is exact
	// (never median-of-medians). Pending outcomes are strictly excluded.
	for _, o := range s.outcomes {
		if ruleID != "" && o.RuleID != ruleID {
			continue
		}
		if o.Verdict == VerdictHelped {
			getAgg(o.Model).helpedGains = append(getAgg(o.Model).helpedGains, o.Gain)
		}
	}

	sort.Slice(report.Entries, func(i, j int) bool {
		if report.Entries[i].Model != report.Entries[j].Model {
			return report.Entries[i].Model < report.Entries[j].Model
		}
		if report.Entries[i].RuleID != report.Entries[j].RuleID {
			return report.Entries[i].RuleID < report.Entries[j].RuleID
		}
		if report.Entries[i].RuleVersion != report.Entries[j].RuleVersion {
			return report.Entries[i].RuleVersion < report.Entries[j].RuleVersion
		}
		if report.Entries[i].Device != report.Entries[j].Device {
			return report.Entries[i].Device < report.Entries[j].Device
		}
		return report.Entries[i].KernelClass < report.Entries[j].KernelClass
	})

	models := make([]string, 0, len(aggByModel))
	for m := range aggByModel {
		models = append(models, m)
	}
	sort.Strings(models)
	report.Models = models

	for _, m := range models {
		a := aggByModel[m]
		entry := ModelTransferEntry{
			RuleID:       ruleID,
			Model:        m,
			Surfaced:     a.surfaced,
			ActedOn:      a.actedOn,
			Evaluated:    a.evaluated,
			PendingCount: a.pending,
			Helped:       a.helped,
			NoEffect:     a.noEffect,
			Hurt:         a.hurt,
			Invalid:      a.invalid,
		}
		if a.evaluated > 0 {
			entry.HelpRate = float64(a.helped) / float64(a.evaluated)
			entry.HurtRate = float64(a.hurt) / float64(a.evaluated)
			entry.WilsonLCB = WilsonLCB(a.helped, a.evaluated)
		}
		if len(a.helpedGains) > 0 {
			entry.MedianVerifiedGain = medianFloat64(a.helpedGains)
		}
		report.ByModel[m] = entry
	}

	for i := 0; i < len(models); i++ {
		for j := i + 1; j < len(models); j++ {
			a := report.ByModel[models[i]]
			b := report.ByModel[models[j]]
			transfers := a.Evaluated > 0 && b.Evaluated > 0 &&
				a.Helped > 0 && b.Helped > 0 &&
				a.HurtRate <= s.cfg.MaxHurtRate && b.HurtRate <= s.cfg.MaxHurtRate
			report.Pairs = append(report.Pairs, ModelTransferPair{
				ModelA:          a.Model,
				ModelB:          b.Model,
				SampleSizeA:     a.Evaluated,
				SampleSizeB:     b.Evaluated,
				HelpRateA:       a.HelpRate,
				HelpRateB:       b.HelpRate,
				HelpRateDelta:   b.HelpRate - a.HelpRate,
				MedianGainA:     a.MedianVerifiedGain,
				MedianGainB:     b.MedianVerifiedGain,
				MedianGainDelta: b.MedianVerifiedGain - a.MedianVerifiedGain,
				Transfers:       transfers,
			})
		}
	}

	return report
}

func (s *Store) computeAllStatsLocked() map[ruleBucketKey]RuleStats {
	type accum struct {
		surfaced    int
		actedOn     int
		pending     int
		helped      int
		noEffect    int
		hurt        int
		invalid     int
		corrections int
		suggestions int
		confusing   int
		helpedGains []float64
	}
	acc := make(map[ruleBucketKey]*accum)
	get := func(k ruleBucketKey) *accum {
		a, ok := acc[k]
		if !ok {
			a = &accum{}
			acc[k] = a
		}
		return a
	}

	for _, f := range s.surfaced {
		k := ruleBucketKey{f.RuleID, f.RuleVersion, f.Model, f.Device, f.KernelClass}
		get(k).surfaced++
	}
	for _, o := range s.outcomes {
		k := ruleBucketKey{o.RuleID, o.RuleVersion, o.Model, o.Device, o.KernelClass}
		a := get(k)
		if o.Verdict == VerdictPending {
			// Pending verdicts never count toward ActedOn, Evaluated, Helped/NoEffect/Hurt/Invalid,
			// or Wilson LCB ranking until resolved by an external trusted scorer.
			a.pending++
			continue
		}
		a.actedOn++
		switch o.Verdict {
		case VerdictHelped:
			a.helped++
			a.helpedGains = append(a.helpedGains, o.Gain)
		case VerdictNoEffect:
			a.noEffect++
		case VerdictHurt:
			a.hurt++
		case VerdictInvalid:
			a.invalid++
		}
	}
	for _, fb := range s.feedback {
		if fb.FindingID == "" {
			continue
		}
		f, ok := s.findings[fb.FindingID]
		if !ok {
			continue
		}
		k := ruleBucketKey{f.RuleID, f.RuleVersion, f.Model, f.Device, f.KernelClass}
		a := get(k)
		switch fb.Kind {
		case FeedbackCorrection:
			a.corrections++
		case FeedbackSuggestion:
			a.suggestions++
		case FeedbackConfusing:
			a.confusing++
		}
	}

	out := make(map[ruleBucketKey]RuleStats, len(acc))
	for k, a := range acc {
		evaluated := a.helped + a.noEffect + a.hurt
		st := RuleStats{
			RuleID:          k.ruleID,
			RuleVersion:     k.ruleVersion,
			Model:           k.model,
			Device:          k.device,
			KernelClass:     k.kernelClass,
			Surfaced:        a.surfaced,
			ActedOn:         a.actedOn,
			Evaluated:       evaluated,
			PendingCount:    a.pending,
			Helped:          a.helped,
			NoEffect:        a.noEffect,
			Hurt:            a.hurt,
			Invalid:         a.invalid,
			CorrectionCount: a.corrections,
			SuggestionCount: a.suggestions,
			ConfusingCount:  a.confusing,
		}
		if evaluated > 0 {
			st.HelpRate = float64(a.helped) / float64(evaluated)
			st.HurtRate = float64(a.hurt) / float64(evaluated)
			st.WilsonLCB = WilsonLCB(a.helped, evaluated)
		}
		if a.surfaced > 0 {
			st.CorrectionRate = float64(a.corrections) / float64(a.surfaced)
		}
		if len(a.helpedGains) > 0 {
			st.MedianVerifiedGain = medianFloat64(a.helpedGains)
		}

		// Review queue thresholds: rules with excessive hurt or correction rate are flagged.
		if evaluated >= s.cfg.MinHurtSample && st.HurtRate > s.cfg.MaxHurtRate {
			st.FlaggedForReview = true
			st.ReviewReasons = append(st.ReviewReasons, fmt.Sprintf("hurt rate %.1f%% (%d/%d) exceeds %.1f%%", st.HurtRate*100, a.hurt, evaluated, s.cfg.MaxHurtRate*100))
		}
		if a.surfaced >= s.cfg.MinCorrectionSample && st.CorrectionRate > s.cfg.MaxCorrectionRate {
			st.FlaggedForReview = true
			st.ReviewReasons = append(st.ReviewReasons, fmt.Sprintf("correction rate %.1f%% (%d/%d) exceeds %.1f%%", st.CorrectionRate*100, a.corrections, a.surfaced, s.cfg.MaxCorrectionRate*100))
		}

		// Ranking score: Wilson LCB * verified expected gain + small Bayesian
		// exploration prior for genuinely new/under-sampled rules
		// (evaluated < ExplorationMinActed). Never inflate expectedGain for
		// 0-helped rules once evaluated >= ExplorationMinActed.
		var expectedGain float64
		if len(a.helpedGains) > 0 {
			expectedGain = math.Max(0, st.MedianVerifiedGain)
		}
		if evaluated < s.cfg.ExplorationMinActed {
			priorGain := expectedGain
			if len(a.helpedGains) == 0 {
				priorGain = defaultPriorExpectedGain
			}
			// Beta(1, 2) Bayesian prior mean scaled down as valid evaluated attempts accumulate.
			priorMean := (float64(a.helped) + 1.0) / (float64(evaluated) + 3.0)
			decay := 1.0 - float64(evaluated)/float64(s.cfg.ExplorationMinActed)
			st.ExplorationPrior = 0.35 * decay * priorMean * priorGain
		}
		score := st.WilsonLCB*expectedGain + st.ExplorationPrior
		if st.FlaggedForReview {
			score *= 0.5
		}
		st.RankScore = score
		st.TrackRecord = formatTrackRecord(st)
		out[k] = st
	}
	return out
}

func formatLatencyDeltaPct(gain float64) float64 {
	deltaPct := -gain * 100.0
	if deltaPct == 0 {
		return 0
	}
	return deltaPct
}

func formatTrackRecord(st RuleStats) string {
	dev := st.Device
	if dev == "" {
		dev = "unknown"
	}
	target := dev
	if st.Model != "" {
		target = st.Model + "/" + dev
	}
	var base string
	if st.ActedOn == 0 {
		base = fmt.Sprintf("new rule (0/0 on %s)", target)
	} else if st.Evaluated == 0 {
		base = fmt.Sprintf("helped 0/0 on %s (%d invalid)", target, st.Invalid)
	} else if st.Helped > 0 {
		base = fmt.Sprintf("helped %d/%d on %s, median %+.1f%%", st.Helped, st.Evaluated, target, formatLatencyDeltaPct(st.MedianVerifiedGain))
	} else {
		base = fmt.Sprintf("helped 0/%d on %s", st.Evaluated, target)
	}
	if st.PendingCount > 0 {
		return fmt.Sprintf("%s [%d pending]", base, st.PendingCount)
	}
	return base
}

func (s *Store) enrichFindingLocked(f Finding) Finding {
	f = cloneFinding(f)
	statsMap := s.computeAllStatsLocked()
	k := ruleBucketKey{f.RuleID, f.RuleVersion, f.Model, f.Device, f.KernelClass}
	if st, ok := statsMap[k]; ok {
		cp := st
		cp.ReviewReasons = append([]string(nil), st.ReviewReasons...)
		f.Stats = &cp
		f.TrackRecord = cp.TrackRecord
		f.RankScore = cp.RankScore
	} else {
		dev := f.Device
		if dev == "" {
			dev = "unknown"
		}
		target := dev
		if f.Model != "" {
			target = f.Model + "/" + dev
		}
		f.TrackRecord = fmt.Sprintf("new rule (0/0 on %s)", target)
	}
	pending := 0
	for _, fb := range s.feedback {
		if fb.Kind == FeedbackCorrection && fb.FindingID == f.FindingID {
			pending++
		}
	}
	f.PendingCorrections = pending
	return f
}

// RankedFindings returns surfaced findings matching the optional captureDigest,
// generationID (>0), and device filters, enriched with per-rule stats, track
// record, and pending corrections, ordered by Wilson LCB * expected gain +
// exploration prior.
func (s *Store) RankedFindings(captureDigest string, generationID int64, device string) []Finding {
	return s.RankedFindingsForModel(captureDigest, generationID, "", device)
}

// RankedFindingsForModel returns surfaced findings matching the optional
// captureDigest, generationID (>0), model, and device filters, enriched with
// per-rule stats, track record, and pending corrections, ordered by Wilson LCB *
// expected gain + exploration prior.
func (s *Store) RankedFindingsForModel(captureDigest string, generationID int64, model, device string) []Finding {
	captureDigest = strings.TrimSpace(captureDigest)
	model = strings.TrimSpace(model)
	device = strings.TrimSpace(device)

	s.mu.RLock()
	defer s.mu.RUnlock()
	statsMap := s.computeAllStatsLocked()
	correctionsByFinding := make(map[string]int)
	for _, fb := range s.feedback {
		if fb.Kind == FeedbackCorrection && fb.FindingID != "" {
			correctionsByFinding[fb.FindingID]++
		}
	}

	var out []Finding
	for _, f := range s.findings {
		if captureDigest != "" && f.CaptureDigest != captureDigest {
			continue
		}
		if generationID > 0 && f.GenerationID != generationID {
			continue
		}
		if model != "" && f.Model != model {
			continue
		}
		if device != "" && f.Device != device {
			continue
		}
		cp := cloneFinding(f)
		k := ruleBucketKey{f.RuleID, f.RuleVersion, f.Model, f.Device, f.KernelClass}
		if st, ok := statsMap[k]; ok {
			stCopy := st
			stCopy.ReviewReasons = append([]string(nil), st.ReviewReasons...)
			cp.Stats = &stCopy
			cp.TrackRecord = stCopy.TrackRecord
			cp.RankScore = stCopy.RankScore
		}
		cp.PendingCorrections = correctionsByFinding[f.FindingID]
		out = append(out, cp)
	}
	sortFindingsByRank(out)
	return out
}

func sortFindingsByRank(findings []Finding) {
	sort.Slice(findings, func(i, j int) bool {
		if findings[i].RankScore != findings[j].RankScore {
			return findings[i].RankScore > findings[j].RankScore
		}
		if findings[i].RuleID != findings[j].RuleID {
			return findings[i].RuleID < findings[j].RuleID
		}
		return findings[i].FindingID < findings[j].FindingID
	})
}

// ReviewQueue returns rules flagged for human review (excess hurt rate or
// correction rate) plus candidate rules from suggestion feedback that carry
// verifiable evidence. Feedback never auto-edits rules.
func (s *Store) ReviewQueue() []ReviewItem {
	s.mu.RLock()
	defer s.mu.RUnlock()
	statsMap := s.computeAllStatsLocked()

	var items []ReviewItem
	for _, st := range statsMap {
		if !st.FlaggedForReview {
			continue
		}
		cp := st
		cp.ReviewReasons = append([]string(nil), st.ReviewReasons...)
		items = append(items, ReviewItem{
			Kind:        "flagged_rule",
			RuleID:      st.RuleID,
			RuleVersion: st.RuleVersion,
			Model:       st.Model,
			Device:      st.Device,
			KernelClass: st.KernelClass,
			Reasons:     append([]string(nil), st.ReviewReasons...),
			Stats:       &cp,
		})
	}

	// Candidate rules from suggestions that carry verifiable evidence.
	type candAccum struct {
		refs  []string
		notes []string
	}
	cands := make(map[string]*candAccum)
	for _, fb := range s.feedback {
		if fb.Kind != FeedbackSuggestion || fb.EvidenceRef == "" {
			continue
		}
		c, ok := cands[fb.RuleID]
		if !ok {
			c = &candAccum{}
			cands[fb.RuleID] = c
		}
		c.refs = append(c.refs, string(fb.EvidenceKind)+":"+fb.EvidenceRef)
		c.notes = append(c.notes, fb.Note)
	}
	for ruleID, c := range cands {
		items = append(items, ReviewItem{
			Kind:          "candidate_rule",
			RuleID:        ruleID,
			Reasons:       []string{fmt.Sprintf("%d suggestion(s) with evidence ready for human review", len(c.refs))},
			EvidenceCount: len(c.refs),
			EvidenceRefs:  append([]string(nil), c.refs...),
			SampleNotes:   append([]string(nil), c.notes...),
		})
	}

	sort.Slice(items, func(i, j int) bool {
		if items[i].Kind != items[j].Kind {
			return items[i].Kind < items[j].Kind
		}
		if items[i].RuleID != items[j].RuleID {
			return items[i].RuleID < items[j].RuleID
		}
		if items[i].RuleVersion != items[j].RuleVersion {
			return items[i].RuleVersion < items[j].RuleVersion
		}
		if items[i].Model != items[j].Model {
			return items[i].Model < items[j].Model
		}
		if items[i].Device != items[j].Device {
			return items[i].Device < items[j].Device
		}
		return items[i].KernelClass < items[j].KernelClass
	})
	return items
}

// AdviceThatWorked returns verified helped findings for a given kernel (and
// optional device filter), ordered by median verified speedup (largest positive
// gain first), then helped count, with linked audit receipt IDs.
func (s *Store) AdviceThatWorked(kernel, device string) []WorkedAdvice {
	return s.AdviceThatWorkedForModel(kernel, "", device)
}

// AdviceThatWorkedForModel returns verified helped findings filtered by optional
// kernel, outcome model, and outcome device. Outcomes are attributed to
// Outcome.Model and Outcome.Device rather than Finding.Model/Finding.Device so
// cross-model outcomes are reported accurately. Pending outcomes are excluded.
func (s *Store) AdviceThatWorkedForModel(kernel, model, device string) []WorkedAdvice {
	kernel = strings.TrimSpace(kernel)
	model = strings.TrimSpace(model)
	device = strings.TrimSpace(device)

	s.mu.RLock()
	defer s.mu.RUnlock()

	type workedKey struct {
		findingID string
		model     string
		device    string
	}
	type workAccum struct {
		finding     Finding
		model       string
		device      string
		kernelClass string
		actedOn     int
		evaluated   int
		helped      int
		gains       []float64
		receipts    []string
	}
	byKey := make(map[workedKey]*workAccum)

	for _, o := range s.outcomes {
		if o.Verdict == VerdictPending {
			continue
		}
		f, ok := s.findings[o.FindingID]
		if !ok {
			continue
		}
		if kernel != "" && f.Kernel != kernel {
			continue
		}
		if model != "" && o.Model != model {
			continue
		}
		if device != "" && o.Device != device {
			continue
		}
		k := workedKey{findingID: f.FindingID, model: o.Model, device: o.Device}
		a, ok := byKey[k]
		if !ok {
			kc := o.KernelClass
			if kc == "" {
				kc = f.KernelClass
			}
			a = &workAccum{
				finding:     f,
				model:       o.Model,
				device:      o.Device,
				kernelClass: kc,
			}
			byKey[k] = a
		}
		a.actedOn++
		if o.Verdict != VerdictInvalid {
			a.evaluated++
		}
		if o.Verdict == VerdictHelped {
			a.helped++
			a.gains = append(a.gains, o.Gain)
			if o.ReceiptID != "" {
				a.receipts = append(a.receipts, o.ReceiptID)
			}
		}
	}

	var out []WorkedAdvice
	for _, a := range byKey {
		if a.helped == 0 {
			continue
		}
		med := medianFloat64(a.gains)
		dev := a.device
		if dev == "" {
			dev = "unknown"
		}
		target := dev
		if a.model != "" {
			target = a.model + "/" + dev
		}
		rec := fmt.Sprintf("helped %d/%d on %s, median %+.1f%%", a.helped, a.evaluated, target, formatLatencyDeltaPct(med))
		out = append(out, WorkedAdvice{
			FindingID:      a.finding.FindingID,
			RuleID:         a.finding.RuleID,
			RuleVersion:    a.finding.RuleVersion,
			Model:          a.model,
			Device:         a.device,
			Kernel:         a.finding.Kernel,
			KernelClass:    a.kernelClass,
			SourceLoc:      a.finding.SourceLoc,
			Summary:        a.finding.Summary,
			Remedy:         a.finding.Remedy,
			HelpedCount:    a.helped,
			EvaluatedCount: a.evaluated,
			ActedOnCount:   a.actedOn,
			MedianGain:     med,
			ReceiptIDs:     append([]string(nil), a.receipts...),
			TrackRecord:    rec,
		})
	}

	// Sort by largest verified speedup (highest positive MedianGain first),
	// then helped count descending, then deterministic tie-breakers.
	sort.Slice(out, func(i, j int) bool {
		if out[i].MedianGain != out[j].MedianGain {
			return out[i].MedianGain > out[j].MedianGain
		}
		if out[i].HelpedCount != out[j].HelpedCount {
			return out[i].HelpedCount > out[j].HelpedCount
		}
		if out[i].FindingID != out[j].FindingID {
			return out[i].FindingID < out[j].FindingID
		}
		if out[i].Model != out[j].Model {
			return out[i].Model < out[j].Model
		}
		return out[i].Device < out[j].Device
	})
	return out
}

// ExportFeedbackJSONL serializes explicit feedback records as newline-delimited JSON.
func (s *Store) ExportFeedbackJSONL() ([]byte, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var buf bytes.Buffer
	for _, fb := range s.feedback {
		b, err := json.Marshal(fb)
		if err != nil {
			return nil, err
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

func isFinitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func medianFloat64(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func cloneFinding(f Finding) Finding {
	cp := f
	cp.Metrics = cloneFloatMap(f.Metrics)
	cp.Thresholds = cloneFloatMap(f.Thresholds)
	if f.Stats != nil {
		st := *f.Stats
		st.ReviewReasons = append([]string(nil), f.Stats.ReviewReasons...)
		cp.Stats = &st
	}
	return cp
}

func cloneFloatMap(m map[string]float64) map[string]float64 {
	if m == nil {
		return nil
	}
	out := make(map[string]float64, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
