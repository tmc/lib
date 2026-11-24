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

// Stable built-in rule identifiers.
const (
	RuleMemoryUncoalescedLoad = "memory.uncoalesced_load"
	RuleLaunchGraphBreakable  = "launch.graph_breakable"
	RuleAllocStagingMemcpy    = "alloc.staging_memcpy"
	RulePDLPostWaitBarrier    = "pdl.post_wait_barrier"
	RuleRouterBF16EarlyCast   = "router.bf16_early_cast"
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
	DefaultNoiseThresholdPct   = 1.5
	DefaultMaxHurtRate         = 0.25
	DefaultMinHurtSample       = 3
	DefaultMaxCorrectionRate   = 0.20
	DefaultMinCorrectionSample = 2
	DefaultExplorationMinActed = 3
	wilsonZ95                  = 1.959963984540054 // 95% confidence z-score
)

var (
	// ErrSelfReportForbidden rejects agent/worker self-reported "this helped" outcomes.
	ErrSelfReportForbidden = errors.New("advise: self-reported outcomes are forbidden; only scorer-measured outcomes count")

	// ErrWorkerUIDForbidden rejects outcomes attributed to or executed under the worker UID.
	ErrWorkerUIDForbidden = errors.New("advise: scorer_uid must be distinct from worker_uid")

	// ErrMissingReceipt rejects outcomes without an auditable receipt link.
	ErrMissingReceipt = errors.New("advise: receipt_id is required to audit scorer outcomes")

	// ErrFindingNotFound indicates a referenced finding_id does not exist.
	ErrFindingNotFound = errors.New("advise: finding not found")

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

// RuleDefinition describes a versioned advise rule in the catalog.
// Rules are never automatically mutated by feedback; rule changes go through
// reviewed commits.
type RuleDefinition struct {
	RuleID          string             `json:"rule_id"`
	Version         string             `json:"rule_version"`
	KernelClass     string             `json:"kernel_class"`
	DefaultSeverity string             `json:"default_severity"`
	Title           string             `json:"title"`
	Remedy          string             `json:"remedy"`
	Thresholds      map[string]float64 `json:"thresholds"`
}

// DefaultRules returns the built-in immutable rule catalog for GPU profiling captures.
func DefaultRules() []RuleDefinition {
	return []RuleDefinition{
		{
			RuleID:          RuleAllocStagingMemcpy,
			Version:         "v1",
			KernelClass:     "alloc",
			DefaultSeverity: "high",
			Title:           "Host-device staging memcpy on hot execution path",
			Remedy:          "Eliminate per-step cudaMemcpy/staging buffers by reusing persistent device-resident arenas or pinned async rings.",
			Thresholds:      map[string]float64{"staging_memcpy_count": 1},
		},
		{
			RuleID:          RuleLaunchGraphBreakable,
			Version:         "v1",
			KernelClass:     "launch",
			DefaultSeverity: "high",
			Title:           "Excessive eager kernel launches breaking CUDA Graph capture",
			Remedy:          "Hoist dynamic host synchronizations and shape checks out of the step loop so execution runs inside a single CUDA Graph.",
			Thresholds:      map[string]float64{"eager_launch_ratio": 0.15},
		},
		{
			RuleID:          RuleMemoryUncoalescedLoad,
			Version:         "v1",
			KernelClass:     "memory",
			DefaultSeverity: "warn",
			Title:           "Uncoalesced global memory loads or unmatched ops inflating step latency",
			Remedy:          "Align thread-to-element strides to 128-byte sectors and vectorize 16-byte LDG.128 or TMA loads.",
			Thresholds:      map[string]float64{"unmatched_ops": 1, "p50_ms": 5.0},
		},
		{
			RuleID:          RulePDLPostWaitBarrier,
			Version:         "v1",
			KernelClass:     "sync",
			DefaultSeverity: "warn",
			Title:           "Programmatic Dependent Launch (PDL) post-wait barrier stall",
			Remedy:          "Issue cudaTriggerProgrammaticLaunchCompletion immediately after dependent store and defer cudaGridDependencySynchronize past prologue loads.",
			Thresholds:      map[string]float64{"p50_ms": 12.0},
		},
		{
			RuleID:          RuleRouterBF16EarlyCast,
			Version:         "v1",
			KernelClass:     "router",
			DefaultSeverity: "warn",
			Title:           "Early BF16 cast in MoE router before top-k / softmax normalization",
			Remedy:          "Keep router logits in FP32 through softmax/top-k and cast routing weights to BF16 only at dispatch writeback.",
			Thresholds:      map[string]float64{"p50_ms": 8.0, "eager_launch_ratio": 0.25},
		},
	}
}

// ComputeFindingID computes the deterministic 16-hex-char finding identifier:
// sha256(rule_id + "|" + kernel + "|" + source_loc + "|" + capture_digest)[:16].
func ComputeFindingID(ruleID, kernel, sourceLoc, captureDigest string) string {
	key := ruleID + "|" + kernel + "|" + sourceLoc + "|" + captureDigest
	sum := sha256.Sum256([]byte(key))
	return hex.EncodeToString(sum[:])[:16]
}

// ComputeFindingIDForModel computes the deterministic 16-hex-char finding identifier
// keyed by model when model != "":
//   - model != "": sha256(rule_id + "|" + model + "|" + kernel + "|" + source_loc + "|" + capture_digest)[:16]
//   - model == "": ComputeFindingID(rule_id, kernel, source_loc, capture_digest)
func ComputeFindingIDForModel(ruleID, model, kernel, sourceLoc, captureDigest string) string {
	model = strings.TrimSpace(model)
	if model == "" {
		return ComputeFindingID(ruleID, kernel, sourceLoc, captureDigest)
	}
	key := ruleID + "|" + model + "|" + kernel + "|" + sourceLoc + "|" + captureDigest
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
	Stats              *RuleStats         `json:"stats,omitempty"`
	TrackRecord        string             `json:"track_record,omitempty"`
	PendingCorrections int                `json:"pending_corrections"`
	RankScore          float64            `json:"rank_score"`
}

// ScorerContext carries trusted scorer-only measurement context for an attempt
// acting on a finding.
type ScorerContext struct {
	ScorerUID         string  `json:"scorer_uid"`
	WorkerUID         string  `json:"worker_uid"`
	Actor             string  `json:"actor,omitempty"`
	SelfReported      bool    `json:"self_reported,omitempty"`
	Model             string  `json:"model,omitempty"`
	SessionID         string  `json:"session_id"`
	AttemptID         string  `json:"attempt_id"`
	GenerationID      int64   `json:"generation_id"`
	ReceiptID         string  `json:"receipt_id"`
	ParityPassed      bool    `json:"parity_passed"`
	CompileFailed     bool    `json:"compile_failed,omitempty"`
	DeltaPct          float64 `json:"delta_pct"`           // Latency delta %: negative = speedup (helped), positive = regression (hurt).
	NoiseThresholdPct float64 `json:"noise_threshold_pct"` // Defaults to DefaultNoiseThresholdPct (1.5%).
}

// ScorerOutcomeInput carries external-scorer verdict inputs for resolving a
// pending outcome or recording a new verified outcome for a finding.
type ScorerOutcomeInput struct {
	FindingID         string  `json:"finding_id"`
	Model             string  `json:"model"`
	Device            string  `json:"device,omitempty"`
	KernelClass       string  `json:"kernel_class,omitempty"`
	SessionID         string  `json:"session_id"`
	AttemptID         string  `json:"attempt_id"`
	GenerationID      int64   `json:"generation_id"`
	ReceiptID         string  `json:"receipt_id"`
	ParityPassed      bool    `json:"parity_passed"`
	CompileFailed     bool    `json:"compile_failed,omitempty"`
	DeltaPct          float64 `json:"delta_pct"`
	NoiseThresholdPct float64 `json:"noise_threshold_pct,omitempty"`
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
	GainPct      float64   `json:"gain_pct"`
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
	RuleID                string   `json:"rule_id"`
	RuleVersion           string   `json:"rule_version"`
	Model                 string   `json:"model"`
	Device                string   `json:"device"`
	KernelClass           string   `json:"kernel_class"`
	Surfaced              int      `json:"surfaced"`
	ActedOn               int      `json:"acted_on"`
	PendingCount          int      `json:"pending_count"`
	Helped                int      `json:"helped"`
	NoEffect              int      `json:"no_effect"`
	Hurt                  int      `json:"hurt"`
	Invalid               int      `json:"invalid"`
	CorrectionCount       int      `json:"correction_count"`
	SuggestionCount       int      `json:"suggestion_count"`
	ConfusingCount        int      `json:"confusing_count"`
	MedianVerifiedGainPct float64  `json:"median_verified_gain_pct"`
	HelpRate              float64  `json:"help_rate"`
	HurtRate              float64  `json:"hurt_rate"`
	CorrectionRate        float64  `json:"correction_rate"`
	WilsonLCB             float64  `json:"wilson_lcb"`
	ExplorationPrior      float64  `json:"exploration_prior"`
	RankScore             float64  `json:"rank_score"`
	FlaggedForReview      bool     `json:"flagged_for_review"`
	ReviewReasons         []string `json:"review_reasons,omitempty"`
	TrackRecord           string   `json:"track_record"`
}

// ModelTransferEntry summarizes scorer-verified rule effectiveness for one
// (model, device, kernel_class) slice in a cross-model transfer matrix.
type ModelTransferEntry struct {
	Model                 string  `json:"model"`
	Device                string  `json:"device"`
	KernelClass           string  `json:"kernel_class"`
	Surfaced              int     `json:"surfaced"`
	ActedOn               int     `json:"acted_on"`
	PendingCount          int     `json:"pending_count"`
	Helped                int     `json:"helped"`
	NoEffect              int     `json:"no_effect"`
	Hurt                  int     `json:"hurt"`
	Invalid               int     `json:"invalid"`
	HelpRate              float64 `json:"help_rate"`
	HurtRate              float64 `json:"hurt_rate"`
	WilsonLCB             float64 `json:"wilson_lcb"`
	MedianVerifiedGainPct float64 `json:"median_verified_gain_pct"`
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

// WorkedAdvice summarizes verified helped advice for a specific kernel and device
// ("advice that worked" view).
type WorkedAdvice struct {
	FindingID     string   `json:"finding_id"`
	RuleID        string   `json:"rule_id"`
	RuleVersion   string   `json:"rule_version"`
	Model         string   `json:"model"`
	Device        string   `json:"device"`
	Kernel        string   `json:"kernel"`
	KernelClass   string   `json:"kernel_class"`
	SourceLoc     string   `json:"source_loc"`
	Summary       string   `json:"summary"`
	Remedy        string   `json:"remedy,omitempty"`
	HelpedCount   int      `json:"helped_count"`
	ActedOnCount  int      `json:"acted_on_count"`
	MedianGainPct float64  `json:"median_gain_pct"`
	ReceiptIDs    []string `json:"receipt_ids"`
	TrackRecord   string   `json:"track_record"`
}

// StoreConfig tunes review thresholds and exploration prior behavior.
type StoreConfig struct {
	NoiseThresholdPct   float64
	MaxHurtRate         float64
	MinHurtSample       int
	MaxCorrectionRate   float64
	MinCorrectionSample int
	ExplorationMinActed int
}

func defaultStoreConfig() StoreConfig {
	return StoreConfig{
		NoiseThresholdPct:   DefaultNoiseThresholdPct,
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
		if cfg.NoiseThresholdPct > 0 {
			s.cfg.NoiseThresholdPct = cfg.NoiseThresholdPct
		}
		if cfg.MaxHurtRate > 0 {
			s.cfg.MaxHurtRate = cfg.MaxHurtRate
		}
		if cfg.MinHurtSample > 0 {
			s.cfg.MinHurtSample = cfg.MinHurtSample
		}
		if cfg.MaxCorrectionRate > 0 {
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

// WithRules registers additional or custom versioned rules in the immutable
// catalog at [Store] construction time. Rules cannot be mutated afterward.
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

// NewStore creates a new advise [Store] optionally synced into sink
// ([TableFindings], [TableOutcomes], [TableFeedback]). Passing sink == nil runs
// purely in memory.
func NewStore(sink Sink, opts ...StoreOption) *Store {
	rules := make(map[string]RuleDefinition)
	for _, r := range DefaultRules() {
		rules[r.RuleID] = r
	}
	s := &Store{
		sink:     sink,
		cfg:      defaultStoreConfig(),
		rules:    rules,
		findings: make(map[string]Finding),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(s)
		}
	}
	return s
}

// Rules returns a sorted snapshot copy of the immutable rule catalog.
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

// SurfaceFinding records a finding with its deterministic finding_id, attaches
// current rule stats and pending corrections, and syncs it to [TableFindings]
// when a [Sink] is configured.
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

	s.mu.Lock()
	s.findings[f.FindingID] = f
	s.surfaced = append(s.surfaced, f)
	enriched := s.enrichFindingLocked(f)
	s.mu.Unlock()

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
	return enriched, nil
}

// AnalyzeCompare inspects capture comparison metrics against built-in rule
// thresholds, surfaces matching findings into the store and optional [Sink],
// and returns them ranked by Wilson LCB + exploration prior.
func (s *Store) AnalyzeCompare(
	ctx context.Context,
	device, captureDigest string,
	stagingMemcpyCount int,
	eagerLaunchRatio float64,
	unmatchedOps int,
	p50Ms float64,
) ([]Finding, error) {
	return s.AnalyzeCompareForModel(ctx, "", device, captureDigest, stagingMemcpyCount, eagerLaunchRatio, unmatchedOps, p50Ms)
}

// AnalyzeCompareForModel inspects capture comparison metrics for a caller-supplied
// model and device against built-in rule thresholds, surfaces matching findings
// keyed by (rule_id, rule_version, model, device, kernel_class), and returns
// them ranked by Wilson LCB + exploration prior.
func (s *Store) AnalyzeCompareForModel(
	ctx context.Context,
	model, device, captureDigest string,
	stagingMemcpyCount int,
	eagerLaunchRatio float64,
	unmatchedOps int,
	p50Ms float64,
) ([]Finding, error) {
	model = strings.TrimSpace(model)
	device = strings.TrimSpace(device)
	if device == "" {
		device = "unknown"
	}
	var candidates []Finding

	if stagingMemcpyCount >= 1 {
		def := s.rules[RuleAllocStagingMemcpy]
		candidates = append(candidates, Finding{
			RuleID:        def.RuleID,
			RuleVersion:   def.Version,
			Model:         model,
			Device:        device,
			Kernel:        "step_staging_memcpy",
			KernelClass:   def.KernelClass,
			SourceLoc:     "runtime:staging_memcpy",
			CaptureDigest: captureDigest,
			Severity:      def.DefaultSeverity,
			Summary:       fmt.Sprintf("Detected %d host-device staging memcpy calls on hot execution path (threshold >= 1)", stagingMemcpyCount),
			Remedy:        def.Remedy,
			Metrics:       map[string]float64{"staging_memcpy_count": float64(stagingMemcpyCount), "p50_ms": p50Ms},
			Thresholds:    cloneFloatMap(def.Thresholds),
		})
	}

	if eagerLaunchRatio >= 0.15 {
		def := s.rules[RuleLaunchGraphBreakable]
		candidates = append(candidates, Finding{
			RuleID:        def.RuleID,
			RuleVersion:   def.Version,
			Model:         model,
			Device:        device,
			Kernel:        "eager_launch_loop",
			KernelClass:   def.KernelClass,
			SourceLoc:     "runtime:eager_launch",
			CaptureDigest: captureDigest,
			Severity:      def.DefaultSeverity,
			Summary:       fmt.Sprintf("Eager launch ratio %.1f%% exceeds CUDA Graph capture threshold (15.0%%)", eagerLaunchRatio*100),
			Remedy:        def.Remedy,
			Metrics:       map[string]float64{"eager_launch_ratio": eagerLaunchRatio, "p50_ms": p50Ms},
			Thresholds:    cloneFloatMap(def.Thresholds),
		})
	}

	if unmatchedOps >= 1 && p50Ms >= 5.0 {
		def := s.rules[RuleMemoryUncoalescedLoad]
		candidates = append(candidates, Finding{
			RuleID:        def.RuleID,
			RuleVersion:   def.Version,
			Model:         model,
			Device:        device,
			Kernel:        "uncoalesced_memory_load",
			KernelClass:   def.KernelClass,
			SourceLoc:     "kernel:memory_load",
			CaptureDigest: captureDigest,
			Severity:      def.DefaultSeverity,
			Summary:       fmt.Sprintf("%d unmatched ops with p50=%.2fms suggest uncoalesced global memory loads", unmatchedOps, p50Ms),
			Remedy:        def.Remedy,
			Metrics:       map[string]float64{"unmatched_ops": float64(unmatchedOps), "p50_ms": p50Ms},
			Thresholds:    cloneFloatMap(def.Thresholds),
		})
	}

	if p50Ms >= 12.0 {
		def := s.rules[RulePDLPostWaitBarrier]
		candidates = append(candidates, Finding{
			RuleID:        def.RuleID,
			RuleVersion:   def.Version,
			Model:         model,
			Device:        device,
			Kernel:        "pdl_post_wait_sync",
			KernelClass:   def.KernelClass,
			SourceLoc:     "kernel:pdl_barrier",
			CaptureDigest: captureDigest,
			Severity:      def.DefaultSeverity,
			Summary:       fmt.Sprintf("Elevated step p50=%.2fms indicates potential PDL post-wait barrier serialization", p50Ms),
			Remedy:        def.Remedy,
			Metrics:       map[string]float64{"p50_ms": p50Ms},
			Thresholds:    cloneFloatMap(def.Thresholds),
		})
	}

	if p50Ms >= 8.0 && eagerLaunchRatio >= 0.25 {
		def := s.rules[RuleRouterBF16EarlyCast]
		candidates = append(candidates, Finding{
			RuleID:        def.RuleID,
			RuleVersion:   def.Version,
			Model:         model,
			Device:        device,
			Kernel:        "router_topk_bf16_cast",
			KernelClass:   def.KernelClass,
			SourceLoc:     "kernel:router_topk",
			CaptureDigest: captureDigest,
			Severity:      def.DefaultSeverity,
			Summary:       fmt.Sprintf("MoE router path (p50=%.2fms, eager=%.1f%%) shows early BF16 cast overhead before top-k", p50Ms, eagerLaunchRatio*100),
			Remedy:        def.Remedy,
			Metrics:       map[string]float64{"p50_ms": p50Ms, "eager_launch_ratio": eagerLaunchRatio},
			Thresholds:    cloneFloatMap(def.Thresholds),
		})
	}

	surfaced := make([]Finding, 0, len(candidates))
	for _, c := range candidates {
		f, err := s.SurfaceFinding(ctx, c)
		if err != nil {
			return nil, err
		}
		surfaced = append(surfaced, f)
	}
	sortFindingsByRank(surfaced)
	return surfaced, nil
}

// RecordPendingOutcome records a pre-edit acts_on outcome with [VerdictPending]
// while awaiting a verified verdict from an external scorer.
//
// Pending outcomes are never inferred and never counted toward Helped, NoEffect,
// Hurt, Invalid, ActedOn, or Wilson LCB ranking until promoted by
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
		GainPct:      0,
		ParityPassed: false,
		ScorerUID:    "",
		RecordedAt:   now,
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

	if err := s.ingestOutcome(ctx, out); err != nil {
		return Outcome{}, err
	}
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
// It enforces the same anti-self-report and worker-UID checks as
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
	merged.DeltaPct = in.DeltaPct
	if in.NoiseThresholdPct > 0 {
		merged.NoiseThresholdPct = in.NoiseThresholdPct
	}
	return s.recordScorerOutcome(ctx, strings.TrimSpace(in.FindingID), merged, strings.TrimSpace(in.Device), strings.TrimSpace(in.KernelClass))
}

// RecordScorerOutcome records a scorer-measured attempt outcome for findingID.
// Self-reported outcomes and outcomes executed under or attributed to the worker
// UID are strictly rejected so only trusted scorer measurements feed statistics.
// If a matching [VerdictPending] outcome exists for (finding_id, session_id,
// attempt_id, generation_id), it is resolved in place so PendingCount drops by 1.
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

	s.mu.RLock()
	finding, ok := s.findings[findingID]
	s.mu.RUnlock()
	if !ok {
		return Outcome{}, fmt.Errorf("%w: %s", ErrFindingNotFound, findingID)
	}

	noise := sc.NoiseThresholdPct
	if noise <= 0 {
		noise = s.cfg.NoiseThresholdPct
	}
	verdict := ClassifyVerdict(sc.ParityPassed, sc.CompileFailed, sc.DeltaPct, noise)

	model := strings.TrimSpace(sc.Model)
	if model == "" {
		model = finding.Model
	}
	device := deviceOverride
	if device == "" {
		device = finding.Device
	}
	kernelClass := kernelClassOverride
	if kernelClass == "" {
		kernelClass = finding.KernelClass
	}
	sessionID := strings.TrimSpace(sc.SessionID)
	attemptID := strings.TrimSpace(sc.AttemptID)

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
		GainPct:      sc.DeltaPct,
		ParityPassed: sc.ParityPassed,
		ScorerUID:    scorerUID,
		RecordedAt:   now,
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

	if err := s.ingestOutcome(ctx, out); err != nil {
		return Outcome{}, err
	}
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
		"gain_pct":      out.GainPct,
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
// latency delta_pct against noiseThresholdPct into a [Verdict]:
//   - !parityPassed or compileFailed -> [VerdictInvalid]
//   - deltaPct <= -noiseThresholdPct -> [VerdictHelped] (significant speedup)
//   - deltaPct >= noiseThresholdPct  -> [VerdictHurt] (significant regression)
//   - otherwise                      -> [VerdictNoEffect] (within noise)
func ClassifyVerdict(parityPassed, compileFailed bool, deltaPct, noiseThresholdPct float64) Verdict {
	if !parityPassed || compileFailed {
		return VerdictInvalid
	}
	if noiseThresholdPct <= 0 {
		noiseThresholdPct = DefaultNoiseThresholdPct
	}
	if deltaPct <= -noiseThresholdPct {
		return VerdictHelped
	}
	if deltaPct >= noiseThresholdPct {
		return VerdictHurt
	}
	return VerdictNoEffect
}

// RecordFeedback records explicit feedback (correction, suggestion, or confusing).
//   - correction MUST reference an existing finding AND carry verifiable evidence
//     (query_hash, capture, or counter_example_attempt).
//   - suggestion may reference a finding or propose a new candidate rule.
//   - confusing MUST reference an existing finding.
//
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

	s.mu.Lock()
	s.feedback = append(s.feedback, fb)
	s.mu.Unlock()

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
	return fb, nil
}

// WilsonLCB computes the 95% confidence Wilson score lower bound for successes
// out of total trials. Returns 0 when total <= 0 or successes <= 0.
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
// Pending verdicts are tracked in PendingCount and strictly excluded from
// scored rates, medians, sample sizes, and Wilson LCB.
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
			Model:                 st.Model,
			Device:                st.Device,
			KernelClass:           st.KernelClass,
			Surfaced:              st.Surfaced,
			ActedOn:               st.ActedOn,
			PendingCount:          st.PendingCount,
			Helped:                st.Helped,
			NoEffect:              st.NoEffect,
			Hurt:                  st.Hurt,
			Invalid:               st.Invalid,
			HelpRate:              st.HelpRate,
			HurtRate:              st.HurtRate,
			WilsonLCB:             st.WilsonLCB,
			MedianVerifiedGainPct: st.MedianVerifiedGainPct,
		})
		a := getAgg(st.Model)
		a.surfaced += st.Surfaced
		a.actedOn += st.ActedOn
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
			getAgg(o.Model).helpedGains = append(getAgg(o.Model).helpedGains, o.GainPct)
		}
	}

	sort.Slice(report.Entries, func(i, j int) bool {
		if report.Entries[i].Model != report.Entries[j].Model {
			return report.Entries[i].Model < report.Entries[j].Model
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
			Model:        m,
			Surfaced:     a.surfaced,
			ActedOn:      a.actedOn,
			PendingCount: a.pending,
			Helped:       a.helped,
			NoEffect:     a.noEffect,
			Hurt:         a.hurt,
			Invalid:      a.invalid,
		}
		if a.actedOn > 0 {
			entry.HelpRate = float64(a.helped) / float64(a.actedOn)
			entry.HurtRate = float64(a.hurt) / float64(a.actedOn)
			entry.WilsonLCB = WilsonLCB(a.helped, a.actedOn)
		}
		if len(a.helpedGains) > 0 {
			entry.MedianVerifiedGainPct = medianFloat64(a.helpedGains)
		}
		report.ByModel[m] = entry
	}

	for i := 0; i < len(models); i++ {
		for j := i + 1; j < len(models); j++ {
			a := report.ByModel[models[i]]
			b := report.ByModel[models[j]]
			transfers := a.ActedOn > 0 && b.ActedOn > 0 &&
				a.Helped > 0 && b.Helped > 0 &&
				a.HurtRate <= s.cfg.MaxHurtRate && b.HurtRate <= s.cfg.MaxHurtRate
			report.Pairs = append(report.Pairs, ModelTransferPair{
				ModelA:          a.Model,
				ModelB:          b.Model,
				SampleSizeA:     a.ActedOn,
				SampleSizeB:     b.ActedOn,
				HelpRateA:       a.HelpRate,
				HelpRateB:       b.HelpRate,
				HelpRateDelta:   b.HelpRate - a.HelpRate,
				MedianGainA:     a.MedianVerifiedGainPct,
				MedianGainB:     b.MedianVerifiedGainPct,
				MedianGainDelta: b.MedianVerifiedGainPct - a.MedianVerifiedGainPct,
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
			// Pending verdicts never count toward ActedOn, Helped/NoEffect/Hurt/Invalid,
			// or Wilson LCB ranking until resolved by an external trusted scorer.
			a.pending++
			continue
		}
		a.actedOn++
		switch o.Verdict {
		case VerdictHelped:
			a.helped++
			a.helpedGains = append(a.helpedGains, o.GainPct)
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
		st := RuleStats{
			RuleID:          k.ruleID,
			RuleVersion:     k.ruleVersion,
			Model:           k.model,
			Device:          k.device,
			KernelClass:     k.kernelClass,
			Surfaced:        a.surfaced,
			ActedOn:         a.actedOn,
			PendingCount:    a.pending,
			Helped:          a.helped,
			NoEffect:        a.noEffect,
			Hurt:            a.hurt,
			Invalid:         a.invalid,
			CorrectionCount: a.corrections,
			SuggestionCount: a.suggestions,
			ConfusingCount:  a.confusing,
		}
		if a.actedOn > 0 {
			st.HelpRate = float64(a.helped) / float64(a.actedOn)
			st.HurtRate = float64(a.hurt) / float64(a.actedOn)
			st.WilsonLCB = WilsonLCB(a.helped, a.actedOn)
		}
		if a.surfaced > 0 {
			st.CorrectionRate = float64(a.corrections) / float64(a.surfaced)
		}
		if len(a.helpedGains) > 0 {
			st.MedianVerifiedGainPct = medianFloat64(a.helpedGains)
		}

		// Review queue thresholds: rules with excessive hurt or correction rate are flagged.
		if a.actedOn >= s.cfg.MinHurtSample && st.HurtRate > s.cfg.MaxHurtRate {
			st.FlaggedForReview = true
			st.ReviewReasons = append(st.ReviewReasons, fmt.Sprintf("hurt rate %.1f%% (%d/%d) exceeds %.1f%%", st.HurtRate*100, a.hurt, a.actedOn, s.cfg.MaxHurtRate*100))
		}
		if a.surfaced >= s.cfg.MinCorrectionSample && st.CorrectionRate > s.cfg.MaxCorrectionRate {
			st.FlaggedForReview = true
			st.ReviewReasons = append(st.ReviewReasons, fmt.Sprintf("correction rate %.1f%% (%d/%d) exceeds %.1f%%", st.CorrectionRate*100, a.corrections, a.surfaced, s.cfg.MaxCorrectionRate*100))
		}

		// Ranking score: Wilson LCB * expected gain + small Bayesian exploration prior
		// for new rules (acted_on < ExplorationMinActed).
		expectedGain := 2.0
		if len(a.helpedGains) > 0 {
			expectedGain = math.Max(0.5, math.Abs(st.MedianVerifiedGainPct))
		}
		if a.actedOn < s.cfg.ExplorationMinActed {
			// Beta(1, 2) Bayesian prior mean scaled down as real attempts accumulate.
			priorMean := (float64(a.helped) + 1.0) / (float64(a.actedOn) + 3.0)
			decay := 1.0 - float64(a.actedOn)/float64(s.cfg.ExplorationMinActed)
			st.ExplorationPrior = 0.35 * decay * priorMean * expectedGain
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
	} else if st.Helped > 0 {
		base = fmt.Sprintf("helped %d/%d on %s, median %+.1f%%", st.Helped, st.ActedOn, target, st.MedianVerifiedGainPct)
	} else {
		base = fmt.Sprintf("helped 0/%d on %s", st.ActedOn, target)
	}
	if st.PendingCount > 0 {
		return fmt.Sprintf("%s [%d pending]", base, st.PendingCount)
	}
	return base
}

func (s *Store) enrichFindingLocked(f Finding) Finding {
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
		cp := f
		cp.Metrics = cloneFloatMap(f.Metrics)
		cp.Thresholds = cloneFloatMap(f.Thresholds)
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
			EvidenceRefs:  c.refs,
			SampleNotes:   c.notes,
		})
	}

	sort.Slice(items, func(i, j int) bool {
		if items[i].Kind != items[j].Kind {
			return items[i].Kind < items[j].Kind
		}
		if items[i].RuleID != items[j].RuleID {
			return items[i].RuleID < items[j].RuleID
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
// optional device filter), ordered by median verified gain (largest speedup
// first), then sample size, with linked audit receipt IDs.
func (s *Store) AdviceThatWorked(kernel, device string) []WorkedAdvice {
	return s.AdviceThatWorkedForModel(kernel, "", device)
}

// AdviceThatWorkedForModel returns verified helped findings filtered by optional
// kernel, model, and device. Pending outcomes are strictly excluded.
func (s *Store) AdviceThatWorkedForModel(kernel, model, device string) []WorkedAdvice {
	kernel = strings.TrimSpace(kernel)
	model = strings.TrimSpace(model)
	device = strings.TrimSpace(device)

	s.mu.RLock()
	defer s.mu.RUnlock()

	type workAccum struct {
		finding  Finding
		actedOn  int
		helped   int
		gains    []float64
		receipts []string
	}
	byFinding := make(map[string]*workAccum)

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
		if model != "" && f.Model != model {
			continue
		}
		if device != "" && f.Device != device {
			continue
		}
		a, ok := byFinding[f.FindingID]
		if !ok {
			a = &workAccum{finding: f}
			byFinding[f.FindingID] = a
		}
		a.actedOn++
		if o.Verdict == VerdictHelped {
			a.helped++
			a.gains = append(a.gains, o.GainPct)
			if o.ReceiptID != "" {
				a.receipts = append(a.receipts, o.ReceiptID)
			}
		}
	}

	var out []WorkedAdvice
	for _, a := range byFinding {
		if a.helped == 0 {
			continue
		}
		med := medianFloat64(a.gains)
		dev := a.finding.Device
		if dev == "" {
			dev = "unknown"
		}
		target := dev
		if a.finding.Model != "" {
			target = a.finding.Model + "/" + dev
		}
		rec := fmt.Sprintf("helped %d/%d on %s, median %+.1f%%", a.helped, a.actedOn, target, med)
		out = append(out, WorkedAdvice{
			FindingID:     a.finding.FindingID,
			RuleID:        a.finding.RuleID,
			RuleVersion:   a.finding.RuleVersion,
			Model:         a.finding.Model,
			Device:        a.finding.Device,
			Kernel:        a.finding.Kernel,
			KernelClass:   a.finding.KernelClass,
			SourceLoc:     a.finding.SourceLoc,
			Summary:       a.finding.Summary,
			Remedy:        a.finding.Remedy,
			HelpedCount:   a.helped,
			ActedOnCount:  a.actedOn,
			MedianGainPct: med,
			ReceiptIDs:    a.receipts,
			TrackRecord:   rec,
		})
	}

	// Sort by largest verified speedup (most negative MedianGainPct first),
	// then helped count descending.
	sort.Slice(out, func(i, j int) bool {
		if out[i].MedianGainPct != out[j].MedianGainPct {
			return out[i].MedianGainPct < out[j].MedianGainPct
		}
		if out[i].HelpedCount != out[j].HelpedCount {
			return out[i].HelpedCount > out[j].HelpedCount
		}
		return out[i].FindingID < out[j].FindingID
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
