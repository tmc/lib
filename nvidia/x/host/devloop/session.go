package devloop

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// HypothesisStatus is the bounded status enum for session hypotheses.
type HypothesisStatus string

const (
	HypothesisOpen      HypothesisStatus = "open"
	HypothesisSupported HypothesisStatus = "supported"
	HypothesisRefuted   HypothesisStatus = "refuted"
	HypothesisAbandoned HypothesisStatus = "abandoned"
)

// FeedbackKind classifies explicit advise feedback entries.
type FeedbackKind string

const (
	FeedbackCorrection FeedbackKind = "correction"
	FeedbackSuggestion FeedbackKind = "suggestion"
	FeedbackConfusing  FeedbackKind = "confusing"
)

var (
	ErrSessionNotFound    = errors.New("devloop: session not found")
	ErrHypothesisNotFound = errors.New("devloop: hypothesis not found")
	ErrAttemptNotFound    = errors.New("devloop: attempt not found")
	ErrInvalidHypothesis  = errors.New("devloop: invalid hypothesis status")
	ErrInvalidFeedback    = errors.New("devloop: invalid feedback entry")
	ErrActsOnAfterEdit    = errors.New("devloop: acts_on must be declared before an edit attaches to the attempt")
	ErrAttemptClosed      = errors.New("devloop: attempt is closed and immutable")
)

// SessionBase records the immutable baseline metadata for a session notebook.
type SessionBase struct {
	RepoCommit  string            `json:"repo_commit,omitempty"`
	ImageDigest string            `json:"image_digest,omitempty"`
	Profile     string            `json:"profile,omitempty"`
	CUDACompat  string            `json:"cuda_compat,omitempty"`
	Extra       map[string]string `json:"extra,omitempty"`
}

// QueryRecord records audited tracedb query evidence executed during a session/attempt.
type QueryRecord struct {
	QuerySHA256 string    `json:"query_sha256"`
	Engine      string    `json:"engine"`
	Database    string    `json:"database,omitempty"`
	Actor       string    `json:"actor,omitempty"`
	Rows        int       `json:"rows"`
	Bytes       int64     `json:"bytes,omitempty"`
	DurationMS  float64   `json:"duration_ms"`
	At          time.Time `json:"at"`
}

// SessionMeta is serialized as `-- session.json --` in the txtar notebook.
type SessionMeta struct {
	SessionID string        `json:"session_id"`
	RunID     string        `json:"run_id"`
	Actor     string        `json:"actor"`
	Goal      string        `json:"goal"`
	StartedAt time.Time     `json:"started_at"`
	Base      SessionBase   `json:"base"`
	Tier      Tier          `json:"tier"`
	Queries   []QueryRecord `json:"queries,omitempty"`
}

// HypothesisRevision is an append-only revision entry for a hypothesis.
type HypothesisRevision struct {
	Rev      int              `json:"rev"`
	At       time.Time        `json:"at"`
	Actor    string           `json:"actor"`
	Status   HypothesisStatus `json:"status"`
	Evidence []string         `json:"evidence,omitempty"`
	Note     string           `json:"note,omitempty"`
}

// Hypothesis represents a falsifiable hypothesis with an append-only revision log.
type Hypothesis struct {
	ID         string               `json:"id"`
	Claim      string               `json:"claim"`
	Prediction string               `json:"prediction"`
	Falsifier  string               `json:"falsifier"`
	Actor      string               `json:"actor"`
	CreatedAt  time.Time            `json:"created_at"`
	Revisions  []HypothesisRevision `json:"revisions"`
}

// CurrentStatus returns the latest status in the hypothesis's append-only revision log.
func (h Hypothesis) CurrentStatus() HypothesisStatus {
	if len(h.Revisions) == 0 {
		return HypothesisOpen
	}
	return h.Revisions[len(h.Revisions)-1].Status
}

// ProfileRef is a content-addressed reference to a binary profile kept on disk.
type ProfileRef struct {
	Kind   string `json:"kind"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Path   string `json:"path"`
}

// AttemptResult is serialized as `-- attempts/<id>/result.json --`.
type AttemptResult struct {
	GenerationID int64          `json:"generation_id,omitempty"`
	Slot         string         `json:"slot,omitempty"`
	SourceSHA256 string         `json:"source_sha256,omitempty"`
	Status       Status         `json:"status"`
	ActsOn       []string       `json:"acts_on,omitempty"`
	Parity       *ParityResult  `json:"parity,omitempty"`
	Timings      map[string]any `json:"timings,omitempty"`
	Stages       map[string]any `json:"stages,omitempty"`
	Queries      []QueryRecord  `json:"queries,omitempty"`
	ReceiptID    string         `json:"receipt_id,omitempty"`
	StartedAt    time.Time      `json:"started_at"`
	EndedAt      time.Time      `json:"ended_at,omitempty"`
}

// Attempt is a numbered, immutable-history step inside a session notebook.
type Attempt struct {
	ID             string         `json:"id"`
	HypothesisID   string         `json:"hypothesis_id"`
	Actor          string         `json:"actor"`
	Intent         string         `json:"intent"`
	ActsOn         []string       `json:"acts_on,omitempty"`
	Slot           string         `json:"slot,omitempty"`
	PatchDiff      string         `json:"patch_diff,omitempty"`
	Source         string         `json:"source,omitempty"`
	Result         *AttemptResult `json:"result,omitempty"`
	Queries        []QueryRecord  `json:"queries,omitempty"`
	ProfileSummary string         `json:"profile_summary,omitempty"`
	Profiles       []ProfileRef   `json:"profiles,omitempty"`
	Log            string         `json:"log,omitempty"`
	EndNote        string         `json:"end_note,omitempty"`
	Open           bool           `json:"open"`
	StartedAt      time.Time      `json:"started_at"`
	EndedAt        time.Time      `json:"ended_at,omitempty"`
	editAttached   bool
}

// EditAttached reports whether an edit/generation has already attached to this attempt.
// Once true, acts_on is locked and cannot be added or mutated post-hoc.
func (a Attempt) EditAttached() bool {
	return a.editAttached
}

// FeedbackEntry is appended to `-- feedback.jsonl --`.
type FeedbackEntry struct {
	At          time.Time    `json:"at"`
	Actor       string       `json:"actor"`
	Summary     string       `json:"summary"`
	Suggestion  string       `json:"suggestion,omitempty"`
	ReceiptID   string       `json:"receipt_id,omitempty"`
	FindingID   string       `json:"finding_id,omitempty"`
	Kind        FeedbackKind `json:"kind,omitempty"`
	Evidence    string       `json:"evidence,omitempty"`
	Engine      string       `json:"engine,omitempty"`
	QuerySHA256 string       `json:"query_sha256,omitempty"`
}

// SessionSummary is an observe-tier listing item returned by SessionList.
type SessionSummary struct {
	SessionID       string    `json:"session_id"`
	RunID           string    `json:"run_id"`
	Actor           string    `json:"actor"`
	Goal            string    `json:"goal"`
	Tier            Tier      `json:"tier"`
	StartedAt       time.Time `json:"started_at"`
	HypothesisCount int       `json:"hypothesis_count"`
	AttemptCount    int       `json:"attempt_count"`
	Concluded       bool      `json:"concluded"`
}

// SessionSnapshot is an observe-tier read-only snapshot of a session notebook.
type SessionSnapshot struct {
	Meta          SessionMeta     `json:"meta"`
	Hypotheses    []Hypothesis    `json:"hypotheses"`
	Attempts      []Attempt       `json:"attempts"`
	Feedback      []FeedbackEntry `json:"feedback,omitempty"`
	Conclusion    string          `json:"conclusion,omitempty"`
	OpenAttemptID string          `json:"open_attempt_id,omitempty"`
}

type sessionState struct {
	meta          SessionMeta
	hypotheses    []*Hypothesis
	hypIndex      map[string]*Hypothesis
	attempts      []*Attempt
	attIndex      map[string]*Attempt
	feedback      []FeedbackEntry
	conclusion    string
	openAttemptID string
}

// SessionStart begins a new append-only session txtar notebook and emits a session_event.
func (s *Store) SessionStart(actor, goal string, baseMeta SessionBase, tier Tier) (string, error) {
	if tier == "" {
		tier = s.tierPolicy.Tier()
	}
	if !tier.Valid() {
		return "", fmt.Errorf("%w: %q", ErrInvalidTier, tier)
	}
	if tier.Rank() > s.tierPolicy.Tier().Rank() {
		return "", fmt.Errorf("%w: session tier %q exceeds pod tier %q", ErrTierRaiseForbidden, tier, s.tierPolicy.Tier())
	}
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	sid := generateID("s")
	now := time.Now().UTC()

	st := &sessionState{
		meta: SessionMeta{
			SessionID: sid,
			RunID:     s.runID,
			Actor:     s.sanitize(actor),
			Goal:      s.sanitize(goal),
			StartedAt: now,
			Base:      baseMeta,
			Tier:      tier,
		},
		hypIndex: make(map[string]*Hypothesis),
		attIndex: make(map[string]*Attempt),
	}

	s.mu.Lock()
	s.sessions[sid] = st
	s.sessionOrder = append(s.sessionOrder, sid)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: st.meta.Actor,
		Data: map[string]any{
			"action":     "session_start",
			"session_id": sid,
			"goal":       st.meta.Goal,
			"tier":       string(tier),
		},
	})
	return sid, nil
}

// HypothesisAdd appends a new falsifiable hypothesis (H1, H2, ...) to the session.
func (s *Store) HypothesisAdd(sessionID, actor, claim, prediction, falsifier string) (string, error) {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	now := time.Now().UTC()

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return "", fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	hid := fmt.Sprintf("H%d", len(st.hypotheses)+1)
	h := &Hypothesis{
		ID:         hid,
		Claim:      s.sanitize(claim),
		Prediction: s.sanitize(prediction),
		Falsifier:  s.sanitize(falsifier),
		Actor:      s.sanitize(actor),
		CreatedAt:  now,
		Revisions: []HypothesisRevision{
			{
				Rev:    1,
				At:     now,
				Actor:  s.sanitize(actor),
				Status: HypothesisOpen,
			},
		},
	}
	st.hypotheses = append(st.hypotheses, h)
	st.hypIndex[hid] = h
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: h.Actor,
		Data: map[string]any{
			"action":        "hypothesis_add",
			"session_id":    sessionID,
			"hypothesis_id": hid,
			"status":        string(HypothesisOpen),
			"claim":         h.Claim,
		},
	})
	return hid, nil
}

// HypothesisUpdate appends a new revision to an existing hypothesis without mutating prior revisions.
func (s *Store) HypothesisUpdate(sessionID, actor, id string, status HypothesisStatus, evidence []string, note string) error {
	switch status {
	case HypothesisOpen, HypothesisSupported, HypothesisRefuted, HypothesisAbandoned:
	default:
		return fmt.Errorf("%w: %q", ErrInvalidHypothesis, status)
	}
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	now := time.Now().UTC()

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	h, ok := st.hypIndex[id]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q in session %q", ErrHypothesisNotFound, id, sessionID)
	}
	evCopy := make([]string, len(evidence))
	for i, e := range evidence {
		evCopy[i] = s.sanitize(e)
	}
	rev := HypothesisRevision{
		Rev:      len(h.Revisions) + 1,
		At:       now,
		Actor:    s.sanitize(actor),
		Status:   status,
		Evidence: evCopy,
		Note:     s.sanitize(note),
	}
	h.Revisions = append(h.Revisions, rev)
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: rev.Actor,
		Data: map[string]any{
			"action":        "hypothesis_update",
			"session_id":    sessionID,
			"hypothesis_id": id,
			"rev":           rev.Rev,
			"status":        string(status),
			"evidence":      evCopy,
			"note":          rev.Note,
		},
	})
	return nil
}

// AttemptBegin opens a new numbered attempt (001, 002, ...) that automatically collects
// subsequent edits, compile logs, parity checks, and profiles from actor until AttemptEnd.
// Optional actsOn finding IDs link the attempt to advise findings it addresses.
func (s *Store) AttemptBegin(sessionID, actor, hypothesisID, intent string, actsOn ...string) (string, error) {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	hypothesisID = strings.TrimSpace(hypothesisID)
	if hypothesisID == "" {
		hypothesisID = "explore"
	}
	var cleanActsOn []string
	for _, fid := range actsOn {
		fid = strings.TrimSpace(fid)
		if fid != "" {
			cleanActsOn = append(cleanActsOn, s.sanitize(fid))
		}
	}
	now := time.Now().UTC()

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return "", fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	if hypothesisID != "explore" {
		if _, exists := st.hypIndex[hypothesisID]; !exists {
			s.mu.Unlock()
			return "", fmt.Errorf("%w: %q in session %q", ErrHypothesisNotFound, hypothesisID, sessionID)
		}
	}

	// Close any previously open attempt for this actor without rewriting its history.
	if prevRef, hasPrev := s.activeAtt[actor]; hasPrev {
		if prevSess, ok := s.sessions[prevRef.sessionID]; ok {
			if prevAtt, ok := prevSess.attIndex[prevRef.attemptID]; ok && prevAtt.Open {
				prevAtt.Open = false
				prevAtt.EndedAt = now
				if prevAtt.EndNote == "" {
					prevAtt.EndNote = "closed automatically when new attempt began"
				}
			}
		}
	}

	attID := fmt.Sprintf("%03d", len(st.attempts)+1)
	att := &Attempt{
		ID:           attID,
		HypothesisID: hypothesisID,
		Actor:        s.sanitize(actor),
		Intent:       s.sanitize(intent),
		ActsOn:       cleanActsOn,
		Open:         true,
		StartedAt:    now,
	}
	st.attempts = append(st.attempts, att)
	st.attIndex[attID] = att
	st.openAttemptID = attID
	s.activeAtt[actor] = activeAttemptRef{sessionID: sessionID, attemptID: attID}
	s.mu.Unlock()

	evData := map[string]any{
		"action":        "attempt_begin",
		"session_id":    sessionID,
		"attempt_id":    attID,
		"hypothesis_id": hypothesisID,
		"intent":        att.Intent,
	}
	if len(cleanActsOn) > 0 {
		evData["acts_on"] = append([]string(nil), cleanActsOn...)
	}
	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: att.Actor,
		Data:  evData,
	})
	return attID, nil
}

// SetAttemptActsOn sets or replaces the acts_on finding IDs for an attempt BEFORE
// any edit/generation has attached to that attempt. Once an edit attaches (or the
// attempt closes), attempting to add or mutate acts_on returns ErrActsOnAfterEdit
// so post-hoc attribution gaming is impossible.
func (s *Store) SetAttemptActsOn(sessionID, actor, attemptID string, actsOn ...string) error {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	var cleanActsOn []string
	for _, fid := range actsOn {
		fid = strings.TrimSpace(fid)
		if fid != "" {
			cleanActsOn = append(cleanActsOn, s.sanitize(fid))
		}
	}

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	att, ok := st.attIndex[attemptID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q in session %q", ErrAttemptNotFound, attemptID, sessionID)
	}
	if !att.Open {
		s.mu.Unlock()
		return fmt.Errorf("%w: %w: attempt %q in session %q is already closed", ErrAttemptClosed, ErrActsOnAfterEdit, attemptID, sessionID)
	}
	if att.editAttached || att.PatchDiff != "" || att.Source != "" || (att.Result != nil && att.Result.GenerationID > 0) {
		s.mu.Unlock()
		return fmt.Errorf("%w: attempt %q in session %q already has an edit attached", ErrActsOnAfterEdit, attemptID, sessionID)
	}
	att.ActsOn = cleanActsOn
	if att.Result != nil {
		att.Result.ActsOn = append([]string(nil), cleanActsOn...)
	}
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: s.sanitize(actor),
		Data: map[string]any{
			"action":     "attempt_acts_on_set",
			"session_id": sessionID,
			"attempt_id": attemptID,
			"acts_on":    append([]string(nil), cleanActsOn...),
		},
	})
	return nil
}

// AttemptEnd closes an open attempt without altering previously recorded attempt artifacts.
func (s *Store) AttemptEnd(sessionID, actor, attemptID, note string) error {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	now := time.Now().UTC()

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	att, ok := st.attIndex[attemptID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q in session %q", ErrAttemptNotFound, attemptID, sessionID)
	}
	if !att.Open {
		s.mu.Unlock()
		return fmt.Errorf("%w: attempt %q in session %q", ErrAttemptClosed, attemptID, sessionID)
	}
	att.Open = false
	att.EndedAt = now
	if note != "" {
		att.EndNote = s.sanitize(note)
	}
	if st.openAttemptID == attemptID {
		st.openAttemptID = ""
	}
	if ref, exists := s.activeAtt[actor]; exists && ref.sessionID == sessionID && ref.attemptID == attemptID {
		delete(s.activeAtt, actor)
	}
	if ref, exists := s.activeAtt[att.Actor]; exists && ref.sessionID == sessionID && ref.attemptID == attemptID {
		delete(s.activeAtt, att.Actor)
	}
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: s.sanitize(actor),
		Data: map[string]any{
			"action":     "attempt_end",
			"session_id": sessionID,
			"attempt_id": attemptID,
			"note":       att.EndNote,
		},
	})
	return nil
}

// SendFeedback appends a feedback entry to the session's feedback.jsonl log.
func (s *Store) SendFeedback(sessionID, actor, summary, suggestion, receiptID string) error {
	return s.AddFeedbackEntry(sessionID, FeedbackEntry{
		Actor:      actor,
		Summary:    summary,
		Suggestion: suggestion,
		ReceiptID:  receiptID,
	})
}

// SendAdviseFeedback records explicit advise feedback (correction, suggestion, or confusing)
// linked to findingID in feedback.jsonl. Corrections require non-empty evidence.
func (s *Store) SendAdviseFeedback(sessionID, actor, findingID string, kind FeedbackKind, note, evidence, receiptID string) error {
	switch kind {
	case FeedbackCorrection, FeedbackSuggestion, FeedbackConfusing:
	default:
		return fmt.Errorf("%w: unknown kind %q", ErrInvalidFeedback, kind)
	}
	if kind == FeedbackCorrection && strings.TrimSpace(evidence) == "" {
		return fmt.Errorf("%w: correction feedback requires non-empty evidence", ErrInvalidFeedback)
	}
	return s.AddFeedbackEntry(sessionID, FeedbackEntry{
		Actor:     actor,
		Summary:   note,
		ReceiptID: receiptID,
		FindingID: findingID,
		Kind:      kind,
		Evidence:  evidence,
	})
}

// AddFeedbackEntry sanitizes and appends a FeedbackEntry to the session's feedback.jsonl log.
func (s *Store) AddFeedbackEntry(sessionID string, entry FeedbackEntry) error {
	if entry.Kind != "" {
		switch entry.Kind {
		case FeedbackCorrection, FeedbackSuggestion, FeedbackConfusing:
		default:
			return fmt.Errorf("%w: unknown kind %q", ErrInvalidFeedback, entry.Kind)
		}
		if entry.Kind == FeedbackCorrection && strings.TrimSpace(entry.Evidence) == "" {
			return fmt.Errorf("%w: correction feedback requires non-empty evidence", ErrInvalidFeedback)
		}
	}
	actor := strings.TrimSpace(entry.Actor)
	if actor == "" {
		actor = "anonymous"
	}
	if entry.At.IsZero() {
		entry.At = time.Now().UTC()
	} else {
		entry.At = entry.At.UTC()
	}
	entry.Actor = s.sanitize(actor)
	entry.Summary = s.sanitize(entry.Summary)
	entry.Suggestion = s.sanitize(entry.Suggestion)
	entry.ReceiptID = s.sanitize(entry.ReceiptID)
	entry.FindingID = s.sanitize(entry.FindingID)
	entry.Evidence = s.sanitize(entry.Evidence)
	entry.Engine = s.sanitize(entry.Engine)
	entry.QuerySHA256 = s.sanitize(entry.QuerySHA256)

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	st.feedback = append(st.feedback, entry)
	s.mu.Unlock()

	evData := map[string]any{
		"action":     "feedback",
		"session_id": sessionID,
		"summary":    entry.Summary,
		"receipt_id": entry.ReceiptID,
	}
	if entry.FindingID != "" {
		evData["finding_id"] = entry.FindingID
	}
	if entry.Kind != "" {
		evData["kind"] = string(entry.Kind)
	}
	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: entry.Actor,
		Data:  evData,
	})
	return nil
}

// AttachQueryEvidence records audited tracedb query evidence (including
// query_sha256, engine, rows, duration_ms, at) on the active session notebook
// (persisted into session.json and, when an attempt is open, into
// attempts/<id>/result.json).
func (s *Store) AttachQueryEvidence(sessionID, actor string, rec QueryRecord) error {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	if rec.At.IsZero() {
		rec.At = time.Now().UTC()
	} else {
		rec.At = rec.At.UTC()
	}
	rec.QuerySHA256 = s.sanitize(strings.TrimSpace(rec.QuerySHA256))
	rec.Engine = s.sanitize(strings.TrimSpace(rec.Engine))
	rec.Database = s.sanitize(strings.TrimSpace(rec.Database))
	rec.Actor = s.sanitize(actor)

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	st.meta.Queries = append(st.meta.Queries, rec)

	var attID string
	var att *Attempt
	if ref, hasRef := s.activeAtt[actor]; hasRef && ref.sessionID == sessionID {
		if a, ok := st.attIndex[ref.attemptID]; ok && a.Open {
			att = a
			attID = a.ID
		}
	}
	if att == nil && st.openAttemptID != "" {
		if a, ok := st.attIndex[st.openAttemptID]; ok && a.Open {
			att = a
			attID = a.ID
		}
	}
	if att != nil {
		att.Queries = append(att.Queries, rec)
		if att.Result == nil {
			att.Result = &AttemptResult{
				Status:    StatusOK,
				ActsOn:    append([]string(nil), att.ActsOn...),
				StartedAt: att.StartedAt,
			}
		}
		att.Result.Queries = append(att.Result.Queries, rec)
	}
	s.mu.Unlock()

	evData := map[string]any{
		"action":       "query_evidence",
		"session_id":   sessionID,
		"query_sha256": rec.QuerySHA256,
		"engine":       rec.Engine,
		"rows":         rec.Rows,
		"duration_ms":  rec.DurationMS,
	}
	if attID != "" {
		evData["attempt_id"] = attID
	}
	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: rec.Actor,
		Data:  evData,
	})
	return nil
}

// AttachProfile writes rawBytes content-addressed on disk under:
//   - <stateDir>/profiles/<sha[0:2]>/<sha>.pb.gz (for pprof kinds)
//   - <stateDir>/captures/<sha>/capture.bin (for cudaprof kinds)
//
// and records only the {kind, sha256, bytes, path} reference in profiles.json plus
// summaryText in profile-summary.txt.
func (s *Store) AttachProfile(sessionID, attemptID, kind string, rawBytes []byte, summaryText string) (ProfileRef, error) {
	kind = strings.TrimSpace(kind)
	if kind == "" {
		kind = "pprof-cpu"
	}
	sum := sha256.Sum256(rawBytes)
	sha := hex.EncodeToString(sum[:])

	var relPath string
	if strings.HasPrefix(strings.ToLower(kind), "cudaprof") {
		relPath = filepath.ToSlash(filepath.Join("captures", sha, "capture.bin"))
	} else {
		relPath = filepath.ToSlash(filepath.Join("profiles", sha[:2], sha+".pb.gz"))
	}

	// Validate that session and attempt exist and are still open before writing profile bytes to disk.
	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	att, ok := st.attIndex[attemptID]
	if !ok {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: %q in session %q", ErrAttemptNotFound, attemptID, sessionID)
	}
	if !att.Open {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: attempt %q in session %q", ErrAttemptClosed, attemptID, sessionID)
	}
	s.mu.Unlock()

	if s.stateDir != "" {
		diskPath := filepath.Join(s.stateDir, filepath.FromSlash(relPath))
		if err := os.MkdirAll(filepath.Dir(diskPath), 0o700); err != nil {
			return ProfileRef{}, fmt.Errorf("devloop: create profile dir: %w", err)
		}
		if _, err := os.Stat(diskPath); errors.Is(err, os.ErrNotExist) {
			if err := atomicWriteFile(diskPath, rawBytes, 0o600); err != nil {
				return ProfileRef{}, fmt.Errorf("devloop: write content-addressed profile: %w", err)
			}
		}
	}

	ref := ProfileRef{
		Kind:   kind,
		SHA256: sha,
		Bytes:  int64(len(rawBytes)),
		Path:   relPath,
	}
	cleanSummary := s.sanitize(summaryText)

	s.mu.Lock()
	st, ok = s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	att, ok = st.attIndex[attemptID]
	if !ok {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: %q in session %q", ErrAttemptNotFound, attemptID, sessionID)
	}
	if !att.Open {
		s.mu.Unlock()
		return ProfileRef{}, fmt.Errorf("%w: attempt %q in session %q", ErrAttemptClosed, attemptID, sessionID)
	}
	att.Profiles = append(att.Profiles, ref)
	if cleanSummary != "" {
		if att.ProfileSummary == "" {
			att.ProfileSummary = cleanSummary
		} else {
			att.ProfileSummary = s.sanitize(att.ProfileSummary + "\n" + cleanSummary)
		}
	}
	actor := att.Actor
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: actor,
		Data: map[string]any{
			"action":     "profile_attached",
			"session_id": sessionID,
			"attempt_id": attemptID,
			"kind":       kind,
			"sha256":     sha,
			"bytes":      ref.Bytes,
			"path":       relPath,
		},
	})
	return ref, nil
}

// SessionConclude writes the conclusion markdown for a session.
func (s *Store) SessionConclude(sessionID, actor, summary string) error {
	actor = strings.TrimSpace(actor)
	if actor == "" {
		actor = "anonymous"
	}
	cleanSummary := s.sanitize(summary)

	s.mu.Lock()
	st, ok := s.sessions[sessionID]
	if !ok {
		s.mu.Unlock()
		return fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}
	st.conclusion = cleanSummary
	s.mu.Unlock()

	s.bus.Publish(Event{
		Type:  EventSessionEvent,
		Actor: s.sanitize(actor),
		Data: map[string]any{
			"action":     "session_conclude",
			"session_id": sessionID,
		},
	})
	return nil
}

// SessionList returns observe-tier summaries of all sessions in creation order.
func (s *Store) SessionList() []SessionSummary {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]SessionSummary, 0, len(s.sessionOrder))
	for _, sid := range s.sessionOrder {
		st := s.sessions[sid]
		out = append(out, SessionSummary{
			SessionID:       st.meta.SessionID,
			RunID:           st.meta.RunID,
			Actor:           st.meta.Actor,
			Goal:            st.meta.Goal,
			Tier:            st.meta.Tier,
			StartedAt:       st.meta.StartedAt,
			HypothesisCount: len(st.hypotheses),
			AttemptCount:    len(st.attempts),
			Concluded:       st.conclusion != "",
		})
	}
	return out
}

// SessionRead returns an observe-tier snapshot of a session notebook.
func (s *Store) SessionRead(sessionID string) (*SessionSnapshot, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, ok := s.sessions[sessionID]
	if !ok {
		return nil, false
	}
	metaCopy := st.meta
	if len(st.meta.Queries) > 0 {
		metaCopy.Queries = append([]QueryRecord(nil), st.meta.Queries...)
	}
	snap := &SessionSnapshot{
		Meta:          metaCopy,
		Conclusion:    st.conclusion,
		OpenAttemptID: st.openAttemptID,
	}
	if len(st.hypotheses) > 0 {
		snap.Hypotheses = make([]Hypothesis, len(st.hypotheses))
		for i, h := range st.hypotheses {
			hc := *h
			hc.Revisions = append([]HypothesisRevision(nil), h.Revisions...)
			snap.Hypotheses[i] = hc
		}
	}
	if len(st.attempts) > 0 {
		snap.Attempts = make([]Attempt, len(st.attempts))
		for i, a := range st.attempts {
			ac := *a
			if len(a.ActsOn) > 0 {
				ac.ActsOn = append([]string(nil), a.ActsOn...)
			}
			if len(a.Queries) > 0 {
				ac.Queries = append([]QueryRecord(nil), a.Queries...)
			}
			if a.Result != nil {
				rc := *a.Result
				if len(a.Result.ActsOn) > 0 {
					rc.ActsOn = append([]string(nil), a.Result.ActsOn...)
				}
				if len(a.Result.Queries) > 0 {
					rc.Queries = append([]QueryRecord(nil), a.Result.Queries...)
				}
				if a.Result.Parity != nil {
					pc := *a.Result.Parity
					rc.Parity = &pc
				}
				rc.Timings = cloneMap(a.Result.Timings)
				rc.Stages = cloneMap(a.Result.Stages)
				ac.Result = &rc
			}
			if len(a.Profiles) > 0 {
				ac.Profiles = append([]ProfileRef(nil), a.Profiles...)
			}
			snap.Attempts[i] = ac
		}
	}
	if len(st.feedback) > 0 {
		snap.Feedback = append([]FeedbackEntry(nil), st.feedback...)
	}
	return snap, true
}

// SessionExportTxtar renders the session notebook as a clean txtar archive, writes it to
// <stateDir>/sessions/<sessionID>.txtar when stateDir is configured, and returns (path, bytes, nil).
func (s *Store) SessionExportTxtar(sessionID string) (string, []byte, error) {
	snap, ok := s.SessionRead(sessionID)
	if !ok {
		return "", nil, fmt.Errorf("%w: %q", ErrSessionNotFound, sessionID)
	}

	var files []TxtarFile

	// 1. session.json
	metaBytes, err := json.MarshalIndent(snap.Meta, "", "  ")
	if err != nil {
		return "", nil, err
	}
	files = append(files, TxtarFile{Name: "session.json", Data: metaBytes})

	// 2. hypotheses.md
	if len(snap.Hypotheses) > 0 {
		files = append(files, TxtarFile{Name: "hypotheses.md", Data: []byte(renderHypothesesMarkdown(snap.Hypotheses))})
	}

	// 3. attempts/<id>/*
	for _, att := range snap.Attempts {
		prefix := "attempts/" + att.ID + "/"
		var intentBuf strings.Builder
		fmt.Fprintf(&intentBuf, "Hypothesis: %s\n", att.HypothesisID)
		if len(att.ActsOn) > 0 {
			fmt.Fprintf(&intentBuf, "Acts-On: %s\n", strings.Join(att.ActsOn, ", "))
		}
		if att.Slot != "" {
			fmt.Fprintf(&intentBuf, "Slot: %s\n", att.Slot)
		}
		if att.Intent != "" {
			intentBuf.WriteString(att.Intent)
			intentBuf.WriteByte('\n')
		}
		if att.EndNote != "" {
			fmt.Fprintf(&intentBuf, "\nNote: %s\n", att.EndNote)
		}
		files = append(files, TxtarFile{Name: prefix + "intent.md", Data: []byte(intentBuf.String())})

		if att.PatchDiff != "" {
			files = append(files, TxtarFile{Name: prefix + "patch.diff", Data: []byte(att.PatchDiff)})
		} else if att.Source != "" {
			files = append(files, TxtarFile{Name: prefix + "source.cu", Data: []byte(att.Source)})
		}
		if att.Result != nil || len(att.Queries) > 0 {
			var resCopy AttemptResult
			if att.Result != nil {
				resCopy = *att.Result
			} else {
				resCopy = AttemptResult{
					Status:    StatusOK,
					StartedAt: att.StartedAt,
					EndedAt:   att.EndedAt,
				}
			}
			if len(resCopy.ActsOn) == 0 && len(att.ActsOn) > 0 {
				resCopy.ActsOn = append([]string(nil), att.ActsOn...)
			}
			if len(resCopy.Queries) == 0 && len(att.Queries) > 0 {
				resCopy.Queries = append([]QueryRecord(nil), att.Queries...)
			}
			resBytes, err := json.MarshalIndent(&resCopy, "", "  ")
			if err != nil {
				return "", nil, err
			}
			files = append(files, TxtarFile{Name: prefix + "result.json", Data: resBytes})
		}
		if att.ProfileSummary != "" {
			files = append(files, TxtarFile{Name: prefix + "profile-summary.txt", Data: []byte(att.ProfileSummary)})
		}
		if len(att.Profiles) > 0 {
			profBytes, err := json.MarshalIndent(att.Profiles, "", "  ")
			if err != nil {
				return "", nil, err
			}
			files = append(files, TxtarFile{Name: prefix + "profiles.json", Data: profBytes})
		}
		if att.Log != "" {
			files = append(files, TxtarFile{Name: prefix + "log.txt", Data: []byte(att.Log)})
		}
	}

	// 4. feedback.jsonl
	if len(snap.Feedback) > 0 {
		var fb bytes.Buffer
		for _, entry := range snap.Feedback {
			line, err := json.Marshal(entry)
			if err != nil {
				return "", nil, err
			}
			fb.Write(line)
			fb.WriteByte('\n')
		}
		files = append(files, TxtarFile{Name: "feedback.jsonl", Data: fb.Bytes()})
	}

	// 5. conclusion.md
	if snap.Conclusion != "" {
		files = append(files, TxtarFile{Name: "conclusion.md", Data: []byte(snap.Conclusion)})
	}

	data := FormatTxtar(files)
	if s.tokens != nil {
		data = []byte(s.tokens.Redact(string(data)))
	}

	var outPath string
	if s.stateDir != "" {
		sessDir := filepath.Join(s.stateDir, "sessions")
		if err := os.MkdirAll(sessDir, 0o700); err != nil {
			return "", nil, fmt.Errorf("devloop: create sessions dir: %w", err)
		}
		outPath = filepath.Join(sessDir, sessionID+".txtar")
		if err := atomicWriteFile(outPath, data, 0o600); err != nil {
			return "", nil, fmt.Errorf("devloop: write session txtar: %w", err)
		}
	}
	return outPath, data, nil
}

func renderHypothesesMarkdown(hyps []Hypothesis) string {
	var b strings.Builder
	for i, h := range hyps {
		if i > 0 {
			b.WriteByte('\n')
		}
		statusTrail := string(HypothesisOpen)
		if len(h.Revisions) > 0 {
			first := h.Revisions[0].Status
			last := h.Revisions[len(h.Revisions)-1].Status
			if len(h.Revisions) == 1 || first == last {
				statusTrail = string(last)
			} else {
				statusTrail = fmt.Sprintf("%s -> %s", first, last)
			}
		}
		fmt.Fprintf(&b, "## %s (%s)\n", h.ID, statusTrail)
		fmt.Fprintf(&b, "Claim: %s\n", h.Claim)
		fmt.Fprintf(&b, "Prediction: %s\n", h.Prediction)
		fmt.Fprintf(&b, "Falsifier: %s\n", h.Falsifier)
		if len(h.Revisions) > 0 {
			b.WriteString("Revisions:\n")
			for _, rev := range h.Revisions {
				fmt.Fprintf(&b, "- r%d [%s] %s by %s", rev.Rev, rev.At.UTC().Format(time.RFC3339), rev.Status, rev.Actor)
				if len(rev.Evidence) > 0 {
					fmt.Fprintf(&b, " evidence=[%s]", strings.Join(rev.Evidence, ", "))
				}
				if rev.Note != "" {
					fmt.Fprintf(&b, " note=%q", rev.Note)
				}
				b.WriteByte('\n')
			}
		}
	}
	return b.String()
}

// attachGenerationToOpenAttemptLocked automatically attaches an edit/revert generation
// to the actor's currently open attempt (if any). Caller holds s.mu.
func (s *Store) attachGenerationToOpenAttemptLocked(actor string, gen *GenerationRecord) *Event {
	ref, ok := s.activeAtt[actor]
	if !ok {
		return nil
	}
	st, ok := s.sessions[ref.sessionID]
	if !ok {
		return nil
	}
	att, ok := st.attIndex[ref.attemptID]
	if !ok || !att.Open {
		return nil
	}
	att.editAttached = true
	att.Slot = gen.Slot
	if gen.UnifiedDiff != "" {
		att.PatchDiff = gen.UnifiedDiff
	}
	if gen.Source != "" {
		att.Source = gen.Source
	}
	existingQueries := append([]QueryRecord(nil), att.Queries...)
	if att.Result != nil && len(att.Result.Queries) > len(existingQueries) {
		existingQueries = append([]QueryRecord(nil), att.Result.Queries...)
	}
	att.Result = &AttemptResult{
		GenerationID: gen.GenerationID,
		Slot:         gen.Slot,
		SourceSHA256: gen.SourceSHA256,
		Status:       gen.Status,
		ActsOn:       append([]string(nil), att.ActsOn...),
		Queries:      existingQueries,
		ReceiptID:    gen.ReceiptID,
		StartedAt:    gen.StartedAt,
		EndedAt:      gen.EndedAt,
	}
	s.genAttempt[gen.GenerationID] = ref
	return &Event{
		Type:         EventSessionEvent,
		Actor:        actor,
		Slot:         gen.Slot,
		GenerationID: gen.GenerationID,
		Data: map[string]any{
			"action":     "attempt_updated",
			"session_id": ref.sessionID,
			"attempt_id": ref.attemptID,
			"status":     string(gen.Status),
		},
	}
}

// syncLinkedAttemptLocked updates the attempt linked to gen when compile/patch/parity/profile arrive.
// Caller holds s.mu.
func (s *Store) syncLinkedAttemptLocked(gen *GenerationRecord) *Event {
	ref, ok := s.genAttempt[gen.GenerationID]
	if !ok {
		return nil
	}
	st, ok := s.sessions[ref.sessionID]
	if !ok {
		return nil
	}
	att, ok := st.attIndex[ref.attemptID]
	if !ok || !att.Open {
		return nil
	}
	att.editAttached = true
	if att.Result == nil {
		att.Result = &AttemptResult{
			GenerationID: gen.GenerationID,
			Slot:         gen.Slot,
			SourceSHA256: gen.SourceSHA256,
			StartedAt:    gen.StartedAt,
		}
	}
	att.Result.Status = gen.Status
	att.Result.ReceiptID = gen.ReceiptID
	att.Result.EndedAt = gen.EndedAt
	if gen.Parity != nil {
		p := *gen.Parity
		att.Result.Parity = &p
	}
	if gen.Profile != nil {
		if att.Result.Timings == nil {
			att.Result.Timings = make(map[string]any)
		}
		att.Result.Timings["p50_ms"] = gen.Profile.P50MS
		att.Result.Timings["gb_s"] = gen.Profile.GBS
		att.Result.Timings["regs"] = gen.Profile.Regs
		if gen.Profile.DiffPrevMS != nil {
			att.Result.Timings["diff_prev_ms"] = *gen.Profile.DiffPrevMS
		}
		if gen.Profile.Summary != "" {
			att.ProfileSummary = gen.Profile.Summary
		}
	}
	if gen.CompilerLog != "" {
		att.Log = gen.CompilerLog
	}
	return &Event{
		Type:         EventSessionEvent,
		Actor:        gen.Actor,
		Slot:         gen.Slot,
		GenerationID: gen.GenerationID,
		Data: map[string]any{
			"action":     "attempt_updated",
			"session_id": ref.sessionID,
			"attempt_id": ref.attemptID,
			"status":     string(gen.Status),
		},
	}
}

// ---------------------------------------------------------------------------
// Pure-Go txtar Codec & Session Replay Engine
// ---------------------------------------------------------------------------

// TxtarFile is a single named entry inside a txtar archive.
type TxtarFile struct {
	Name string
	Data []byte
}

func isTxtarMarkerLine(line string) bool {
	if !strings.HasPrefix(line, "-- ") || !strings.HasSuffix(line, " --") || len(line) <= 6 {
		return false
	}
	return strings.TrimSpace(line[3:len(line)-3]) != ""
}

func isEscapedTxtarMarkerLine(line string) bool {
	i := 0
	for i < len(line) && line[i] == '\\' {
		i++
	}
	return i > 0 && isTxtarMarkerLine(line[i:])
}

// FormatTxtar formats files into standard `-- name --` txtar archive bytes,
// losslessly escaping any content line matching `-- name --` (or already backslash-escaped
// marker lines) so embedded content cannot inject forged txtar file boundaries.
func FormatTxtar(files []TxtarFile) []byte {
	var b bytes.Buffer
	for _, f := range files {
		safeName := strings.ReplaceAll(strings.ReplaceAll(f.Name, "\r", ""), "\n", "")
		fmt.Fprintf(&b, "-- %s --\n", safeName)
		content := strings.ReplaceAll(string(f.Data), "\r\n", "\n")
		if content == "" {
			b.WriteByte('\n')
			continue
		}
		trimmed := strings.TrimSuffix(content, "\n")
		for _, line := range strings.Split(trimmed, "\n") {
			if isTxtarMarkerLine(line) || isEscapedTxtarMarkerLine(line) {
				b.WriteByte('\\')
			}
			b.WriteString(line)
			b.WriteByte('\n')
		}
	}
	return b.Bytes()
}

// ParseTxtar parses a `-- name --` txtar archive into ordered TxtarFile entries,
// validating every entry path with ValidateSafeRelPath and unescaping marker lines
// escaped by FormatTxtar.
func ParseTxtar(data []byte) ([]TxtarFile, error) {
	lines := strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")
	var files []TxtarFile
	var curName string
	var curBuf bytes.Buffer
	inFile := false

	flush := func() {
		if !inFile {
			return
		}
		files = append(files, TxtarFile{
			Name: curName,
			Data: append([]byte(nil), curBuf.Bytes()...),
		})
		curBuf.Reset()
	}

	for idx, line := range lines {
		if isTxtarMarkerLine(line) {
			name := strings.TrimSpace(line[3 : len(line)-3])
			if err := ValidateSafeRelPath(name); err != nil {
				return nil, fmt.Errorf("devloop: unsafe txtar entry name %q: %w", name, err)
			}
			flush()
			curName = name
			inFile = true
			continue
		}
		if !inFile {
			continue
		}
		if idx == len(lines)-1 && line == "" {
			continue
		}
		if isEscapedTxtarMarkerLine(line) {
			line = line[1:]
		}
		curBuf.WriteString(line)
		curBuf.WriteByte('\n')
	}
	flush()
	return files, nil
}

// ReplayAttemptInput contains the parsed artifacts for one numbered attempt in a txtar notebook.
type ReplayAttemptInput struct {
	AttemptID      string         `json:"attempt_id"`
	Intent         string         `json:"intent"`
	ActsOn         []string       `json:"acts_on,omitempty"`
	Slot           string         `json:"slot,omitempty"`
	PatchDiff      string         `json:"patch_diff,omitempty"`
	Source         string         `json:"source,omitempty"`
	ExpectedResult *AttemptResult `json:"expected_result,omitempty"`
	Profiles       []ProfileRef   `json:"profiles,omitempty"`
}

// ReplayAttemptOutcome is the result of replaying a single attempt.
type ReplayAttemptOutcome struct {
	AttemptID  string `json:"attempt_id"`
	Passed     bool   `json:"passed"`
	Status     Status `json:"status"`
	Error      string `json:"error,omitempty"`
	DurationMS int64  `json:"duration_ms"`
	Details    string `json:"details,omitempty"`
}

// ReplayRunner executes a replayed attempt against base metadata.
type ReplayRunner interface {
	RunAttempt(ctx context.Context, base SessionBase, attempt ReplayAttemptInput) (ReplayAttemptOutcome, error)
}

// ReplayRunnerFunc adapts a function to ReplayRunner.
type ReplayRunnerFunc func(ctx context.Context, base SessionBase, attempt ReplayAttemptInput) (ReplayAttemptOutcome, error)

func (f ReplayRunnerFunc) RunAttempt(ctx context.Context, base SessionBase, attempt ReplayAttemptInput) (ReplayAttemptOutcome, error) {
	return f(ctx, base, attempt)
}

// ReplayReport summarizes replaying every numbered attempt in a session txtar notebook.
type ReplayReport struct {
	SessionID string                 `json:"session_id"`
	Base      SessionBase            `json:"base"`
	Attempts  []ReplayAttemptOutcome `json:"attempts"`
	Passed    int                    `json:"passed"`
	Failed    int                    `json:"failed"`
	AllPassed bool                   `json:"all_passed"`
}

// ReplaySession parses txtarBytes, iterates every numbered attempt in order, applies its
// patch.diff (or source.cu) via runner, runs checks, and returns a per-attempt ReplayReport.
func ReplaySession(ctx context.Context, txtarBytes []byte, runner ReplayRunner) (*ReplayReport, error) {
	if runner == nil {
		return nil, errors.New("devloop: replay runner is required")
	}
	files, err := ParseTxtar(txtarBytes)
	if err != nil {
		return nil, err
	}

	var meta SessionMeta
	attemptMap := make(map[string]*ReplayAttemptInput)

	getAttempt := func(id string) *ReplayAttemptInput {
		a, ok := attemptMap[id]
		if !ok {
			a = &ReplayAttemptInput{AttemptID: id}
			attemptMap[id] = a
		}
		return a
	}

	for _, f := range files {
		if f.Name == "session.json" {
			if err := json.Unmarshal(f.Data, &meta); err != nil {
				return nil, fmt.Errorf("devloop: parse session.json: %w", err)
			}
			continue
		}
		if !strings.HasPrefix(f.Name, "attempts/") {
			continue
		}
		rest := strings.TrimPrefix(f.Name, "attempts/")
		slash := strings.IndexByte(rest, '/')
		if slash <= 0 {
			continue
		}
		attID := rest[:slash]
		sub := rest[slash+1:]
		att := getAttempt(attID)
		switch sub {
		case "intent.md":
			att.Intent = string(f.Data)
			for _, line := range strings.Split(att.Intent, "\n") {
				if strings.HasPrefix(line, "Slot:") {
					att.Slot = strings.TrimSpace(strings.TrimPrefix(line, "Slot:"))
				} else if strings.HasPrefix(line, "Acts-On:") {
					rawList := strings.TrimSpace(strings.TrimPrefix(line, "Acts-On:"))
					for _, item := range strings.Split(rawList, ",") {
						item = strings.TrimSpace(item)
						if item != "" {
							att.ActsOn = append(att.ActsOn, item)
						}
					}
				}
			}
		case "patch.diff":
			att.PatchDiff = string(f.Data)
		case "source.cu":
			att.Source = string(f.Data)
		case "result.json":
			var res AttemptResult
			if err := json.Unmarshal(f.Data, &res); err == nil {
				att.ExpectedResult = &res
				if att.Slot == "" && res.Slot != "" {
					att.Slot = res.Slot
				}
			}
		case "profiles.json":
			var profs []ProfileRef
			if err := json.Unmarshal(f.Data, &profs); err == nil {
				att.Profiles = profs
			}
		}
	}

	ids := make([]string, 0, len(attemptMap))
	for id := range attemptMap {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		ni, ei := strconv.Atoi(ids[i])
		nj, ej := strconv.Atoi(ids[j])
		if ei == nil && ej == nil {
			return ni < nj
		}
		return ids[i] < ids[j]
	})

	report := &ReplayReport{
		SessionID: meta.SessionID,
		Base:      meta.Base,
		Attempts:  make([]ReplayAttemptOutcome, 0, len(ids)),
	}

	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		att := attemptMap[id]
		start := time.Now()
		outcome, runErr := runner.RunAttempt(ctx, meta.Base, *att)
		if outcome.AttemptID == "" {
			outcome.AttemptID = id
		}
		if outcome.DurationMS == 0 {
			outcome.DurationMS = time.Since(start).Milliseconds()
		}
		if runErr != nil {
			outcome.Passed = false
			if outcome.Error == "" {
				outcome.Error = runErr.Error()
			}
			if outcome.Status == "" {
				outcome.Status = StatusCompileError
			}
		}
		if outcome.Passed {
			report.Passed++
		} else {
			report.Failed++
		}
		report.Attempts = append(report.Attempts, outcome)
	}

	report.AllPassed = report.Failed == 0
	return report, nil
}
