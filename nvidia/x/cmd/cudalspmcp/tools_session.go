package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/host/txtar"
)

var (
	reProfilePBRef  = regexp.MustCompile(`^profiles/[0-9a-f]{2}/[0-9a-f]{64}\.pb\.gz$`)
	reCaptureDirRef = regexp.MustCompile(`^captures/[0-9a-f]{8,64}(/[A-Za-z0-9._-]+)*/?$`)
)

// notebookStore manages E1BE-compatible research sessions inside a harness.
// All mutations are guarded by harness.mu.
type notebookStore struct {
	sessions []*notebookSession
	activeID string
	seq      int
}

func newNotebookStore() *notebookStore {
	return &notebookStore{}
}

type notebookSession struct {
	ID            string                `json:"id"`
	Goal          string                `json:"goal"`
	Base          string                `json:"base"`
	BaseRev       uint64                `json:"base_rev"`
	Tier          string                `json:"tier"`
	Status        string                `json:"status"`
	CreatedAt     string                `json:"created_at"`
	ConcludedAt   string                `json:"concluded_at,omitempty"`
	Conclusion    string                `json:"conclusion,omitempty"`
	KernelPath    string                `json:"kernel_path,omitempty"`
	KernelName    string                `json:"kernel_name,omitempty"`
	WritablePaths []string              `json:"writable_paths,omitempty"`
	ReceiptID     string                `json:"receipt_id,omitempty"`
	GenerationID  string                `json:"generation_id,omitempty"`
	Hypotheses    []*notebookHypothesis `json:"hypotheses"`
	Attempts      []*notebookAttempt    `json:"attempts"`
	feedbackLog   []byte
	baseFiles     []txtar.File
}

type notebookHypothesis struct {
	ID         string            `json:"id"`
	Claim      string            `json:"claim"`
	Prediction string            `json:"prediction"`
	Falsifier  string            `json:"falsifier"`
	CreatedAt  string            `json:"created_at"`
	Status     string            `json:"status"`
	Updates    []hypothesisEvent `json:"updates"`
}

type hypothesisEvent struct {
	Seq       int    `json:"seq"`
	Timestamp string `json:"timestamp"`
	Status    string `json:"status"`
	Evidence  string `json:"evidence,omitempty"`
	Note      string `json:"note,omitempty"`
}

type notebookAttempt struct {
	Index          int                  `json:"index"`
	ID             string               `json:"id"`
	HypothesisID   string               `json:"hypothesis_id"`
	Intent         string               `json:"intent"`
	ActsOn         []string             `json:"acts_on,omitempty"`
	Open           bool                 `json:"open"`
	Status         string               `json:"status"`
	Notes          string               `json:"notes,omitempty"`
	StartRev       uint64               `json:"start_rev"`
	EndRev         uint64               `json:"end_rev"`
	StartedAt      string               `json:"started_at"`
	EndedAt        string               `json:"ended_at,omitempty"`
	PatchDiff      string               `json:"-"`
	ProfileSummary string               `json:"profile_summary,omitempty"`
	Profiles       []string             `json:"profiles,omitempty"`
	ReceiptID      string               `json:"receipt_id,omitempty"`
	GenerationID   string               `json:"generation_id,omitempty"`
	Edits          []attemptEditEvent   `json:"edits,omitempty"`
	Checks         []attemptCheckResult `json:"checks,omitempty"`
	LogLines       []string             `json:"-"`
	baselineErrors int
	baselineWarns  int
	actedRecorded  bool
}

type attemptEditEvent struct {
	Timestamp string `json:"timestamp"`
	Path      string `json:"path"`
	OldRev    uint64 `json:"old_rev"`
	NewRev    uint64 `json:"new_rev"`
	SHA256    string `json:"sha256"`
	DiffBytes int    `json:"diff_bytes"`
}

type attemptCheckResult struct {
	Timestamp    string              `json:"timestamp"`
	Iteration    int                 `json:"iteration"`
	Rev          uint64              `json:"rev"`
	OverallPass  bool                `json:"overall_pass"`
	Stage        cudakorrect.Stage `json:"stage,omitempty"`
	Outcome      string            `json:"outcome,omitempty"`
	Reason       string              `json:"reason,omitempty"`
	Holdout      *holdoutResult      `json:"holdout,omitempty"`
	ErrorCount   int                 `json:"error_count"`
	WarningCount int                 `json:"warning_count"`
	TxtarSHA256  string              `json:"txtar_sha256,omitempty"`
	ReceiptID    string              `json:"receipt_id,omitempty"`
	GenerationID string              `json:"generation_id,omitempty"`
}

func (ns *notebookStore) active() *notebookSession {
	if ns == nil || ns.activeID == "" {
		return nil
	}
	for _, s := range ns.sessions {
		if s.ID == ns.activeID {
			return s
		}
	}
	return nil
}

func (ns *notebookStore) byID(id string) *notebookSession {
	if ns == nil {
		return nil
	}
	if strings.TrimSpace(id) == "" {
		return ns.active()
	}
	for _, s := range ns.sessions {
		if s.ID == id {
			return s
		}
	}
	return nil
}

func (s *notebookSession) openAttempt() *notebookAttempt {
	if s == nil || len(s.Attempts) == 0 {
		return nil
	}
	last := s.Attempts[len(s.Attempts)-1]
	if last.Open {
		return last
	}
	return nil
}

func (s *notebookSession) findHypothesis(id string) *notebookHypothesis {
	for _, hyp := range s.Hypotheses {
		if hyp.ID == id {
			return hyp
		}
	}
	return nil
}

type sessionStartInput struct {
	Goal string `json:"goal" jsonschema:"Research or optimization goal for this session (required)"`
	Base string `json:"base,omitempty" jsonschema:"Optional baseline identifier (defaults to current VFS rev)"`
	Tier string `json:"tier,omitempty" jsonschema:"Optional session tier: observe, kernel, or eval (defaults to kernel)"`
}

type sessionStartOutput struct {
	SessionID    string `json:"session_id"`
	Goal         string `json:"goal"`
	Base         string `json:"base"`
	BaseRev      uint64 `json:"base_rev"`
	Tier         string `json:"tier"`
	Status       string `json:"status"`
	CreatedAt    string `json:"created_at"`
	GenerationID string `json:"generation_id"`
}

type hypothesisAddInput struct {
	Claim      string `json:"claim" jsonschema:"Falsifiable claim being tested (required)"`
	Prediction string `json:"prediction" jsonschema:"Concrete observable prediction if the claim holds (required)"`
	Falsifier  string `json:"falsifier" jsonschema:"Condition that refutes the claim (required)"`
}

type hypothesisAddOutput struct {
	SessionID  string `json:"session_id"`
	ID         string `json:"id"`
	Status     string `json:"status"`
	Claim      string `json:"claim"`
	Prediction string `json:"prediction"`
	Falsifier  string `json:"falsifier"`
	CreatedAt  string `json:"created_at"`
}

type hypothesisUpdateInput struct {
	ID       string `json:"id" jsonschema:"Hypothesis ID (e.g. H1)"`
	Status   string `json:"status" jsonschema:"New status: open, supported, refuted, or abandoned"`
	Evidence string `json:"evidence,omitempty" jsonschema:"Verified evidence supporting this status transition"`
	Note     string `json:"note,omitempty" jsonschema:"Additional append-only observation note"`
}

type hypothesisUpdateOutput struct {
	SessionID   string            `json:"session_id"`
	ID          string            `json:"id"`
	Status      string            `json:"status"`
	UpdateCount int               `json:"update_count"`
	Event       hypothesisEvent   `json:"event"`
	History     []hypothesisEvent `json:"history"`
}

type attemptBeginInput struct {
	HypothesisID string   `json:"hypothesis_id" jsonschema:"Hypothesis ID (e.g. H1) or 'explore'"`
	Intent       string   `json:"intent" jsonschema:"Concrete intent of this attempt (required)"`
	ActsOn       []string `json:"acts_on,omitempty" jsonschema:"Optional advise finding IDs that this attempt acts on"`
}

type attemptBeginOutput struct {
	SessionID    string   `json:"session_id"`
	AttemptID    string   `json:"attempt_id"`
	Index        int      `json:"index"`
	HypothesisID string   `json:"hypothesis_id"`
	Intent       string   `json:"intent"`
	ActsOn       []string `json:"acts_on,omitempty"`
	StartRev     uint64   `json:"start_rev"`
	StartedAt    string   `json:"started_at"`
}

type attemptEndInput struct {
	Status         string   `json:"status" jsonschema:"Terminal status: completed, passed, failed, aborted, reverted, or inconclusive"`
	Notes          string   `json:"notes,omitempty" jsonschema:"Concise outcome notes"`
	ProfileSummary string   `json:"profile_summary,omitempty" jsonschema:"Optional short text summary of profile observations"`
	Profiles       []string `json:"profiles,omitempty" jsonschema:"Optional content-addressed profile refs only (profiles/<sha2>/<sha>.pb.gz or captures/<sha>/)"`
}

type attemptEndOutput struct {
	SessionID    string   `json:"session_id"`
	AttemptID    string   `json:"attempt_id"`
	Index        int      `json:"index"`
	Status       string   `json:"status"`
	StartRev     uint64   `json:"start_rev"`
	EndRev       uint64   `json:"end_rev"`
	EndedAt      string   `json:"ended_at"`
	EditCount    int      `json:"edit_count"`
	CheckCount   int      `json:"check_count"`
	Profiles     []string `json:"profiles,omitempty"`
	ReceiptID    string   `json:"receipt_id,omitempty"`
	GenerationID string   `json:"generation_id,omitempty"`
}

type sessionExportTxtarInput struct {
	SessionID string `json:"session_id,omitempty" jsonschema:"Optional session ID (defaults to active session)"`
	Filename  string `json:"filename,omitempty" jsonschema:"Optional output filename under -out-dir"`
}

type sessionExportTxtarOutput struct {
	SessionID    string               `json:"session_id"`
	Path         string               `json:"path,omitempty"`
	SHA256       string               `json:"sha256"`
	ReceiptID    string               `json:"receipt_id,omitempty"`
	GenerationID string               `json:"generation_id,omitempty"`
	Files        []txtar.ManifestFile `json:"files"`
	Txtar        string               `json:"txtar"`
}

type sessionConcludeInput struct {
	Summary string `json:"summary" jsonschema:"Final session conclusion summary (required)"`
}

type sessionConcludeOutput struct {
	SessionID   string `json:"session_id"`
	Status      string `json:"status"`
	ConcludedAt string `json:"concluded_at"`
	Summary     string `json:"summary"`
}

type sessionListInput struct{}

type sessionSummaryItem struct {
	ID              string `json:"id"`
	Goal            string `json:"goal"`
	Base            string `json:"base"`
	Tier            string `json:"tier"`
	Status          string `json:"status"`
	CreatedAt       string `json:"created_at"`
	ConcludedAt     string `json:"concluded_at,omitempty"`
	HypothesesCount int    `json:"hypotheses_count"`
	AttemptsCount   int    `json:"attempts_count"`
	Active          bool   `json:"active"`
	ReceiptID       string `json:"receipt_id,omitempty"`
	GenerationID    string `json:"generation_id,omitempty"`
}

type sessionListOutput struct {
	ActiveSessionID string               `json:"active_session_id,omitempty"`
	Sessions        []sessionSummaryItem `json:"sessions"`
}

type sessionReadInput struct {
	SessionID string `json:"session_id,omitempty" jsonschema:"Optional session ID (defaults to active session)"`
	Section   string `json:"section,omitempty" jsonschema:"Optional section: all, summary, hypotheses, attempts, feedback, or conclusion"`
}

type sessionReadOutput struct {
	Session       *notebookSession `json:"session"`
	FeedbackCount int              `json:"feedback_count"`
	FeedbackJSONL string           `json:"feedback_jsonl,omitempty"`
}

func (h *harness) registerSessionTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_start",
		Description: "Start a new E1BE-compatible research notebook session with a goal, optional base ref, and tier.",
	}, h.handleSessionStart)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "hypothesis_add",
		Description: "Add a falsifiable hypothesis (claim, prediction, falsifier) to the active session; returns H<n>.",
	}, h.handleHypothesisAdd)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "hypothesis_update",
		Description: "Append a status transition (open|supported|refuted|abandoned) with evidence and note to an existing hypothesis (append-only, never edits in place).",
	}, h.handleHypothesisUpdate)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "attempt_begin",
		Description: "Open a new tracked attempt linked to a hypothesis ID or 'explore' and optional acts_on finding IDs. Edits and checks auto-attach while open.",
	}, h.handleAttemptBegin)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "attempt_end",
		Description: "Close the open attempt with status, notes, optional profile_summary, and content-addressed profile refs. Attempts are immutable once ended; retry is a new attempt.",
	}, h.handleAttemptEnd)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_export_txtar",
		Description: "Export a deterministic per-session txtar archive with session.json, hypotheses.md, attempts/NNN/*, feedback.jsonl, conclusion.md, and content-addressed profile refs only.",
	}, h.handleSessionExportTxtar)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_conclude",
		Description: "Conclude the active research session with a summary.",
	}, h.handleSessionConclude)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_list",
		Description: "Observe-tier tool that lists all research notebook sessions in this harness.",
	}, h.handleSessionList)

	mcp.AddTool(s, &mcp.Tool{
		Name:        "session_read",
		Description: "Observe-tier tool that reads structured state for the active or specified research session.",
	}, h.handleSessionRead)
}

func (h *harness) handleSessionStart(ctx context.Context, _ *mcp.CallToolRequest, in sessionStartInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	goal := strings.TrimSpace(in.Goal)
	if goal == "" {
		return toolJSON(nil, true, errors.New("session_start: goal is required"))
	}
	tier := strings.TrimSpace(in.Tier)
	if tier == "" {
		tier = "kernel"
	}
	switch tier {
	case "observe", "kernel", "eval":
	default:
		return toolJSON(nil, true, fmt.Errorf("session_start: invalid tier %q (want observe, kernel, or eval)", tier))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	if cur := h.notebook.active(); cur != nil && cur.openAttempt() != nil {
		return toolJSON(nil, true, fmt.Errorf("session_start: close open attempt %s in session %s before starting a new session", cur.openAttempt().ID, cur.ID))
	}

	now := h.now().UTC()
	h.notebook.seq++
	rev := h.vfs.Rev()
	base := strings.TrimSpace(in.Base)
	if base == "" {
		base = fmt.Sprintf("vfs:rev-%d", rev)
	}

	var writablePaths []string
	var baseFiles []txtar.File
	for _, info := range h.vfs.List() {
		if info.Mode == txtar.ModeWritable {
			writablePaths = append(writablePaths, info.Path)
		}
		if info.Mode == txtar.ModeDerived {
			continue
		}
		rr, err := h.vfs.Read(info.Path, 0, 0)
		if err != nil {
			continue
		}
		baseFiles = append(baseFiles, txtar.File{
			Name: info.Path,
			Data: []byte(rr.Text),
		})
	}
	slices.Sort(writablePaths)

	sessID := fmt.Sprintf("sess-%s-%03d", now.Format("20060102T150405Z"), h.notebook.seq)
	genID := fmt.Sprintf("gen-%s-%03d", h.runID, h.notebook.seq)
	sess := &notebookSession{
		ID:            sessID,
		Goal:          goal,
		Base:          base,
		BaseRev:       rev,
		Tier:          tier,
		Status:        "active",
		CreatedAt:     now.Format(time.RFC3339Nano),
		KernelPath:    h.kernelPath,
		KernelName:    h.kernelName,
		WritablePaths: writablePaths,
		GenerationID:  genID,
		Hypotheses:    []*notebookHypothesis{},
		Attempts:      []*notebookAttempt{},
		baseFiles:     baseFiles,
	}
	h.notebook.sessions = append(h.notebook.sessions, sess)
	h.notebook.activeID = sess.ID

	return toolJSON(sessionStartOutput{
		SessionID:    sess.ID,
		Goal:         sess.Goal,
		Base:         sess.Base,
		BaseRev:      sess.BaseRev,
		Tier:         sess.Tier,
		Status:       sess.Status,
		CreatedAt:    sess.CreatedAt,
		GenerationID: sess.GenerationID,
	}, false, nil)
}

func (h *harness) handleHypothesisAdd(ctx context.Context, _ *mcp.CallToolRequest, in hypothesisAddInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	claim := strings.TrimSpace(in.Claim)
	pred := strings.TrimSpace(in.Prediction)
	fals := strings.TrimSpace(in.Falsifier)
	if claim == "" || pred == "" || fals == "" {
		return toolJSON(nil, true, errors.New("hypothesis_add: claim, prediction, and falsifier are all required"))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.active()
	if sess == nil {
		return toolJSON(nil, true, errors.New("hypothesis_add: no active session (call session_start first)"))
	}
	if sess.Status == "concluded" {
		return toolJSON(nil, true, fmt.Errorf("hypothesis_add: session %s is already concluded", sess.ID))
	}

	now := h.now().UTC().Format(time.RFC3339Nano)
	id := fmt.Sprintf("H%d", len(sess.Hypotheses)+1)
	hyp := &notebookHypothesis{
		ID:         id,
		Claim:      claim,
		Prediction: pred,
		Falsifier:  fals,
		CreatedAt:  now,
		Status:     "open",
		Updates: []hypothesisEvent{{
			Seq:       1,
			Timestamp: now,
			Status:    "open",
			Note:      "created",
		}},
	}
	sess.Hypotheses = append(sess.Hypotheses, hyp)

	return toolJSON(hypothesisAddOutput{
		SessionID:  sess.ID,
		ID:         hyp.ID,
		Status:     hyp.Status,
		Claim:      hyp.Claim,
		Prediction: hyp.Prediction,
		Falsifier:  hyp.Falsifier,
		CreatedAt:  hyp.CreatedAt,
	}, false, nil)
}

func (h *harness) handleHypothesisUpdate(ctx context.Context, _ *mcp.CallToolRequest, in hypothesisUpdateInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	id := strings.TrimSpace(in.ID)
	status := strings.TrimSpace(in.Status)
	switch status {
	case "open", "supported", "refuted", "abandoned":
	default:
		return toolJSON(nil, true, fmt.Errorf("hypothesis_update: invalid status %q (want open, supported, refuted, or abandoned)", status))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.active()
	if sess == nil {
		return toolJSON(nil, true, errors.New("hypothesis_update: no active session"))
	}
	if sess.Status == "concluded" {
		return toolJSON(nil, true, fmt.Errorf("hypothesis_update: session %s is already concluded", sess.ID))
	}
	hyp := sess.findHypothesis(id)
	if hyp == nil {
		return toolJSON(nil, true, fmt.Errorf("hypothesis_update: hypothesis %q not found in session %s", id, sess.ID))
	}

	ev := hypothesisEvent{
		Seq:       len(hyp.Updates) + 1,
		Timestamp: h.now().UTC().Format(time.RFC3339Nano),
		Status:    status,
		Evidence:  strings.TrimSpace(in.Evidence),
		Note:      strings.TrimSpace(in.Note),
	}
	// Append-only: never overwrite earlier events or original hypothesis fields.
	hyp.Updates = append(hyp.Updates, ev)
	hyp.Status = status

	return toolJSON(hypothesisUpdateOutput{
		SessionID:   sess.ID,
		ID:          hyp.ID,
		Status:      hyp.Status,
		UpdateCount: len(hyp.Updates),
		Event:       ev,
		History:     slices.Clone(hyp.Updates),
	}, false, nil)
}

func (h *harness) handleAttemptBegin(ctx context.Context, _ *mcp.CallToolRequest, in attemptBeginInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	hypID := strings.TrimSpace(in.HypothesisID)
	intent := strings.TrimSpace(in.Intent)
	if hypID == "" {
		return toolJSON(nil, true, errors.New("attempt_begin: hypothesis_id is required (H<n> or 'explore')"))
	}
	if intent == "" {
		return toolJSON(nil, true, errors.New("attempt_begin: intent is required"))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.active()
	if sess == nil {
		return toolJSON(nil, true, errors.New("attempt_begin: no active session"))
	}
	if sess.Status == "concluded" {
		return toolJSON(nil, true, fmt.Errorf("attempt_begin: session %s is already concluded", sess.ID))
	}
	if open := sess.openAttempt(); open != nil {
		return toolJSON(nil, true, fmt.Errorf("attempt_begin: attempt %s is already open; call attempt_end first", open.ID))
	}
	if hypID != "explore" && sess.findHypothesis(hypID) == nil {
		return toolJSON(nil, true, fmt.Errorf("attempt_begin: unknown hypothesis_id %q (must be 'explore' or an existing H<n>)", hypID))
	}

	var actsOn []string
	seen := make(map[string]bool)
	for _, fid := range in.ActsOn {
		fid = strings.TrimSpace(fid)
		if fid == "" || seen[fid] {
			continue
		}
		seen[fid] = true
		actsOn = append(actsOn, fid)
	}

	now := h.now().UTC().Format(time.RFC3339Nano)
	idx := len(sess.Attempts) + 1
	snap := h.engine.Snapshot()
	diagOut := collectDiagnostics(snap, h.vfs.Rev(), "")
	att := &notebookAttempt{
		Index:          idx,
		ID:             fmt.Sprintf("A%03d", idx),
		HypothesisID:   hypID,
		Intent:         intent,
		ActsOn:         actsOn,
		Open:           true,
		Status:         "open",
		StartRev:       h.vfs.Rev(),
		EndRev:         h.vfs.Rev(),
		StartedAt:      now,
		GenerationID:   fmt.Sprintf("%s-a%03d", sess.GenerationID, idx),
		baselineErrors: diagOut.ErrorCount,
		baselineWarns:  diagOut.WarningCount,
		LogLines: []string{
			fmt.Sprintf("%s attempt_begin %s hypothesis=%s start_rev=%d intent=%q", now, fmt.Sprintf("A%03d", idx), hypID, h.vfs.Rev(), intent),
		},
	}
	sess.Attempts = append(sess.Attempts, att)

	return toolJSON(attemptBeginOutput{
		SessionID:    sess.ID,
		AttemptID:    att.ID,
		Index:        att.Index,
		HypothesisID: att.HypothesisID,
		Intent:       att.Intent,
		ActsOn:       slices.Clone(att.ActsOn),
		StartRev:     att.StartRev,
		StartedAt:    att.StartedAt,
	}, false, nil)
}

func (h *harness) handleAttemptEnd(ctx context.Context, _ *mcp.CallToolRequest, in attemptEndInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	status := strings.TrimSpace(in.Status)
	switch status {
	case "completed", "passed", "failed", "aborted", "reverted", "inconclusive":
	default:
		return toolJSON(nil, true, fmt.Errorf("attempt_end: invalid status %q (want completed, passed, failed, aborted, reverted, or inconclusive)", status))
	}

	var profiles []string
	seen := make(map[string]bool)
	for _, ref := range in.Profiles {
		ref = strings.TrimSpace(ref)
		if ref == "" {
			continue
		}
		if err := validateContentAddressedProfileRef(ref); err != nil {
			return toolJSON(nil, true, fmt.Errorf("attempt_end: %w", err))
		}
		if !seen[ref] {
			seen[ref] = true
			profiles = append(profiles, ref)
		}
	}
	slices.Sort(profiles)

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.active()
	if sess == nil {
		return toolJSON(nil, true, errors.New("attempt_end: no active session"))
	}
	att := sess.openAttempt()
	if att == nil {
		return toolJSON(nil, true, errors.New("attempt_end: no open attempt (ended attempts are immutable; call attempt_begin for a retry)"))
	}

	endRev := h.vfs.Rev()
	diff, err := h.attemptWritableDiffLocked(att.StartRev, endRev)
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("attempt_end: compute attempt diff: %w", err))
	}

	now := h.now().UTC().Format(time.RFC3339Nano)
	att.Open = false
	att.Status = status
	att.Notes = strings.TrimSpace(in.Notes)
	att.ProfileSummary = strings.TrimSpace(in.ProfileSummary)
	att.Profiles = profiles
	att.EndRev = endRev
	att.EndedAt = now
	att.PatchDiff = diff
	att.LogLines = append(att.LogLines, fmt.Sprintf("%s attempt_end %s status=%s end_rev=%d edits=%d checks=%d", now, att.ID, status, endRev, len(att.Edits), len(att.Checks)))

	return toolJSON(attemptEndOutput{
		SessionID:    sess.ID,
		AttemptID:    att.ID,
		Index:        att.Index,
		Status:       att.Status,
		StartRev:     att.StartRev,
		EndRev:       att.EndRev,
		EndedAt:      att.EndedAt,
		EditCount:    len(att.Edits),
		CheckCount:   len(att.Checks),
		Profiles:     slices.Clone(att.Profiles),
		ReceiptID:    att.ReceiptID,
		GenerationID: att.GenerationID,
	}, false, nil)
}

func (h *harness) handleSessionConclude(ctx context.Context, _ *mcp.CallToolRequest, in sessionConcludeInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	summary := strings.TrimSpace(in.Summary)
	if summary == "" {
		return toolJSON(nil, true, errors.New("session_conclude: summary is required"))
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.active()
	if sess == nil {
		return toolJSON(nil, true, errors.New("session_conclude: no active session"))
	}
	if sess.Status == "concluded" {
		return toolJSON(nil, true, fmt.Errorf("session_conclude: session %s is already concluded", sess.ID))
	}
	if open := sess.openAttempt(); open != nil {
		return toolJSON(nil, true, fmt.Errorf("session_conclude: close open attempt %s before concluding", open.ID))
	}

	now := h.now().UTC().Format(time.RFC3339Nano)
	sess.Status = "concluded"
	sess.ConcludedAt = now
	sess.Conclusion = summary

	return toolJSON(sessionConcludeOutput{
		SessionID:   sess.ID,
		Status:      sess.Status,
		ConcludedAt: sess.ConcludedAt,
		Summary:     sess.Conclusion,
	}, false, nil)
}

func (h *harness) handleSessionList(ctx context.Context, _ *mcp.CallToolRequest, _ sessionListInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()

	items := make([]sessionSummaryItem, 0, len(h.notebook.sessions))
	for _, sess := range h.notebook.sessions {
		items = append(items, sessionSummaryItem{
			ID:              sess.ID,
			Goal:            sess.Goal,
			Base:            sess.Base,
			Tier:            sess.Tier,
			Status:          sess.Status,
			CreatedAt:       sess.CreatedAt,
			ConcludedAt:     sess.ConcludedAt,
			HypothesesCount: len(sess.Hypotheses),
			AttemptsCount:   len(sess.Attempts),
			Active:          sess.ID == h.notebook.activeID,
			ReceiptID:       sess.ReceiptID,
			GenerationID:    sess.GenerationID,
		})
	}
	return toolJSON(sessionListOutput{
		ActiveSessionID: h.notebook.activeID,
		Sessions:        items,
	}, false, nil)
}

func (h *harness) handleSessionRead(ctx context.Context, _ *mcp.CallToolRequest, in sessionReadInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.byID(in.SessionID)
	if sess == nil {
		if strings.TrimSpace(in.SessionID) == "" {
			return toolJSON(nil, true, errors.New("session_read: no active session"))
		}
		return toolJSON(nil, true, fmt.Errorf("session_read: session %q not found", in.SessionID))
	}

	section := strings.ToLower(strings.TrimSpace(in.Section))
	if section == "" {
		section = "all"
	}
	switch section {
	case "all", "summary", "hypotheses", "attempts", "feedback", "conclusion":
	default:
		return toolJSON(nil, true, fmt.Errorf("session_read: invalid section %q", in.Section))
	}

	cp := *sess
	cp.Hypotheses = slices.Clone(sess.Hypotheses)
	cp.Attempts = slices.Clone(sess.Attempts)
	if section == "summary" || section == "conclusion" || section == "feedback" {
		cp.Hypotheses = nil
		cp.Attempts = nil
	} else if section == "hypotheses" {
		cp.Attempts = nil
	} else if section == "attempts" {
		cp.Hypotheses = nil
	}

	out := sessionReadOutput{
		Session:       &cp,
		FeedbackCount: countJSONLLines(sess.feedbackLog),
	}
	if section == "all" || section == "feedback" {
		out.FeedbackJSONL = string(sess.feedbackLog)
	}
	return toolJSON(out, false, nil)
}

func (h *harness) handleSessionExportTxtar(ctx context.Context, _ *mcp.CallToolRequest, in sessionExportTxtarInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	sess := h.notebook.byID(in.SessionID)
	if sess == nil {
		if strings.TrimSpace(in.SessionID) == "" {
			return toolJSON(nil, true, errors.New("session_export_txtar: no active session"))
		}
		return toolJSON(nil, true, fmt.Errorf("session_export_txtar: session %q not found", in.SessionID))
	}

	arc, err := h.buildSessionTxtarLocked(sess)
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("session_export_txtar: %w", err))
	}
	formatted := txtar.Format(arc)
	archiveSHA := sha256Hex(formatted)
	manifest := arc.Manifest()

	var outPath string
	if h.outDir != "" {
		name := strings.TrimSpace(in.Filename)
		if name == "" {
			name = "session-" + sess.ID + ".txtar"
		} else {
			var cerr error
			name, cerr = cleanOutFilename(name, h.vfs.Rev())
			if cerr != nil {
				return toolJSON(nil, true, fmt.Errorf("session_export_txtar: %w", cerr))
			}
		}
		outPath = filepath.Join(h.outDir, name)
		if err := writeFileAtomic(outPath, formatted); err != nil {
			return toolJSON(nil, true, fmt.Errorf("session_export_txtar: write %s: %w", name, err))
		}
	}

	return toolJSON(sessionExportTxtarOutput{
		SessionID:    sess.ID,
		Path:         outPath,
		SHA256:       archiveSHA,
		ReceiptID:    sess.ReceiptID,
		GenerationID: sess.GenerationID,
		Files:        manifest.Files,
		Txtar:        string(formatted),
	}, false, nil)
}

func (h *harness) buildSessionTxtarLocked(sess *notebookSession) (*txtar.Archive, error) {
	type sessionMeta struct {
		SchemaVersion string   `json:"schema_version"`
		ID            string   `json:"id"`
		Goal          string   `json:"goal"`
		Base          string   `json:"base"`
		BaseRev       uint64   `json:"base_rev"`
		Tier          string   `json:"tier"`
		Status        string   `json:"status"`
		CreatedAt     string   `json:"created_at"`
		ConcludedAt   string   `json:"concluded_at,omitempty"`
		KernelPath    string   `json:"kernel_path,omitempty"`
		KernelName    string   `json:"kernel_name,omitempty"`
		WritablePaths []string `json:"writable_paths,omitempty"`
		ReceiptID     string   `json:"receipt_id,omitempty"`
		GenerationID  string   `json:"generation_id,omitempty"`
		ProfileRefs   []string `json:"profile_refs,omitempty"`
	}

	profileRefSet := make(map[string]bool)
	for _, p := range h.engine.Snapshot().Profiles {
		if p != nil && len(p.SHA256) == 64 {
			ref := fmt.Sprintf("profiles/%s/%s.pb.gz", p.SHA256[:2], p.SHA256)
			profileRefSet[ref] = true
		}
	}
	for _, att := range sess.Attempts {
		for _, ref := range att.Profiles {
			if err := validateContentAddressedProfileRef(ref); err != nil {
				return nil, err
			}
			profileRefSet[ref] = true
		}
	}
	var allProfileRefs []string
	for ref := range profileRefSet {
		allProfileRefs = append(allProfileRefs, ref)
	}
	slices.Sort(allProfileRefs)

	meta := sessionMeta{
		SchemaVersion: "e1be-session/v1",
		ID:            sess.ID,
		Goal:          sess.Goal,
		Base:          sess.Base,
		BaseRev:       sess.BaseRev,
		Tier:          sess.Tier,
		Status:        sess.Status,
		CreatedAt:     sess.CreatedAt,
		ConcludedAt:   sess.ConcludedAt,
		KernelPath:    sess.KernelPath,
		KernelName:    sess.KernelName,
		WritablePaths: sess.WritablePaths,
		ReceiptID:     sess.ReceiptID,
		GenerationID:  sess.GenerationID,
		ProfileRefs:   allProfileRefs,
	}
	metaJSON, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return nil, err
	}

	var header strings.Builder
	fmt.Fprintf(&header, "# E1BE Session Notebook Archive\n")
	fmt.Fprintf(&header, "# session_id:    %s\n", sess.ID)
	fmt.Fprintf(&header, "# tier:          %s\n", sess.Tier)
	fmt.Fprintf(&header, "# status:        %s\n", sess.Status)
	if sess.ReceiptID != "" {
		fmt.Fprintf(&header, "# receipt_id:    %s\n", sess.ReceiptID)
	}
	if sess.GenerationID != "" {
		fmt.Fprintf(&header, "# generation_id: %s\n", sess.GenerationID)
	}

	arc := &txtar.Archive{
		Comment: []byte(header.String()),
	}
	addFile := func(name string, data []byte) {
		arc.Files = append(arc.Files, txtar.File{Name: name, Data: data})
	}

	addFile("session.json", append(metaJSON, '\n'))
	addFile("hypotheses.md", []byte(renderHypothesesMarkdown(sess)))
	addFile("feedback.jsonl", append([]byte(nil), sess.feedbackLog...))
	addFile("conclusion.md", []byte(renderConclusionMarkdown(sess)))

	// Include base workspace files under base/ so session replay is self-contained.
	for _, bf := range sess.baseFiles {
		addFile(path.Join("base", bf.Name), append([]byte(nil), bf.Data...))
	}

	for _, att := range sess.Attempts {
		prefix := fmt.Sprintf("attempts/%03d", att.Index)

		// intent.md
		var intentMD strings.Builder
		fmt.Fprintf(&intentMD, "# Attempt %03d (%s)\n\n", att.Index, att.ID)
		fmt.Fprintf(&intentMD, "- hypothesis_id: %s\n", att.HypothesisID)
		fmt.Fprintf(&intentMD, "- start_rev: %d\n", att.StartRev)
		fmt.Fprintf(&intentMD, "- started_at: %s\n", att.StartedAt)
		if len(att.ActsOn) > 0 {
			fmt.Fprintf(&intentMD, "- acts_on: %s\n", strings.Join(att.ActsOn, ", "))
		}
		fmt.Fprintf(&intentMD, "\n## Intent\n\n%s\n", att.Intent)
		addFile(prefix+"/intent.md", []byte(intentMD.String()))

		// patch.diff
		patchDiff := att.PatchDiff
		if att.Open {
			if d, derr := h.attemptWritableDiffLocked(att.StartRev, h.vfs.Rev()); derr == nil {
				patchDiff = d
			}
		}
		addFile(prefix+"/patch.diff", []byte(patchDiff))

		// result.json
		type attemptResultFile struct {
			ID           string               `json:"id"`
			Index        int                  `json:"index"`
			HypothesisID string               `json:"hypothesis_id"`
			Status       string               `json:"status"`
			Open         bool                 `json:"open"`
			StartRev     uint64               `json:"start_rev"`
			EndRev       uint64               `json:"end_rev"`
			StartedAt    string               `json:"started_at"`
			EndedAt      string               `json:"ended_at,omitempty"`
			Notes        string               `json:"notes,omitempty"`
			ActsOn       []string             `json:"acts_on,omitempty"`
			ReceiptID    string               `json:"receipt_id,omitempty"`
			GenerationID string               `json:"generation_id,omitempty"`
			Edits        []attemptEditEvent   `json:"edits,omitempty"`
			Checks       []attemptCheckResult `json:"checks,omitempty"`
		}
		resFile := attemptResultFile{
			ID:           att.ID,
			Index:        att.Index,
			HypothesisID: att.HypothesisID,
			Status:       att.Status,
			Open:         att.Open,
			StartRev:     att.StartRev,
			EndRev:       att.EndRev,
			StartedAt:    att.StartedAt,
			EndedAt:      att.EndedAt,
			Notes:        att.Notes,
			ActsOn:       att.ActsOn,
			ReceiptID:    att.ReceiptID,
			GenerationID: att.GenerationID,
			Edits:        att.Edits,
			Checks:       att.Checks,
		}
		resJSON, err := json.MarshalIndent(resFile, "", "  ")
		if err != nil {
			return nil, err
		}
		addFile(prefix+"/result.json", append(resJSON, '\n'))

		// profile-summary.txt
		profSummary := att.ProfileSummary
		if profSummary != "" && !strings.HasSuffix(profSummary, "\n") {
			profSummary += "\n"
		}
		addFile(prefix+"/profile-summary.txt", []byte(profSummary))

		// profiles.json (content-addressed profile refs only)
		refs := att.Profiles
		if refs == nil {
			refs = []string{}
		}
		profJSON, err := json.MarshalIndent(map[string]any{
			"profile_refs":  refs,
			"receipt_id":    att.ReceiptID,
			"generation_id": att.GenerationID,
		}, "", "  ")
		if err != nil {
			return nil, err
		}
		addFile(prefix+"/profiles.json", append(profJSON, '\n'))

		// log.txt
		var logBuf bytes.Buffer
		for _, line := range att.LogLines {
			logBuf.WriteString(line)
			logBuf.WriteByte('\n')
		}
		addFile(prefix+"/log.txt", logBuf.Bytes())
	}

	arc.Sort()
	return arc, nil
}

func renderHypothesesMarkdown(sess *notebookSession) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Hypotheses (%s)\n\n", sess.ID)
	if len(sess.Hypotheses) == 0 {
		b.WriteString("No hypotheses recorded.\n")
		return b.String()
	}
	for _, hyp := range sess.Hypotheses {
		fmt.Fprintf(&b, "## %s [%s]\n\n", hyp.ID, hyp.Status)
		fmt.Fprintf(&b, "- Claim: %s\n", hyp.Claim)
		fmt.Fprintf(&b, "- Prediction: %s\n", hyp.Prediction)
		fmt.Fprintf(&b, "- Falsifier: %s\n", hyp.Falsifier)
		fmt.Fprintf(&b, "- Created: %s\n\n", hyp.CreatedAt)
		b.WriteString("### History (append-only)\n\n")
		for _, ev := range hyp.Updates {
			fmt.Fprintf(&b, "%d. `%s` -> **%s**", ev.Seq, ev.Timestamp, ev.Status)
			if ev.Evidence != "" {
				fmt.Fprintf(&b, " | evidence: %s", ev.Evidence)
			}
			if ev.Note != "" {
				fmt.Fprintf(&b, " | note: %s", ev.Note)
			}
			b.WriteByte('\n')
		}
		b.WriteByte('\n')
	}
	return b.String()
}

func renderConclusionMarkdown(sess *notebookSession) string {
	var b strings.Builder
	fmt.Fprintf(&b, "# Conclusion (%s)\n\n", sess.ID)
	fmt.Fprintf(&b, "- Goal: %s\n", sess.Goal)
	fmt.Fprintf(&b, "- Status: %s\n", sess.Status)
	if sess.ConcludedAt != "" {
		fmt.Fprintf(&b, "- Concluded: %s\n", sess.ConcludedAt)
	}
	if sess.Conclusion != "" {
		fmt.Fprintf(&b, "\n%s\n", sess.Conclusion)
	} else {
		b.WriteString("\nSession not yet concluded.\n")
	}
	return b.String()
}

func validateContentAddressedProfileRef(ref string) error {
	if strings.Contains(ref, "..") || strings.HasPrefix(ref, "/") || strings.Contains(ref, "\\") {
		return fmt.Errorf("invalid profile ref %q: must be a relative content-addressed ref", ref)
	}
	if reProfilePBRef.MatchString(ref) || reCaptureDirRef.MatchString(ref) {
		return nil
	}
	return fmt.Errorf("invalid profile ref %q: expected profiles/<sha2>/<sha>.pb.gz or captures/<sha>/", ref)
}

// recordAttemptEditLocked auto-attaches a VFS edit to the active open attempt.
func (h *harness) recordAttemptEditLocked(eres txtar.EditResult) {
	sess := h.notebook.active()
	if sess == nil {
		return
	}
	att := sess.openAttempt()
	if att == nil {
		return
	}
	now := h.now().UTC().Format(time.RFC3339Nano)
	att.Edits = append(att.Edits, attemptEditEvent{
		Timestamp: now,
		Path:      eres.Path,
		OldRev:    eres.OldRev,
		NewRev:    eres.NewRev,
		SHA256:    eres.SHA256,
		DiffBytes: len(eres.UnifiedDiff),
	})
	att.EndRev = eres.NewRev
	att.LogLines = append(att.LogLines, fmt.Sprintf("%s vfs_edit path=%s rev=%d->%d sha256=%s", now, eres.Path, eres.OldRev, eres.NewRev, eres.SHA256))
}

// recordAttemptLogLocked appends a log line to the active open attempt, if any.
func (h *harness) recordAttemptLogLocked(msg string) {
	sess := h.notebook.active()
	if sess == nil {
		return
	}
	att := sess.openAttempt()
	if att == nil {
		return
	}
	now := h.now().UTC().Format(time.RFC3339Nano)
	att.EndRev = h.vfs.Rev()
	att.LogLines = append(att.LogLines, now+" "+msg)
}

// recordAttemptCheckLocked auto-attaches a verified check_correctness verdict
// to the active open attempt and updates closed-loop advise outcomes strictly
// from the verified verdict (never self-reported).
func (h *harness) recordAttemptCheckLocked(out checkCorrectnessOutput, evalErr error) {
	sess := h.notebook.active()
	if sess == nil {
		return
	}
	receiptID := out.TxtarSHA256
	if out.TxtarPath != "" {
		receiptID = filepath.Base(out.TxtarPath) + ":" + out.TxtarSHA256
	}
	if receiptID != "" {
		sess.ReceiptID = receiptID
	}

	att := sess.openAttempt()
	if att == nil {
		return
	}
	diagOut := collectDiagnostics(h.engine.Snapshot(), h.vfs.Rev(), "")
	now := h.now().UTC().Format(time.RFC3339Nano)
	chk := attemptCheckResult{
		Timestamp:    now,
		Iteration:    out.Iteration,
		Rev:          out.Rev,
		OverallPass:  out.OverallPass,
		Stage:        out.Verdict.Stage,
		Outcome:      string(out.Verdict.Outcome),
		Reason:       out.Verdict.Reason,
		Holdout:      out.Holdout,
		ErrorCount:   diagOut.ErrorCount,
		WarningCount: diagOut.WarningCount,
		TxtarSHA256:  out.TxtarSHA256,
		ReceiptID:    receiptID,
		GenerationID: att.GenerationID,
	}
	if evalErr != nil && chk.Reason == "" {
		chk.Reason = evalErr.Error()
	}
	att.Checks = append(att.Checks, chk)
	att.EndRev = out.Rev
	if receiptID != "" {
		att.ReceiptID = receiptID
	}
	att.LogLines = append(att.LogLines, fmt.Sprintf("%s check_correctness iter=%d rev=%d pass=%t outcome=%s errors=%d warnings=%d",
		now, out.Iteration, out.Rev, out.OverallPass, out.Verdict.Outcome, diagOut.ErrorCount, diagOut.WarningCount))

	// Closed-loop advise outcome recording: strictly from verified check verdict.
	if len(att.ActsOn) > 0 && !att.actedRecorded {
		att.actedRecorded = true
		h.advise.recordVerifiedOutcome(att.ActsOn, out.OverallPass, att.baselineErrors, att.baselineWarns, diagOut.ErrorCount, diagOut.WarningCount)
	}
}

// attemptWritableDiffLocked computes a deterministic unified diff between
// startRev and endRev covering only writable workspace files (excluding derived
// harness artifacts like correctness/ and diagnostics/).
func (h *harness) attemptWritableDiffLocked(startRev, endRev uint64) (string, error) {
	beforeArc, err := h.vfs.SnapshotAt(startRev, "")
	if err != nil {
		return "", err
	}
	afterArc, err := h.vfs.SnapshotAt(endRev, "")
	if err != nil {
		return "", err
	}
	before := make(map[string]string, len(beforeArc.Files))
	for _, f := range beforeArc.Files {
		before[f.Name] = string(f.Data)
	}
	after := make(map[string]string, len(afterArc.Files))
	for _, f := range afterArc.Files {
		after[f.Name] = string(f.Data)
	}
	var b strings.Builder
	for _, info := range h.vfs.List() {
		if info.Mode != txtar.ModeWritable {
			continue
		}
		b.WriteString(cudakorrect.UnifiedDiff("a/"+info.Path, "b/"+info.Path, before[info.Path], after[info.Path]))
	}
	return b.String(), nil
}

// attachSessionFeedbackLocked appends a local JSONL feedback record to the
// active session's feedback.jsonl buffer.
func (h *harness) attachSessionFeedbackLocked(line []byte) {
	sess := h.notebook.active()
	if sess == nil || len(line) == 0 {
		return
	}
	sess.feedbackLog = append(sess.feedbackLog, line...)
	if line[len(line)-1] != '\n' {
		sess.feedbackLog = append(sess.feedbackLog, '\n')
	}
}
