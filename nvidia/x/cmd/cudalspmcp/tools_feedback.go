package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

const (
	feedbackDerivedVFSPath     = "feedback/agent_feedback.jsonl"
	maxFeedbackSummaryBytes    = 512
	maxFeedbackSuggestionBytes = 4096
	maxFeedbackLabelBytes      = 256
	maxFeedbackReceiptBytes    = 512
)

type sendFeedbackInput struct {
	Category        string `json:"category" jsonschema:"Feedback category: bug, ergonomics, missing_feature, error_message, performance, or other"`
	Severity        string `json:"severity,omitempty" jsonschema:"Optional severity: low, medium, or high (defaults to medium)"`
	ToolName        string `json:"tool_name,omitempty" jsonschema:"Optional MCP tool name or names this feedback relates to"`
	ExperimentLabel string `json:"experiment_label,omitempty" jsonschema:"Optional current iteration or experiment label"`
	ReceiptID       string `json:"receipt_id,omitempty" jsonschema:"Optional receipt identifier such as iter-001.txtar or a SHA-256 digest"`
	Summary         string `json:"summary" jsonschema:"Concise summary of the issue or friction (required, <= 512 bytes)"`
	Suggestion      string `json:"suggestion,omitempty" jsonschema:"Optional concrete suggestion or workaround (<= 4096 bytes)"`
}

type feedbackRecord struct {
	ID              string `json:"id"`
	TimestampUTC    string `json:"timestamp_utc"`
	Category        string `json:"category"`
	Severity        string `json:"severity"`
	ToolName        string `json:"tool_name,omitempty"`
	ExperimentLabel string `json:"experiment_label,omitempty"`
	ReceiptID       string `json:"receipt_id,omitempty"`
	Summary         string `json:"summary"`
	Suggestion      string `json:"suggestion,omitempty"`
}

type sendFeedbackOutput struct {
	ID    string `json:"id"`
	Path  string `json:"path"`
	Count int    `json:"count"`
}

func (h *harness) registerFeedbackTools(s *mcp.Server) {
	mcp.AddTool(s, &mcp.Tool{
		Name:        "send_feedback",
		Description: "Record structured feedback locally for tool bugs, confusing errors, missing capabilities, or workflow friction. Reference a receipt_id (such as iter-001.txtar or a SHA-256) instead of pasting secrets, raw logs, or model weights. Also updates feedback/agent_feedback.jsonl in the virtual workspace so exported txtar bundles include all agent feedback.",
	}, h.handleSendFeedback)
}

func ensurePrivateFeedbackDir(dir string) error {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create feedback directory: %w", err)
	}
	info, err := os.Stat(dir)
	if err != nil {
		return fmt.Errorf("stat feedback directory: %w", err)
	}
	if !info.IsDir() || info.Mode().Perm()&0o077 != 0 {
		return errors.New("feedback directory must be private (mode 0700)")
	}
	return nil
}

func (h *harness) initFeedbackDir() error {
	if err := ensurePrivateFeedbackDir(h.feedbackDir); err != nil {
		return fmt.Errorf("cudalspmcp: %w", err)
	}
	jsonlPath := filepath.Join(h.feedbackDir, "feedback.jsonl")
	raw, err := os.ReadFile(jsonlPath)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		return fmt.Errorf("cudalspmcp: read existing feedback log: %w", err)
	}
	if len(raw) == 0 {
		return nil
	}
	h.feedbackLog = raw
	h.feedbackCount = countJSONLLines(raw)
	if err := h.vfs.SetDerived(feedbackDerivedVFSPath, append([]byte(nil), h.feedbackLog...)); err != nil {
		return fmt.Errorf("cudalspmcp: seed derived feedback log: %w", err)
	}
	return nil
}

func countJSONLLines(data []byte) int {
	n := 0
	for _, line := range bytes.Split(data, []byte{'\n'}) {
		if len(bytes.TrimSpace(line)) > 0 {
			n++
		}
	}
	return n
}

func validateFeedbackInput(in sendFeedbackInput) (sendFeedbackInput, error) {
	in.Category = strings.TrimSpace(in.Category)
	switch in.Category {
	case "bug", "ergonomics", "missing_feature", "error_message", "performance", "other":
	default:
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: invalid category %q", in.Category)
	}

	in.Severity = strings.TrimSpace(in.Severity)
	if in.Severity == "" {
		in.Severity = "medium"
	}
	switch in.Severity {
	case "low", "medium", "high":
	default:
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: invalid severity %q", in.Severity)
	}

	if strings.TrimSpace(in.Summary) == "" {
		return sendFeedbackInput{}, errors.New("send_feedback: summary is required")
	}
	if len(in.Summary) > maxFeedbackSummaryBytes {
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: summary exceeds %d bytes", maxFeedbackSummaryBytes)
	}
	if len(in.Suggestion) > maxFeedbackSuggestionBytes {
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: suggestion exceeds %d bytes", maxFeedbackSuggestionBytes)
	}
	if len(in.ToolName) > maxFeedbackLabelBytes {
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: tool_name exceeds %d bytes", maxFeedbackLabelBytes)
	}
	if len(in.ExperimentLabel) > maxFeedbackLabelBytes {
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: experiment_label exceeds %d bytes", maxFeedbackLabelBytes)
	}
	if len(in.ReceiptID) > maxFeedbackReceiptBytes {
		return sendFeedbackInput{}, fmt.Errorf("send_feedback: receipt_id exceeds %d bytes", maxFeedbackReceiptBytes)
	}
	return in, nil
}

func (h *harness) handleSendFeedback(ctx context.Context, _ *mcp.CallToolRequest, raw sendFeedbackInput) (*mcp.CallToolResult, any, error) {
	if err := ctx.Err(); err != nil {
		return toolJSON(nil, true, err)
	}
	in, err := validateFeedbackInput(raw)
	if err != nil {
		return toolJSON(nil, true, err)
	}

	h.mu.Lock()
	defer h.mu.Unlock()

	if h.feedbackDir == "" {
		return toolJSON(nil, true, errors.New("send_feedback: feedback directory is not configured"))
	}

	now := h.now().UTC()
	nextCount := h.feedbackCount + 1
	id, err := newFeedbackID(now, nextCount)
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("send_feedback: generate id: %w", err))
	}

	rec := feedbackRecord{
		ID:              id,
		TimestampUTC:    now.Format(time.RFC3339Nano),
		Category:        in.Category,
		Severity:        in.Severity,
		ToolName:        in.ToolName,
		ExperimentLabel: in.ExperimentLabel,
		ReceiptID:       in.ReceiptID,
		Summary:         in.Summary,
		Suggestion:      in.Suggestion,
	}

	lineBytes, err := json.Marshal(rec)
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("send_feedback: encode record: %w", err))
	}
	lineBytes = append(lineBytes, '\n')

	prettyBytes, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return toolJSON(nil, true, fmt.Errorf("send_feedback: encode record file: %w", err))
	}
	prettyBytes = append(prettyBytes, '\n')

	recordPath := filepath.Join(h.feedbackDir, id+".json")
	if err := writePrivateFileAtomic(h.feedbackDir, recordPath, prettyBytes); err != nil {
		return toolJSON(nil, true, fmt.Errorf("send_feedback: write %s.json: %w", id, err))
	}

	jsonlPath := filepath.Join(h.feedbackDir, "feedback.jsonl")
	if err := appendPrivateFile(jsonlPath, lineBytes); err != nil {
		_ = os.Remove(recordPath)
		return toolJSON(nil, true, fmt.Errorf("send_feedback: append feedback.jsonl: %w", err))
	}

	nextLog := make([]byte, len(h.feedbackLog)+len(lineBytes))
	copy(nextLog, h.feedbackLog)
	copy(nextLog[len(h.feedbackLog):], lineBytes)

	if err := h.vfs.SetDerived(feedbackDerivedVFSPath, append([]byte(nil), nextLog...)); err != nil {
		return toolJSON(nil, true, fmt.Errorf("send_feedback: update derived feedback log: %w", err))
	}

	h.feedbackLog = nextLog
	h.feedbackCount = nextCount
	h.attachSessionFeedbackLocked(lineBytes)

	return toolJSON(sendFeedbackOutput{
		ID:    id,
		Path:  recordPath,
		Count: h.feedbackCount,
	}, false, nil)
}

func newFeedbackID(now time.Time, seq int) (string, error) {
	var buf [4]byte
	if _, err := rand.Read(buf[:]); err != nil {
		return "", err
	}
	return fmt.Sprintf("fb-%s-%04d-%s", now.UTC().Format("20060102T150405Z"), seq, hex.EncodeToString(buf[:])), nil
}

func writePrivateFileAtomic(dir, dst string, data []byte) error {
	f, err := os.CreateTemp(dir, ".feedback-*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmp)
		}
	}()
	if err := f.Chmod(0o600); err != nil {
		return errors.Join(err, f.Close())
	}
	if _, err := f.Write(data); err != nil {
		return errors.Join(err, f.Close())
	}
	if err := f.Sync(); err != nil {
		return errors.Join(err, f.Close())
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, dst); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func appendPrivateFile(dst string, data []byte) error {
	f, err := os.OpenFile(dst, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		return errors.Join(err, f.Close())
	}
	if err := f.Sync(); err != nil {
		return errors.Join(err, f.Close())
	}
	return f.Close()
}
