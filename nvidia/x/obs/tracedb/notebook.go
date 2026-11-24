package tracedb

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// MaxNotebookLogBytes is the maximum byte length retained per attempt log.txt.
const MaxNotebookLogBytes = 64 << 10

// BaseEnv describes the immutable baseline environment a session starts from.
type BaseEnv struct {
	Commit      string `json:"commit"`
	ImageDigest string `json:"image_digest"`
	Profile     string `json:"profile"`
	CUDACompat  string `json:"cuda_compat"`
}

// SessionMeta holds top-level metadata stored in session.json.
type SessionMeta struct {
	SessionID string  `json:"session_id"`
	RunID     string  `json:"run_id"`
	Actor     string  `json:"actor"`
	Goal      string  `json:"goal"`
	Base      BaseEnv `json:"base"`
	Tier      string  `json:"tier"`
}

// HypothesisEntry represents one append-only hypothesis record or revision in
// hypotheses.md.
type HypothesisEntry struct {
	ID         string   `json:"id"`
	Revision   int      `json:"revision"`
	Claim      string   `json:"claim"`
	Prediction string   `json:"prediction"`
	Falsifier  string   `json:"falsifier"`
	Evidence   []string `json:"evidence,omitempty"`
	Verdict    string   `json:"verdict,omitempty"`
	Status     string   `json:"status"` // open|supported|refuted|abandoned
}

// ProfileRef is a content-addressed reference stored in attempts/NNN/profiles.json.
type ProfileRef struct {
	Ref    string `json:"ref"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

// AttemptOutcome records the verified outcome of an advice finding acted on in
// an attempt.
type AttemptOutcome struct {
	FindingID    string  `json:"finding_id"`
	RuleID       string  `json:"rule_id,omitempty"`
	Outcome      string  `json:"outcome"`
	VerifiedGain float64 `json:"verified_gain,omitempty"`
}

// AttemptResult holds the structured evaluation stored in attempts/NNN/result.json.
type AttemptResult struct {
	GenerationID    string             `json:"generation_id"`
	Status          string             `json:"status"` // ok|compile_error|test_failed|reverted
	ParityMatched   bool               `json:"parity_matched"`
	ParityAttempted bool               `json:"parity_attempted"`
	Timings         map[string]float64 `json:"timings,omitempty"`
	Stages          map[string]int64   `json:"stages,omitempty"`
	ReceiptID       string             `json:"receipt_id,omitempty"`
	ActsOn          []string           `json:"acts_on,omitempty"`
	Outcomes        []AttemptOutcome   `json:"outcomes,omitempty"`
}

// NotebookAttempt is one immutable attempt under attempts/NNN/.
type NotebookAttempt struct {
	Number         int
	Intent         string
	PatchDiff      string
	SourceCU       string
	Result         AttemptResult
	ProfileSummary string
	Profiles       []ProfileRef
	Log            string
	Finalized      bool
}

// Notebook is a per-session optimization notebook serializable as a txtar archive.
type Notebook struct {
	Meta       SessionMeta
	Hypotheses []HypothesisEntry
	Attempts   []NotebookAttempt
	Feedback   []AdviseFeedbackRow
	Conclusion string

	nextHypID int
}

// NewNotebook creates a new empty session notebook for meta.
func NewNotebook(meta SessionMeta) *Notebook {
	return &Notebook{Meta: meta}
}

func validateHypothesisStatus(status string) error {
	switch status {
	case "open", "supported", "refuted", "abandoned":
		return nil
	default:
		return fmt.Errorf("invalid hypothesis status %q (want open, supported, refuted, or abandoned)", status)
	}
}

func validateAttemptStatus(status string) error {
	switch status {
	case "ok", "compile_error", "test_failed", "reverted":
		return nil
	default:
		return fmt.Errorf("invalid attempt status %q (want ok, compile_error, test_failed, or reverted)", status)
	}
}

// AddHypothesis appends a new H<n> hypothesis entry to the notebook and returns
// its assigned identifier (for example "H1").
func (n *Notebook) AddHypothesis(h HypothesisEntry) (string, error) {
	if h.Status == "" {
		h.Status = "open"
	}
	if err := validateHypothesisStatus(h.Status); err != nil {
		return "", fmt.Errorf("add hypothesis: %w", err)
	}
	if strings.TrimSpace(h.Claim) == "" {
		return "", fmt.Errorf("add hypothesis: empty claim")
	}
	n.nextHypID++
	h.ID = fmt.Sprintf("H%d", n.nextHypID)
	h.Revision = 1
	h.Evidence = append([]string(nil), h.Evidence...)
	n.Hypotheses = append(n.Hypotheses, h)
	return h.ID, nil
}

// UpdateHypothesis appends a new revision for an existing hypothesis id.
// Prior entries are never edited in place.
func (n *Notebook) UpdateHypothesis(id string, rev HypothesisEntry) error {
	if err := validateHypothesisStatus(rev.Status); err != nil {
		return fmt.Errorf("update hypothesis %s: %w", id, err)
	}
	lastRev := 0
	var prev HypothesisEntry
	for _, h := range n.Hypotheses {
		if h.ID == id {
			lastRev = h.Revision
			prev = h
		}
	}
	if lastRev == 0 {
		return fmt.Errorf("update hypothesis: unknown hypothesis %q", id)
	}
	entry := HypothesisEntry{
		ID:         id,
		Revision:   lastRev + 1,
		Claim:      rev.Claim,
		Prediction: rev.Prediction,
		Falsifier:  rev.Falsifier,
		Evidence:   append([]string(nil), rev.Evidence...),
		Verdict:    rev.Verdict,
		Status:     rev.Status,
	}
	if entry.Claim == "" {
		entry.Claim = prev.Claim
	}
	if entry.Prediction == "" {
		entry.Prediction = prev.Prediction
	}
	if entry.Falsifier == "" {
		entry.Falsifier = prev.Falsifier
	}
	n.Hypotheses = append(n.Hypotheses, entry)
	return nil
}

// BeginAttempt starts a new immutable attempt directory (attempts/NNN/) and
// returns its 1-based attempt number. A retry always allocates a new attempt.
func (n *Notebook) BeginAttempt(intent, patchDiff, sourceCU string) (int, error) {
	if len(n.Attempts) > 0 && !n.Attempts[len(n.Attempts)-1].Finalized {
		return 0, fmt.Errorf("begin attempt: attempt %03d is still open", n.Attempts[len(n.Attempts)-1].Number)
	}
	if strings.TrimSpace(intent) == "" {
		return 0, fmt.Errorf("begin attempt: empty intent")
	}
	if strings.TrimSpace(patchDiff) == "" && strings.TrimSpace(sourceCU) == "" {
		return 0, fmt.Errorf("begin attempt: either patch.diff or source.cu is required")
	}
	num := len(n.Attempts) + 1
	n.Attempts = append(n.Attempts, NotebookAttempt{
		Number:    num,
		Intent:    intent,
		PatchDiff: patchDiff,
		SourceCU:  sourceCU,
	})
	return num, nil
}

// EndAttempt records the final result, profile summary, profile refs, and
// sanitized/capped log for attemptNum. Once finalized, an attempt is immutable
// and cannot be rewritten.
func (n *Notebook) EndAttempt(
	attemptNum int,
	res AttemptResult,
	profileSummary string,
	profiles []ProfileRef,
	rawLog string,
) error {
	if attemptNum < 1 || attemptNum > len(n.Attempts) {
		return fmt.Errorf("end attempt: unknown attempt %03d", attemptNum)
	}
	att := &n.Attempts[attemptNum-1]
	if att.Finalized {
		return fmt.Errorf("end attempt: attempt %03d is immutable and already finalized", attemptNum)
	}
	if err := validateAttemptStatus(res.Status); err != nil {
		return fmt.Errorf("end attempt %03d: %w", attemptNum, err)
	}
	for i, p := range profiles {
		if err := validateProfileRef(p); err != nil {
			return fmt.Errorf("end attempt %03d profile %d: %w", attemptNum, i, err)
		}
	}
	att.Result = res
	att.ProfileSummary = profileSummary
	att.Profiles = append([]ProfileRef(nil), profiles...)
	att.Log = sanitizeAndCapLog(rawLog, MaxNotebookLogBytes)
	att.Finalized = true
	return nil
}

func validateProfileRef(p ProfileRef) error {
	if p.Ref == "" {
		return fmt.Errorf("empty profile ref")
	}
	if !strings.HasPrefix(p.Ref, "profiles/") && !strings.HasPrefix(p.Ref, "captures/") {
		return fmt.Errorf("profile ref %q must start with profiles/ or captures/", p.Ref)
	}
	if strings.Contains(p.Ref, "..") {
		return fmt.Errorf("profile ref %q contains path traversal", p.Ref)
	}
	if p.Bytes < 0 {
		return fmt.Errorf("profile ref %q has negative bytes %d", p.Ref, p.Bytes)
	}
	return nil
}

var ansiEscapeRe = regexp.MustCompile(`\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)`)

func sanitizeAndCapLog(raw string, maxBytes int) string {
	clean := ansiEscapeRe.ReplaceAllString(raw, "")
	var b strings.Builder
	b.Grow(len(clean))
	for i := 0; i < len(clean); i++ {
		c := clean[i]
		if c == '\n' || c == '\t' || (c >= 0x20 && c != 0x7f) {
			b.WriteByte(c)
		} else if c == '\r' {
			// normalize CRLF / CR
			if i+1 < len(clean) && clean[i+1] == '\n' {
				continue
			}
			b.WriteByte('\n')
		}
	}
	s := b.String()
	if maxBytes > 0 && len(s) > maxBytes {
		const suffix = "\n... [truncated]\n"
		keep := maxBytes - len(suffix)
		if keep < 0 {
			return s[:maxBytes]
		}
		return s[:keep] + suffix
	}
	return s
}

// AddFeedback validates and appends a structured feedback row to feedback.jsonl.
func (n *Notebook) AddFeedback(fb AdviseFeedbackRow) error {
	if err := ValidateFeedback(fb); err != nil {
		return fmt.Errorf("add feedback: %w", err)
	}
	n.Feedback = append(n.Feedback, fb)
	return nil
}

// Conclude sets the session conclusion markdown (conclusion.md).
func (n *Notebook) Conclude(markdown string) {
	n.Conclusion = markdown
}

type txtarFile struct {
	Name string
	Data []byte
}

func formatTxtar(files []txtarFile) []byte {
	var buf bytes.Buffer
	for _, f := range files {
		buf.WriteString("-- ")
		buf.WriteString(f.Name)
		buf.WriteString(" --\n")
		buf.Write(f.Data)
		if len(f.Data) > 0 && f.Data[len(f.Data)-1] != '\n' {
			buf.WriteByte('\n')
		}
	}
	return buf.Bytes()
}

func parseTxtarFiles(data []byte) ([]txtarFile, error) {
	var files []txtarFile
	var curName string
	var curBuf bytes.Buffer
	inFile := false

	lines := bytes.Split(data, []byte("\n"))
	for i, line := range lines {
		// Drop trailing empty element from final newline.
		if i == len(lines)-1 && len(line) == 0 {
			break
		}
		if name, ok := parseTxtarHeader(line); ok {
			if inFile {
				files = append(files, txtarFile{Name: curName, Data: append([]byte(nil), curBuf.Bytes()...)})
				curBuf.Reset()
			}
			curName = name
			inFile = true
			continue
		}
		if !inFile {
			// Ignore leading comments outside any file section.
			continue
		}
		curBuf.Write(line)
		curBuf.WriteByte('\n')
	}
	if inFile {
		files = append(files, txtarFile{Name: curName, Data: append([]byte(nil), curBuf.Bytes()...)})
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("parse txtar: no file sections found")
	}
	return files, nil
}

func parseTxtarHeader(line []byte) (string, bool) {
	const prefix = "-- "
	const suffix = " --"
	if !bytes.HasPrefix(line, []byte(prefix)) || !bytes.HasSuffix(line, []byte(suffix)) {
		return "", false
	}
	if len(line) <= len(prefix)+len(suffix) {
		return "", false
	}
	name := strings.TrimSpace(string(line[len(prefix) : len(line)-len(suffix)]))
	if name == "" {
		return "", false
	}
	return name, true
}

// ExportTxtar serializes the notebook into the canonical per-session txtar layout.
func (n *Notebook) ExportTxtar() ([]byte, error) {
	var files []txtarFile

	metaJSON, err := json.MarshalIndent(n.Meta, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("export txtar session.json: %w", err)
	}
	files = append(files, txtarFile{Name: "session.json", Data: append(metaJSON, '\n')})
	files = append(files, txtarFile{Name: "hypotheses.md", Data: []byte(formatHypothesesMD(n.Hypotheses))})

	for _, att := range n.Attempts {
		prefix := fmt.Sprintf("attempts/%03d/", att.Number)
		files = append(files, txtarFile{Name: prefix + "intent.md", Data: ensureTrailingNewline(att.Intent)})
		if att.PatchDiff != "" {
			files = append(files, txtarFile{Name: prefix + "patch.diff", Data: ensureTrailingNewline(att.PatchDiff)})
		}
		if att.SourceCU != "" {
			files = append(files, txtarFile{Name: prefix + "source.cu", Data: ensureTrailingNewline(att.SourceCU)})
		}
		if att.Finalized {
			resJSON, err := json.MarshalIndent(att.Result, "", "  ")
			if err != nil {
				return nil, fmt.Errorf("export txtar %sresult.json: %w", prefix, err)
			}
			files = append(files, txtarFile{Name: prefix + "result.json", Data: append(resJSON, '\n')})
			files = append(files, txtarFile{Name: prefix + "profile-summary.txt", Data: ensureTrailingNewline(att.ProfileSummary)})
			profs := att.Profiles
			if profs == nil {
				profs = []ProfileRef{}
			}
			profJSON, err := json.MarshalIndent(profs, "", "  ")
			if err != nil {
				return nil, fmt.Errorf("export txtar %sprofiles.json: %w", prefix, err)
			}
			files = append(files, txtarFile{Name: prefix + "profiles.json", Data: append(profJSON, '\n')})
			files = append(files, txtarFile{Name: prefix + "log.txt", Data: ensureTrailingNewline(att.Log)})
		}
	}

	var fbBuf bytes.Buffer
	for i, fb := range n.Feedback {
		line, err := json.Marshal(fb)
		if err != nil {
			return nil, fmt.Errorf("export txtar feedback %d: %w", i, err)
		}
		fbBuf.Write(line)
		fbBuf.WriteByte('\n')
	}
	files = append(files, txtarFile{Name: "feedback.jsonl", Data: fbBuf.Bytes()})
	files = append(files, txtarFile{Name: "conclusion.md", Data: ensureTrailingNewline(n.Conclusion)})

	return formatTxtar(files), nil
}

func ensureTrailingNewline(s string) []byte {
	if s == "" {
		return nil
	}
	if strings.HasSuffix(s, "\n") {
		return []byte(s)
	}
	return []byte(s + "\n")
}

func formatHypothesesMD(entries []HypothesisEntry) string {
	if len(entries) == 0 {
		return ""
	}
	var b strings.Builder
	for i, h := range entries {
		if i > 0 {
			b.WriteByte('\n')
		}
		if h.Revision > 1 {
			fmt.Fprintf(&b, "## %s (rev %d) [%s]\n", h.ID, h.Revision, h.Status)
		} else {
			fmt.Fprintf(&b, "## %s [%s]\n", h.ID, h.Status)
		}
		fmt.Fprintf(&b, "- Claim: %s\n", h.Claim)
		fmt.Fprintf(&b, "- Prediction: %s\n", h.Prediction)
		fmt.Fprintf(&b, "- Falsifier: %s\n", h.Falsifier)
		fmt.Fprintf(&b, "- Evidence: %s\n", strings.Join(h.Evidence, ", "))
		fmt.Fprintf(&b, "- Verdict: %s\n", h.Verdict)
	}
	return b.String()
}

func parseHypothesesMD(data string) ([]HypothesisEntry, int, error) {
	var entries []HypothesisEntry
	maxID := 0
	var cur *HypothesisEntry

	flush := func() {
		if cur != nil {
			entries = append(entries, *cur)
			cur = nil
		}
	}

	for _, rawLine := range strings.Split(data, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "## ") {
			flush()
			hdr := strings.TrimSpace(strings.TrimPrefix(line, "## "))
			openBracket := strings.LastIndex(hdr, "[")
			closeBracket := strings.LastIndex(hdr, "]")
			if openBracket < 0 || closeBracket <= openBracket {
				return nil, 0, fmt.Errorf("malformed hypothesis header %q", line)
			}
			status := strings.TrimSpace(hdr[openBracket+1 : closeBracket])
			if err := validateHypothesisStatus(status); err != nil {
				return nil, 0, err
			}
			idPart := strings.TrimSpace(hdr[:openBracket])
			id := idPart
			rev := 1
			if lp := strings.Index(idPart, "(rev "); lp >= 0 && strings.HasSuffix(idPart, ")") {
				id = strings.TrimSpace(idPart[:lp])
				revStr := strings.TrimSuffix(strings.TrimPrefix(idPart[lp:], "(rev "), ")")
				parsedRev, err := strconv.Atoi(strings.TrimSpace(revStr))
				if err != nil || parsedRev < 1 {
					return nil, 0, fmt.Errorf("malformed hypothesis revision in %q", line)
				}
				rev = parsedRev
			}
			if strings.HasPrefix(id, "H") {
				if num, err := strconv.Atoi(strings.TrimPrefix(id, "H")); err == nil && num > maxID {
					maxID = num
				}
			}
			cur = &HypothesisEntry{
				ID:       id,
				Revision: rev,
				Status:   status,
			}
			continue
		}
		if cur == nil {
			continue
		}
		switch {
		case strings.HasPrefix(line, "- Claim:"):
			cur.Claim = strings.TrimSpace(strings.TrimPrefix(line, "- Claim:"))
		case strings.HasPrefix(line, "- Prediction:"):
			cur.Prediction = strings.TrimSpace(strings.TrimPrefix(line, "- Prediction:"))
		case strings.HasPrefix(line, "- Falsifier:"):
			cur.Falsifier = strings.TrimSpace(strings.TrimPrefix(line, "- Falsifier:"))
		case strings.HasPrefix(line, "- Evidence:"):
			ev := strings.TrimSpace(strings.TrimPrefix(line, "- Evidence:"))
			if ev != "" {
				parts := strings.Split(ev, ",")
				for _, p := range parts {
					p = strings.TrimSpace(p)
					if p != "" {
						cur.Evidence = append(cur.Evidence, p)
					}
				}
			}
		case strings.HasPrefix(line, "- Verdict:"):
			cur.Verdict = strings.TrimSpace(strings.TrimPrefix(line, "- Verdict:"))
		}
	}
	flush()
	return entries, maxID, nil
}

// ParseTxtar parses a per-session txtar archive back into a [Notebook].
func ParseTxtar(data []byte) (*Notebook, error) {
	files, err := parseTxtarFiles(data)
	if err != nil {
		return nil, err
	}
	nb := &Notebook{}
	hasSession := false
	attemptMap := make(map[int]*NotebookAttempt)
	getAttempt := func(num int) *NotebookAttempt {
		a, ok := attemptMap[num]
		if !ok {
			a = &NotebookAttempt{Number: num}
			attemptMap[num] = a
		}
		return a
	}

	for _, f := range files {
		switch {
		case f.Name == "session.json":
			if err := json.Unmarshal(f.Data, &nb.Meta); err != nil {
				return nil, fmt.Errorf("parse txtar session.json: %w", err)
			}
			hasSession = true
		case f.Name == "hypotheses.md":
			hyps, maxID, err := parseHypothesesMD(string(f.Data))
			if err != nil {
				return nil, fmt.Errorf("parse txtar hypotheses.md: %w", err)
			}
			nb.Hypotheses = hyps
			nb.nextHypID = maxID
		case f.Name == "feedback.jsonl":
			for _, line := range strings.Split(string(f.Data), "\n") {
				line = strings.TrimSpace(line)
				if line == "" {
					continue
				}
				var fb AdviseFeedbackRow
				if err := json.Unmarshal([]byte(line), &fb); err != nil {
					return nil, fmt.Errorf("parse txtar feedback.jsonl: %w", err)
				}
				nb.Feedback = append(nb.Feedback, fb)
			}
		case f.Name == "conclusion.md":
			nb.Conclusion = strings.TrimSuffix(string(f.Data), "\n")
		case strings.HasPrefix(f.Name, "attempts/"):
			rest := strings.TrimPrefix(f.Name, "attempts/")
			numStr, leaf, ok := strings.Cut(rest, "/")
			if !ok {
				return nil, fmt.Errorf("parse txtar: malformed attempt path %q", f.Name)
			}
			num, err := strconv.Atoi(numStr)
			if err != nil || num < 1 {
				return nil, fmt.Errorf("parse txtar: invalid attempt number %q", numStr)
			}
			att := getAttempt(num)
			switch leaf {
			case "intent.md":
				att.Intent = strings.TrimSuffix(string(f.Data), "\n")
			case "patch.diff":
				att.PatchDiff = strings.TrimSuffix(string(f.Data), "\n")
			case "source.cu":
				att.SourceCU = strings.TrimSuffix(string(f.Data), "\n")
			case "result.json":
				if err := json.Unmarshal(f.Data, &att.Result); err != nil {
					return nil, fmt.Errorf("parse txtar %s: %w", f.Name, err)
				}
				att.Finalized = true
			case "profile-summary.txt":
				att.ProfileSummary = strings.TrimSuffix(string(f.Data), "\n")
			case "profiles.json":
				if err := json.Unmarshal(f.Data, &att.Profiles); err != nil {
					return nil, fmt.Errorf("parse txtar %s: %w", f.Name, err)
				}
			case "log.txt":
				att.Log = strings.TrimSuffix(string(f.Data), "\n")
			}
		}
	}

	if !hasSession {
		return nil, fmt.Errorf("parse txtar: missing session.json")
	}

	nums := make([]int, 0, len(attemptMap))
	for num := range attemptMap {
		nums = append(nums, num)
	}
	sort.Ints(nums)
	for _, num := range nums {
		nb.Attempts = append(nb.Attempts, *attemptMap[num])
	}
	return nb, nil
}

// ReplayRunner executes a notebook's attempts from a clean base environment.
type ReplayRunner interface {
	// ResetBase resets the execution workspace to the session's base environment.
	ResetBase(ctx context.Context, base BaseEnv) error
	// ApplyAndCheck applies attempt's patch or source onto base and runs checks.
	ApplyAndCheck(ctx context.Context, attempt NotebookAttempt) (AttemptResult, error)
}

// ReplayAttemptReport records the comparison between recorded and replayed
// results for one attempt.
type ReplayAttemptReport struct {
	AttemptNumber int           `json:"attempt_number"`
	Recorded      AttemptResult `json:"recorded"`
	Replayed      AttemptResult `json:"replayed"`
	Matched       bool          `json:"matched"`
	Diff          string        `json:"diff,omitempty"`
}

// ReplayReport summarizes the outcome of replaying an entire session notebook.
type ReplayReport struct {
	SessionID string                `json:"session_id"`
	Base      BaseEnv               `json:"base"`
	Attempts  []ReplayAttemptReport `json:"attempts"`
	Matched   bool                  `json:"matched"`
}

// Replay parses txtarBytes and re-applies each attempt onto the session's base
// environment using runner, comparing recorded and replayed results.
func Replay(ctx context.Context, txtarBytes []byte, runner ReplayRunner) (*ReplayReport, error) {
	if runner == nil {
		return nil, fmt.Errorf("replay notebook: nil runner")
	}
	nb, err := ParseTxtar(txtarBytes)
	if err != nil {
		return nil, fmt.Errorf("replay notebook: %w", err)
	}
	report := &ReplayReport{
		SessionID: nb.Meta.SessionID,
		Base:      nb.Meta.Base,
		Matched:   true,
	}
	for _, att := range nb.Attempts {
		if err := runner.ResetBase(ctx, nb.Meta.Base); err != nil {
			return nil, fmt.Errorf("replay attempt %03d reset base: %w", att.Number, err)
		}
		got, err := runner.ApplyAndCheck(ctx, att)
		if err != nil {
			return nil, fmt.Errorf("replay attempt %03d apply and check: %w", att.Number, err)
		}
		diff := compareAttemptResults(att.Result, got)
		matched := diff == ""
		if !matched {
			report.Matched = false
		}
		report.Attempts = append(report.Attempts, ReplayAttemptReport{
			AttemptNumber: att.Number,
			Recorded:      att.Result,
			Replayed:      got,
			Matched:       matched,
			Diff:          diff,
		})
	}
	return report, nil
}

func compareAttemptResults(recorded, replayed AttemptResult) string {
	var diffs []string
	if recorded.Status != replayed.Status {
		diffs = append(diffs, fmt.Sprintf("status recorded=%q replayed=%q", recorded.Status, replayed.Status))
	}
	if recorded.ParityAttempted != replayed.ParityAttempted {
		diffs = append(diffs, fmt.Sprintf("parity_attempted recorded=%v replayed=%v", recorded.ParityAttempted, replayed.ParityAttempted))
	}
	if recorded.ParityMatched != replayed.ParityMatched {
		diffs = append(diffs, fmt.Sprintf("parity_matched recorded=%v replayed=%v", recorded.ParityMatched, replayed.ParityMatched))
	}
	return strings.Join(diffs, "; ")
}
