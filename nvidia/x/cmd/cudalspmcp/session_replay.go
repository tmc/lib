package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/host/txtar"
)

type replayAttemptReport struct {
	Index        int    `json:"index"`
	AttemptID    string `json:"attempt_id"`
	HypothesisID string `json:"hypothesis_id,omitempty"`
	PatchApplied bool   `json:"patch_applied"`
	PatchError   string `json:"patch_error,omitempty"`
	DiffSHA256   string `json:"diff_sha256,omitempty"`
	RecordedPass *bool  `json:"recorded_pass,omitempty"`
	ReplayedPass bool   `json:"replayed_pass"`
	Regression   bool   `json:"regression"`
	ErrorCount   int    `json:"error_count"`
	WarningCount int    `json:"warning_count"`
	Outcome      string `json:"outcome,omitempty"`
	Reason       string `json:"reason,omitempty"`
}

type replayReport struct {
	SessionID     string                `json:"session_id"`
	Goal          string                `json:"goal,omitempty"`
	ReceiptID     string                `json:"receipt_id,omitempty"`
	GenerationID  string                `json:"generation_id,omitempty"`
	TotalAttempts int                   `json:"total_attempts"`
	Replayed      int                   `json:"replayed"`
	Passed        int                   `json:"passed"`
	Failed        int                   `json:"failed"`
	Regressions   int                   `json:"regressions"`
	Attempts      []replayAttemptReport `json:"attempts"`
}

func runSessionReplay(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("session replay", flag.ContinueOnError)
	fs.SetOutput(stderr)
	seedPath := fs.String("seed", "", "optional override seed .txtar archive")
	fixturePath := fs.String("fixture", "", "optional JSON fixture spec for HostEmu verification")
	writable := fs.String("writable", "", "optional comma-separated writable virtual paths")
	lockEntries := fs.String("lock-entries", "", "optional comma-separated locked CUDA __global__ entries")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("usage: cudalspmcp session replay [flags] <session.txtar>")
	}
	txtarPath := fs.Arg(0)
	raw, err := os.ReadFile(txtarPath)
	if err != nil {
		return fmt.Errorf("read session archive %q: %w", txtarPath, err)
	}

	report, err := replaySessionArchive(context.Background(), raw, replayOptions{
		SeedPath:      *seedPath,
		FixturePath:   *fixturePath,
		WritablePaths: cleanCSVList([]string{*writable}),
		LockedEntries: cleanCSVList([]string{*lockEntries}),
	})
	if err != nil {
		return err
	}

	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		return err
	}
	if report.Regressions > 0 {
		return fmt.Errorf("session replay detected %d regression(s)", report.Regressions)
	}
	return nil
}

type replayOptions struct {
	SeedPath      string
	FixturePath   string
	WritablePaths []string
	LockedEntries []string
}

func replaySessionArchive(ctx context.Context, raw []byte, opts replayOptions) (replayReport, error) {
	arc := txtar.Parse(raw)
	filesByName := make(map[string][]byte, len(arc.Files))
	for _, f := range arc.Files {
		filesByName[f.Name] = f.Data
	}

	var meta struct {
		ID            string   `json:"id"`
		Goal          string   `json:"goal"`
		WritablePaths []string `json:"writable_paths"`
		ReceiptID     string   `json:"receipt_id"`
		GenerationID  string   `json:"generation_id"`
	}
	if b, ok := filesByName["session.json"]; ok {
		if err := json.Unmarshal(b, &meta); err != nil {
			return replayReport{}, fmt.Errorf("decode session.json: %w", err)
		}
	}

	// Build base archive either from -seed or from base/* files inside the session txtar.
	var baseArchive *txtar.Archive
	if opts.SeedPath != "" {
		sb, err := os.ReadFile(opts.SeedPath)
		if err != nil {
			return replayReport{}, fmt.Errorf("read seed %q: %w", opts.SeedPath, err)
		}
		baseArchive = txtar.Parse(sb)
	} else {
		baseArchive = &txtar.Archive{}
		for _, f := range arc.Files {
			if strings.HasPrefix(f.Name, "base/") {
				rel := strings.TrimPrefix(f.Name, "base/")
				if rel != "" {
					baseArchive.Files = append(baseArchive.Files, txtar.File{
						Name: rel,
						Data: append([]byte(nil), f.Data...),
					})
				}
			}
		}
		baseArchive.Sort()
	}

	// Discover attempt directories attempts/NNN/.
	attemptIdxSet := make(map[int]bool)
	for _, f := range arc.Files {
		if !strings.HasPrefix(f.Name, "attempts/") {
			continue
		}
		rest := strings.TrimPrefix(f.Name, "attempts/")
		dir, _, ok := strings.Cut(rest, "/")
		if !ok {
			continue
		}
		n, err := strconv.Atoi(dir)
		if err == nil && n > 0 {
			attemptIdxSet[n] = true
		}
	}
	var attemptIndices []int
	for n := range attemptIdxSet {
		attemptIndices = append(attemptIndices, n)
	}
	slices.Sort(attemptIndices)

	report := replayReport{
		SessionID:     meta.ID,
		Goal:          meta.Goal,
		ReceiptID:     meta.ReceiptID,
		GenerationID:  meta.GenerationID,
		TotalAttempts: len(attemptIndices),
		Attempts:      make([]replayAttemptReport, 0, len(attemptIndices)),
	}

	tmpDir, err := os.MkdirTemp("", "cudalspmcp-replay-*")
	if err != nil {
		return replayReport{}, err
	}
	defer os.RemoveAll(tmpDir)

	baseSeedFile := path.Join(tmpDir, "base.txtar")
	if err := os.WriteFile(baseSeedFile, txtar.Format(baseArchive), 0o600); err != nil {
		return replayReport{}, err
	}

	for _, idx := range attemptIndices {
		prefix := fmt.Sprintf("attempts/%03d", idx)
		patchBytes := filesByName[prefix+"/patch.diff"]
		resultBytes := filesByName[prefix+"/result.json"]

		var rec struct {
			ID           string               `json:"id"`
			HypothesisID string               `json:"hypothesis_id"`
			Checks       []attemptCheckResult `json:"checks"`
		}
		if len(resultBytes) > 0 {
			_ = json.Unmarshal(resultBytes, &rec)
		}
		attID := rec.ID
		if attID == "" {
			attID = fmt.Sprintf("A%03d", idx)
		}

		ar := replayAttemptReport{
			Index:        idx,
			AttemptID:    attID,
			HypothesisID: rec.HypothesisID,
			DiffSHA256:   sha256Hex(patchBytes),
		}
		if len(rec.Checks) > 0 {
			last := rec.Checks[len(rec.Checks)-1].OverallPass
			ar.RecordedPass = &last
		}

		filePatches, parseErr := parseUnifiedDiff(string(patchBytes))
		if parseErr != nil {
			ar.PatchError = parseErr.Error()
			ar.Regression = true
			report.Failed++
			report.Regressions++
			report.Attempts = append(report.Attempts, ar)
			continue
		}

		writablePaths := slices.Clone(opts.WritablePaths)
		if len(writablePaths) == 0 {
			writablePaths = slices.Clone(meta.WritablePaths)
		}
		for _, fp := range filePatches {
			if !slices.Contains(writablePaths, fp.path) {
				writablePaths = append(writablePaths, fp.path)
			}
		}

		h, err := newHarness(harnessConfig{
			SeedPath:      baseSeedFile,
			WritablePaths: writablePaths,
			LockedEntries: opts.LockedEntries,
			FixturePath:   opts.FixturePath,
		})
		if err != nil {
			ar.PatchError = err.Error()
			ar.Regression = true
			report.Failed++
			report.Regressions++
			report.Attempts = append(report.Attempts, ar)
			continue
		}

		applyOK := true
		for _, fp := range filePatches {
			rr, rerr := h.vfs.Read(fp.path, 0, 0)
			if rerr != nil {
				ar.PatchError = fmt.Sprintf("read %q: %v", fp.path, rerr)
				applyOK = false
				break
			}
			patched, aerr := applyFilePatch(rr.Text, fp)
			if aerr != nil {
				ar.PatchError = fmt.Sprintf("apply patch to %q: %v", fp.path, aerr)
				applyOK = false
				break
			}
			if _, werr := h.vfs.ApplyBytes(fp.path, rr.Rev, []byte(patched), txtar.EditOptions{AllowSyntaxError: true}); werr != nil {
				ar.PatchError = fmt.Sprintf("commit %q: %v", fp.path, werr)
				applyOK = false
				break
			}
			h.syncDocLocked(fp.path)
		}
		if !applyOK {
			ar.Regression = true
			report.Failed++
			report.Regressions++
			report.Attempts = append(report.Attempts, ar)
			continue
		}
		ar.PatchApplied = true
		report.Replayed++

		// Re-run checks in the fresh harness.
		diagOut := collectDiagnostics(h.engine.Snapshot(), h.vfs.Rev(), "")
		ar.ErrorCount = diagOut.ErrorCount
		ar.WarningCount = diagOut.WarningCount

		if h.kernelPath != "" {
			rr, err := h.vfs.Read(h.kernelPath, 0, 0)
			if err != nil {
				ar.Reason = err.Error()
			} else {
				cand := cudakorrect.Candidate{
					Name:   h.kernelName,
					Entry:  h.kernelName,
					Source: rr.Text,
				}
				iter, evalErr := h.session.Submit(ctx, cand)
				ar.ReplayedPass = evalErr == nil && iter.Verdict.Pass
				ar.Outcome = string(iter.Verdict.Outcome)
				ar.Reason = iter.Verdict.Reason
				if evalErr != nil && ar.Reason == "" {
					ar.Reason = evalErr.Error()
				}
			}
		} else {
			ar.ReplayedPass = diagOut.ErrorCount == 0
			if ar.ReplayedPass {
				ar.Outcome = "pass"
			} else {
				ar.Outcome = "diagnostics_error"
			}
		}

		if ar.ReplayedPass {
			report.Passed++
		} else {
			report.Failed++
		}
		if ar.RecordedPass != nil && *ar.RecordedPass && !ar.ReplayedPass {
			ar.Regression = true
			report.Regressions++
		}
		report.Attempts = append(report.Attempts, ar)
	}

	return report, nil
}

type unifiedFilePatch struct {
	path  string
	hunks []unifiedHunk
}

type unifiedHunk struct {
	oldStart int
	oldCount int
	newStart int
	newCount int
	lines    []string
}

var reHunkHeader = regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)

func parseUnifiedDiff(diff string) ([]unifiedFilePatch, error) {
	if strings.TrimSpace(diff) == "" {
		return nil, nil
	}
	lines := strings.Split(strings.TrimSuffix(diff, "\n"), "\n")
	var patches []unifiedFilePatch
	var cur *unifiedFilePatch
	var curHunk *unifiedHunk

	flushHunk := func() {
		if cur != nil && curHunk != nil {
			cur.hunks = append(cur.hunks, *curHunk)
			curHunk = nil
		}
	}
	flushFile := func() {
		flushHunk()
		if cur != nil && cur.path != "" {
			patches = append(patches, *cur)
		}
		cur = nil
	}

	for _, line := range lines {
		switch {
		case strings.HasPrefix(line, "--- "):
			flushFile()
			cur = &unifiedFilePatch{}
		case strings.HasPrefix(line, "+++ "):
			if cur == nil {
				cur = &unifiedFilePatch{}
			}
			p := strings.TrimSpace(strings.TrimPrefix(line, "+++ "))
			p = strings.TrimPrefix(p, "b/")
			p = strings.TrimPrefix(p, "a/")
			if tab := strings.IndexByte(p, '\t'); tab >= 0 {
				p = p[:tab]
			}
			cur.path = path.Clean(p)
		case strings.HasPrefix(line, "@@ "):
			if cur == nil {
				return nil, errors.New("unified diff hunk without file header")
			}
			flushHunk()
			m := reHunkHeader.FindStringSubmatch(line)
			if len(m) == 0 {
				return nil, fmt.Errorf("malformed hunk header %q", line)
			}
			oldStart, _ := strconv.Atoi(m[1])
			oldCount := 1
			if m[2] != "" {
				oldCount, _ = strconv.Atoi(m[2])
			}
			newStart, _ := strconv.Atoi(m[3])
			newCount := 1
			if m[4] != "" {
				newCount, _ = strconv.Atoi(m[4])
			}
			curHunk = &unifiedHunk{
				oldStart: oldStart,
				oldCount: oldCount,
				newStart: newStart,
				newCount: newCount,
			}
		default:
			if curHunk != nil {
				if line == `\ No newline at end of file` {
					continue
				}
				curHunk.lines = append(curHunk.lines, line)
			}
		}
	}
	flushFile()
	return patches, nil
}

func applyFilePatch(orig string, fp unifiedFilePatch) (string, error) {
	if len(fp.hunks) == 0 {
		return orig, nil
	}
	hasTrailingNL := strings.HasSuffix(orig, "\n")
	var origLines []string
	if orig != "" {
		origLines = strings.Split(strings.TrimSuffix(orig, "\n"), "\n")
	}

	var out []string
	pos := 0 // 0-based index into origLines
	for _, h := range fp.hunks {
		target := max(0, h.oldStart-1)
		if target < pos || target > len(origLines) {
			return "", fmt.Errorf("hunk start line %d out of range (cursor=%d, lines=%d)", h.oldStart, pos+1, len(origLines))
		}
		out = append(out, origLines[pos:target]...)
		pos = target

		for _, l := range h.lines {
			if l == "" {
				// Treat bare empty line as empty context line.
				if pos >= len(origLines) || origLines[pos] != "" {
					return "", fmt.Errorf("context mismatch at line %d", pos+1)
				}
				out = append(out, origLines[pos])
				pos++
				continue
			}
			prefix := l[0]
			text := l[1:]
			switch prefix {
			case ' ':
				if pos >= len(origLines) || origLines[pos] != text {
					return "", fmt.Errorf("context mismatch at line %d: want %q", pos+1, text)
				}
				out = append(out, origLines[pos])
				pos++
			case '-':
				if pos >= len(origLines) || origLines[pos] != text {
					return "", fmt.Errorf("delete mismatch at line %d: want %q", pos+1, text)
				}
				pos++
			case '+':
				out = append(out, text)
			default:
				return "", fmt.Errorf("unexpected diff line prefix %q", prefix)
			}
		}
	}
	out = append(out, origLines[pos:]...)
	if len(out) == 0 {
		return "", nil
	}
	res := strings.Join(out, "\n")
	if hasTrailingNL || len(out) > 0 {
		var buf bytes.Buffer
		buf.WriteString(res)
		buf.WriteByte('\n')
		return buf.String(), nil
	}
	return res, nil
}
