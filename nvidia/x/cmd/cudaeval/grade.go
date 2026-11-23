package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing/fstest"

	"github.com/tmc/lib/nvidia/x/compile/cudakorrect"
	"github.com/tmc/lib/nvidia/x/host/eval"
	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/host/txtar"
	"github.com/tmc/lib/nvidia/x/obs/diag/kernelcheck"
)

type scorecard struct {
	RunID       string            `json:"run_id,omitempty"`
	Schema      string            `json:"schema"`
	Task        string            `json:"task_id,omitempty"`
	Mode        string            `json:"mode,omitempty"`
	Stage       string            `json:"stage_reached"`
	Pass        bool              `json:"pass"`
	Artifacts   map[string]string `json:"artifacts"`
	Correctness correctness       `json:"correctness"`
	Provenance  provenance        `json:"provenance"`
	Performance performance       `json:"performance"`
	Cost        *usage            `json:"cost_and_latency,omitempty"`
	Feedback    feedbackSummary   `json:"feedback_summary"`
	Unmeasured  []string          `json:"unmeasured"`
}

type correctness struct {
	Public         *bool    `json:"pass_public"`
	Holdout        *bool    `json:"pass_heldout"`
	HoldoutState   string   `json:"heldout_status,omitempty"`
	Iterations     int      `json:"total_iterations"`
	FirstPass      *int     `json:"iterations_to_pass"`
	VFSEdits       *int     `json:"vfs_edits_total"`
	VFSRejected    *int     `json:"vfs_edits_rejected"`
	VFSReverts     *int     `json:"vfs_reverts"`
	StaticFailures int      `json:"static_or_compile_failures"`
	CatchRate      *float64 `json:"pre_compile_catch_rate"`
	Stale          bool     `json:"stale,omitempty"`
}

type provenance struct {
	UnverifiedClaim bool  `json:"claim_unverified,omitempty"`
	Manifest        bool  `json:"manifest_valid"`
	Admission       *bool `json:"admission_receipt_valid"`
	Receipt         *bool `json:"kernel_receipt_valid"`
}

type performance struct {
	Speedup  *float64 `json:"speedup_ratio"`
	Eligible bool     `json:"eligible"`
	Status   string   `json:"status"`
}

type usage struct {
	Input  *int     `json:"input_tokens"`
	Output *int     `json:"output_tokens"`
	Cached *int     `json:"cached_input_tokens"`
	USD    *float64 `json:"total_usd"`
}

type feedbackSummary struct {
	Count      int            `json:"count"`
	ByCategory map[string]int `json:"by_category,omitempty"`
	BySeverity map[string]int `json:"by_severity,omitempty"`
}

type oracleEvidence struct {
	cudakorrect.Verdict
	Holdout *struct {
		Status string `json:"status"`
		SHA256 string `json:"fixture_sha256"`
	} `json:"holdout"`
	Stale bool `json:"stale"`
}

func verifiedArchive(data []byte) (map[string][]byte, error) {
	arc := txtar.Parse(data)
	files := make(map[string][]byte, len(arc.Files))
	body := &txtar.Archive{Comment: arc.Comment}
	for _, file := range arc.Files {
		if _, ok := files[file.Name]; ok || file.Name == "." || !fs.ValidPath(file.Name) || strings.Contains(file.Name, "\\") {
			return nil, fmt.Errorf("invalid or duplicate member %q", file.Name)
		}
		files[file.Name] = file.Data
		if file.Name != "manifest.json" {
			body.Files = append(body.Files, file)
		}
	}
	var manifest txtar.Manifest
	if err := json.Unmarshal(files["manifest.json"], &manifest); err != nil {
		return nil, fmt.Errorf("decode manifest: %w", err)
	}
	want := body.Manifest()
	if manifest.Schema != want.Schema || manifest.ArchiveSHA256 != want.ArchiveSHA256 || !slices.Equal(manifest.Files, want.Files) {
		return nil, fmt.Errorf("manifest does not match archive")
	}
	return files, nil
}

func grade(data []byte) (scorecard, error) {
	card := scorecard{
		Schema: "evalscorecard/v0", Stage: "S0",
		Artifacts:   map[string]string{"latest_txtar_sha256": cudakorrect.SHA256Hex(data)},
		Performance: performance{Status: "unmeasured"},
		Unmeasured:  cudakorrect.DefaultUnmeasured(),
	}
	files, err := verifiedArchive(data)
	if err != nil {
		return card, err
	}
	card.Provenance.Manifest = true
	for line := range strings.SplitSeq(string(txtar.Parse(data).Comment), "\n") {
		if id, ok := strings.CutPrefix(line, "# run_id:"); ok {
			card.RunID = strings.TrimSpace(id)
			break
		}
	}
	card.Stage = "S1"
	if raw, ok := files["receipt/kernelreceipt.json"]; ok {
		valid := false
		card.Provenance.Receipt = &valid
		r, err := receipt.Parse(raw)
		if err != nil {
			return card, err
		}
		if err := r.Validate(); err != nil {
			return card, err
		}
		baseCubin, err := hex.DecodeString(strings.TrimSpace(string(files["receipt/baseline.cubin.hex"])))
		if err != nil || len(baseCubin) == 0 {
			return card, fmt.Errorf("missing or invalid baseline cubin")
		}
		candCubin, err := hex.DecodeString(strings.TrimSpace(string(files["receipt/candidate.cubin.hex"])))
		if err != nil || len(candCubin) == 0 {
			return card, fmt.Errorf("missing or invalid candidate cubin")
		}
		report, err := receipt.Verify(context.Background(), r, baseCubin, candCubin, kernelcheck.VerifierRunner{StaticOnly: true})
		if err != nil {
			return card, err
		}
		if !report.Agree {
			return card, fmt.Errorf("kernel receipt disagrees with independent static verification")
		}
		valid = true
		card.Artifacts["receipt_sha256"] = cudakorrect.SHA256Hex(raw)
	}
	if raw, ok := files["eval/receipt.json"]; ok {
		valid := false
		card.Provenance.Admission = &valid
		r, err := eval.ReadReceipt(bytes.NewReader(raw))
		if err != nil {
			return card, err
		}
		archive := make(fstest.MapFS, len(files))
		for name, data := range files {
			archive[name] = &fstest.MapFile{Data: data}
		}
		if err := eval.Verify(archive, r); err != nil {
			return card, err
		}
		valid = true
		card.Artifacts["eval_receipt_sha256"] = cudakorrect.SHA256Hex(raw)
	}
	if err := eachJSONLine(files["feedback/agent_feedback.jsonl"], func(raw []byte) error {
		var record struct{ Category, Severity string }
		if err := json.Unmarshal(raw, &record); err != nil {
			return err
		}
		if card.Feedback.Count == 0 {
			card.Feedback.ByCategory = make(map[string]int)
			card.Feedback.BySeverity = make(map[string]int)
		}
		card.Feedback.Count++
		card.Feedback.ByCategory[record.Category]++
		card.Feedback.BySeverity[record.Severity]++
		return nil
	}); err != nil {
		return card, fmt.Errorf("decode feedback: %w", err)
	}

	var last cudakorrect.IterationRecord

	if err := eachJSONLine(files["correctness/iterations.jsonl"], func(raw []byte) error {
		var row cudakorrect.IterationRecord
		if err := json.Unmarshal(raw, &row); err != nil {
			return err
		}
		if row.Iteration != last.Iteration+1 || row.Pass != row.Verdict.Pass || row.Stage != row.Verdict.Stage ||
			row.SourceSHA256 != row.Verdict.SourceSHA256 || row.Outcome != row.Verdict.Outcome {
			return fmt.Errorf("inconsistent iteration %d", row.Iteration)
		}
		if !row.Pass {
			if row.Stage == cudakorrect.StageStatic || row.Outcome == "compile_error" {
				card.Correctness.StaticFailures++
			}
		} else if card.Correctness.FirstPass == nil {
			card.Correctness.FirstPass = &row.Iteration
		}
		switch row.Stage {
		case cudakorrect.StageStatic:
			card.Stage = max(card.Stage, "S1")
		case cudakorrect.StageHostEmu:
			card.Stage = max(card.Stage, "S2")
		case cudakorrect.StageEquiv:
			card.Stage = max(card.Stage, "S3")
		case cudakorrect.StageOracle:
			card.Stage = max(card.Stage, "S4")
		default:
			return fmt.Errorf("unknown stage %q", row.Stage)
		}
		last = row
		return nil
	}); err != nil {
		return card, fmt.Errorf("decode iteration history: %w", err)
	}
	card.Correctness.Iterations = last.Iteration
	raw, ok := files["correctness/oracle_report.json"]
	if !ok && last.Iteration == 0 {
		return card, nil
	}
	var report oracleEvidence
	if err := json.Unmarshal(raw, &report); err != nil {
		return card, fmt.Errorf("decode oracle report: %w", err)
	}
	verdict, _ := json.Marshal(report.Verdict)
	recorded, _ := json.Marshal(last.Verdict)
	if last.Iteration == 0 || !bytes.Equal(verdict, recorded) {
		return card, fmt.Errorf("oracle report disagrees with iteration history")
	}
	for _, field := range cudakorrect.DefaultUnmeasured() {
		if !slices.Contains(report.Unmeasured, field) {
			return card, fmt.Errorf("oracle report omits unmeasured %s", field)
		}
	}
	card.Unmeasured = report.Unmeasured
	card.Correctness.Stale = report.Stale
	card.Correctness.Public = &report.Pass
	card.Pass = report.Pass && !report.Stale
	if report.FixtureSHA256 != "" {
		card.Artifacts["public_fixture_sha256"] = report.FixtureSHA256
	}
	if report.Holdout != nil {
		holdout := report.Holdout
		digest, err := hex.DecodeString(holdout.SHA256)
		if err != nil || len(digest) != 32 {
			return card, fmt.Errorf("invalid holdout fixture digest")
		}
		if (holdout.Status == "not_run") == report.Pass {
			return card, fmt.Errorf("holdout status disagrees with public verdict")
		}
		card.Artifacts["heldout_fixture_sha256"] = holdout.SHA256
		card.Correctness.HoldoutState = holdout.Status
		switch holdout.Status {
		case "pass", "holdout_mismatch", "error":
			pass := holdout.Status == "pass"
			card.Correctness.Holdout = &pass
			card.Pass = card.Pass && pass
		case "not_run":
			card.Pass = false
		default:
			return card, fmt.Errorf("unknown holdout status %q", holdout.Status)
		}
		if !card.Pass {
			card.Correctness.FirstPass = nil
		}
	}
	return card, nil
}

func gradeFile(path string) (scorecard, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return scorecard{}, err
	}
	card, err := grade(data)
	if err != nil || card.Correctness.Holdout == nil || !*card.Correctness.Holdout || card.Correctness.Stale {
		return card, err
	}
	// A public pass can precede a holdout pass. Use immutable per-check
	// snapshots, when available, to find the first joint pass.
	card.Correctness.FirstPass = nil
	for i := 1; i <= card.Correctness.Iterations; i++ {
		data, err := os.ReadFile(filepath.Join(filepath.Dir(path), fmt.Sprintf("iter-%03d.txtar", i)))
		if os.IsNotExist(err) {
			break
		}
		if err != nil {
			return card, err
		}
		prior, err := grade(data)
		if err != nil {
			return card, err
		}
		if prior.Correctness.Iterations != i || prior.Artifacts["heldout_fixture_sha256"] != card.Artifacts["heldout_fixture_sha256"] {
			return card, fmt.Errorf("iteration %d has inconsistent holdout evidence", i)
		}
		if prior.Pass {
			card.Correctness.FirstPass = &i
			break
		}
	}
	return card, nil
}

func eachJSONLine(data []byte, consume func([]byte) error) error {
	s := bufio.NewScanner(bytes.NewReader(data))
	s.Buffer(nil, 16<<20)
	for s.Scan() {
		if len(bytes.TrimSpace(s.Bytes())) > 0 {
			if err := consume(s.Bytes()); err != nil {
				return err
			}
		}
	}
	return s.Err()
}

func writeJSON(w io.Writer, value any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(value)
}
