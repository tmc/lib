package httpapi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// NewPromotionAuthorizer uses a retained cudaprof hillclimb JSONL snapshot
// as an [AdmissionGate.Authorize] policy. The embedding application must
// supply the trusted SHA-256 of the complete file from an independent trust
// source and the cohort it serves. Computing a pin from an untrusted upload
// does not establish authority. The returned policy retains no reader or file.
//
// The latest row carrying each receipt digest controls that receipt. A
// refusal with that digest revokes it. A refusal without a receipt digest,
// such as a Stage 1 failure, cannot identify or revoke an earlier approval.
func NewPromotionAuthorizer(r io.Reader, trustedSHA256, cohort string) (func(context.Context, string) error, error) {
	const maxSnapshot = 32 << 20
	const maxRow = 1 << 20
	if !receipt.ValidDigest(trustedSHA256) {
		return nil, errors.New("promotion snapshot: independently trusted SHA-256 is required")
	}
	sm, err := cuda.ParseSM(cohort)
	if err != nil || cohort != sm.Target() {
		return nil, fmt.Errorf("promotion snapshot: unsupported cohort %q", cohort)
	}
	if r == nil {
		return nil, errors.New("promotion snapshot: nil reader")
	}
	body, err := io.ReadAll(io.LimitReader(r, maxSnapshot+1))
	if err != nil {
		return nil, fmt.Errorf("read promotion snapshot: %w", err)
	}
	if len(body) > maxSnapshot {
		return nil, errors.New("promotion snapshot: exceeds 32 MiB")
	}
	if receipt.DigestBytes(body) != trustedSHA256 {
		return nil, errors.New("promotion snapshot: SHA-256 does not match trusted pin")
	}
	if len(body) == 0 || body[len(body)-1] != '\n' {
		return nil, errors.New("promotion snapshot: requires a complete newline-terminated ledger")
	}

	type identity struct{ kernel, baseline, candidate string }
	type decision struct {
		identity
		promoted bool
	}
	decisions := make(map[string]decision)
	rowNumber := 0
	for line := range bytes.SplitSeq(body[:len(body)-1], []byte("\n")) {
		rowNumber++
		if len(line) > maxRow {
			return nil, fmt.Errorf("promotion snapshot row %d: exceeds 1 MiB", rowNumber)
		}
		row, err := readPromotionRow(line)
		if err != nil {
			return nil, fmt.Errorf("promotion snapshot row %d: %w", rowNumber, err)
		}
		if row.Cohort != cohort {
			return nil, fmt.Errorf("promotion snapshot row %d: cohort %q does not match %q", rowNumber, row.Cohort, cohort)
		}
		if row.ReceiptSHA256 == "" {
			continue
		}
		artifact := identity{row.Kernel, row.BaseSHA256, row.CandidateSHA256}
		if previous, ok := decisions[row.ReceiptSHA256]; ok && previous.identity != artifact {
			return nil, fmt.Errorf("promotion snapshot row %d: receipt aliases a different kernel or artifact pair", rowNumber)
		}
		decisions[row.ReceiptSHA256] = decision{artifact, *row.Promoted}
	}
	return func(ctx context.Context, digest string) error {
		if ctx == nil {
			return errors.New("promotion snapshot: nil context")
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if !decisions[digest].promoted {
			return errors.New("receipt is not promoted in the pinned snapshot")
		}
		return nil
	}, nil
}

type promotionRow struct {
	Schema          string `json:"schema"`
	Cohort          string `json:"cohort"`
	Kernel          string `json:"kernel"`
	BaseSHA256      string `json:"base_sha256,omitempty"`
	CandidateSHA256 string `json:"candidate_sha256,omitempty"`
	Stage           int    `json:"stage"`
	Promoted        *bool  `json:"promoted"`
	DeadEnd         string `json:"dead_end,omitempty"`
	EvidenceSHA256  string `json:"evidence_sha256,omitempty"`
	ReceiptSHA256   string `json:"receipt_sha256,omitempty"`
}

func readPromotionRow(line []byte) (promotionRow, error) {
	var row promotionRow
	if err := validateJSON(line); err != nil {
		return row, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(line, &fields); err != nil {
		return row, err
	}
	// Scope the versioned identity fields to their exact spellings. In
	// particular, accepting an alias for an optional receipt member could
	// turn a refusal into a row that looks like it cannot revoke.
	for name := range fields {
		switch name {
		case "schema", "cohort", "kernel", "base_sha256", "candidate_sha256",
			"stage", "promoted", "dead_end", "evidence_sha256", "receipt_sha256",
			"evaluator_gpu_seconds", "details", "limiter_before", "limiter_after",
			"speedup", "abba_wall", "limiter_relief", "steering_action", "stall_relief", "provenance":
		default:
			return row, fmt.Errorf("unexpected member %q", name)
		}
	}
	if err := json.Unmarshal(line, &row); err != nil {
		return row, err
	}
	if row.Schema != "cudaprof-hillclimb-step/v1" || !validName(row.Kernel) ||
		(row.Stage != 1 && row.Stage != 2) || row.Promoted == nil {
		return row, errors.New("invalid schema, kernel, stage or promotion decision")
	}
	for name, hash := range map[string]string{"base_sha256": row.BaseSHA256, "candidate_sha256": row.CandidateSHA256,
		"evidence_sha256": row.EvidenceSHA256, "receipt_sha256": row.ReceiptSHA256} {
		if fields[name] != nil && !receipt.ValidDigest(hash) {
			return row, errors.New("invalid evidence or artifact digest")
		}
	}
	if row.ReceiptSHA256 != "" && (row.Stage != 2 || row.BaseSHA256 == "" || row.CandidateSHA256 == "" ||
		row.BaseSHA256 == row.CandidateSHA256 || row.EvidenceSHA256 == "") {
		return row, errors.New("receipt requires Stage 2 evidence and distinct artifact identities")
	}
	if *row.Promoted && (row.DeadEnd != "" || row.ReceiptSHA256 == "") {
		return row, errors.New("promotion requires a receipt without a refusal reason")
	}
	if !*row.Promoted && row.DeadEnd == "" {
		return row, errors.New("refusal requires a reason")
	}
	return row, nil
}
