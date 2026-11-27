package kernelfuzz

import (
	"bufio"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/ir/contract"
)

// GPUReceipt records an externally supplied A/B/B/A benchmark result.
type GPUReceipt struct {
	BaselineMedianNs  float64  `json:"baseline_median_ns"`
	CandidateMedianNs float64  `json:"candidate_median_ns"`
	SpeedupPct        float64  `json:"speedup_pct"`
	ABBAConsistent    bool     `json:"abba_consistent"`
	ConsistencyNote   string   `json:"consistency_note,omitempty"`
	DeviceName        string   `json:"device_name,omitempty"`
	DriverVersion     string   `json:"driver_version,omitempty"`
	CUDAVersion       string   `json:"cuda_version,omitempty"`
	AdviseTopCauses   []string `json:"advise_top_causes,omitempty"`
}

// HillClimbEntry records one attempt. Attempt counts submissions of the same
// candidate, including a later submission with GPU evidence.
type HillClimbEntry struct {
	CandidateID string             `json:"candidate_id"`
	ParentID    string             `json:"parent_id,omitempty"`
	Attempt     uint64             `json:"attempt,omitempty"`
	Timestamp   *time.Time         `json:"timestamp,omitempty"`
	TargetArch  string             `json:"target_arch"`
	Stage1      *GateReceipt       `json:"stage1"`
	Stage2      *GPUReceipt        `json:"stage2,omitempty"`
	Optimizer   *OptimizerEvidence `json:"optimizer,omitempty"`
	Verdict     string             `json:"verdict"`
	Reason      string             `json:"reason"`

	// Set only after the planned evaluation verifies the site window.
	siteWindowDigest string
}

const (
	RejectedHostGate     = "rejected_host_gate"
	PendingGPU           = "pending_gpu"
	Accepted             = "accepted"
	RejectedRegression   = "rejected_regression"
	RejectedInconsistent = "rejected_inconsistent"
	RejectedLimiter      = "rejected_limiter"
)

// EvaluateCandidate runs the host gate before considering a GPU receipt.
// SpeedupPct is computed from the medians as percentage latency reduction.
func EvaluateCandidate(ctx context.Context, req GateRequest, stage2 *GPUReceipt) (HillClimbEntry, error) {
	stage1, err := RunHostGate(ctx, req)
	if err != nil {
		return HillClimbEntry{}, err
	}
	id, err := candidateID(req)
	if err != nil {
		return HillClimbEntry{}, err
	}
	e := HillClimbEntry{CandidateID: id, TargetArch: req.TargetArch, Stage1: stage1}
	if !stage1.Pass {
		e.Verdict = RejectedHostGate
		e.Reason = strings.Join(stage1.RejectReasons, ", ")
		return e, nil
	}
	return evaluateTiming(e, stage2), nil
}

func evaluateTiming(e HillClimbEntry, stage2 *GPUReceipt) HillClimbEntry {
	if stage2 == nil {
		e.Verdict, e.Reason = PendingGPU, "GPU receipt required"
		return e
	}
	gpu := *stage2
	gpu.AdviseTopCauses = append([]string(nil), stage2.AdviseTopCauses...)
	// Keep invalid numeric evidence serializable, with the verdict preserving
	// why it could not be used.
	gpu.SpeedupPct = 0
	b, c := gpu.BaselineMedianNs, gpu.CandidateMedianNs
	if !finite(b) {
		gpu.BaselineMedianNs = 0
	}
	if !finite(c) {
		gpu.CandidateMedianNs = 0
	}
	if finite(b) && finite(c) && b > 0 && c > 0 {
		if pct := 100 * (1 - c/b); finite(pct) {
			gpu.SpeedupPct = pct
		}
	}
	e.Stage2 = &gpu
	switch {
	case !gpu.ABBAConsistent:
		e.Verdict, e.Reason = RejectedInconsistent, "A/B/B/A timing is inconsistent"
		if gpu.ConsistencyNote != "" {
			e.Reason = gpu.ConsistencyNote
		}
	case !finite(b) || !finite(c) || b <= 0 || c <= 0:
		e.Verdict, e.Reason = RejectedInconsistent, "GPU medians must be finite and positive"
	default:
		if c >= b {
			e.Verdict, e.Reason = RejectedRegression, "candidate median did not improve"
		} else {
			e.Verdict, e.Reason = Accepted, "candidate median improved"
		}
	}
	return e
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

func candidateID(req GateRequest) (string, error) {
	var ptxDigest string
	if req.PTX != nil {
		ptxDigest = contract.SHA256Hex(req.PTX)
	}
	return candidateIDWithPTX(req, ptxDigest)
}

func candidateIDWithPTX(req GateRequest, ptxDigest string) (string, error) {
	// Hash a versioned tuple with typed fields so artifact boundaries and
	// formats remain part of the candidate identity.
	key := struct {
		Version                                        int
		Kernel, Target, IR, PTX, SASS, Cubin, Contract string
	}{Version: 1, Kernel: req.KernelName, Target: req.TargetArch, PTX: ptxDigest}
	if req.Module != nil {
		key.IR = contract.SHA256Hex([]byte(req.Module.String()))
	}
	if req.CandidateSASS != nil {
		key.SASS = contract.SHA256Hex(req.CandidateSASS)
	}
	if req.Cubin != nil {
		key.Cubin = contract.SHA256Hex(req.Cubin)
	}
	if req.Contract != nil {
		digest, err := req.Contract.CanonicalDigest()
		if err != nil {
			// Rejected contracts still need stable identities in the ledger.
			b, marshalErr := json.Marshal(req.Contract)
			if marshalErr != nil {
				return "", marshalErr
			}
			digest = contract.SHA256Hex(b)
		}
		key.Contract = digest
	}
	b, err := json.Marshal(key)
	if err != nil {
		return "", err
	}
	return contract.SHA256Hex(b), nil
}

// AppendLedger appends an entry with the next attempt number for its candidate.
func AppendLedger(path string, entry HillClimbEntry) error {
	_, err := AppendLedgerEntry(path, entry)
	return err
}

// AppendLedgerEntry appends an entry and returns it with its recorded attempt.
func AppendLedgerEntry(path string, entry HillClimbEntry) (HillClimbEntry, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR|os.O_APPEND, 0o644)
	if err != nil {
		return HillClimbEntry{}, err
	}
	defer f.Close()
	if err := lockLedger(f, true); err != nil {
		return HillClimbEntry{}, err
	}
	entries, err := readLedger(f)
	if err != nil {
		return HillClimbEntry{}, err
	}
	entry.Attempt = 1
	for _, old := range entries {
		if old.CandidateID == entry.CandidateID {
			if old.Attempt == math.MaxUint64 {
				return HillClimbEntry{}, errors.New("ledger attempt number exhausted")
			}
			entry.Attempt = old.Attempt + 1
		}
	}
	if entry.Verdict == Accepted && !entry.siteWindowQualified() {
		return HillClimbEntry{}, errors.New("planned optimizer acceptance requires verified site window evidence")
	}
	if err := validateLedgerEntry(entry); err != nil {
		return HillClimbEntry{}, err
	}
	b, err := json.Marshal(entry)
	if err != nil {
		return HillClimbEntry{}, err
	}
	if _, err = f.Write(append(b, '\n')); err != nil {
		return HillClimbEntry{}, err
	}
	if err = f.Sync(); err != nil {
		return HillClimbEntry{}, err
	}
	return entry, nil
}

// ReadLedger reads complete entries in append order.
func ReadLedger(path string) ([]HillClimbEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	if err := lockLedger(f, false); err != nil {
		return nil, err
	}
	return readLedger(f)
}

func readLedger(r io.Reader) ([]HillClimbEntry, error) {
	br := bufio.NewReader(r)
	var entries []HillClimbEntry
	attempts := make(map[string]uint64)
	for line := 1; ; line++ {
		b, err := br.ReadBytes('\n')
		if err == io.EOF && len(b) == 0 {
			return entries, nil
		}
		if err != nil {
			return nil, fmt.Errorf("ledger line %d: %w", line, err)
		}
		var e HillClimbEntry
		if err := json.Unmarshal(b, &e); err != nil {
			return nil, fmt.Errorf("ledger line %d: %w", line, err)
		}
		if err := validateLedgerEntry(e); err != nil {
			return nil, fmt.Errorf("ledger line %d: %w", line, err)
		}
		if e.Attempt != attempts[e.CandidateID]+1 {
			return nil, fmt.Errorf("ledger line %d: nonconsecutive candidate attempt", line)
		}
		attempts[e.CandidateID] = e.Attempt
		entries = append(entries, e)
	}
}

func validateLedgerEntry(e HillClimbEntry) error {
	if b, err := hex.DecodeString(e.CandidateID); err != nil || len(b) != 32 || e.Attempt == 0 || e.Stage1 == nil {
		return errors.New("invalid candidate ID, attempt, or host receipt")
	}
	switch e.Verdict {
	case RejectedHostGate:
		if !e.Stage1.Pass && e.Stage2 == nil {
			return nil
		}
	case PendingGPU:
		if e.Stage1.Pass && e.Stage2 == nil {
			return nil
		}
	case Accepted:
		if e.Stage1.Pass && faster(e.Stage2) && (e.Optimizer == nil || optimizerQualified(e.Optimizer, e.Stage1)) {
			return nil
		}
	case RejectedLimiter:
		if e.Stage1.Pass && faster(e.Stage2) && e.Optimizer != nil && !optimizerQualified(e.Optimizer, e.Stage1) {
			return nil
		}
	case RejectedRegression:
		if e.Stage1.Pass && validGPU(e.Stage2) && !faster(e.Stage2) {
			return nil
		}
	case RejectedInconsistent:
		if e.Stage1.Pass && e.Stage2 != nil && !validGPU(e.Stage2) {
			return nil
		}
	}
	return fmt.Errorf("receipt does not support verdict %q", e.Verdict)
}

func validGPU(g *GPUReceipt) bool {
	return g != nil && g.ABBAConsistent && finite(g.BaselineMedianNs) && finite(g.CandidateMedianNs) &&
		g.BaselineMedianNs > 0 && g.CandidateMedianNs > 0
}

func faster(g *GPUReceipt) bool { return validGPU(g) && g.CandidateMedianNs < g.BaselineMedianNs }

// BestAccepted selects the lowest accepted median, breaking ties by ID.
// Planned entries require live verification in this process. Reading the ledger
// retains their site provenance for audit without restoring that authority.
func BestAccepted(entries []HillClimbEntry) (HillClimbEntry, bool) {
	var best HillClimbEntry
	for _, e := range entries {
		if e.Verdict != Accepted || e.Stage1 == nil || !e.Stage1.Pass || !faster(e.Stage2) ||
			!e.siteWindowQualified() || (e.Optimizer != nil && !optimizerQualified(e.Optimizer, e.Stage1)) {
			continue
		}
		if best.Stage2 == nil || e.Stage2.CandidateMedianNs < best.Stage2.CandidateMedianNs ||
			(e.Stage2.CandidateMedianNs == best.Stage2.CandidateMedianNs && (e.CandidateID < best.CandidateID ||
				e.CandidateID == best.CandidateID && e.Attempt < best.Attempt)) {
			best = e
		}
	}
	return best, best.Stage2 != nil
}
