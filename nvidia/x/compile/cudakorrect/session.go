package cudakorrect

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
	"github.com/tmc/lib/nvidia/x/host/receipt"
)

// SessionConfig configures a correctness iteration [Session].
type SessionConfig struct {
	RunID          string
	KernelName     string
	BaselineSource string
	BaselineFiles  []BundleFile
	// Receipt supplies optional, independently collected kernel evidence.
	// NewSession validates and copies it. Host emulation alone produces
	// an oracle report.
	Receipt *receipt.Receipt
	Runner  *Runner
	Now     func() time.Time
}

// IterationRecord is one append-only JSONL record written to
// correctness/iterations.jsonl.
type IterationRecord struct {
	Iteration     int             `json:"iteration"`
	Timestamp     string          `json:"timestamp"`
	Label         string          `json:"label,omitempty"`
	Pass          bool            `json:"pass"`
	Stage         Stage           `json:"stage"`
	Outcome       hotswap.Outcome `json:"outcome"`
	Reason        string          `json:"reason,omitempty"`
	SourceSHA256  string          `json:"source_sha256"`
	FixtureSHA256 string          `json:"fixture_sha256,omitempty"`
	DiffBytes     int             `json:"diff_bytes"`
	Verdict       Verdict         `json:"verdict"`
}

// Iteration holds the complete artifacts and verdict for one candidate attempt.
type Iteration struct {
	Record    IterationRecord
	Candidate Candidate
	Diff      string
	Verdict   Verdict
}

// Session tracks a sequence of kernel candidate submissions against a fixed
// baseline, records iterations.jsonl history, and emits deterministic txtar
// bundles for any iteration. Construct a Session with [NewSession].
type Session struct {
	mu          sync.Mutex
	cfg         SessionConfig
	history     []Iteration
	receiptJSON []byte
}

// NewSession validates cfg and constructs a [Session].
func NewSession(cfg SessionConfig) (*Session, error) {
	if cfg.KernelName == "" || strings.ContainsAny(cfg.KernelName, `/\`) || strings.Contains(cfg.KernelName, "..") {
		return nil, fmt.Errorf("cudakorrect: invalid kernel name %q", cfg.KernelName)
	}
	if cfg.Runner == nil {
		return nil, fmt.Errorf("cudakorrect: session requires a non-nil Runner")
	}
	for _, f := range cfg.BaselineFiles {
		if err := validateBundlePath(f.Name); err != nil {
			return nil, err
		}
	}
	if cfg.RunID == "" {
		cfg.RunID = "run-" + SHA256Hex([]byte(cfg.KernelName + "\n" + cfg.BaselineSource))[:12]
	}
	if cfg.Now == nil {
		cfg.Now = func() time.Time { return time.Now().UTC() }
	}
	baseFiles := make([]BundleFile, len(cfg.BaselineFiles))
	for i, f := range cfg.BaselineFiles {
		baseFiles[i] = BundleFile{Name: f.Name, Data: append([]byte(nil), f.Data...)}
	}
	cfg.BaselineFiles = baseFiles
	var receiptJSON []byte
	if cfg.Receipt != nil {
		var err error
		receiptJSON, err = cfg.Receipt.MarshalIndent()
		if err != nil {
			return nil, fmt.Errorf("cudakorrect: supplied kernel receipt: %w", err)
		}
		cfg.Receipt = nil
	}
	return &Session{cfg: cfg, receiptJSON: receiptJSON}, nil
}

// Submit evaluates candidate through the session's [Runner], records the
// attempt in the session's iteration history (even on rejection), and returns
// the recorded [Iteration].
func (s *Session) Submit(ctx context.Context, candidate Candidate) (Iteration, error) {
	if s == nil {
		return Iteration{}, fmt.Errorf("cudakorrect: nil session")
	}
	for _, f := range candidate.ExtraFiles {
		if err := validateBundlePath(f.Name); err != nil {
			return Iteration{}, err
		}
	}
	if candidate.Name == "" {
		candidate.Name = s.cfg.KernelName
	}

	verdict, evalErr := s.cfg.Runner.Evaluate(ctx, candidate)
	verdict.Unmeasured = ensureUnmeasured(verdict.Unmeasured)
	if verdict.SourceSHA256 == "" {
		verdict.SourceSHA256 = SHA256Hex([]byte(candidate.Source))
	}

	basePath := fmt.Sprintf("kernel/%s.baseline.cu", s.cfg.KernelName)
	candPath := fmt.Sprintf("kernel/%s.candidate.cu", s.cfg.KernelName)
	diff := UnifiedDiff(basePath, candPath, s.cfg.BaselineSource, candidate.Source)

	candCopy := candidate
	if len(candidate.ExtraFiles) > 0 {
		candCopy.ExtraFiles = make([]BundleFile, len(candidate.ExtraFiles))
		for i, f := range candidate.ExtraFiles {
			candCopy.ExtraFiles[i] = BundleFile{Name: f.Name, Data: append([]byte(nil), f.Data...)}
		}
	}

	s.mu.Lock()
	iterNum := len(s.history) + 1
	ts := s.cfg.Now().UTC().Format(time.RFC3339Nano)
	rec := IterationRecord{
		Iteration:     iterNum,
		Timestamp:     ts,
		Label:         candidate.Label,
		Pass:          verdict.Pass,
		Stage:         verdict.Stage,
		Outcome:       verdict.Outcome,
		Reason:        verdict.Reason,
		SourceSHA256:  verdict.SourceSHA256,
		FixtureSHA256: verdict.FixtureSHA256,
		DiffBytes:     len(diff),
		Verdict:       verdict,
	}
	iter := Iteration{
		Record:    rec,
		Candidate: candCopy,
		Diff:      diff,
		Verdict:   verdict,
	}
	s.history = append(s.history, iter)
	s.mu.Unlock()

	return iter, evalErr
}

// History returns a snapshot of every recorded iteration in submission order.
func (s *Session) History() []Iteration {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]Iteration, len(s.history))
	copy(out, s.history)
	return out
}

// IterationsJSONL encodes the session's recorded iterations as newline-delimited
// JSON (one [IterationRecord] per line).
func (s *Session) IterationsJSONL() ([]byte, error) {
	if s == nil {
		return nil, fmt.Errorf("cudakorrect: nil session")
	}
	s.mu.Lock()
	iters := make([]Iteration, len(s.history))
	copy(iters, s.history)
	s.mu.Unlock()
	return marshalIterationsJSONL(iters)
}

func marshalIterationsJSONL(iters []Iteration) ([]byte, error) {
	var buf bytes.Buffer
	for _, it := range iters {
		line, err := json.Marshal(it.Record)
		if err != nil {
			return nil, fmt.Errorf("cudakorrect: marshal iteration %d: %w", it.Record.Iteration, err)
		}
		buf.Write(line)
		buf.WriteByte('\n')
	}
	return buf.Bytes(), nil
}

// Bundle returns the txtar header comment and deterministic [BundleFile] list
// for iteration iterNum (1-based). Passing iterNum == 0 selects the latest
// recorded iteration.
func (s *Session) Bundle(iterNum int) (string, []BundleFile, error) {
	if s == nil {
		return "", nil, fmt.Errorf("cudakorrect: nil session")
	}
	s.mu.Lock()
	n := len(s.history)
	if n == 0 {
		s.mu.Unlock()
		return "", nil, fmt.Errorf("cudakorrect: no iterations recorded")
	}
	if iterNum == 0 {
		iterNum = n
	}
	if iterNum < 1 || iterNum > n {
		s.mu.Unlock()
		return "", nil, fmt.Errorf("cudakorrect: iteration %d out of range [1,%d]", iterNum, n)
	}
	iters := make([]Iteration, iterNum)
	copy(iters, s.history[:iterNum])
	cfg := s.cfg
	s.mu.Unlock()

	iter := iters[iterNum-1]

	byName := make(map[string][]byte)
	setFile := func(name string, data []byte) error {
		if err := validateBundlePath(name); err != nil {
			return err
		}
		byName[name] = data
		return nil
	}

	// Caller-attached baseline and per-candidate files first; generated
	// correctness artifacts are authoritative for their canonical paths.
	for _, f := range cfg.BaselineFiles {
		if err := setFile(f.Name, append([]byte(nil), f.Data...)); err != nil {
			return "", nil, err
		}
	}
	for _, f := range iter.Candidate.ExtraFiles {
		if err := setFile(f.Name, append([]byte(nil), f.Data...)); err != nil {
			return "", nil, err
		}
	}

	name := cfg.KernelName
	if err := setFile(fmt.Sprintf("kernel/%s.baseline.cu", name), []byte(cfg.BaselineSource)); err != nil {
		return "", nil, err
	}
	if err := setFile(fmt.Sprintf("kernel/%s.candidate.cu", name), []byte(iter.Candidate.Source)); err != nil {
		return "", nil, err
	}
	if err := setFile(fmt.Sprintf("kernel/%s.diff", name), []byte(iter.Diff)); err != nil {
		return "", nil, err
	}
	if strings.TrimSpace(iter.Candidate.PTX) != "" {
		if err := setFile(fmt.Sprintf("compiled/%s.ptx", name), []byte(iter.Candidate.PTX)); err != nil {
			return "", nil, err
		}
	}
	if strings.TrimSpace(iter.Candidate.SASS) != "" {
		if err := setFile(fmt.Sprintf("compiled/%s.sass", name), []byte(iter.Candidate.SASS)); err != nil {
			return "", nil, err
		}
	}
	if strings.TrimSpace(iter.Candidate.TileIR) != "" {
		if err := setFile(fmt.Sprintf("ir/%s.tileir", name), []byte(iter.Candidate.TileIR)); err != nil {
			return "", nil, err
		}
	}

	findings := iter.Verdict.StaticFindings
	if findings == nil {
		findings = []StaticFinding{}
	}
	staticJSON, err := json.MarshalIndent(findings, "", "  ")
	if err != nil {
		return "", nil, fmt.Errorf("cudakorrect: marshal static diagnostics: %w", err)
	}
	staticJSON = append(staticJSON, '\n')
	if err := setFile("diagnostics/static.json", staticJSON); err != nil {
		return "", nil, err
	}

	oracleJSON, err := json.MarshalIndent(iter.Verdict, "", "  ")
	if err != nil {
		return "", nil, fmt.Errorf("cudakorrect: marshal oracle report: %w", err)
	}
	oracleJSON = append(oracleJSON, '\n')
	if err := setFile("correctness/oracle_report.json", oracleJSON); err != nil {
		return "", nil, err
	}

	jsonl, err := marshalIterationsJSONL(iters)
	if err != nil {
		return "", nil, err
	}
	if err := setFile("correctness/iterations.jsonl", jsonl); err != nil {
		return "", nil, err
	}

	if len(s.receiptJSON) != 0 {
		if err := setFile("receipt/kernelreceipt.json", bytes.Clone(s.receiptJSON)); err != nil {
			return "", nil, err
		}
	}

	delete(byName, "manifest.json")
	files := make([]BundleFile, 0, len(byName)+1)
	for k, v := range byName {
		files = append(files, BundleFile{Name: k, Data: v})
	}
	sortBundleFiles(files)

	manifestFile, err := buildManifestFile(cfg.RunID, cfg.KernelName, iter.Record.Iteration, iter.Verdict, files)
	if err != nil {
		return "", nil, err
	}
	out := make([]BundleFile, 0, len(files)+1)
	out = append(out, manifestFile)
	out = append(out, files...)

	status := "REJECTED"
	if iter.Verdict.Pass {
		status = "PASSED"
	}
	verdictLine := fmt.Sprintf("%s (%s)", status, iter.Verdict.Outcome)
	if iter.Verdict.Reason != "" {
		verdictLine = fmt.Sprintf("%s (%s: %s)", status, iter.Verdict.Outcome, iter.Verdict.Reason)
	}
	var hdr strings.Builder
	fmt.Fprintf(&hdr, "# Kernel Correctness Iteration Bundle\n")
	fmt.Fprintf(&hdr, "# run_id:       %s\n", cfg.RunID)
	fmt.Fprintf(&hdr, "# kernel:       %s (iteration=%d)\n", cfg.KernelName, iter.Record.Iteration)
	fmt.Fprintf(&hdr, "# verdict:      %s\n", verdictLine)
	if iter.Verdict.FixtureSHA256 != "" {
		fmt.Fprintf(&hdr, "# fixture_sha:  %s\n", iter.Verdict.FixtureSHA256)
	}
	fmt.Fprintf(&hdr, "# source_sha:   %s\n", iter.Verdict.SourceSHA256)
	fmt.Fprintf(&hdr, "# timing:       unmeasured (correctness-only harness)\n")

	return hdr.String(), out, nil
}

// FormatBundle builds and formats the txtar archive for iteration iterNum
// (or the latest iteration when iterNum == 0).
func (s *Session) FormatBundle(iterNum int) ([]byte, error) {
	hdr, files, err := s.Bundle(iterNum)
	if err != nil {
		return nil, err
	}
	return FormatTxtar(hdr, files), nil
}
