package eval

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"sync"
	"time"
)

// A Record is the raw evidence of one run a gate made. The sequence sets
// RunID and Gate when it writes the record, so a runner cannot cite a record
// from another run.
type Record struct {
	RunID   string    `json:"run_id"`
	Gate    Kind      `json:"gate"`
	Name    string    `json:"name"`
	Device  string    `json:"device,omitempty"` // DeviceID of the device, empty for host-only runs
	Driver  string    `json:"driver,omitempty"`
	Toolkit string    `json:"toolkit,omitempty"`
	Start   time.Time `json:"start"`
	End     time.Time `json:"end"`
	Samples []float64 `json:"samples,omitempty"` // raw timing samples in run order
	Output  []byte    `json:"output,omitempty"`  // raw tool output, such as go test -json
	// Format says how a Derivation reads the record, such as
	// FormatTest2JSON, and ExitCode is the exit status of the command
	// that wrote Output.
	Format   string `json:"format,omitempty"`
	ExitCode int    `json:"exit_code,omitempty"`
}

// DeviceID returns the hashed form of a device identity, such as a GPU UUID,
// for use in [Record.Device].
func DeviceID(identity string) string {
	sum := sha256.Sum256([]byte(identity))
	return "sha256:" + hex.EncodeToString(sum[:])
}

// A Ref cites a written record by its path and the SHA-256 of its bytes.
type Ref struct {
	Path   string `json:"path"` // slash-separated, relative to the record store
	SHA256 string `json:"sha256"`
}

// A RecordWriter stores records and returns a reference to each.
type RecordWriter interface {
	WriteRecord(r *Record) (Ref, error)
}

// A DirStore writes records as JSON files in a directory, named by gate and
// write order. The receipt is meant to sit beside them, so that
// os.DirFS(Dir) resolves its references.
type DirStore struct {
	Dir string

	mu sync.Mutex
	n  int
}

// WriteRecord writes r to a new file under s.Dir/records and returns its
// reference. The file is written to a temporary name and renamed, so a
// reader never sees a partial record.
func (s *DirStore) WriteRecord(r *Record) (Ref, error) {
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return Ref{}, fmt.Errorf("encode record: %w", err)
	}
	b = append(b, '\n')
	s.mu.Lock()
	s.n++
	rel := path.Join("records", fmt.Sprintf("%03d-%s.json", s.n, r.Gate))
	s.mu.Unlock()
	name := filepath.Join(s.Dir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		return Ref{}, fmt.Errorf("write record: %w", err)
	}
	if _, err := os.Stat(name); err == nil {
		return Ref{}, fmt.Errorf("write record: %s exists", name)
	}
	tmp := name + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return Ref{}, fmt.Errorf("write record: %w", err)
	}
	if err := os.Rename(tmp, name); err != nil {
		os.Remove(tmp)
		return Ref{}, fmt.Errorf("write record: %w", err)
	}
	return Ref{Path: rel, SHA256: hash(b)}, nil
}

func hash(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// Verify rechecks r against the records in fsys. It reports every problem it
// finds: a record that is missing, whose bytes do not match its hash, or that
// names another run or gate, or is cited twice; gates out of sequence order;
// a gate after the first non-passing one that is not NOT_RUN or cites
// records; evidence other than what a gate's [Derivation] derives from its
// records; and a gate status or verdict that the evidence does not support.
func Verify(fsys fs.FS, r *Receipt) error {
	var errs []error
	fail := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }
	if r.Schema != Schema {
		fail("schema %q, want %q", r.Schema, Schema)
	}
	if r.RunID == "" {
		fail("receipt has no run id")
	}
	if err := r.Candidate.check(); err != nil {
		fail("%v", err)
	}
	if !(r.Alpha > 0 && r.Alpha < 1) {
		fail("alpha %v not in (0, 1)", r.Alpha)
	}
	if len(r.Gates) != len(order) {
		fail("%d gates, want %d", len(r.Gates), len(order))
	}
	var stopped Kind
	seen := make(map[string]bool)
	for i := range r.Gates {
		g := &r.Gates[i]
		if i < len(order) && g.Gate != order[i] {
			fail("gate %d is %s, want %s", i, g.Gate, order[i])
		}
		var recs []*Record
		recsOK := true
		for _, ref := range g.Records {
			if seen[ref.Path] {
				fail("%s: record %s cited twice", g.Gate, ref.Path)
			}
			seen[ref.Path] = true
			rec, err := verifyRecord(fsys, ref, r.RunID, g.Gate)
			if err != nil {
				fail("%s: %v", g.Gate, err)
				recsOK = false
				continue
			}
			recs = append(recs, rec)
		}
		if d, ok := derivations[g.Gate]; ok && recsOK && len(recs) > 0 && g.Err == "" && stopped == "" {
			if err := d.Verify(g, recs); err != nil {
				fail("%s: %v", g.Gate, err)
			}
		}
		if stopped != "" {
			if g.Status != GateNotRun || g.Reason != stoppedReason(stopped) || len(g.Records) > 0 {
				fail("%s: ran after %s stopped the sequence", g.Gate, stopped)
			}
			continue
		}
		status, _ := judgeGate(g, r.Gates[:i], r.Alpha)
		if status != g.Status {
			fail("%s: status %s, evidence supports %s", g.Gate, g.Status, status)
		}
		if g.Status != GatePass {
			stopped = g.Gate
		}
	}
	if v, _ := decide(r.Gates); v != r.Verdict {
		fail("verdict %s, gates support %s", r.Verdict, v)
	}
	return errors.Join(errs...)
}

func verifyRecord(fsys fs.FS, ref Ref, runID string, gate Kind) (*Record, error) {
	b, err := fs.ReadFile(fsys, ref.Path)
	if err != nil {
		return nil, fmt.Errorf("read record: %w", err)
	}
	if got := hash(b); got != ref.SHA256 {
		return nil, fmt.Errorf("record %s: sha256 %s, receipt says %s", ref.Path, got, ref.SHA256)
	}
	var rec Record
	if err := admissionDecodeStrict(b, &rec); err != nil {
		return nil, fmt.Errorf("record %s: %w", ref.Path, err)
	}
	if rec.RunID != runID {
		return nil, fmt.Errorf("record %s is from run %q, not %q", ref.Path, rec.RunID, runID)
	}
	if rec.Gate != gate {
		return nil, fmt.Errorf("record %s is from gate %s", ref.Path, rec.Gate)
	}
	return &rec, nil
}
