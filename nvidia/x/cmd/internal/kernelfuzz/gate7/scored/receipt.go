package scored

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

// MaxSmoke is the maximum number of joined inputs in a wire smoke arm.
const MaxSmoke = 4096

// Receipt describes persisted child-level evidence. Complete does not imply
// that the enclosing GPU lease has closed successfully.
type Receipt struct {
	Result        experiment.Result `json:"result"`
	Joined        int               `json:"joined_records"`
	WitnessSHA256 string            `json:"witness_sha256"`
	Failure       string            `json:"failure,omitempty"`
}

// RunSmoke writes a bounded evidence stream into a fresh directory. Header
// publication precedes launch. Finalization follows synced records and worker
// closure. An absent receipt.json indicates an interrupted or failed write.
func RunSmoke(ctx context.Context, dir string, cfg Config, routeA, nvbit Worker, key func(uint64, experiment.Input) launchjoin.Key) (Receipt, error) {
	return runAndRecord(ctx, dir, cfg, routeA, nvbit, key, MaxSmoke)
}

func runAndRecord(ctx context.Context, dir string, cfg Config, routeA, nvbit Worker, key func(uint64, experiment.Input) launchjoin.Key, limit int) (_ Receipt, retErr error) {
	started := false
	defer func() {
		if !started {
			// Run owns cleanup only after both workers have been passed to it.
			cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
			defer cancel()
			for _, worker := range [...]Worker{routeA, nvbit} {
				if worker != nil {
					retErr = errors.Join(retErr, worker.Abort(cleanup))
				}
			}
		}
	}()
	if routeA == nil || nvbit == nil {
		return Receipt{}, fmt.Errorf("missing separate fixture worker")
	}
	if cfg.Experiment.Count < 1 || cfg.Experiment.Count > limit {
		return Receipt{}, fmt.Errorf("fixture run requires 1 to %d inputs", limit)
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return Receipt{}, err
	}
	if err := writeJSON(dir, "header.json", cfg); err != nil {
		return Receipt{}, err
	}
	f, err := os.OpenFile(filepath.Join(dir, "joined.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
	if err != nil {
		return Receipt{}, err
	}
	h := sha256.New()
	out := bufio.NewWriter(f)
	records := newRecordWriter(out, h)
	started = true
	result, runErr := Run(ctx, cfg, routeA, nvbit, key, records.keep)
	if cfg.ProtocolSHA256 != "" {
		// Timing retains raw numerical evidence but exposes no campaign endpoint.
		result.Findings = nil
	}
	flushErr := out.Flush()
	syncErr := f.Sync()
	closeErr := f.Close()
	r := Receipt{Result: result, Joined: records.count, WitnessSHA256: fmt.Sprintf("%x", h.Sum(nil))}
	if err := errors.Join(flushErr, syncErr, closeErr); err != nil {
		r.Result.Complete = false
		return r, errors.Join(runErr, fmt.Errorf("persist joined receipts: %w", err))
	}
	if runErr != nil {
		r.Failure = runErr.Error()
	}
	if err := writeJSON(dir, "receipt.json", r); err != nil {
		r.Result.Complete = false
		return r, errors.Join(runErr, err)
	}
	return r, runErr
}

type recordWriter struct {
	encoder *json.Encoder
	count   int
}

func newRecordWriter(w io.Writer, h hash.Hash) *recordWriter {
	return &recordWriter{encoder: json.NewEncoder(io.MultiWriter(w, h))}
}

func (w *recordWriter) keep(record Record) error {
	if err := w.encoder.Encode(record); err != nil {
		return err
	}
	w.count++
	return nil
}

func writeJSON(dir, name string, data any) error {
	f, err := os.CreateTemp(dir, ".record-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	enc := json.NewEncoder(f)
	if err := errors.Join(enc.Encode(data), f.Sync(), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), filepath.Join(dir, name))
}
