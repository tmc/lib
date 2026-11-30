// Package gate7timing validates an unscored Gate 7 qualification schedule. It has
// no native entry point and acquires no GPU resources.
package gate7timing

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
)

// InputsPerArm is the number of joined inputs in each qualification arm.
const InputsPerArm = 100_000

const (
	stopAt     = 1000 * time.Second
	teardownAt = 1050 * time.Second
)

// Digest identifies a SHA-256 of a retained artifact.
type Digest [32]byte

// Pins names the signed protocol and the artifacts used throughout the run.
type Pins struct {
	Protocol Digest
	Runner   Digest
	RouteA   Digest
	NVBit    Digest
	Fixture  Digest
	Tools    Digest
}

func (p Pins) complete() bool {
	zero := Digest{}
	return p.Protocol != zero && p.Runner != zero && p.RouteA != zero &&
		p.NVBit != zero && p.Fixture != zero && p.Tools != zero
}

// Config binds timing inputs frozen before acquisition to verified runtime
// artifact pins. LeaseStart is the outer supervisor's monotonic anchor for
// acquisition, represented in this process. Setup and sealed runtime artifact
// building after acquisition count against the deadlines.
type Config struct {
	Pins
	LeaseID      string
	LeaseStart   time.Time
	ConstantSeed uint64
	ShuffledSeed uint64
	NullSeed     uint64
	Batch        int
	OutputDir    string
}

// Arm specifies one fresh, unscored instance in the frozen sequence.
type Arm struct {
	Pins
	Instance string
	Selector experiment.Arm
	Seed     uint64
	Inputs   int
	Batch    int
}

// Process records one child's process instance, exit, and completed launches.
// Identity distinguishes process instances across PID reuse and comes from
// the parent that starts and collects the process.
type Process struct {
	Identity  string
	Completed int
	ExitCode  int
	Reaped    bool
}

// ArmReceipt records one arm. Witness is the ordered timing-independent
// witness, excluding process and run labels. Artifacts binds the raw evidence.
type ArmReceipt struct {
	Arm          `json:"Arm"`
	RouteA       Process
	NVBit        Process
	Joined       int
	FirstOrdinal int
	LastOrdinal  int
	Witness      Digest
	Artifacts    Digest
	Finalized    bool
}

// RunArm starts two fresh children, validates each actual joined reply and
// reaps both children before returning, including after cancellation. It
// returns partial evidence on failure. dir is a fresh, existing arm directory.
type RunArm func(ctx context.Context, arm Arm, dir string) (ArmReceipt, error)

// Attempt retains scheduler-observed timing, child evidence and validation.
type Attempt struct {
	Spec          Arm
	Receipt       ArmReceipt
	Elapsed       time.Duration
	EndSinceLease time.Duration
	Failure       string
}

// Result retains all attempts, including the first failure. A successful
// sequence remains unqualified until VerifyClosure accepts lease evidence.
type Result struct {
	LeaseID   string
	Planned   int
	Validated int
	Joined    int
	RouteA    int
	NVBit     int
	Attempts  []Attempt
	Failure   string
}

// Closure describes authenticated evidence supplied by the outer lease
// supervisor after the holder has released the device.
type Closure struct {
	LeaseID           string
	Evidence          Digest
	ArmManifest       Digest
	Released          bool
	ExitCode          int
	InventoryVerified bool
}

// VerifyClosure validates the retained arm manifest after release. The caller
// authenticates closure.Evidence and obtains cfg from the signed protocol. The
// closure artifact must bind ArmManifest to the exact retained JSON bytes.
func VerifyClosure(cfg Config, manifest []byte, closure Closure) error {
	if err := checkFrozenConfig(cfg); err != nil {
		return err
	}
	return verifyClosure(cfg, manifest, closure, InputsPerArm)
}

func verifyClosure(cfg Config, manifest []byte, closure Closure, count int) error {
	if cfg.LeaseID == "" || closure.LeaseID != cfg.LeaseID ||
		closure.Evidence == (Digest{}) || !closure.Released ||
		closure.ExitCode != 0 || !closure.InventoryVerified ||
		closure.ArmManifest != sha256.Sum256(manifest) {
		return errors.New("missing successful timing lease closure evidence")
	}
	var r Result
	dec := json.NewDecoder(bytes.NewReader(manifest))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&r); err != nil {
		return fmt.Errorf("decode timing arm manifest: %w", err)
	}
	if err := dec.Decode(new(json.RawMessage)); err != io.EOF {
		return errors.New("trailing timing arm manifest data")
	}
	arms := schedule(cfg, count)
	if !cfg.Pins.complete() || cfg.Batch < 2 || cfg.Batch > count || cfg.Batch > 4096 ||
		r.LeaseID != cfg.LeaseID || r.Failure != "" ||
		r.Planned != len(arms) || r.Validated != len(arms) || len(r.Attempts) != len(arms) ||
		r.Joined != count*len(arms) || r.RouteA != r.Joined || r.NVBit != r.Joined {
		return errors.New("qualification arm sequence did not pass")
	}
	seen := make(map[string]bool)
	var priorEnd time.Duration
	for i, a := range r.Attempts {
		if a.Failure != "" || a.Spec != arms[i] || a.Elapsed <= 0 ||
			a.EndSinceLease < priorEnd || a.EndSinceLease >= stopAt ||
			a.Elapsed > a.EndSinceLease-priorEnd {
			return fmt.Errorf("%s: invalid timing attempt", arms[i].Instance)
		}
		if err := checkAttempt(a, seen); err != nil {
			return fmt.Errorf("%s: %w", arms[i].Instance, err)
		}
		priorEnd = a.EndSinceLease
	}
	return checkNull(r.Attempts[8], r.Attempts[9])
}

// Run executes the two ABBA blocks and identical-binary null pair. The
// supervisor must enforce the teardown cutoff if a child ignores cancellation.
func Run(ctx context.Context, cfg Config, runArm RunArm) (Result, error) {
	if err := checkFrozenConfig(cfg); err != nil {
		return Result{LeaseID: cfg.LeaseID, Planned: len(schedule(cfg, InputsPerArm)), Failure: err.Error()}, err
	}
	return run(ctx, cfg, runArm, time.Now, InputsPerArm)
}

func schedule(cfg Config, count int) []Arm {
	return []Arm{
		{cfg.Pins, "gc-a1", experiment.Guided, cfg.ConstantSeed, count, cfg.Batch},
		{cfg.Pins, "gc-b1", experiment.Constant, cfg.ConstantSeed, count, cfg.Batch},
		{cfg.Pins, "gc-b2", experiment.Constant, cfg.ConstantSeed, count, cfg.Batch},
		{cfg.Pins, "gc-a2", experiment.Guided, cfg.ConstantSeed, count, cfg.Batch},
		{cfg.Pins, "gs-a1", experiment.Guided, cfg.ShuffledSeed, count, cfg.Batch},
		{cfg.Pins, "gs-b1", experiment.Shuffled, cfg.ShuffledSeed, count, cfg.Batch},
		{cfg.Pins, "gs-b2", experiment.Shuffled, cfg.ShuffledSeed, count, cfg.Batch},
		{cfg.Pins, "gs-a2", experiment.Guided, cfg.ShuffledSeed, count, cfg.Batch},
		{cfg.Pins, "null-1", experiment.Constant, cfg.NullSeed, count, cfg.Batch},
		{cfg.Pins, "null-2", experiment.Constant, cfg.NullSeed, count, cfg.Batch},
	}
}

func run(ctx context.Context, cfg Config, runArm RunArm, now func() time.Time, count int) (Result, error) {
	arms := schedule(cfg, count)
	result := Result{LeaseID: cfg.LeaseID, Planned: len(arms)}
	fail := func(err error) (Result, error) {
		result.Failure = err.Error()
		return result, err
	}
	if runArm == nil || cfg.LeaseID == "" || !cfg.Pins.complete() || cfg.Batch < 2 ||
		cfg.Batch > count || cfg.Batch > 4096 || !filepath.IsAbs(cfg.OutputDir) ||
		cfg.LeaseStart.IsZero() || cfg.LeaseStart == cfg.LeaseStart.Round(0) {
		return fail(errors.New("invalid timing qualification config"))
	}
	elapsed := now().Sub(cfg.LeaseStart)
	if elapsed < 0 || elapsed >= stopAt {
		return fail(errors.New("outside timing qualification start window"))
	}
	ctx, cancel := context.WithTimeout(ctx, stopAt-elapsed)
	defer cancel()
	if err := os.Mkdir(cfg.OutputDir, 0o700); err != nil {
		return fail(fmt.Errorf("create timing directory: %w", err))
	}
	seen := make(map[string]bool)
	for _, arm := range arms {
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		if now().Sub(cfg.LeaseStart) >= stopAt {
			return fail(errors.New("timing qualification deadline"))
		}
		dir := filepath.Join(cfg.OutputDir, arm.Instance)
		if err := os.Mkdir(dir, 0o700); err != nil {
			return fail(fmt.Errorf("create %s directory: %w", arm.Instance, err))
		}
		start := now()
		if start.Sub(cfg.LeaseStart) >= stopAt {
			return fail(errors.New("timing qualification deadline"))
		}
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		receipt, err := runArm(ctx, arm, dir)
		end := now()
		attempt := Attempt{Spec: arm, Receipt: receipt, Elapsed: end.Sub(start), EndSinceLease: end.Sub(cfg.LeaseStart)}
		switch {
		case attempt.EndSinceLease >= teardownAt:
			err = errors.Join(err, errors.New("timing qualification teardown cutoff"))
		case attempt.EndSinceLease >= stopAt:
			err = errors.Join(err, errors.New("timing qualification deadline"))
		case ctx.Err() != nil:
			err = errors.Join(err, ctx.Err())
		case err == nil:
			err = checkAttempt(attempt, seen)
		}
		if err != nil {
			attempt.Failure = err.Error()
			result.Attempts = append(result.Attempts, attempt)
			return fail(fmt.Errorf("%s: %w", arm.Instance, err))
		}
		result.Attempts = append(result.Attempts, attempt)
		result.Validated++
		result.Joined += receipt.Joined
		result.RouteA += receipt.RouteA.Completed
		result.NVBit += receipt.NVBit.Completed
	}
	if err := checkNull(result.Attempts[8], result.Attempts[9]); err != nil {
		return fail(err)
	}
	return result, nil
}

func checkNull(first, second Attempt) error {
	if first.Receipt.Witness != second.Receipt.Witness {
		return errors.New("identical-binary null witnesses differ")
	}
	faster, slower := min(first.Elapsed, second.Elapsed), max(first.Elapsed, second.Elapsed)
	if nullDenominator*slower > nullNumerator*faster {
		return errors.New("identical-binary null timings exceed 1.10 ratio")
	}
	return nil
}

func checkAttempt(a Attempt, seen map[string]bool) error {
	r := a.Receipt
	if r.Arm != a.Spec || a.Elapsed <= 0 || !r.Finalized ||
		r.Witness == (Digest{}) || r.Artifacts == (Digest{}) ||
		r.Joined != a.Spec.Inputs || r.FirstOrdinal != 1 || r.LastOrdinal != r.Joined {
		return errors.New("invalid or incomplete arm receipt")
	}
	for _, p := range []Process{r.RouteA, r.NVBit} {
		if p.Identity == "" || seen[p.Identity] || !p.Reaped ||
			p.ExitCode != 0 || p.Completed != r.Joined {
			return errors.New("invalid, reused, or incomplete child process")
		}
		seen[p.Identity] = true
	}
	return nil
}
