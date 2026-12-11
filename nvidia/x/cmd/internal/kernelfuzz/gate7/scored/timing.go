package scored

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/gate7timing"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredartifact"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// TimingRunner adapts the sealed fixed-fixture artifact set to the frozen
// unscored arm schedule. The caller verifies the outer lease closure.
func TimingRunner(files *scoredartifact.Set) gate7timing.RunArm {
	return func(ctx context.Context, arm gate7timing.Arm, dir string) (gate7timing.ArmReceipt, error) {
		return runTimingArm(ctx, arm, dir, files)
	}
}

func runTimingArm(ctx context.Context, arm gate7timing.Arm, dir string, files *scoredartifact.Set) (gate7timing.ArmReceipt, error) {
	out := gate7timing.ArmReceipt{Arm: arm}
	lease, err := lock.Ensure(ctx, lock.WithLabel("gate7-timing"))
	if err != nil {
		return out, err
	}
	defer lease.Close()
	if files == nil || !filepath.IsAbs(dir) || arm.Inputs != scoredwire.TimingLaunches {
		return out, fmt.Errorf("invalid timing arm fixture, path or input count")
	}
	protocol := gate7timing.FrozenProtocol()
	checked, err := gate7timing.CheckProtocol(protocol)
	if err != nil {
		return out, err
	}
	pins := files.Pins()
	if checked.Digest() != arm.Protocol ||
		fmt.Sprintf("%x", arm.Runner) != pins.HarnessSHA256 ||
		fmt.Sprintf("%x", arm.RouteA) != pins.PatchSHA256 ||
		fmt.Sprintf("%x", arm.NVBit) != pins.NVBitSHA256 ||
		fmt.Sprintf("%x", arm.Fixture) != pins.FixtureSHA256 ||
		fmt.Sprintf("%x", arm.Tools) != pins.ToolsSHA256 {
		return out, fmt.Errorf("timing arm pins differ from frozen protocol or sealed artifacts")
	}
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return out, err
	}
	shape := scoredwire.Key(scoredwire.Request{Ordinal: 1})
	cfg := Config{
		Experiment: experiment.Config{Arm: arm.Selector, Count: arm.Inputs, Batch: arm.Batch, Seed: arm.Seed},
		Nonce:      fmt.Sprintf("%x", nonce), FixtureSHA256: pins.FixtureSHA256, ToolsSHA256: pins.ToolsSHA256,
		PatchSHA256: pins.PatchSHA256, NVBitSHA256: pins.NVBitSHA256, ProtocolSHA256: fmt.Sprintf("%x", arm.Protocol),
		Kernel: shape.Kernel, Grid: shape.Grid, Block: shape.Block,
	}
	dir = filepath.Join(dir, "process")
	if err := os.Mkdir(dir, 0o700); err != nil {
		return out, err
	}
	path := filepath.Join(dir, "protocol.json")
	if err := os.WriteFile(path, protocol, 0o400); err != nil {
		return out, err
	}
	profile := processProfile{mode: scoredwire.Timing, protocolPath: path}
	a, err := startChild(ctx, cfg, files, dir, launchjoin.RouteA, profile)
	if err != nil {
		return out, err
	}
	b, err := startChild(ctx, cfg, files, dir, launchjoin.NVBit, profile)
	if err != nil {
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		abortErr := a.Abort(cleanup)
		out.RouteA = a.custody().Process
		return out, errors.Join(err, abortErr, writeJSON(dir, "route-a-partial.json", a.custody()))
	}
	joined, runErr := runAndRecord(ctx, filepath.Join(dir, "joined"), cfg, a, b,
		func(n uint64, in experiment.Input) launchjoin.Key {
			return scoredwire.Key(scoredwire.Request{Ordinal: n, Input: in})
		}, scoredwire.TimingLaunches)
	aState, bState := a.custody(), b.custody()
	out.RouteA, out.NVBit, out.Joined = aState.Process, bState.Process, joined.Joined
	if out.Joined != 0 {
		out.FirstOrdinal, out.LastOrdinal = 1, out.Joined
	}
	if err := errors.Join(runErr, writeJSON(dir, "children.json", []childCustody{aState, bState})); err != nil {
		return out, err
	}
	if !joined.Result.Complete || out.Joined != arm.Inputs {
		return out, fmt.Errorf("incomplete timing arm")
	}

	start := time.Now()
	w, err := verifyWitness(ctx, dir, cfg, joined.WitnessSHA256)
	if err != nil {
		return out, err
	}
	out.Witness = gate7timing.Digest(w.Hash)
	counts := struct {
		RawSnapshotBytes int64
		WitnessReadNS    int64
	}{w.RawBytes, time.Since(start).Nanoseconds()}
	if err := writeJSON(dir, "io-accounting.json", counts); err != nil {
		return out, err
	}
	out.Artifacts, err = digestInventory(ctx, dir, true)
	if err != nil {
		return out, err
	}
	out.Finalized = true
	return out, nil
}

type childCustody struct {
	Process gate7timing.Process
	Ready   Ready
	PID     int
	Started time.Time
	Replies uint64
	Done    uint64
}

func (w *pipeWorker) custody() childCustody {
	start := w.startedAt
	out := childCustody{Ready: w.ready, PID: w.cmd.Process.Pid, Started: start, Replies: w.seen, Done: w.done}
	out.Process.Identity = fmt.Sprintf("%s-%s-%d-%d", w.nonce, w.role, out.PID, start.UnixNano())
	out.Process.Completed = int(w.seen)
	out.Process.ExitCode = -1
	select {
	case <-w.exit:
		out.Process.Reaped = true
		out.Process.ExitCode = w.cmd.ProcessState.ExitCode()
	default:
	}
	if w.finished {
		out.Process.Completed = int(w.done)
	}
	return out
}

// digestInventory binds every retained regular file, including the raw
// snapshots and child logs. WalkDir traverses names in lexical order.
func digestInventory(ctx context.Context, dir string, durable bool) (gate7timing.Digest, error) {
	var result gate7timing.Digest
	sum := sha256.New()
	enc := json.NewEncoder(sum)
	if err := enc.Encode("gate7-timing-artifacts-v1"); err != nil {
		return result, err
	}
	err := filepath.WalkDir(dir, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		if entry.IsDir() {
			if !durable {
				return nil
			}
			f, err := os.Open(path)
			if err != nil {
				return err
			}
			return errors.Join(f.Sync(), f.Close())
		}
		if !entry.Type().IsRegular() {
			return fmt.Errorf("unexpected nonregular timing artifact: %s", path)
		}
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		h := sha256.New()
		size, readErr := io.Copy(h, file)
		if durable && readErr == nil {
			readErr = file.Sync()
		}
		if err := errors.Join(readErr, file.Close()); err != nil {
			return err
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		return enc.Encode(struct {
			Path   string
			Size   int64
			SHA256 string
		}{filepath.ToSlash(rel), size, fmt.Sprintf("%x", h.Sum(nil))})
	})
	if err != nil {
		return result, err
	}
	copy(result[:], sum.Sum(nil))
	return result, nil
}

// VerifyTimingEvidence reconstructs an arm witness from the raw, retained
// evidence after the children exit. It does not verify the outer lease.
func VerifyTimingEvidence(ctx context.Context, armDir string, r gate7timing.ArmReceipt) error {
	if !r.Finalized || r.Inputs != scoredwire.TimingLaunches || r.Joined != r.Inputs ||
		r.FirstOrdinal != 1 || r.LastOrdinal != r.Inputs {
		return fmt.Errorf("invalid completed timing arm receipt")
	}
	dir := filepath.Join(armDir, "process")
	var cfg Config
	if err := readJSON(filepath.Join(dir, "joined", "header.json"), &cfg); err != nil {
		return err
	}
	shape := scoredwire.Key(scoredwire.Request{Ordinal: 1})
	if cfg.Experiment != (experiment.Config{Arm: r.Selector, Count: r.Inputs, Batch: r.Batch, Seed: r.Seed}) ||
		cfg.ProtocolSHA256 != fmt.Sprintf("%x", r.Protocol) || cfg.ToolsSHA256 != fmt.Sprintf("%x", r.Tools) ||
		cfg.FixtureSHA256 != fmt.Sprintf("%x", r.Fixture) || cfg.PatchSHA256 != fmt.Sprintf("%x", r.Arm.Pins.RouteA) ||
		cfg.NVBitSHA256 != fmt.Sprintf("%x", r.Arm.Pins.NVBit) ||
		cfg.Kernel != shape.Kernel || cfg.Grid != shape.Grid || cfg.Block != shape.Block {
		return fmt.Errorf("retained timing arm header differs from receipt")
	}
	protocol, err := os.ReadFile(filepath.Join(dir, "protocol.json"))
	if err != nil {
		return err
	}
	checked, err := gate7timing.CheckProtocol(protocol)
	if err != nil || checked.Digest() != r.Protocol {
		return fmt.Errorf("retained protocol differs from timing arm")
	}
	var children []childCustody
	if err := readJSON(filepath.Join(dir, "children.json"), &children); err != nil {
		return err
	}
	if len(children) != 2 {
		return fmt.Errorf("want two retained timing children")
	}
	roles := [...]launchjoin.Role{launchjoin.RouteA, launchjoin.NVBit}
	pins := [...]string{cfg.PatchSHA256, cfg.NVBitSHA256}
	processes := [...]gate7timing.Process{r.RouteA, r.NVBit}
	for i, child := range children {
		ready, proc := child.Ready, child.Process
		if ready.Role != roles[i] || ready.Nonce != cfg.Nonce || ready.ProtocolSHA256 != cfg.ProtocolSHA256 ||
			ready.ToolSHA256 != pins[i] || ready.ToolsSHA256 != cfg.ToolsSHA256 || ready.FixtureSHA256 != cfg.FixtureSHA256 ||
			ready.DeviceOrdinal != 0 || ready.DeviceName != "NVIDIA GB10" || ready.ComputeMajor != 12 || ready.ComputeMinor != 1 ||
			child.PID <= 0 || child.Started.IsZero() || proc.Identity != fmt.Sprintf("%s-%s-%d-%d", cfg.Nonce, roles[i], child.PID, child.Started.UnixNano()) ||
			proc != processes[i] || !proc.Reaped || proc.ExitCode != 0 || proc.Completed != r.Inputs ||
			child.Done != uint64(r.Inputs) || child.Replies != child.Done {
			return fmt.Errorf("retained %s child evidence differs from receipt", roles[i])
		}
	}
	var joined Receipt
	if err := readJSON(filepath.Join(dir, "joined", "receipt.json"), &joined); err != nil {
		return err
	}
	if joined.Joined != r.Joined || !joined.Result.Complete || joined.Failure != "" || !validSHA256(joined.WitnessSHA256) {
		return fmt.Errorf("retained joined receipt differs from timing arm")
	}
	w, err := verifyWitness(ctx, dir, cfg, joined.WitnessSHA256)
	if err != nil {
		return err
	}
	if gate7timing.Digest(w.Hash) != r.Witness {
		return fmt.Errorf("reconstructed timing witness differs from receipt")
	}
	raw, err := digestInventory(ctx, dir, false)
	if err != nil {
		return err
	}
	if raw != r.Artifacts {
		return fmt.Errorf("retained timing artifact inventory differs from receipt")
	}
	return nil
}

func readJSON(path string, data any) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	dec := json.NewDecoder(io.LimitReader(f, 64<<10))
	dec.DisallowUnknownFields()
	if err := dec.Decode(data); err != nil {
		return err
	}
	if err := dec.Decode(new(json.RawMessage)); err != io.EOF {
		return fmt.Errorf("unexpected trailing data in %s", path)
	}
	return nil
}
