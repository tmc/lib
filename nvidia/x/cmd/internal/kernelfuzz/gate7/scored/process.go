package scored

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/experiment"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredartifact"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/internal/scoredwire"
	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// RunProcessSmoke starts two fresh fixture-only children and records their
// joined evidence. The caller supplies already-built approved artifacts and
// verifies outer lease closure separately.
func RunProcessSmoke(ctx context.Context, dir string, cfg Config, files *scoredartifact.Set) (Receipt, error) {
	lease, err := lock.Ensure(ctx, lock.WithLabel("gate7-process-smoke"))
	if err != nil {
		return Receipt{}, fmt.Errorf("fixture wire smoke: %w", err)
	}
	defer lease.Close()
	if !filepath.IsAbs(dir) || files == nil {
		return Receipt{}, fmt.Errorf("fixture wire smoke requires a sealed set and absolute receipt path")
	}
	pins := files.Pins()
	if cfg.FixtureSHA256 != pins.FixtureSHA256 || cfg.ToolsSHA256 != pins.ToolsSHA256 ||
		cfg.PatchSHA256 != pins.PatchSHA256 || cfg.NVBitSHA256 != pins.NVBitSHA256 {
		return Receipt{}, fmt.Errorf("fixture wire smoke pins differ from sealed artifacts")
	}
	if cfg.Experiment.Count < 2 || cfg.Experiment.Count > scoredwire.MaxLaunches {
		return Receipt{}, fmt.Errorf("invalid fixture wire smoke count")
	}
	first := scoredwire.Key(scoredwire.Request{Ordinal: 1})
	if cfg.Kernel != first.Kernel || cfg.Grid != first.Grid || cfg.Block != first.Block {
		return Receipt{}, fmt.Errorf("wire smoke launch shape differs from fixture")
	}
	id, err := hex.DecodeString(cfg.Nonce)
	if err != nil || len(id) != 16 || cfg.Nonce != strings.ToLower(cfg.Nonce) ||
		!validSHA256(cfg.FixtureSHA256) || !validSHA256(cfg.ToolsSHA256) ||
		!validSHA256(cfg.PatchSHA256) || !validSHA256(cfg.NVBitSHA256) {
		return Receipt{}, fmt.Errorf("invalid fixture wire smoke pins")
	}
	if err := os.Mkdir(dir, 0o700); err != nil {
		return Receipt{}, err
	}
	a, err := startChild(ctx, cfg, files, dir, launchjoin.RouteA, processProfile{})
	if err != nil {
		return Receipt{}, err
	}
	b, err := startChild(ctx, cfg, files, dir, launchjoin.NVBit, processProfile{})
	if err != nil {
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), 5*time.Second)
		defer cancel()
		return Receipt{}, errors.Join(err, a.Abort(cleanup))
	}
	return RunSmoke(ctx, filepath.Join(dir, "joined"), cfg, a, b, func(ordinal uint64, in experiment.Input) launchjoin.Key {
		return scoredwire.Key(scoredwire.Request{Ordinal: ordinal, Input: in})
	})
}

func startChild(ctx context.Context, cfg Config, files *scoredartifact.Set, dir string, role launchjoin.Role, profile processProfile) (*pipeWorker, error) {
	childDir := filepath.Join(dir, string(role))
	paths, descriptors, err := files.Open(scoredwire.ReplyFD + 1)
	if err != nil {
		return nil, err
	}
	defer func() {
		for _, f := range descriptors {
			_ = f.Close()
		}
	}()
	prefix := "scored-"
	if profile.mode == scoredwire.Timing {
		prefix = "timing-"
	}
	cmd := exec.CommandContext(ctx, paths.Harness, paths.Fixture, paths.Patch, prefix+string(role), childDir)
	cmd.ExtraFiles = descriptors
	cmd.Env = runtimeEnv(os.Getenv)
	tool := cfg.PatchSHA256
	if role == launchjoin.NVBit {
		tool = cfg.NVBitSHA256
		cmd.Env = append(cmd.Env,
			"LD_PRELOAD="+paths.NVBit,
			scoredwire.NVBitToolPathEnv+"="+paths.NVBit,
			"NVBITCOV_FLUSH_PER_LAUNCH=1",
			"NVBITCOV_KERNEL_FILTER="+scoredwire.Kernel,
			"NVBITCOV_OUT="+filepath.Join(childDir, "live.cov"),
		)
	}
	cmd.Env = append(cmd.Env, scoredwire.NonceEnv+"="+cfg.Nonce,
		scoredwire.ToolsSHA256Env+"="+cfg.ToolsSHA256, scoredwire.ToolSHA256Env+"="+tool,
		scoredwire.FixtureSHA256Env+"="+cfg.FixtureSHA256)
	if profile.mode == scoredwire.Timing {
		cmd.Env = append(cmd.Env, scoredwire.ProtocolPathEnv+"="+profile.protocolPath,
			scoredwire.ProtocolSHA256Env+"="+cfg.ProtocolSHA256)
	}
	log, err := os.OpenFile(filepath.Join(dir, string(role)+".log"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return nil, err
	}
	return startPipeWorker(cmd, log, role, cfg.Nonce, profile.mode)
}

func runtimeEnv(getenv func(string) string) []string {
	env := []string{"PATH=/usr/bin:/bin", "LC_ALL=C", "TZ=UTC"}
	for _, key := range []string{"HOME", "TMPDIR", "GPU_LOCK_HELD", "GPU_LOCKDIR", "CUDA_VISIBLE_DEVICES"} {
		if value := getenv(key); value != "" {
			env = append(env, key+"="+value)
		}
	}
	return env
}

type processProfile struct {
	mode         scoredwire.Mode
	protocolPath string
}

type pipeWorker struct {
	startedAt time.Time
	mode      scoredwire.Mode
	ready     Ready
	seen      uint64
	done      uint64
	finished  bool
	role      launchjoin.Role
	nonce     string
	cmd       *exec.Cmd
	input     *os.File
	output    *os.File
	exit      chan struct{}
	err       error // immutable after exit is closed
}

func startPipeWorker(cmd *exec.Cmd, log *os.File, role launchjoin.Role, nonce string, mode scoredwire.Mode) (*pipeWorker, error) {
	started := false
	defer func() {
		if !started {
			_ = log.Close()
		}
	}()
	childInput, parentInput, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	defer childInput.Close()
	parentOutput, childOutput, err := os.Pipe()
	if err != nil {
		parentInput.Close()
		return nil, err
	}
	defer childOutput.Close()
	cmd.ExtraFiles = append([]*os.File{childInput, childOutput}, cmd.ExtraFiles...)
	cmd.Stdout, cmd.Stderr = log, log
	if err := cmd.Start(); err != nil {
		parentInput.Close()
		parentOutput.Close()
		return nil, err
	}
	w := &pipeWorker{mode: mode, startedAt: time.Now().UTC(), role: role, nonce: nonce, cmd: cmd, input: parentInput, output: parentOutput, exit: make(chan struct{})}
	started = true
	go func() {
		w.err = errors.Join(cmd.Wait(), log.Sync(), log.Close())
		close(w.exit)
	}()
	return w, nil
}

func deadline(ctx context.Context) time.Time {
	stop := time.Now().Add(scoredwire.Deadline)
	if deadline, ok := ctx.Deadline(); ok && deadline.Before(stop) {
		stop = deadline
	}
	return stop
}

func (w *pipeWorker) Ready(ctx context.Context) (Ready, error) {
	if err := w.output.SetReadDeadline(deadline(ctx)); err != nil {
		return Ready{}, err
	}
	v, err := w.mode.ReadReady(w.output)
	w.ready = Ready{Role: v.Role, Nonce: v.Nonce, FixtureSHA256: v.FixtureSHA256, ToolsSHA256: v.ToolsSHA256,
		ToolSHA256: v.ToolSHA256, DeviceOrdinal: v.DeviceOrdinal, DeviceName: v.DeviceName,
		ComputeMajor: v.Major, ComputeMinor: v.Minor, ProtocolSHA256: v.ProtocolSHA256}
	return w.ready, err
}

func (w *pipeWorker) Launch(ctx context.Context, ordinal uint64, in experiment.Input) (Reply, error) {
	stop := deadline(ctx)
	if err := w.input.SetWriteDeadline(stop); err != nil {
		return Reply{}, err
	}
	if err := w.mode.WriteRequest(w.input, scoredwire.Request{Ordinal: ordinal, Input: in}); err != nil {
		return Reply{}, err
	}
	if err := w.output.SetReadDeadline(stop); err != nil {
		return Reply{}, err
	}
	v, err := w.mode.ReadReply(w.output)
	if err == nil {
		w.seen++
	}
	return Reply(v), err
}

func (w *pipeWorker) Finish(ctx context.Context, ordinal uint64) error {
	if err := w.input.Close(); err != nil {
		return err
	}
	if err := w.output.SetReadDeadline(deadline(ctx)); err != nil {
		return err
	}
	done, err := w.mode.ReadDone(w.output)
	if err != nil {
		return err
	}
	if done.Role != w.role || done.Nonce != w.nonce || done.Completed != ordinal {
		return fmt.Errorf("fixture worker closure differs from plan")
	}
	w.done = done.Completed
	var extra [1]byte
	if n, err := w.output.Read(extra[:]); n != 0 || err != io.EOF {
		return fmt.Errorf("expected fixture stream EOF, got %d bytes and %v", n, err)
	}
	if err := w.output.Close(); err != nil {
		return err
	}
	closeCtx, cancel := context.WithDeadline(ctx, deadline(ctx))
	defer cancel()
	select {
	case <-w.exit:
		w.finished = w.err == nil
		return w.err
	case <-closeCtx.Done():
		return closeCtx.Err()
	}
}

func (w *pipeWorker) Abort(ctx context.Context) error {
	_ = w.input.Close()
	_ = w.output.Close()
	err := w.cmd.Process.Kill()
	if errors.Is(err, os.ErrProcessDone) {
		err = nil
	}
	select {
	case <-w.exit:
		return err
	case <-ctx.Done():
		return errors.Join(err, fmt.Errorf("fixture worker did not exit after abort: %w", ctx.Err()))
	}
}
