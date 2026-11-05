//go:build linux && !android

package gpucampaign

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"time"

	"golang.org/x/sys/unix"
)

// runProcessGroup uses Cmd only for its public path/environment preparation.
// The Linux child is owned through os.Process, so no Cmd watcher can race a
// group signal with reaping. External waiters and automatic child reaping
// violate this private ownership contract.
func runProcessGroup(ctx context.Context, cmd *exec.Cmd) error {
	output := cmd.Stdout
	if output == nil || cmd.Stderr != output || cmd.Stdin != nil || len(cmd.ExtraFiles) != 0 {
		return errors.New("process group requires runner-owned combined output and no stdin/extra files")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if cmd.Err != nil {
		return cmd.Err
	}
	if cmd.Path == "" {
		return errors.New("exec: no command")
	}
	if cmd.SysProcAttr == nil || !cmd.SysProcAttr.Setpgid {
		return errors.New("owned child process group required")
	}
	stdin, err := os.Open(os.DevNull)
	if err != nil {
		return err
	}
	defer stdin.Close()
	reader, writer, err := os.Pipe()
	if err != nil {
		return err
	}
	defer reader.Close()
	defer writer.Close()
	grace := cmd.WaitDelay
	env, err := commandEnvironment(cmd)
	if err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	process, err := os.StartProcess(cmd.Path, cmd.Args, &os.ProcAttr{
		Dir: cmd.Dir, Env: env, Files: []*os.File{stdin, writer, writer}, Sys: cmd.SysProcAttr,
	})
	if err != nil {
		return err
	}
	pid := process.Pid
	closeErr := writer.Close() // Child owns its dup; parent must allow EOF.
	copied := make(chan error, 1)
	go func() {
		_, copyErr := io.Copy(output, reader)
		pipeCloseErr := reader.Close()
		copied <- errors.Join(copyErr, pipeCloseErr)
	}()
	owner := groupOwner{
		pid: pid,
		observe: func() (bool, error) {
			var info unix.Siginfo
			err := unix.Waitid(unix.P_PID, pid, &info, unix.WEXITED|unix.WNOWAIT|unix.WNOHANG, nil)
			if err != nil {
				return false, err
			}
			if info.Signo == 0 {
				return false, nil
			}
			if info.Signo != int32(unix.SIGCHLD) {
				return false, errors.New("unexpected nonreaping wait signal")
			}
			return true, nil
		},
		kill: func() error { return killProcessGroup(process) },
		wait: func() error {
			state, err := process.Wait()
			if err == nil && !state.Success() {
				return &exec.ExitError{ProcessState: state}
			}
			return err
		},
		release: process.Release,
	}
	waitErr, deadline := owner.finish(ctx, grace)
	copyErr := drainGroupOutput(reader, copied, deadline)
	if copyErr != nil {
		return errors.Join(waitErr, closeErr, fmt.Errorf("process group %d output: %w", pid,
			errors.Join(errGroupUnconfirmed, copyErr)))
	}
	return errors.Join(waitErr, closeErr)
}

func processGroupDeadlineReason(err error, cap time.Duration) string {
	if errors.Is(err, errGroupSignaled) {
		return fmt.Sprintf("cap %v expired; process group killed", cap)
	}
	return fmt.Sprintf("cap %v expired before phase completed; no group signal claimed", cap)
}
