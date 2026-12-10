//go:build unix

package lock

import (
	"errors"
	"os/exec"
	"syscall"
	"time"
)

const runWaitDelay = 5 * time.Second

// configureRunCmd isolates the child in its own process group so cancelling ctx
// terminates the entire process group rather than leaving grandchildren behind.
func configureRunCmd(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		if errors.Is(err, syscall.ESRCH) {
			return nil
		}
		return err
	}
	cmd.WaitDelay = runWaitDelay
}
