//go:build unix

package servestrategy

import (
	"os/exec"
	"syscall"
)

// setProcessGroup runs cmd in its own process group and kills the
// whole group on cancel so a timed-out servepair cannot leave a child
// server running or holding a GPU lock.
func setProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		if cmd.Process == nil {
			return nil
		}
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}
