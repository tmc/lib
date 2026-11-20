//go:build unix

package parityrun

import (
	"os/exec"
	"syscall"
)

// setProcessGroup runs cmd in its own process group and makes
// cancellation kill the whole group, since load_inline starts ninja and
// nvcc children.
func setProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}
