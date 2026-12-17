package diag

import (
	"os/exec"
	"syscall"
)

// setParentDeath makes the kernel kill cmd's process when its parent dies,
// however the parent dies and whatever the child is doing: the child needs
// to run no code for it, so it covers a child that is stopped or has not
// yet reached [ServeQuarantine]. It reaches only the process cmd starts,
// not that process's descendants.
//
// The kernel sends the signal when the thread that started the child
// exits, not when the process does. The caller must keep that thread
// alive until the child has exited, or the child is killed early.
func setParentDeath(cmd *exec.Cmd) {
	if cmd.SysProcAttr == nil {
		cmd.SysProcAttr = &syscall.SysProcAttr{}
	}
	cmd.SysProcAttr.Pdeathsig = syscall.SIGKILL
}
