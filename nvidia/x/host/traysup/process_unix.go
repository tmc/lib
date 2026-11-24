//go:build unix

package traysup

import (
	"os/exec"
	"syscall"
)

// configureWorkerProc isolates the worker in its own process group and, when
// configured, runs it under a separate UID/GID so it cannot read the
// supervisor's 0600 token file or exporter credentials.
func configureWorkerProc(cmd *exec.Cmd, uid, gid *uint32) {
	attr := &syscall.SysProcAttr{
		Setpgid: true,
	}
	if uid != nil || gid != nil {
		cred := &syscall.Credential{}
		if uid != nil {
			cred.Uid = *uid
		}
		if gid != nil {
			cred.Gid = *gid
		}
		attr.Credential = cred
	}
	cmd.SysProcAttr = attr
}

func signalProcessGroup(pid int, sig syscall.Signal) error {
	if pid <= 0 {
		return nil
	}
	return syscall.Kill(-pid, sig)
}

func terminateProcessGroup(pid int) error {
	return signalProcessGroup(pid, syscall.SIGTERM)
}

func killProcessGroup(pid int) error {
	return signalProcessGroup(pid, syscall.SIGKILL)
}
