//go:build !unix

package traysup

import (
	"os"
	"os/exec"
)

func configureWorkerProc(_ *exec.Cmd, _, _ *uint32) {}

func terminateProcessGroup(pid int) error {
	p, err := os.FindProcess(pid)
	if err != nil {
		return err
	}
	return p.Kill()
}

func killProcessGroup(pid int) error {
	return terminateProcessGroup(pid)
}
