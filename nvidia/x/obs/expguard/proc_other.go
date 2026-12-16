//go:build !darwin && !linux

package expguard

import (
	"errors"
	"os"
	"os/exec"
)

func setProcessGroup(_ *exec.Cmd) {}

func killProcessGroup(pgid int) error {
	if pgid <= 1 {
		return nil
	}
	p, err := os.FindProcess(pgid)
	if err != nil {
		return nil
	}
	if err := p.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		return err
	}
	return nil
}

func statfsFreeBytes(_ string) (uint64, error) {
	return 0, errors.New("statfs unsupported on this platform")
}
