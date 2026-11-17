//go:build !linux && !darwin

package runbookcmd

import (
	"errors"
	"os/exec"
)

func setGroup(cmd *exec.Cmd) {}

func killGroup(cmd *exec.Cmd, hard bool) { cmd.Process.Kill() }

func freeBytes(dir string) (int64, error) { return 0, errors.New("not supported on this system") }
