//go:build !unix

package parityrun

import "os/exec"

func setProcessGroup(cmd *exec.Cmd) {}
