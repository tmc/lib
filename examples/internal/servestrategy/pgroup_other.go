//go:build !unix

package servestrategy

import "os/exec"

func setProcessGroup(cmd *exec.Cmd) {}
