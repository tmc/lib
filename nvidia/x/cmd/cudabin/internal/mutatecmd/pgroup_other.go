//go:build !unix

package mutatecmd

import "os/exec"

func setProcessGroup(cmd *exec.Cmd) {}
