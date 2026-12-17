//go:build !linux

package diag

import "os/exec"

// setParentDeath does nothing: only Linux has a parent-death signal.
func setParentDeath(cmd *exec.Cmd) {}
